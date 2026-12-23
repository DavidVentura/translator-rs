use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};

use crate::event::PushError;

// Recognition throttles its own re-decoding to stay under real time, so a
// device this far behind is not going to catch up.
const MAX_BACKLOG_SAMPLES: usize = 30 * tinyasr::SAMPLE_RATE as usize;
// Small enough for a cancel to take effect promptly while catching up.
pub(crate) const BATCH_SAMPLES: usize = tinyasr::SAMPLE_RATE as usize / 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputEnd {
    Finished,
    FellBehind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Open,
    Ending(InputEnd),
    Closed,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Next {
    Audio(Vec<f32>),
    End(InputEnd),
    Closed,
}

struct State {
    samples: VecDeque<f32>,
    phase: Phase,
}

pub(crate) struct Inbox {
    state: Mutex<State>,
    changed: Condvar,
}

impl Inbox {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(State {
                samples: VecDeque::new(),
                phase: Phase::Open,
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("speech inbox poisoned")
    }

    pub(crate) fn push(&self, samples: &[f32]) -> Result<(), PushError> {
        let mut state = self.lock();
        match state.phase {
            Phase::Open => {}
            Phase::Ending(InputEnd::FellBehind) => return Err(PushError::FellBehind),
            Phase::Ending(InputEnd::Finished) | Phase::Closed => return Err(PushError::Ended),
        }
        let result = if state.samples.len() + samples.len() > MAX_BACKLOG_SAMPLES {
            state.phase = Phase::Ending(InputEnd::FellBehind);
            Err(PushError::FellBehind)
        } else {
            state.samples.extend(samples);
            Ok(())
        };
        self.changed.notify_one();
        result
    }

    pub(crate) fn finish(&self) {
        let mut state = self.lock();
        if state.phase == Phase::Open {
            state.phase = Phase::Ending(InputEnd::Finished);
            self.changed.notify_one();
        }
    }

    pub(crate) fn close(&self) {
        let mut state = self.lock();
        state.phase = Phase::Closed;
        state.samples = VecDeque::new();
        self.changed.notify_one();
    }

    pub(crate) fn close_unless_ending(&self) {
        let mut state = self.lock();
        if state.phase == Phase::Open {
            state.phase = Phase::Closed;
            state.samples = VecDeque::new();
            self.changed.notify_one();
        }
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.lock().phase == Phase::Closed
    }

    pub(crate) fn next(&self) -> Next {
        let mut state = self
            .changed
            .wait_while(self.lock(), |state| {
                state.phase == Phase::Open && state.samples.is_empty()
            })
            .expect("speech inbox poisoned");
        if state.phase == Phase::Closed {
            return Next::Closed;
        }
        if let Phase::Ending(end) = state.phase
            && state.samples.is_empty()
        {
            return Next::End(end);
        }
        let batch = state.samples.len().min(BATCH_SAMPLES);
        Next::Audio(state.samples.drain(..batch).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finishing_hands_out_all_queued_audio_first() {
        let inbox = Inbox::new();
        let audio = (0..BATCH_SAMPLES + 5)
            .map(|sample| sample as f32)
            .collect::<Vec<_>>();
        inbox.push(&audio).unwrap();
        inbox.finish();

        assert_eq!(inbox.push(&[0.0]), Err(PushError::Ended));
        assert_eq!(inbox.next(), Next::Audio(audio[..BATCH_SAMPLES].to_vec()));
        assert_eq!(inbox.next(), Next::Audio(audio[BATCH_SAMPLES..].to_vec()));
        assert_eq!(inbox.next(), Next::End(InputEnd::Finished));
    }

    #[test]
    fn a_full_backlog_ends_the_input_but_keeps_what_was_accepted() {
        let inbox = Inbox::new();
        inbox.push(&vec![0.5; MAX_BACKLOG_SAMPLES]).unwrap();

        assert_eq!(inbox.push(&[0.0]), Err(PushError::FellBehind));
        let mut accepted = 0;
        let end = loop {
            match inbox.next() {
                Next::Audio(batch) => accepted += batch.len(),
                other => break other,
            }
        };
        assert_eq!(accepted, MAX_BACKLOG_SAMPLES);
        assert_eq!(end, Next::End(InputEnd::FellBehind));
        inbox.finish();
        assert_eq!(inbox.push(&[0.0]), Err(PushError::FellBehind));
    }

    #[test]
    fn closing_drops_queued_audio_and_outlasts_finish() {
        let inbox = Inbox::new();
        inbox.push(&[0.0; 10]).unwrap();
        inbox.close();
        inbox.finish();

        assert_eq!(inbox.next(), Next::Closed);
        assert_eq!(inbox.push(&[0.0]), Err(PushError::Ended));
    }
}
