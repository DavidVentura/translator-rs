use std::path::Path;

use tinyasr::{SAMPLE_RATE, Vad, VadState};

use crate::event::TranscriptionError;
use crate::live::read_model_file;

// What Silero takes at a time.
const CHUNK_SAMPLES: usize = 512;
const SPEECH_STARTS_ABOVE: f32 = 0.5;
const SPEECH_ENDS_BELOW: f32 = 0.35;
// Anything shorter is more likely a click than a word.
const MIN_SPEECH_CHUNKS: usize = chunks_in_ms(130);
// Long enough to breathe or think between two sentences.
const FINAL_SILENCE_CHUNKS: usize = chunks_in_ms(1500);
const MAX_WAIT_CHUNKS: usize = chunks_in_ms(7000);

const fn chunks_in_ms(ms: usize) -> usize {
    (ms * SAMPLE_RATE as usize / 1000).div_ceil(CHUNK_SAMPLES)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Enum))]
pub enum Utterance {
    Awaited,
    Speaking,
    Over,
    NeverStarted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    Awaited { waited: usize, voiced: usize },
    Speaking { silent: usize },
    Over,
    NeverStarted,
}

impl Progress {
    const START: Self = Self::Awaited {
        waited: 0,
        voiced: 0,
    };

    fn after(self, speech_probability: f32) -> Self {
        match self {
            Self::Awaited { waited, voiced } => {
                let threshold = if voiced > 0 {
                    SPEECH_ENDS_BELOW
                } else {
                    SPEECH_STARTS_ABOVE
                };
                let waited = waited + 1;
                if speech_probability > threshold {
                    let voiced = voiced + 1;
                    return if voiced >= MIN_SPEECH_CHUNKS {
                        Self::Speaking { silent: 0 }
                    } else {
                        Self::Awaited { waited, voiced }
                    };
                }
                if waited >= MAX_WAIT_CHUNKS {
                    return Self::NeverStarted;
                }
                Self::Awaited { waited, voiced: 0 }
            }
            Self::Speaking { silent } => {
                let threshold = if silent > 0 {
                    SPEECH_STARTS_ABOVE
                } else {
                    SPEECH_ENDS_BELOW
                };
                if speech_probability > threshold {
                    return Self::Speaking { silent: 0 };
                }
                if silent + 1 >= FINAL_SILENCE_CHUNKS {
                    return Self::Over;
                }
                Self::Speaking { silent: silent + 1 }
            }
            Self::Over | Self::NeverStarted => self,
        }
    }

    fn utterance(self) -> Utterance {
        match self {
            Self::Awaited { .. } => Utterance::Awaited,
            Self::Speaking { .. } => Utterance::Speaking,
            Self::Over => Utterance::Over,
            Self::NeverStarted => Utterance::NeverStarted,
        }
    }
}

/// Tells when a speaker who says one thing has finished. Separate from the
/// transcription, which can lag behind the microphone and keeps going across pauses.
pub struct Endpointer {
    vad: Vad,
    vad_state: VadState,
    pending: Vec<f32>,
    progress: Progress,
}

impl Endpointer {
    pub fn load(vad: &Path) -> Result<Self, TranscriptionError> {
        let model = Vad::from_onnx(&read_model_file(vad)?).map_err(|reason| {
            TranscriptionError::ModelLoad {
                reason: format!("{reason} ({})", vad.display()),
            }
        })?;
        Ok(Self {
            vad: model,
            vad_state: VadState::new(),
            pending: Vec::new(),
            progress: Progress::START,
        })
    }

    pub fn hear(&mut self, samples: &[f32]) -> Utterance {
        self.pending.extend(samples);
        let whole = self.pending.len() / CHUNK_SAMPLES * CHUNK_SAMPLES;
        for chunk in self.pending[..whole].chunks_exact(CHUNK_SAMPLES) {
            let probability = self.vad.chunk(&mut self.vad_state, chunk);
            self.progress = self.progress.after(probability);
        }
        self.pending.drain(..whole);
        self.progress.utterance()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEECH: f32 = 0.9;
    const SILENCE: f32 = 0.01;

    fn after(progress: Progress, probability: f32, chunks: usize) -> Progress {
        std::iter::repeat_n(probability, chunks).fold(progress, Progress::after)
    }

    #[test]
    fn silence_after_speech_ends_the_utterance() {
        let spoken = after(Progress::START, SPEECH, 20);
        assert_eq!(spoken.utterance(), Utterance::Speaking);
        let pausing = after(spoken, SILENCE, FINAL_SILENCE_CHUNKS - 1);
        assert_eq!(pausing.utterance(), Utterance::Speaking);
        assert_eq!(pausing.after(SILENCE).utterance(), Utterance::Over);
    }

    #[test]
    fn speaking_again_restarts_the_silence() {
        let spoken = after(Progress::START, SPEECH, 20);
        let pausing = after(spoken, SILENCE, FINAL_SILENCE_CHUNKS - 1);
        let resumed = pausing.after(SPEECH);
        assert_eq!(
            after(resumed, SILENCE, FINAL_SILENCE_CHUNKS - 1).utterance(),
            Utterance::Speaking
        );
    }

    #[test]
    fn a_click_is_not_speech() {
        let clicked = after(Progress::START, SPEECH, MIN_SPEECH_CHUNKS - 1);
        assert_eq!(clicked.utterance(), Utterance::Awaited);
        assert_eq!(
            after(clicked.after(SILENCE), SPEECH, MIN_SPEECH_CHUNKS - 1).utterance(),
            Utterance::Awaited
        );
    }

    #[test]
    fn nobody_speaking_gives_up() {
        let waiting = after(Progress::START, SILENCE, MAX_WAIT_CHUNKS - 1);
        assert_eq!(waiting.utterance(), Utterance::Awaited);
        let gave_up = waiting.after(SILENCE);
        assert_eq!(gave_up.utterance(), Utterance::NeverStarted);
        assert_eq!(after(gave_up, SPEECH, 20), gave_up);
    }

    #[test]
    fn an_unsure_detector_neither_starts_nor_ends_speech() {
        let unsure = (SPEECH_STARTS_ABOVE + SPEECH_ENDS_BELOW) / 2.0;
        assert_eq!(
            after(Progress::START, unsure, 20).utterance(),
            Utterance::Awaited
        );
        assert_eq!(
            after(
                after(Progress::START, SPEECH, 20),
                unsure,
                FINAL_SILENCE_CHUNKS
            )
            .utterance(),
            Utterance::Speaking
        );
    }
}
