use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tinyasr::{Event, Files, Models, Options, Session};
use translator_core::catalog::AsrModelLanguage;
use translator_core::thread_priority::BackgroundPriority;

use crate::event::{
    PushError, TranscribedWord, TranscriptionError, TranscriptionEvent, TranscriptionListener,
};
use crate::identify::{Certainty, Identifier, LanguageDetection, SpeechCandidate};
use crate::inbox::{BATCH_SAMPLES, Inbox, InputEnd, Next};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechModel {
    pub recognizer: PathBuf,
    pub vad: PathBuf,
    pub language: AsrModelLanguage,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpokenLanguage {
    Known(SpeechModel),
    Detect(LanguageDetection),
}

pub struct LiveTranscription {
    inbox: Arc<Inbox>,
}

impl LiveTranscription {
    // Models load on the worker so recording can start at once: audio pushed
    // meanwhile is queued.
    pub fn start(
        spoken: SpokenLanguage,
        threads: NonZeroUsize,
        listener: Arc<dyn TranscriptionListener>,
    ) -> Self {
        let inbox = Arc::new(Inbox::new());
        let worker_inbox = Arc::clone(&inbox);
        std::thread::Builder::new()
            .name("asr".to_string())
            .spawn(move || {
                // Entered before the first inference: the recognizer's pool
                // threads inherit it.
                let _priority = BackgroundPriority::enter();
                let emit = |event| {
                    if !worker_inbox.is_closed() {
                        listener.on_event(event);
                    }
                };
                // An unreported panic would leave the listener waiting forever.
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    run(spoken, threads, &worker_inbox, &emit)
                }))
                .unwrap_or(Err(TranscriptionError::WorkerPanicked));
                emit(match outcome {
                    Ok(()) => TranscriptionEvent::Finished,
                    Err(error) => TranscriptionEvent::Failed { error },
                });
                worker_inbox.close();
            })
            .expect("failed to spawn speech recognition thread");
        Self { inbox }
    }

    pub fn push(&self, samples: &[f32]) -> Result<(), PushError> {
        self.inbox.push(samples)
    }

    pub fn finish(&self) {
        self.inbox.finish();
    }

    pub fn cancel(&self) {
        self.inbox.close();
    }
}

impl Drop for LiveTranscription {
    // A caller that drops the handle right after `finish` still gets the flush.
    fn drop(&mut self) {
        self.inbox.close_unless_ending();
    }
}

fn ending(end: InputEnd) -> Result<(), TranscriptionError> {
    match end {
        InputEnd::Finished => Ok(()),
        InputEnd::FellBehind => Err(TranscriptionError::FellBehind),
    }
}

#[derive(Default)]
pub(crate) struct Opening {
    pub(crate) audio: Vec<f32>,
    pub(crate) skipped_samples: usize,
}

enum Outcome<'a> {
    Ended,
    // The input's end is set when it ended before the switch.
    Switched(&'a SpeechCandidate, Certainty, Option<InputEnd>),
}

// Keeps identifying the language while its best guess is already being transcribed.
struct Watch<'w, 'a> {
    identifier: &'w mut Identifier<'a>,
    guess: &'a SpeechCandidate,
}

fn run(
    spoken: SpokenLanguage,
    threads: NonZeroUsize,
    inbox: &Inbox,
    emit: &impl Fn(TranscriptionEvent),
) -> Result<(), TranscriptionError> {
    match spoken {
        SpokenLanguage::Known(model) => {
            let models = load_models(&model, threads)?;
            let mut session = open_session(&models, &model)?;
            transcribe(&mut session, Opening::default(), None, inbox, emit, None)?;
            Ok(())
        }
        SpokenLanguage::Detect(detection) => detect(&detection, threads, inbox, emit),
    }
}

fn detect(
    detection: &LanguageDetection,
    threads: NonZeroUsize,
    inbox: &Inbox,
    emit: &impl Fn(TranscriptionEvent),
) -> Result<(), TranscriptionError> {
    let mut identifier = Identifier::load(detection)?;
    let (mut candidate, mut certainty, mut end) = loop {
        match inbox.next() {
            Next::Audio(samples) => {
                if let Some((candidate, certainty)) = identifier.hear(&samples)? {
                    break (candidate, certainty, None);
                }
            }
            Next::End(end) => match identifier.conclude()? {
                Some(candidate) => break (candidate, Certainty::Settled, Some(end)),
                None => return ending(end),
            },
            Next::Closed => return Ok(()),
        }
    };
    let mut models = load_models(&candidate.model, threads)?;
    loop {
        emit(TranscriptionEvent::LanguageDetected {
            language_code: candidate.language_code.clone(),
        });
        let mut session = open_session(&models, &candidate.model)?;
        let opening = identifier.opening();
        let watch = match certainty {
            Certainty::Leaning => Some(Watch {
                identifier: &mut identifier,
                guess: candidate,
            }),
            Certainty::Settled => None,
        };
        match transcribe(&mut session, opening, end, inbox, emit, watch)? {
            Outcome::Ended => return Ok(()),
            Outcome::Switched(better, better_certainty, better_end) => {
                drop(session);
                if better.model.recognizer != candidate.model.recognizer {
                    models = load_models(&better.model, threads)?;
                }
                (candidate, certainty, end) = (better, better_certainty, better_end);
            }
        }
    }
}

fn open_session<'m>(
    models: &'m Models,
    model: &SpeechModel,
) -> Result<Session<'m>, TranscriptionError> {
    let language = model.language.as_str();
    // tinyasr would otherwise recognize in every language of the model.
    if !models.langs().contains(&language) {
        return Err(TranscriptionError::UnsupportedLanguage {
            language: language.to_string(),
        });
    }
    Ok(Session::new(models, &[language], Options::default()))
}

fn transcribe<'a>(
    session: &mut Session,
    opening: Opening,
    end: Option<InputEnd>,
    inbox: &Inbox,
    emit: &impl Fn(TranscriptionEvent),
    mut watch: Option<Watch<'_, 'a>>,
) -> Result<Outcome<'a>, TranscriptionError> {
    let skipped_seconds = opening.skipped_samples as f32 / tinyasr::SAMPLE_RATE as f32;
    let emit_all = |events: Vec<Event>| {
        events
            .into_iter()
            .filter_map(|event| convert(event, skipped_seconds))
            .for_each(emit)
    };
    for samples in opening.audio.chunks(BATCH_SAMPLES) {
        if inbox.is_closed() {
            return Ok(Outcome::Ended);
        }
        emit_all(session.push(samples));
    }
    if let Some(end) = end {
        emit_all(session.finish());
        return ending(end).map(|()| Outcome::Ended);
    }
    loop {
        match inbox.next() {
            Next::Audio(samples) => {
                if let Some(Watch { identifier, guess }) = &mut watch
                    && let Some((candidate, certainty)) = identifier.hear(&samples)?
                {
                    if candidate != *guess {
                        return Ok(Outcome::Switched(candidate, certainty, None));
                    }
                    if certainty == Certainty::Settled {
                        watch = None;
                    }
                }
                emit_all(session.push(&samples));
            }
            Next::End(end) => {
                if let Some(Watch { identifier, guess }) = &watch
                    && let Some(candidate) = identifier.conclude()?
                    && candidate != *guess
                {
                    return Ok(Outcome::Switched(candidate, Certainty::Settled, Some(end)));
                }
                emit_all(session.finish());
                return ending(end).map(|()| Outcome::Ended);
            }
            Next::Closed => return Ok(Outcome::Ended),
        }
    }
}

fn load_models(model: &SpeechModel, threads: NonZeroUsize) -> Result<Models, TranscriptionError> {
    let recognizer = read_model_file(&model.recognizer)?;
    let vad = read_model_file(&model.vad)?;
    let mut models = Models::load(Files {
        asr: &recognizer,
        vad: &vad,
    })
    .map_err(|reason| TranscriptionError::ModelLoad {
        reason: format!(
            "{reason} ({}, {})",
            model.recognizer.display(),
            model.vad.display()
        ),
    })?;
    models.set_threads(threads.get());
    Ok(models)
}

pub(crate) fn read_model_file(path: &Path) -> Result<Vec<u8>, TranscriptionError> {
    std::fs::read(path).map_err(|error| TranscriptionError::ModelLoad {
        reason: format!("{error} ({})", path.display()),
    })
}

fn convert(event: Event, skipped_seconds: f32) -> Option<TranscriptionEvent> {
    let transcribed = |word: tinyasr::Word| {
        TranscribedWord::from(tinyasr::Word {
            start: word.start + skipped_seconds,
            end: word.end + skipped_seconds,
            ..word
        })
    };
    match event {
        Event::Commit(words) => Some(TranscriptionEvent::Committed {
            words: words.into_iter().map(transcribed).collect(),
        }),
        Event::Partial { open, tail } => Some(TranscriptionEvent::Partial {
            words: open.into_iter().chain(tail).map(transcribed).collect(),
        }),
        Event::Eou { .. } => None,
        Event::Language(_) => unreachable!("only sent when several languages are allowed"),
        Event::Replace(_) => unreachable!("only sent with a paragraph model, which is never set"),
    }
}
