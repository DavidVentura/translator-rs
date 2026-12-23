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
use crate::identify::{Identified, LanguageDetection, Opening, identify};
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

fn run(
    spoken: SpokenLanguage,
    threads: NonZeroUsize,
    inbox: &Inbox,
    emit: &impl Fn(TranscriptionEvent),
) -> Result<(), TranscriptionError> {
    let detection = match spoken {
        SpokenLanguage::Known(model) => {
            let opening = Opening {
                audio: Vec::new(),
                skipped_samples: 0,
                end: None,
            };
            return transcribe(&model, threads, opening, inbox, emit);
        }
        SpokenLanguage::Detect(detection) => detection,
    };
    match identify(&detection, inbox)? {
        Identified::Silence(end) => end.map_or(Ok(()), ending),
        Identified::Candidate(candidate, opening) => {
            emit(TranscriptionEvent::LanguageDetected {
                language_code: candidate.language_code,
            });
            transcribe(&candidate.model, threads, opening, inbox, emit)
        }
    }
}

fn transcribe(
    model: &SpeechModel,
    threads: NonZeroUsize,
    opening: Opening,
    inbox: &Inbox,
    emit: &impl Fn(TranscriptionEvent),
) -> Result<(), TranscriptionError> {
    let models = load_models(model, threads)?;
    let language = model.language.as_str();
    // tinyasr would otherwise recognize in every language of the model.
    if !models.langs().contains(&language) {
        return Err(TranscriptionError::UnsupportedLanguage {
            language: language.to_string(),
        });
    }
    let mut session = Session::new(&models, &[language], Options::default());
    let skipped_seconds = opening.skipped_samples as f32 / tinyasr::SAMPLE_RATE as f32;
    let emit_all = |events: Vec<Event>| {
        events
            .into_iter()
            .filter_map(|event| convert(event, skipped_seconds))
            .for_each(emit)
    };
    for samples in opening.audio.chunks(BATCH_SAMPLES) {
        if inbox.is_closed() {
            return Ok(());
        }
        emit_all(session.push(samples));
    }
    if let Some(end) = opening.end {
        emit_all(session.finish());
        return ending(end);
    }
    loop {
        match inbox.next() {
            Next::Audio(samples) => emit_all(session.push(&samples)),
            Next::End(end) => {
                emit_all(session.finish());
                return ending(end);
            }
            Next::Closed => return Ok(()),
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
