#[cfg(feature = "uniffi")]
uniffi::setup_scaffolding!();

mod endpoint;
mod event;
mod identify;
mod inbox;
mod live;

pub use endpoint::{Endpointer, Utterance};
pub use event::{
    PushError, TranscribedWord, TranscriptionError, TranscriptionEvent, TranscriptionListener,
    WordSpacing, transcript_text,
};
pub use identify::{LanguageDetection, SpeechCandidate};
pub use live::{LiveTranscription, SpeechModel, SpokenLanguage};

pub const SAMPLE_RATE: u32 = tinyasr::SAMPLE_RATE;
