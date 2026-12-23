use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Enum))]
pub enum WordSpacing {
    SpaceBefore,
    // Chinese characters and Khmer syllables each come as their own word.
    JoinedToPrevious,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Record))]
pub struct TranscribedWord {
    pub text: String,
    pub start_seconds: f32,
    pub end_seconds: f32,
    pub spacing: WordSpacing,
}

impl From<tinyasr::Word> for TranscribedWord {
    fn from(word: tinyasr::Word) -> Self {
        Self {
            text: word.text,
            start_seconds: word.start,
            end_seconds: word.end,
            spacing: if word.join {
                WordSpacing::JoinedToPrevious
            } else {
                WordSpacing::SpaceBefore
            },
        }
    }
}

pub fn transcript_text<'a>(words: impl IntoIterator<Item = &'a TranscribedWord>) -> String {
    words.into_iter().fold(String::new(), |mut text, word| {
        if !text.is_empty() && word.spacing == WordSpacing::SpaceBefore {
            text.push(' ');
        }
        text.push_str(&word.text);
        text
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Enum))]
pub enum TranscriptionError {
    ModelLoad { reason: String },
    UnsupportedLanguage { language: String },
    NoModelForLanguage { language: Option<String> },
    FellBehind,
    WorkerPanicked,
}

impl fmt::Display for TranscriptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ModelLoad { reason } => write!(f, "loading the speech model failed: {reason}"),
            Self::UnsupportedLanguage { language } => {
                write!(f, "the speech model does not recognize {language}")
            }
            Self::NoModelForLanguage { language } => write!(
                f,
                "no candidate speech model for the spoken language ({})",
                language.as_deref().unwrap_or("unknown")
            ),
            Self::FellBehind => write!(f, "speech recognition cannot keep up with the audio"),
            Self::WorkerPanicked => write!(f, "speech recognition crashed"),
        }
    }
}

impl std::error::Error for TranscriptionError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Error))]
pub enum PushError {
    Ended,
    FellBehind,
}

impl fmt::Display for PushError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ended => write!(f, "the transcription has ended"),
            Self::FellBehind => write!(f, "speech recognition cannot keep up with the audio"),
        }
    }
}

impl std::error::Error for PushError {}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "uniffi", derive(uniffi::Enum))]
pub enum TranscriptionEvent {
    // Can come again when more speech changes the guess: the words so far are
    // then replaced by the ones that follow.
    LanguageDetected { language_code: String },
    Committed { words: Vec<TranscribedWord> },
    Partial { words: Vec<TranscribedWord> },
    Finished,
    Failed { error: TranscriptionError },
}

#[cfg_attr(feature = "uniffi", uniffi::export(with_foreign))]
pub trait TranscriptionListener: Send + Sync {
    fn on_event(&self, event: TranscriptionEvent);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, spacing: WordSpacing) -> TranscribedWord {
        TranscribedWord {
            text: text.to_string(),
            start_seconds: 0.0,
            end_seconds: 0.0,
            spacing,
        }
    }

    #[test]
    fn joins_characters_without_spaces_and_words_with_them() {
        use WordSpacing::{JoinedToPrevious, SpaceBefore};
        let words = [
            word("你", SpaceBefore),
            word("好", JoinedToPrevious),
            word("world", SpaceBefore),
        ];
        assert_eq!(transcript_text(&words), "你好 world");
    }
}
