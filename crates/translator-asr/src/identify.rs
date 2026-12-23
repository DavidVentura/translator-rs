use std::path::PathBuf;

use tinyasr::SAMPLE_RATE;
use tinyasr::lid::{Mode, Model};

use crate::event::TranscriptionError;
use crate::live::{Opening, SpeechModel, read_model_file};

const SECOND: usize = SAMPLE_RATE as usize;
const LISTEN_STEP_SAMPLES: usize = SECOND / 4;
const FIRST_GUESS_SPEECH_SAMPLES: usize = SECOND / 2;
const MIN_RELIABLE_SPEECH_SAMPLES: usize = SECOND;
const MAX_SPEECH_SAMPLES: usize = 4 * SECOND;
// Shorter speech too often looks like a language nobody asked for.
const MIN_REFUSABLE_SPEECH_SAMPLES: usize = 2 * SECOND;
const PAUSE_SAMPLES: usize = 3 * SECOND / 2;
// Speech can be under way for a moment before the detector reports it.
const KEPT_SILENCE_SAMPLES: usize = SECOND;
const CONFIDENT: f32 = 0.8;
const FOREIGN: f32 = 0.9;
const OTHER_LANGUAGE: &str = "other";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeechCandidate {
    pub language_code: String,
    pub model: SpeechModel,
}

/// Where several candidates speak the identified language (Chinese scripts,
/// Norwegian standards), the first one wins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LanguageDetection {
    pub identifier: PathBuf,
    pub vad: PathBuf,
    pub candidates: Vec<SpeechCandidate>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Certainty {
    Leaning,
    Settled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoreSpeech {
    Expected,
    Unlikely,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Accept,
    Lean,
    Refuse,
    KeepListening,
}

fn verdict(candidate: f32, foreign: f32, speech_samples: usize, more: MoreSpeech) -> Verdict {
    if more == MoreSpeech::Expected && speech_samples < MIN_RELIABLE_SPEECH_SAMPLES {
        return if candidate >= CONFIDENT {
            Verdict::Lean
        } else {
            Verdict::KeepListening
        };
    }
    if candidate >= CONFIDENT {
        return Verdict::Accept;
    }
    if more == MoreSpeech::Expected && speech_samples < MAX_SPEECH_SAMPLES {
        return if candidate > foreign {
            Verdict::Lean
        } else {
            Verdict::KeepListening
        };
    }
    if speech_samples >= MIN_REFUSABLE_SPEECH_SAMPLES && foreign > FOREIGN {
        return Verdict::Refuse;
    }
    Verdict::Accept
}

fn base_language(code: &str) -> &str {
    code.split('-').next().unwrap_or(code)
}

fn load_identifier(detection: &LanguageDetection) -> Result<Model, TranscriptionError> {
    let failed = |reason: &str, path: &PathBuf| TranscriptionError::ModelLoad {
        reason: format!("{reason} ({})", path.display()),
    };
    let mut model = Model::from_bytes(&read_model_file(&detection.identifier)?)
        .map_err(|reason| failed(reason, &detection.identifier))?;
    model
        .set_vad(&read_model_file(&detection.vad)?)
        .map_err(|reason| failed(reason, &detection.vad))?;
    Ok(model)
}

pub(crate) struct Identifier<'a> {
    detection: &'a LanguageDetection,
    model: Model,
    audio: Vec<f32>,
    skipped_samples: usize,
    unheard_samples: usize,
    next_check: usize,
}

impl<'a> Identifier<'a> {
    pub(crate) fn load(detection: &'a LanguageDetection) -> Result<Self, TranscriptionError> {
        Ok(Self {
            detection,
            model: load_identifier(detection)?,
            audio: Vec::new(),
            skipped_samples: 0,
            unheard_samples: 0,
            next_check: FIRST_GUESS_SPEECH_SAMPLES,
        })
    }

    pub(crate) fn opening(&self) -> Opening {
        Opening {
            audio: self.audio.clone(),
            skipped_samples: self.skipped_samples,
        }
    }

    // None while there is nothing new to say about the language.
    pub(crate) fn hear(
        &mut self,
        samples: &[f32],
    ) -> Result<Option<(&'a SpeechCandidate, Certainty)>, TranscriptionError> {
        self.audio.extend(samples);
        self.unheard_samples += samples.len();
        if self.unheard_samples < LISTEN_STEP_SAMPLES {
            return Ok(None);
        }
        self.unheard_samples = 0;

        let Some((speech, speech_end)) = self.speech() else {
            let silence = self.audio.len().saturating_sub(KEPT_SILENCE_SAMPLES);
            self.audio.drain(..silence);
            self.skipped_samples += silence;
            return Ok(None);
        };
        let more = if self.audio.len() - speech_end >= PAUSE_SAMPLES {
            MoreSpeech::Unlikely
        } else {
            MoreSpeech::Expected
        };
        if more == MoreSpeech::Expected && speech.len() < self.next_check {
            return Ok(None);
        }
        self.next_check = (speech.len() / SECOND + 1) * SECOND;
        self.judge(&speech, more)
    }

    // None when nobody spoke.
    pub(crate) fn conclude(&self) -> Result<Option<&'a SpeechCandidate>, TranscriptionError> {
        let Some((speech, _)) = self.speech() else {
            return Ok(None);
        };
        let judged = self.judge(&speech, MoreSpeech::Unlikely)?;
        Ok(judged.map(|(candidate, _)| candidate))
    }

    fn speech(&self) -> Option<(Vec<f32>, usize)> {
        let ranges = self
            .model
            .speech_ranges(&self.audio)
            .expect("the identifier was loaded with a VAD");
        let &(_, speech_end) = ranges.last()?;
        let speech = ranges
            .iter()
            .flat_map(|&(start, end)| &self.audio[start..end])
            .copied()
            .collect();
        Some((speech, speech_end))
    }

    fn judge(
        &self,
        speech: &[f32],
        more: MoreSpeech,
    ) -> Result<Option<(&'a SpeechCandidate, Certainty)>, TranscriptionError> {
        let model = &self.model;
        let candidates = &self.detection.candidates;
        let probabilities = model.predict(speech, Mode::Fast);
        let allowed = candidates
            .iter()
            .map(|candidate| candidate.model.language.as_str())
            .collect::<Vec<_>>();
        let restricted = model.restrict(&probabilities, &allowed);
        let probability_of = |language: &str| {
            model
                .languages()
                .iter()
                .position(|known| known == language)
                .map_or(0.0, |index| restricted[index])
        };
        let mut best: Option<(&SpeechCandidate, f32)> = None;
        for candidate in candidates {
            let probability = probability_of(base_language(candidate.model.language.as_str()));
            if best.is_none_or(|(_, highest)| probability > highest) {
                best = Some((candidate, probability));
            }
        }
        let (candidate, probability) = best.expect("detection has candidates");
        let foreign = probability_of(OTHER_LANGUAGE);
        match verdict(probability, foreign, speech.len(), more) {
            Verdict::KeepListening => Ok(None),
            Verdict::Lean => Ok(Some((candidate, Certainty::Leaning))),
            Verdict::Accept => Ok(Some((candidate, Certainty::Settled))),
            Verdict::Refuse => Err(TranscriptionError::NoModelForLanguage {
                language: model
                    .top(&probabilities, 1)
                    .first()
                    .map(|(code, _)| code.to_string())
                    .filter(|code| code != OTHER_LANGUAGE),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_confident_match_is_accepted_early() {
        assert_eq!(
            verdict(0.85, 0.1, SECOND, MoreSpeech::Expected),
            Verdict::Accept
        );
    }

    #[test]
    fn a_match_in_very_little_speech_is_at_most_a_guess() {
        assert_eq!(
            verdict(0.95, 0.01, SECOND / 2, MoreSpeech::Expected),
            Verdict::Lean
        );
        assert_eq!(
            verdict(0.7, 0.2, SECOND / 2, MoreSpeech::Expected),
            Verdict::KeepListening
        );
    }

    #[test]
    fn a_language_less_likely_than_a_foreign_one_is_not_guessed() {
        assert_eq!(
            verdict(0.5, 0.4, 2 * SECOND, MoreSpeech::Expected),
            Verdict::Lean
        );
        assert_eq!(
            verdict(0.4, 0.5, 2 * SECOND, MoreSpeech::Expected),
            Verdict::KeepListening
        );
    }

    #[test]
    fn an_unclear_language_waits_for_more_speech_up_to_a_limit() {
        assert_eq!(
            verdict(0.4, 0.5, 3 * SECOND, MoreSpeech::Expected),
            Verdict::KeepListening
        );
        assert_eq!(
            verdict(0.4, 0.5, MAX_SPEECH_SAMPLES, MoreSpeech::Expected),
            Verdict::Accept
        );
    }

    #[test]
    fn a_foreign_language_is_refused_only_with_enough_speech() {
        assert_eq!(
            verdict(0.02, 0.98, 2 * SECOND, MoreSpeech::Unlikely),
            Verdict::Refuse
        );
        assert_eq!(
            verdict(0.02, 0.98, SECOND, MoreSpeech::Unlikely),
            Verdict::Accept
        );
    }
}
