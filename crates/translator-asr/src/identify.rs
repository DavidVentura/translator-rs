use std::path::PathBuf;

use tinyasr::SAMPLE_RATE;
use tinyasr::lid::{Mode, Model};

use crate::event::TranscriptionError;
use crate::inbox::{Inbox, InputEnd, Next};
use crate::live::{SpeechModel, read_model_file};

const SECOND: usize = SAMPLE_RATE as usize;
const LISTEN_STEP_SAMPLES: usize = SECOND / 4;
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

pub(crate) struct Opening {
    pub(crate) audio: Vec<f32>,
    pub(crate) skipped_samples: usize,
    pub(crate) end: Option<InputEnd>,
}

pub(crate) enum Identified {
    Candidate(SpeechCandidate, Opening),
    // The input ended, or was cancelled, before anyone spoke.
    Silence(Option<InputEnd>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoreSpeech {
    Expected,
    Unlikely,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Accept,
    Refuse,
    KeepListening,
}

fn verdict(candidate: f32, foreign: f32, speech_samples: usize, more: MoreSpeech) -> Verdict {
    if candidate >= CONFIDENT {
        return Verdict::Accept;
    }
    if more == MoreSpeech::Expected && speech_samples < MAX_SPEECH_SAMPLES {
        return Verdict::KeepListening;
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

pub(crate) fn identify(
    detection: &LanguageDetection,
    inbox: &Inbox,
) -> Result<Identified, TranscriptionError> {
    let model = load_identifier(detection)?;
    let mut audio: Vec<f32> = Vec::new();
    let mut skipped_samples = 0;
    let mut unheard_samples = 0;
    let mut next_check = SECOND;
    loop {
        let end = match inbox.next() {
            Next::Audio(samples) => {
                unheard_samples += samples.len();
                audio.extend(samples);
                None
            }
            Next::End(end) => Some(end),
            Next::Closed => return Ok(Identified::Silence(None)),
        };
        if end.is_none() && unheard_samples < LISTEN_STEP_SAMPLES {
            continue;
        }
        unheard_samples = 0;

        let ranges = model
            .speech_ranges(&audio)
            .expect("the identifier was loaded with a VAD");
        let Some(&(_, speech_end)) = ranges.last() else {
            if end.is_some() {
                return Ok(Identified::Silence(end));
            }
            let silence = audio.len().saturating_sub(KEPT_SILENCE_SAMPLES);
            audio.drain(..silence);
            skipped_samples += silence;
            continue;
        };
        let speech = ranges
            .iter()
            .flat_map(|&(start, end)| &audio[start..end])
            .copied()
            .collect::<Vec<_>>();
        let more = if end.is_some() || audio.len() - speech_end >= PAUSE_SAMPLES {
            MoreSpeech::Unlikely
        } else {
            MoreSpeech::Expected
        };
        if more == MoreSpeech::Expected && speech.len() < next_check {
            continue;
        }
        next_check = (speech.len() / SECOND + 1) * SECOND;

        let probabilities = model.predict(&speech, Mode::Fast);
        let allowed = detection
            .candidates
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
        for candidate in &detection.candidates {
            let probability = probability_of(base_language(candidate.model.language.as_str()));
            if best.is_none_or(|(_, highest)| probability > highest) {
                best = Some((candidate, probability));
            }
        }
        let (candidate, probability) = best.expect("detection has candidates");
        let foreign = probability_of(OTHER_LANGUAGE);
        match verdict(probability, foreign, speech.len(), more) {
            Verdict::KeepListening => {}
            Verdict::Accept => {
                return Ok(Identified::Candidate(
                    candidate.clone(),
                    Opening {
                        audio,
                        skipped_samples,
                        end,
                    },
                ));
            }
            Verdict::Refuse => {
                return Err(TranscriptionError::NoModelForLanguage {
                    language: model
                        .top(&probabilities, 1)
                        .first()
                        .map(|(code, _)| code.to_string())
                        .filter(|code| code != OTHER_LANGUAGE),
                });
            }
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
