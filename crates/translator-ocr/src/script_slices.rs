//! The per-slice script classifier trained by `scripts/script_id`: 48px strips of any width in,
//! the probability of every script for each 8px slice out.

use std::collections::BTreeMap;

use image::{DynamicImage, RgbImage, imageops::FilterType};
use translator_core::api::{TranslatorError, TranslatorErrorKind};

use crate::mnn_inference::MnnSession;
use crate::ppocr::{PpocrScriptClass, PpocrScriptPrediction};

const HEIGHT: u32 = 48;
/// Strips are widened to a multiple of this, as in training, so that lines of about the same
/// length share a batch.
const WIDTH_STEP: u32 = 64;
const MAX_BATCH: usize = 16;
const MIN_STRIP_SIDE: u32 = 8;
const CONFIDENT_SHARE: f32 = 0.6;

/// How much of a line each script makes up, largest first. Empty when the line has no script to
/// tell, such as a price.
#[derive(Debug, Clone, Default)]
pub struct LineScripts(Vec<PpocrScriptPrediction>);

impl LineScripts {
    #[cfg(test)]
    pub(crate) fn new(shares: &[(PpocrScriptClass, f32)]) -> Self {
        Self(
            shares
                .iter()
                .map(|&(class, score)| PpocrScriptPrediction { class, score })
                .collect(),
        )
    }

    pub fn ranked(&self) -> &[PpocrScriptPrediction] {
        &self.0
    }

    /// The script of most of the line. Vietnamese is written in Latin letters, so a line torn
    /// between the two is surely in one of them.
    pub fn confident(&self) -> Option<PpocrScriptPrediction> {
        let latin_letters = |class| {
            matches!(
                class,
                PpocrScriptClass::Latin | PpocrScriptClass::Vietnamese
            )
        };
        let top = self.0.first()?;
        let score = self
            .0
            .iter()
            .filter(|part| {
                part.class == top.class || (latin_letters(part.class) && latin_letters(top.class))
            })
            .map(|part| part.score)
            .sum();
        (score >= CONFIDENT_SHARE).then_some(PpocrScriptPrediction {
            class: top.class,
            score,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceLabel {
    Script(PpocrScriptClass),
    /// Digits and punctuation, which every script uses.
    Shared,
    /// A script outside the list, or something that is not writing.
    Other,
    Blank,
}

/// The model's output order, which is `scripts.py`'s.
const LABELS: [SliceLabel; 28] = {
    use PpocrScriptClass::*;
    use SliceLabel::Script;
    [
        Script(Latin),
        Script(Cyrillic),
        Script(Greek),
        Script(Armenian),
        Script(Georgian),
        Script(Hebrew),
        Script(Arabic),
        Script(Devanagari),
        Script(Bengali),
        Script(Gurmukhi),
        Script(Gujarati),
        Script(Odia),
        Script(Tamil),
        Script(Telugu),
        Script(Kannada),
        Script(Malayalam),
        Script(Sinhala),
        Script(Thai),
        Script(Lao),
        Script(Khmer),
        Script(Myanmar),
        Script(Ethiopic),
        Script(ChineseOrJapanese),
        Script(Korean),
        Script(Vietnamese),
        SliceLabel::Shared,
        SliceLabel::Other,
        SliceLabel::Blank,
    ]
};

pub(crate) struct ScriptSliceModel {
    session: MnnSession,
}

impl ScriptSliceModel {
    pub(crate) const LABEL_COUNT: usize = LABELS.len();

    pub(crate) fn new(session: MnnSession) -> Self {
        Self { session }
    }

    pub(crate) fn classify_many(
        &self,
        crops: &[DynamicImage],
    ) -> Result<Vec<LineScripts>, TranslatorError> {
        let mut by_width: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (index, crop) in crops.iter().enumerate() {
            if crop.width().min(crop.height()) < MIN_STRIP_SIDE {
                continue;
            }
            let width = scaled_width(crop).div_ceil(WIDTH_STEP) * WIDTH_STEP;
            by_width.entry(width).or_default().push(index);
        }
        let mut lines = vec![LineScripts::default(); crops.len()];
        for (width, indices) in by_width {
            for batch in indices.chunks(MAX_BATCH) {
                let input: Vec<f32> = batch
                    .iter()
                    .flat_map(|&index| strip_planes(&crops[index], width))
                    .collect();
                let (output, shape) = self
                    .session
                    .run(&input, &[batch.len(), 3, HEIGHT as usize, width as usize])?;
                let &[count, LABEL_COUNT, slices] = shape.as_slice() else {
                    return Err(unexpected_shape(&shape));
                };
                if count != batch.len() || slices == 0 {
                    return Err(unexpected_shape(&shape));
                }
                for (&index, scores) in batch.iter().zip(output.chunks_exact(LABEL_COUNT * slices))
                {
                    lines[index] = line_scripts(scores, slices);
                }
            }
        }
        Ok(lines)
    }
}

const LABEL_COUNT: usize = ScriptSliceModel::LABEL_COUNT;

fn unexpected_shape(shape: &[usize]) -> TranslatorError {
    TranslatorError::new(
        TranslatorErrorKind::Internal,
        format!("script slice model output shape unexpected: {shape:?}"),
    )
}

fn scaled_width(crop: &DynamicImage) -> u32 {
    let scale = HEIGHT as f32 / crop.height().max(1) as f32;
    ((crop.width() as f32 * scale).round() as u32).max(1)
}

/// The strip at 48px height as three planes in -1..1. Its last column runs on to `width`, since
/// a flat colour would put an edge beside every short line.
fn strip_planes(crop: &DynamicImage, width: u32) -> Vec<f32> {
    let content = scaled_width(crop);
    let resized: RgbImage = crop
        .resize_exact(content, HEIGHT, FilterType::Triangle)
        .to_rgb8();
    (0..3)
        .flat_map(|channel| {
            let resized = &resized;
            (0..HEIGHT).flat_map(move |y| {
                (0..width).map(move |x| {
                    resized.get_pixel(x.min(content - 1), y)[channel] as f32 / 127.5 - 1.0
                })
            })
        })
        .collect()
}

/// Each script's share of a line from its slices (`scores` is labels x slices), out of everything
/// that is writing or could be mistaken for it. Shared characters do not vote, and a line that is
/// mostly those has no script.
fn line_scripts(scores: &[f32], slices: usize) -> LineScripts {
    let totals = || {
        LABELS
            .iter()
            .zip(scores.chunks_exact(slices))
            .map(|(label, row)| (*label, row.iter().sum::<f32>()))
    };
    let sum = |counts: fn(SliceLabel) -> bool| -> f32 {
        totals()
            .filter(|(label, _)| counts(*label))
            .map(|(_, total)| total)
            .sum()
    };
    let votes = sum(|label| matches!(label, SliceLabel::Script(_) | SliceLabel::Other));
    if votes <= sum(|label| label == SliceLabel::Shared) {
        return LineScripts::default();
    }
    let mut ranked: Vec<PpocrScriptPrediction> = totals()
        .filter_map(|(label, total)| match label {
            SliceLabel::Script(class) => Some(PpocrScriptPrediction {
                class,
                score: total / votes,
            }),
            SliceLabel::Shared | SliceLabel::Other | SliceLabel::Blank => None,
        })
        .collect();
    ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    LineScripts(ranked)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores(slices: &[&[(SliceLabel, f32)]]) -> Vec<f32> {
        LABELS
            .iter()
            .flat_map(|label| {
                slices.iter().map(move |slice| {
                    slice
                        .iter()
                        .find(|(named, _)| named == label)
                        .map_or(0.0, |(_, score)| *score)
                })
            })
            .collect()
    }

    const THAI: SliceLabel = SliceLabel::Script(PpocrScriptClass::Thai);
    const LAO: SliceLabel = SliceLabel::Script(PpocrScriptClass::Lao);

    #[test]
    fn line_takes_the_script_of_most_slices_and_ignores_blanks() {
        let line = scores(&[
            &[(THAI, 1.0)],
            &[(SliceLabel::Blank, 1.0)],
            &[(THAI, 0.5), (LAO, 0.5)],
            &[(SliceLabel::Shared, 1.0)],
        ]);
        let candidate = line_scripts(&line, 4).confident().expect("a script");
        assert_eq!(candidate.class, PpocrScriptClass::Thai);
        assert!((candidate.score - 0.75).abs() < 1e-6);
    }

    #[test]
    fn line_torn_between_latin_and_vietnamese_is_sure() {
        use PpocrScriptClass::{Cyrillic, Latin, Vietnamese};
        let top = |shares| LineScripts::new(shares).confident().map(|top| top.class);
        assert_eq!(top(&[(Vietnamese, 0.5), (Latin, 0.4)]), Some(Vietnamese));
        assert_eq!(top(&[(Latin, 0.5), (Vietnamese, 0.4)]), Some(Latin));
        assert_eq!(top(&[(Cyrillic, 0.5), (Latin, 0.4)]), None);
    }

    #[test]
    fn numbers_and_pictures_have_no_script() {
        let number = scores(&[&[(SliceLabel::Shared, 0.9), (LAO, 0.1)]]);
        assert!(line_scripts(&number, 1).confident().is_none());
        let picture = scores(&[&[(SliceLabel::Other, 0.8), (LAO, 0.2)]]);
        assert!(line_scripts(&picture, 1).confident().is_none());
        let empty = scores(&[&[(SliceLabel::Blank, 1.0)]]);
        assert!(line_scripts(&empty, 1).confident().is_none());
    }

    #[test]
    fn strip_keeps_its_aspect_and_runs_its_last_column_on() {
        let crop = DynamicImage::ImageRgb8(RgbImage::from_fn(20, 24, |x, _| {
            image::Rgb(if x < 10 { [0, 0, 0] } else { [255, 255, 255] })
        }));
        assert_eq!(scaled_width(&crop), 40);
        let planes = strip_planes(&crop, 64);
        assert_eq!(planes.len(), 3 * 48 * 64);
        assert_eq!(planes[0], -1.0);
        assert!(planes[39..64].iter().all(|&v| v == 1.0));
    }
}
