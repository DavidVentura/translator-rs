use std::sync::Mutex;

use rayon::prelude::*;

use crate::ppocr::{
    InkChannelOrder, PpocrEngine, PpocrProfile, PpocrScriptClass, PpocrScriptPrediction,
    PpocrScriptPredictions,
};
use crate::script_slices::LineScripts;
use translator_core::api::{LanguageCode, ScriptedLanguage, TranslatorError};
use translator_core::catalog::CatalogSnapshot;
use translator_core::catalog::{OcrPack, PackKind, PpocrScript};
use translator_core::ocr::{
    DetectedTextBox, OcrSourceSelection, OrientedRect, RecognizedTextLine, TextLine,
};
use translator_core::ocr::{
    PreparedImageOverlay, ReadingOrder, RecognizedImageOverlay, Rect, TextBlock,
};
use translator_core::script::Script;
use translator_core::settings::BackgroundMode;
use translator_raster::live_frame::StillImage;
use translator_raster::overlay::prepare_overlay_image;
use translator_raster::text_metrics::{LineMetrics, measure_line};
use translator_translate::engine::TranslationEngine;
use translator_translate::language_detect::detect_language_robust_code;
use translator_translate::translate::Translator;

/// Build the still image's display-orient RGB + detector downscale once. The caller (e.g. the
/// `OcrImage` handle) caches it so a staged detect→ocr pass doesn't rebuild it.
pub fn build_still_image(
    rgba_bytes: &[u8],
    width: u32,
    height: u32,
    max_image_size: u32,
) -> Result<StillImage, TranslatorError> {
    let det_max_pixels = saturating_square(max_image_size);
    StillImage::build_still_rgb(rgba_bytes, width, height, det_max_pixels)
        .map_err(|e| TranslatorError::ocr(format!("ppocr build still image failed: {e}")))
}

pub fn detect_boxes_from_still(
    ppocr: &PpocrEngine,
    still: &StillImage,
    width: u32,
    height: u32,
) -> Result<Vec<DetectedTextBox>, TranslatorError> {
    Ok(ppocr
        .detect_only_image(&still.rgb_det, PpocrProfile::Still)
        .map_err(|e| TranslatorError::ocr(format!("ppocr detection failed: {e}")))?
        .into_iter()
        .map(|b| scale_detected_box(b, still.det_to_full, width, height))
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub fn translate_image_rgba_ppocr_in_snapshot(
    engine: &Mutex<TranslationEngine>,
    ppocr: &PpocrEngine,
    snapshot: &CatalogSnapshot,
    still: &StillImage,
    rgba_bytes: &[u8],
    width: u32,
    height: u32,
    source_selection: &OcrSourceSelection,
    target_code: &LanguageCode,
    min_confidence: u32,
    background_mode: BackgroundMode,
    reading_order: Option<ReadingOrder>,
    // Detected boxes from a prior `detect_boxes_from_still` pass; when `Some`, detection is
    // skipped so the staged detect→translate path runs the detector only once.
    detection: Option<Vec<DetectedTextBox>>,
) -> Result<RecognizedImageOverlay, TranslatorError> {
    let rgb = &still.rgb;
    let det_boxes: Vec<DetectedTextBox> = match detection {
        Some(boxes) => boxes,
        None => detect_boxes_from_still(ppocr, still, width, height)?,
    };

    // Still images are display-oriented, so the canonical reading frame is R0.
    // Passing it explicitly (instead of None) pins the dewarp direction of
    // near-vertical strips — CJK vertical columns — to top-char-first; with
    // None the PCA sign for those strips is per-column noise.
    let scripts = match source_selection {
        OcrSourceSelection::Auto => {
            let predictions = ppocr
                .classify_text_boxes_image(
                    rgb,
                    &det_boxes,
                    Some(translator_core::coords::Quadrant::R0),
                )
                .map_err(|e| {
                    TranslatorError::ocr(format!("ppocr script classification failed: {e}"))
                })?;
            route_ppocr_predictions(ppocr, &predictions, &det_boxes)?
        }
        OcrSourceSelection::Specific { language_code } => {
            let script = recognizer_script_for_language(snapshot, language_code)?;
            vec![script; det_boxes.len()]
        }
    };

    // No requested reading order: infer it. Only CJK pages can read
    // vertically (modern Korean is horizontal, so the gate is the shared
    // Chinese+Japanese recognizer script, not "any CJK language"), and within
    // those the detections' own long-axis orientations carry the answer.
    let reading_order = reading_order.unwrap_or_else(|| {
        let cj_boxes = scripts.iter().filter(|s| **s == PpocrScript::Cj).count();
        let cjk_dominant = cj_boxes * 2 >= scripts.len() && !scripts.is_empty();
        let resolved =
            if cjk_dominant && translator_core::ocr::detected_lines_read_vertically(&det_boxes) {
                ReadingOrder::TopToBottomRightToLeft
            } else {
                ReadingOrder::LeftToRight
            };
        log::info!(
            "ppocr auto reading order: {} cj boxes of {} → {:?}",
            cj_boxes,
            scripts.len(),
            resolved,
        );
        resolved
    });

    let t_dewarp = std::time::Instant::now();
    let mut strips =
        ppocr.dewarp_strips(rgb, &det_boxes, Some(translator_core::coords::Quadrant::R0));
    let dewarp_ms = t_dewarp.elapsed().as_secs_f32() * 1000.0;

    let lines = ppocr
        .recognize_from_strips(
            &strips,
            &det_boxes,
            &scripts,
            PpocrProfile::Still,
            width,
            height,
            dewarp_ms,
        )
        .map_err(|e| TranslatorError::ocr(format!("ppocr recognition failed: {e}")))?;

    // A box recognition rejected (empty / low-score) never reaches the overlay, so its matte is
    // wasted inference — drop it before inking. The dewarp already ran (shared with rec).
    for (i, line) in lines.iter().enumerate() {
        if line.text.trim().is_empty() {
            strips[i] = None;
        }
    }

    // Per-box ink mattes feed both paragraph grouping (x-height + baseline-tilt
    // recovery, applied to each line before it groups) and the overlay erase
    // (the union ink mask). Compute them once, here, before grouping needs them.
    let (ink_strips, ink_rgba) = if ppocr.has_ink() {
        let ink_strips =
            ppocr.ink_strips_from(&strips, InkChannelOrder::Bgr, (dewarp_ms * 1000.0) as u128);
        let t_ink_copy = std::time::Instant::now();
        let rgba = image::RgbaImage::from_raw(width, height, rgba_bytes.to_vec())
            .expect("rgba image from caller-owned bytes");
        log::info!(
            "ppocr ink rgba copy (union mask): {width}x{height} — {:.1}ms",
            t_ink_copy.elapsed().as_secs_f32() * 1000.0,
        );
        (ink_strips, Some(rgba))
    } else {
        (Vec::new(), None)
    };
    // The matte (ch0) drives grouping metrics + the overlay union mask; the bold channel
    // (ch1), pooled per box and thresholded, is the typography weight when present.
    let t_clone = std::time::Instant::now();
    let ink_masks: Vec<Option<image::GrayImage>> = ink_strips
        .iter()
        .map(|s| s.as_ref().map(|s| s.matte.clone()))
        .collect();
    // Erase mask = matte ∪ rule, so under/strike/over-line rules are erased too. Kept separate
    // from `ink_masks` (pure matte) so the rule never distorts x-height/baseline/grouping metrics.
    // Identical to the matte for 1-/2-channel models (no rule channel) — graceful downgrade.
    let erase_masks: Vec<Option<image::GrayImage>> = ink_strips
        .iter()
        .map(|s| s.as_ref().map(|s| s.erase_mask()))
        .collect();
    let ink_src_maps: Vec<Option<Vec<(f32, f32)>>> = ink_strips
        .iter()
        .map(|s| s.as_ref().and_then(|s| s.src_map.clone()))
        .collect();
    let clone_ms = t_clone.elapsed().as_secs_f32() * 1000.0;
    let t_bold_pool = std::time::Instant::now();
    let model_bold: Vec<Option<bool>> = ink_strips
        .iter()
        .map(|s| {
            s.as_ref()
                .and_then(|s| s.pooled_bold())
                .map(|p| p >= translator_raster::text_metrics::MODEL_BOLD_THRESHOLD)
        })
        .collect();
    let model_colors: Vec<Option<translator_core::ocr::InkColor>> = ink_strips
        .iter()
        .map(|s| s.as_ref().and_then(|s| s.pooled_color()))
        .collect();
    let bold_pool_ms = t_bold_pool.elapsed().as_secs_f32() * 1000.0;
    let t_box_metrics = std::time::Instant::now();
    let text_metrics = box_line_metrics(&det_boxes, &ink_masks);
    let metrics_ms = t_box_metrics.elapsed().as_secs_f32() * 1000.0;

    // Per-word style from the ink channels + the line's CTC firings: bold from the bold channel
    // (falling back to a whole-line range when the model pooled bold but firings weren't usable —
    // RTL, multi-chunk), and under/strike/over-line decoration from the rule channel. Bold and
    // decoration ranges may overlap; they carry distinct `StyleKind`s.
    let t_bold = std::time::Instant::now();
    let line_style_ranges: Vec<Vec<translator_core::ocr::StyleRange>> = lines
        .iter()
        .enumerate()
        .map(|(i, line)| {
            let strip = ink_strips.get(i).and_then(|s| s.as_ref());
            let firings: Vec<(char, f32)> = line
                .firings
                .iter()
                .map(|f| (char::from_u32(f.ch).unwrap_or('\u{fffd}'), f.at))
                .collect();
            let is_cjk = scripts[i] == PpocrScript::Cj;
            let mut ranges: Vec<translator_core::ocr::StyleRange> = Vec::new();

            let bold_words = match strip.and_then(|s| s.bold_profile()) {
                Some(profile) => translator_raster::text_metrics::word_bold_ranges(
                    &line.text,
                    &firings,
                    is_cjk,
                    &profile,
                    translator_raster::text_metrics::MODEL_BOLD_THRESHOLD,
                ),
                None => Vec::new(),
            };
            if !bold_words.is_empty() {
                ranges.extend(bold_words.into_iter().map(|(start, end)| {
                    translator_core::ocr::StyleRange {
                        start,
                        end,
                        kind: translator_core::ocr::StyleKind::Bold,
                    }
                }));
            } else if model_bold.get(i).copied().flatten().unwrap_or(false) && !line.text.is_empty()
            {
                ranges.push(translator_core::ocr::StyleRange {
                    start: 0,
                    end: line.text.len() as u32,
                    kind: translator_core::ocr::StyleKind::Bold,
                });
            }

            if let Some(profile) = strip.and_then(|s| s.rule_profile()) {
                ranges.extend(
                    translator_raster::text_metrics::word_decoration_ranges(
                        &line.text, &firings, is_cjk, &profile,
                    )
                    .into_iter()
                    .map(|(start, end, dec)| {
                        translator_core::ocr::StyleRange {
                            start,
                            end,
                            kind: translator_core::ocr::StyleKind::Decoration(dec),
                        }
                    }),
                );
            }

            // Emphasis colour: words whose ink colour is an outlier from the line's dominant ink
            // (a red word in black body). The line's base colour stays geometric (assigned per
            // line at render); only these overrides cross translation.
            if let (Some(strip), Some(src)) = (strip, ink_rgba.as_ref()) {
                ranges.extend(line_emphasis_colors(strip, src, &line.text, &firings));
            }
            ranges
        })
        .collect();
    let bold_ms = t_bold.elapsed().as_secs_f32() * 1000.0;

    // Per-word source boxes from the CTC firings, in recognition order. Built here while the
    // recognized `lines` are still in hand (grouping below consumes them) and the translation
    // hasn't run yet, so the boxes register against the original recognized text.
    let t_words = std::time::Instant::now();
    let source_words = still_source_words(&lines, &scripts);
    let words_ms = t_words.elapsed().as_secs_f32() * 1000.0;

    let t_blocks = std::time::Instant::now();
    let blocks = still_ppocr_lines_to_blocks(
        &det_boxes,
        lines,
        &text_metrics,
        &line_style_ranges,
        &model_colors,
        min_confidence,
        reading_order,
    );
    log::info!(
        "ppocr post-ink: clones={clone_ms:.1}ms model_bold={bold_pool_ms:.1}ms \
         box_metrics={metrics_ms:.1}ms bold_ranges={bold_ms:.1}ms \
         source_words={words_ms:.1}ms blocks+grouping={:.1}ms",
        t_blocks.elapsed().as_secs_f32() * 1000.0,
    );
    let (source_code, blocks, block_pieces) = match source_selection {
        OcrSourceSelection::Specific { language_code } => {
            if blocks
                .iter()
                .all(|b| b.translation_text().trim().is_empty())
            {
                return Err(TranslatorError::ocr("No text found in image"));
            }
            let block_pieces = blocks
                .iter()
                .map(|b| {
                    vec![BlockPiece {
                        range: 0..b.translation_text().len(),
                        translation: PieceTranslation::From(language_code.clone()),
                    }]
                })
                .collect();
            (language_code.clone(), blocks, block_pieces)
        }
        OcrSourceSelection::Auto => {
            let block_texts: Vec<String> = blocks.iter().map(TextBlock::translation_text).collect();
            let block_ranges: Vec<Vec<std::ops::Range<usize>>> =
                block_texts.iter().map(|t| split_script_pieces(t)).collect();
            let piece_texts: Vec<String> = block_texts
                .iter()
                .zip(&block_ranges)
                .flat_map(|(text, ranges)| ranges.iter().map(|r| text[r.clone()].to_string()))
                .collect();
            let routes = plan_piece_sources(
                &piece_texts,
                &available_scripted_languages(snapshot),
                target_code,
                |code| snapshot.can_translate(code, target_code),
            );
            log::info!("ppocr auto piece sources: {routes:?}");
            let source_code = image_source_code(&piece_texts, &routes, target_code)?;
            let mut routes = routes.into_iter();
            // Only blocks with a translated piece are drawn; the rest keep their original pixels.
            let (blocks, block_pieces): (Vec<TextBlock>, Vec<Vec<BlockPiece>>) = blocks
                .into_iter()
                .zip(block_ranges)
                .map(|(block, ranges)| {
                    let pieces: Vec<BlockPiece> = ranges
                        .into_iter()
                        .map(|range| BlockPiece {
                            range,
                            translation: match routes.next().expect("one route per piece") {
                                PieceSource::Translate(code) => PieceTranslation::From(code),
                                PieceSource::Target
                                | PieceSource::NotInstalled(_)
                                | PieceSource::Undetected => PieceTranslation::Keep,
                            },
                        })
                        .collect();
                    (block, pieces)
                })
                .filter(|(_, pieces)| {
                    pieces
                        .iter()
                        .any(|p| matches!(p.translation, PieceTranslation::From(_)))
                })
                .unzip();
            (source_code, blocks, block_pieces)
        }
    };

    // The same per-box mattes → one full-image union mask. The overlay erase
    // replaces just the inked pixels with a reconstructed background instead of
    // flat-filling each line's rect. `None` when no ink model is installed →
    // flat-fill fallback.
    let ink_union = ink_rgba.as_ref().map(|rgba| {
        translator_raster::color_matting::union_ink_mask(
            rgba,
            &det_boxes,
            &erase_masks,
            &ink_src_maps,
        )
    });

    let mut overlay = finalize_image_overlay(
        engine,
        snapshot,
        rgba_bytes,
        width,
        height,
        &block_pieces,
        target_code,
        blocks,
        background_mode,
        reading_order,
        ink_union.as_deref(),
    )?;
    let rtl_lines: std::collections::HashSet<u32> = scripts
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_rtl())
        .map(|(i, _)| i as u32)
        .collect();
    overlay.source_words = translator_core::ocr::order_words_visually(source_words, &rtl_lines);
    Ok(RecognizedImageOverlay {
        overlay,
        source_code,
    })
}

/// Flatten the recognized lines into per-word source boxes in image space, in recognition
/// order. Each line's CTC firings drive the word split + positions (see
/// [`translator_raster::text_metrics::firing_word_boxes`]); CJK lines split per glyph.
fn still_source_words(
    lines: &[translator_core::ocr::RecognizedTextLine],
    scripts: &[PpocrScript],
) -> Vec<translator_core::ocr::PositionedWord> {
    lines
        .iter()
        .enumerate()
        .flat_map(|(i, line)| {
            let firings: Vec<(char, f32)> = line
                .visual_firings
                .iter()
                .map(|f| (char::from_u32(f.ch).unwrap_or('\u{fffd}'), f.at))
                .collect();
            let script = scripts.get(i).copied();
            if script.is_some_and(|s| s.is_rtl()) {
                // The firings are in visual (left-to-right) order, so carve the boxes against the
                // visual text (`reverse_visual_to_logical` is its own inverse), then flip each
                // word's glyphs back to logical for the copied text. Word order is handled later
                // by `order_words_visually` reversing the RTL line.
                let visual_text = crate::ppocr::reverse_visual_to_logical(&line.text);
                let mut words = translator_raster::text_metrics::firing_word_boxes(
                    &visual_text,
                    &firings,
                    false,
                    &line.oriented_box,
                    i as u32,
                );
                for w in &mut words {
                    w.text = crate::ppocr::reverse_visual_to_logical(&w.text);
                }
                return words;
            }
            let is_cjk = script == Some(PpocrScript::Cj);
            translator_raster::text_metrics::firing_word_boxes(
                &line.text,
                &firings,
                is_cjk,
                &line.oriented_box,
                i as u32,
            )
        })
        .collect()
}

/// Detect-only pass over a still image: builds the oriented image and runs the PPOCR detector,
/// returning the text boxes in image-pixel space. The caller feeds these back into
/// `translate_image_rgba_ppocr_in_snapshot` so recognition + translation skip a second detection.
pub fn detect_image_boxes_ppocr(
    ppocr: &PpocrEngine,
    rgba_bytes: &[u8],
    width: u32,
    height: u32,
    max_image_size: u32,
) -> Result<Vec<DetectedTextBox>, TranslatorError> {
    let still = build_still_image(rgba_bytes, width, height, max_image_size)?;
    detect_boxes_from_still(ppocr, &still, width, height)
}

fn saturating_square(side: u32) -> u32 {
    let n = (side as u64).saturating_mul(side as u64);
    n.min(u32::MAX as u64) as u32
}

fn scale_detected_box(b: DetectedTextBox, scale: f32, max_w: u32, max_h: u32) -> DetectedTextBox {
    let left = ((b.rect.left as f32) * scale).max(0.0) as u32;
    let top = ((b.rect.top as f32) * scale).max(0.0) as u32;
    let right = ((b.rect.right as f32) * scale).min(max_w as f32) as u32;
    let bottom = ((b.rect.bottom as f32) * scale).min(max_h as f32) as u32;
    let rect = Rect {
        left: left.min(right.saturating_sub(1)),
        top: top.min(bottom.saturating_sub(1)),
        right: right.max(left + 1),
        bottom: bottom.max(top + 1),
    };
    let scale_oriented = |o: OrientedRect| OrientedRect {
        cx: o.cx * scale,
        cy: o.cy * scale,
        width: o.width * scale,
        height: o.height * scale,
        angle_radians: o.angle_radians,
    };
    let contour = b.contour.iter().map(|v| v * scale).collect();
    DetectedTextBox {
        rect,
        oriented_box: scale_oriented(b.oriented_box),
        tight_box: scale_oriented(b.tight_box),
        contour,
        score: b.score,
    }
}

/// Per-box ink-matte typography (x-height + baseline tilt), 1:1 with `boxes`.
/// `None` for a box with no matte (no ink model, degenerate box, or no coherent
/// ink band); the caller then keeps the box's own tight height and angle.
fn box_line_metrics(
    boxes: &[DetectedTextBox],
    masks: &[Option<image::GrayImage>],
) -> Vec<Option<LineMetrics>> {
    boxes
        .par_iter()
        .enumerate()
        .map(|(i, b)| {
            let mask = masks.get(i)?.as_ref()?;
            measure_line(mask, b.oriented_box.width, b.oriented_box.height)
        })
        .collect()
}

/// Pair the still-path detector boxes with their recognised lines, carrying the
/// tight oriented rect forward into [`TextLine`] so paragraph grouping has the
/// glyph-tight metric (the `RecognizedTextLine` shape doesn't carry it on its
/// own). Where the ink matte resolved a line's typography, rebuild that tight box
/// from the matte band — its height becomes the glyph-content-stable x-height, its
/// centre snaps to the band centreline, and its angle is corrected by the recovered
/// baseline tilt — so grouping keys size *and* spacing on the real ink, not the
/// detection box. The render `oriented_box` gets the same tilt correction.
fn still_ppocr_lines_to_blocks(
    boxes: &[DetectedTextBox],
    lines: Vec<RecognizedTextLine>,
    text_metrics: &[Option<LineMetrics>],
    line_style_ranges: &[Vec<translator_core::ocr::StyleRange>],
    model_colors: &[Option<translator_core::ocr::InkColor>],
    min_confidence: u32,
    reading_order: ReadingOrder,
) -> Vec<TextBlock> {
    // The user's confidence setting (0–100) is a stricter line gate on top of the
    // recognizer's built-in `rec_drop_score`: lines the model accepted but whose mean
    // CTC score sits below the user's bar are dropped before paragraph grouping.
    let min_score = min_confidence as f32 / 100.0;
    let text_lines: Vec<TextLine> = boxes
        .iter()
        .zip(lines.into_iter())
        .zip(text_metrics.iter())
        .zip(line_style_ranges.iter())
        .zip(model_colors.iter())
        .filter(|((((_, line), _), _), _)| {
            !line.text.trim().is_empty() && line.confidence >= min_score
        })
        .map(|((((b, line), metrics), style_ranges), ink_color)| {
            // Line orientation is the detection reading frame — its adaptive clamp already
            // keeps a genuine lean and snaps short labels to the frame. The ink matte resolves
            // typography (x-height, centre, decoration, bold) but no longer re-decides the angle.
            let angle = line.oriented_box.angle_radians;
            let oriented_box = line.oriented_box;

            // Re-fit the grouping box to the actual ink (x-height, ink width,
            // centred on the ink) where the matte resolved it; otherwise keep the
            // detection box. Both carry the resolved line angle.
            let tight_box = match metrics {
                Some(m) => m.refit(b.tight_box, angle),
                None => OrientedRect {
                    angle_radians: angle,
                    ..b.tight_box
                },
            };
            TextLine {
                text: line.text,
                bounding_box: line.rect,
                oriented_box,
                tight_box,
                word_rects: vec![line.rect],
                style_ranges: style_ranges.clone(),
                ink_color: *ink_color,
            }
        })
        .collect();
    match reading_order {
        ReadingOrder::LeftToRight => {
            translator_core::ocr::group_lines_into_paragraphs(text_lines, Default::default())
        }
        ReadingOrder::TopToBottomRightToLeft => {
            translator_core::ocr::group_vertical_lines_into_paragraphs(
                text_lines,
                Default::default(),
            )
        }
    }
}

/// Map a script class to the best installed PPOCR recognizer script. Tries the
/// specialist first (Vietnamese before Latin), then a general fallback. Returns `None`
/// when nothing applicable is installed.
fn ppocr_script_for_class(ppocr: &PpocrEngine, class: PpocrScriptClass) -> Option<PpocrScript> {
    let installed: std::collections::HashSet<PpocrScript> = ppocr.installed_scripts().collect();
    recognizers_for_class(class)
        .iter()
        .find(|s| installed.contains(s))
        .copied()
}

/// The recognizers that read a script, best first.
pub fn recognizers_for_class(class: PpocrScriptClass) -> &'static [PpocrScript] {
    match class {
        PpocrScriptClass::Arabic => &[PpocrScript::Arabic],
        PpocrScriptClass::Armenian => &[PpocrScript::Armenian],
        PpocrScriptClass::Chinese
        | PpocrScriptClass::Japanese
        | PpocrScriptClass::ChineseOrJapanese => &[PpocrScript::Cj],
        PpocrScriptClass::Cyrillic => &[PpocrScript::Cyrillic],
        PpocrScriptClass::Devanagari => &[PpocrScript::Devanagari],
        PpocrScriptClass::Georgian => &[PpocrScript::Georgian],
        PpocrScriptClass::Greek => &[PpocrScript::El],
        PpocrScriptClass::Hebrew => &[PpocrScript::Hebrew],
        PpocrScriptClass::Bengali
        | PpocrScriptClass::Gujarati
        | PpocrScriptClass::Kannada
        | PpocrScriptClass::Malayalam => &[PpocrScript::Indic],
        PpocrScriptClass::Gurmukhi | PpocrScriptClass::Odia | PpocrScriptClass::Sinhala => {
            &[PpocrScript::Indic2]
        }
        PpocrScriptClass::Korean => &[PpocrScript::Korean],
        PpocrScriptClass::Tamil => &[PpocrScript::Ta],
        PpocrScriptClass::Telugu => &[PpocrScript::Te],
        PpocrScriptClass::Thai => &[PpocrScript::Th],
        PpocrScriptClass::Latin => &[PpocrScript::Latin],
        PpocrScriptClass::Ethiopic => &[PpocrScript::Amharic],
        PpocrScriptClass::Khmer | PpocrScriptClass::Lao => &[PpocrScript::KhmerLao],
        PpocrScriptClass::Myanmar => &[PpocrScript::Burmese],
        PpocrScriptClass::Vietnamese => &[PpocrScript::Vietnamese, PpocrScript::Latin],
    }
}

pub fn recognizer_script_for_language(
    snapshot: &CatalogSnapshot,
    language_code: &LanguageCode,
) -> Result<PpocrScript, TranslatorError> {
    let pack_id = snapshot
        .catalog
        .ocr_pack_id_for_engine(language_code, "ppocr")
        .ok_or_else(|| {
            TranslatorError::missing_asset(format!(
                "no ppocr pack for language {}",
                language_code.as_str()
            ))
        })?;
    let pack = snapshot.catalog.pack(&pack_id).ok_or_else(|| {
        TranslatorError::missing_asset(format!("ppocr pack {pack_id} missing from catalog"))
    })?;
    match &pack.kind {
        PackKind::Ocr(OcrPack::PpocrRecognizer { script }) => Ok(*script),
        _ => Err(TranslatorError::missing_asset(format!(
            "pack {pack_id} is not a ppocr recognizer"
        ))),
    }
}

const PPOCR_ROUTE_DOMINANT_MIN_RATIO: f32 = 0.55;
const PPOCR_ROUTE_MINOR_KEEP_RATIO: f32 = 0.20;
const PPOCR_ROUTE_SMOOTH_MIN_CLASSIFIED: usize = 8;

/// Below this share, the other script in a line is more likely the classifier's doubt than text.
const PPOCR_ROUTE_MIXED_MIN_SHARE: f32 = 0.25;

/// Pick each strip's recognizer from what the classifier said about it.
pub fn route_ppocr_predictions(
    ppocr: &PpocrEngine,
    predictions: &PpocrScriptPredictions,
    boxes: &[DetectedTextBox],
) -> Result<Vec<PpocrScript>, TranslatorError> {
    match predictions {
        PpocrScriptPredictions::Pulc(predictions) => {
            route_pulc_predictions(ppocr, predictions, boxes)
        }
        PpocrScriptPredictions::Slices(lines) => {
            route_line_scripts(lines, |class| ppocr_script_for_class(ppocr, class))
        }
    }
}

/// Send each line to the recognizer for its own script. The scripts the photo surely has settle
/// the lines the classifier is unsure of. They also claim lines they share with Latin: every
/// recognizer reads Latin, and the Latin one reads nothing else.
fn route_line_scripts(
    lines: &[LineScripts],
    recognizer: impl Fn(PpocrScriptClass) -> Option<PpocrScript>,
) -> Result<Vec<PpocrScript>, TranslatorError> {
    let sure: Vec<Option<PpocrScript>> = lines
        .iter()
        .map(|line| line.confident().and_then(|top| recognizer(top.class)))
        .collect();
    let seen: Vec<PpocrScript> = sure.iter().flatten().copied().collect();
    let Some(dominant) = dominant_script(&seen) else {
        return Err(TranslatorError::ocr(
            "could not classify script for any detected text strip",
        ));
    };
    Ok(lines
        .iter()
        .zip(sure)
        .map(|(line, sure)| {
            let shared_with = || {
                line.ranked()
                    .iter()
                    .filter(|part| part.score >= PPOCR_ROUTE_MIXED_MIN_SHARE)
                    .filter_map(|part| recognizer(part.class))
                    .filter(|script| seen.contains(script))
            };
            match sure {
                Some(script) if script != PpocrScript::Latin => script,
                _ => shared_with()
                    .find(|script| *script != PpocrScript::Latin)
                    .or(sure)
                    .or_else(|| shared_with().next())
                    .unwrap_or(dominant),
            }
        })
        .collect())
}

/// Resolve per-strip PULC predictions into per-strip PPOCR recognizer scripts. Strips
/// PULC could not classify fall back to the dominant classified script; minority
/// scripts below `PPOCR_ROUTE_MINOR_KEEP_RATIO` are folded into the dominant; Latin
/// strips in an otherwise single non-Latin batch fold into that non-Latin script
/// (PPOCR's non-Latin recognizers can handle Latin glyphs but not vice versa).
fn route_pulc_predictions(
    ppocr: &PpocrEngine,
    predictions: &[Option<PpocrScriptPrediction>],
    boxes: &[DetectedTextBox],
) -> Result<Vec<PpocrScript>, TranslatorError> {
    let latin_installed = ppocr
        .installed_scripts()
        .any(|s| s == PpocrScript::Latin)
        .then_some(PpocrScript::Latin);
    let mut routed: Vec<Option<PpocrScript>> = Vec::with_capacity(predictions.len());
    let mut classified = Vec::new();
    let mut missing_indices = Vec::new();
    for (idx, prediction) in predictions.iter().enumerate() {
        let Some(prediction) = prediction else {
            missing_indices.push(idx);
            routed.push(None);
            continue;
        };
        let script = ppocr_script_for_class(ppocr, prediction.class);
        if let Some(box_) = boxes.get(idx) {
            log::debug!(
                "ppocr route strip={} class={} score={:.3} det_score={:.3} width={} height={} area={} script={:?}",
                idx,
                prediction.class.name(),
                prediction.score,
                box_.score,
                box_.rect.width(),
                box_.rect.height(),
                box_.rect.width().saturating_mul(box_.rect.height()),
                script.as_ref().map(PpocrScript::as_slug),
            );
        }
        match script {
            Some(script) => {
                classified.push(script);
                routed.push(Some(script));
            }
            None => {
                missing_indices.push(idx);
                routed.push(None);
            }
        }
    }

    let fallback = dominant_script(&classified);
    if !missing_indices.is_empty() {
        let Some(fallback) = fallback else {
            return Err(TranslatorError::ocr(
                "could not classify script for any detected text strip",
            ));
        };
        for idx in missing_indices {
            log::debug!(
                "ppocr route strip={} script=unknown -> {} (fallback=dominant)",
                idx,
                fallback.as_slug(),
            );
            routed[idx] = Some(fallback);
        }
    }

    smooth_dominant_routes(&mut routed, &classified);

    if let Some(latin) = latin_installed {
        let non_latin: std::collections::HashSet<PpocrScript> = routed
            .iter()
            .filter_map(|s| *s)
            .filter(|s| *s != latin)
            .collect();
        if non_latin.len() == 1 {
            let target = *non_latin.iter().next().unwrap();
            for slot in &mut routed {
                if *slot == Some(latin) {
                    *slot = Some(target);
                }
            }
            log::debug!(
                "ppocr route merged latin into {} for mixed-script batch",
                target.as_slug(),
            );
        }
    }

    Ok(routed
        .into_iter()
        .map(|s| s.expect("all ppocr routes populated"))
        .collect())
}

fn dominant_script(scripts: &[PpocrScript]) -> Option<PpocrScript> {
    scripts
        .iter()
        .fold(
            std::collections::HashMap::<PpocrScript, usize>::new(),
            |mut counts, script| {
                *counts.entry(*script).or_default() += 1;
                counts
            },
        )
        .into_iter()
        .max_by_key(|(script, count)| (*count, *script != PpocrScript::Latin, script.as_slug()))
        .map(|(script, _)| script)
}

fn smooth_dominant_routes(routed: &mut [Option<PpocrScript>], classified: &[PpocrScript]) {
    if classified.len() < PPOCR_ROUTE_SMOOTH_MIN_CLASSIFIED {
        return;
    }
    let counts: std::collections::HashMap<PpocrScript, usize> =
        classified
            .iter()
            .fold(std::collections::HashMap::new(), |mut counts, script| {
                *counts.entry(*script).or_default() += 1;
                counts
            });
    let Some((&dominant, &dominant_count)) = counts.iter().max_by_key(|(_, count)| **count) else {
        return;
    };
    let total = classified.len() as f32;
    let dominant_ratio = dominant_count as f32 / total;
    if dominant_ratio < PPOCR_ROUTE_DOMINANT_MIN_RATIO {
        return;
    }

    let minority: std::collections::HashSet<PpocrScript> = counts
        .iter()
        .filter_map(|(&script, &count)| {
            let ratio = count as f32 / total;
            (script != dominant && ratio < PPOCR_ROUTE_MINOR_KEEP_RATIO).then_some(script)
        })
        .collect();
    for script in &minority {
        log::debug!(
            "ppocr route smoothing: folding script={} into dominant={} dominant_ratio={:.2}",
            script.as_slug(),
            dominant.as_slug(),
            dominant_ratio,
        );
    }
    for slot in routed.iter_mut() {
        if let Some(s) = slot {
            if minority.contains(s) {
                *slot = Some(dominant);
            }
        }
    }
}

/// Run CLD over recognized text and pick the best installed source language. When
/// `target_code` is given, the picked language must also be translatable to that
/// target (otherwise returns `None`). Used both still-mode (where the caller turns
/// `None` into a `MissingAsset`) and live-mode (where the caller keeps `None` so the
/// frame renders as untranslated text).
fn ocr_source_from_text(
    snapshot: &CatalogSnapshot,
    text: &str,
    target_code: Option<&LanguageCode>,
) -> Option<LanguageCode> {
    let detected =
        detect_language_robust_code(text, None, &available_scripted_languages(snapshot))?;
    if let Some(target) = target_code {
        if !snapshot.can_translate(&detected, target) {
            return None;
        }
    }
    Some(detected)
}

/// Every catalog language, installed or not, so detection can name a language the user
/// still has to download.
fn available_scripted_languages(snapshot: &CatalogSnapshot) -> Vec<ScriptedLanguage> {
    snapshot
        .availability_by_code
        .keys()
        .filter_map(|code| {
            snapshot
                .catalog
                .scripted_language(&LanguageCode::from(code.as_str()))
        })
        .collect()
}

/// A run of a block's text in one writing script, and whether it gets translated.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BlockPiece {
    /// Byte range into the block's `translation_text`.
    range: std::ops::Range<usize>,
    translation: PieceTranslation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PieceTranslation {
    From(LanguageCode),
    Keep,
}

/// Byte ranges covering `text` exactly, one per run of a single writing script. Mixed-language
/// text is written with its languages in separate clauses ("Они сказали тебе … закрылся. (They
/// told you …)", "Я иду в парк – Je marche au parc"), so the cuts are at clause punctuation and only
/// where the script changes; another script inside a clause ("купи iPhone сегодня", an email) stays
/// part of it. Line breaks aren't cuts: a block's lines are layout, and a clause often spans them.
fn split_script_pieces(text: &str) -> Vec<std::ops::Range<usize>> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let spaced = |ch: Option<char>| ch.is_none_or(char::is_whitespace);
    let mut cuts = vec![0, text.len()];
    for (k, &(i, c)) in chars.iter().enumerate() {
        let prev = k.checked_sub(1).map(|p| chars[p].1);
        let next = chars.get(k + 1).map(|&(_, n)| n);
        let end = i + c.len_utf8();
        match c {
            '(' | '[' | '«' | '“' => cuts.push(i),
            ')' | ']' | '»' | '”' => cuts.push(end),
            '.' | ';' | ':' | '!' | '?' if spaced(next) => cuts.push(end),
            '–' | '—' => cuts.extend([i, end]),
            '-' if spaced(prev) && spaced(next) => cuts.extend([i, end]),
            _ => {}
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    let mut pieces: Vec<(std::ops::Range<usize>, Option<Script>)> = Vec::new();
    for clause in cuts.windows(2).map(|w| w[0]..w[1]) {
        let script = clause_script(&text[clause.clone()]);
        match pieces.last_mut() {
            Some((last, last_script))
                if script.is_none() || last_script.is_none() || *last_script == script =>
            {
                last.end = clause.end;
                *last_script = last_script.or(script);
            }
            _ => pieces.push((clause, script)),
        }
    }
    pieces.into_iter().map(|(range, _)| range).collect()
}

/// The script most of a clause's words are written in. Counted per word, not per letter, so one
/// long token in another script (an email, a URL, a product name) doesn't outvote the words
/// around it.
fn clause_script(clause: &str) -> Option<Script> {
    let mut votes: Vec<(Script, usize)> = Vec::new();
    for script in clause.split_whitespace().filter_map(Script::dominant) {
        match votes.iter_mut().find(|(s, _)| *s == script) {
            Some((_, count)) => *count += 1,
            None => votes.push((script, 1)),
        }
    }
    let best = votes.iter().map(|(_, count)| *count).max()?;
    let mut leaders = votes.iter().filter(|(_, count)| *count == best);
    let (script, _) = leaders.next()?;
    if leaders.next().is_some() {
        return Script::dominant(clause);
    }
    Some(*script)
}

/// What still-image auto-detect decided for one piece of a block.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PieceSource {
    Translate(LanguageCode),
    Target,
    /// Detected, but no installed models translate it to the target.
    NotInstalled(LanguageCode),
    Undetected,
}

/// Detect each piece of a still image on its own. A page can mix languages (Russian sentences
/// glossed in English, a French and a Russian column), and a single image-wide verdict there is
/// either unreliable or names one language for all of them. A piece too short to detect alone
/// takes the language detected over all of the image's text in its script, so a one-word label on
/// a single-language sign still translates.
fn plan_piece_sources(
    block_texts: &[String],
    available: &[ScriptedLanguage],
    target: &LanguageCode,
    can_translate: impl Fn(&LanguageCode) -> bool,
) -> Vec<PieceSource> {
    let mut script_context: std::collections::HashMap<Script, Option<LanguageCode>> =
        std::collections::HashMap::new();
    block_texts
        .iter()
        .map(|text| {
            let Some(script) = Script::dominant(text) else {
                return PieceSource::Undetected;
            };
            let detected = detect_language_robust_code(text, None, available).or_else(|| {
                script_context
                    .entry(script)
                    .or_insert_with(|| {
                        let same_script = block_texts
                            .iter()
                            .filter(|t| Script::dominant(t) == Some(script))
                            .map(String::as_str)
                            .collect::<Vec<_>>()
                            .join("\n");
                        detect_language_robust_code(&same_script, None, available)
                    })
                    .clone()
            });
            match detected {
                None => PieceSource::Undetected,
                Some(code) if &code == target => PieceSource::Target,
                Some(code) if can_translate(&code) => PieceSource::Translate(code),
                Some(code) => PieceSource::NotInstalled(code),
            }
        })
        .collect()
}

/// Fewer letters than this are more likely an icon read as a letter than a text worth a download.
const MIN_LETTERS_TO_REPORT_MISSING: usize = 3;

/// Whether `text` is enough to say that the image is in its language. One CJK character can be a
/// whole word.
fn is_reportable_text(text: &str) -> bool {
    match Script::dominant(text) {
        None => false,
        Some(Script::Han | Script::Hiragana | Script::Katakana | Script::Hangul) => true,
        Some(_) => {
            text.chars().filter(|c| c.is_alphabetic()).count() >= MIN_LETTERS_TO_REPORT_MISSING
        }
    }
}

/// The language a still image is reported as read in: the translated language covering the most
/// text. An image with nothing to translate is an error unless all of its detected text already
/// is the target, and a detected language without models is reported as missing so the user can
/// download it, if the image has enough text in it.
fn image_source_code(
    block_texts: &[String],
    routes: &[PieceSource],
    target: &LanguageCode,
) -> Result<LanguageCode, TranslatorError> {
    let text_by_code = |pick: fn(&PieceSource) -> Option<&LanguageCode>| {
        let mut text_by_code: Vec<(LanguageCode, String)> = Vec::new();
        for (text, route) in block_texts.iter().zip(routes) {
            let Some(code) = pick(route) else {
                continue;
            };
            match text_by_code.iter_mut().find(|(c, _)| c == code) {
                Some((_, all)) => all.push_str(text),
                None => text_by_code.push((code.clone(), text.clone())),
            }
        }
        text_by_code
    };
    let translated = text_by_code(|r| match r {
        PieceSource::Translate(code) => Some(code),
        _ => None,
    });
    if let Some((code, _)) = translated
        .into_iter()
        .max_by_key(|(_, text)| text.chars().count())
    {
        return Ok(code);
    }
    let missing = text_by_code(|r| match r {
        PieceSource::NotInstalled(code) => Some(code),
        _ => None,
    });
    if let Some((code, _)) = missing
        .into_iter()
        .filter(|(_, text)| is_reportable_text(text))
        .max_by_key(|(_, text)| text.chars().count())
    {
        return Err(TranslatorError::missing_asset(format!(
            "no installed translation for {}->{}",
            code.as_str(),
            target.as_str()
        )));
    }
    if routes.contains(&PieceSource::Target) {
        return Ok(target.clone());
    }
    Err(TranslatorError::ocr(
        "could not detect image source language",
    ))
}

pub fn ocr_source_for_lines(
    snapshot: &CatalogSnapshot,
    lines: &[RecognizedTextLine],
    target_code: Option<&LanguageCode>,
) -> Option<LanguageCode> {
    let text = lines
        .iter()
        .map(|line| line.text.trim())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    ocr_source_from_text(snapshot, &text, target_code)
}

fn finalize_image_overlay(
    engine: &Mutex<TranslationEngine>,
    snapshot: &CatalogSnapshot,
    rgba_bytes: &[u8],
    width: u32,
    height: u32,
    block_pieces: &[Vec<BlockPiece>],
    target_code: &LanguageCode,
    blocks: Vec<TextBlock>,
    background_mode: BackgroundMode,
    reading_order: ReadingOrder,
    ink_mask: Option<&[bool]>,
) -> Result<PreparedImageOverlay, TranslatorError> {
    let t_translate = std::time::Instant::now();
    let (translated_blocks, block_style_ranges) = {
        let mut engine_guard = engine.lock().expect("translation engine lock poisoned");
        translate_block_texts(
            &mut engine_guard,
            snapshot,
            target_code,
            &blocks,
            block_pieces,
        )?
    };
    let translate_ms = t_translate.elapsed().as_secs_f32() * 1000.0;

    let t_overlay = std::time::Instant::now();
    let mut overlay = prepare_overlay_image(
        rgba_bytes,
        width,
        height,
        &blocks,
        &translated_blocks,
        &block_style_ranges,
        background_mode,
        reading_order,
        ink_mask,
    )
    .map_err(TranslatorError::ocr)?;
    // Carry the source-language styles (pre-remap, over the source text) so a later language switch
    // can re-remap them onto the new translation instead of stranding `style_spans` at these offsets.
    for (pb, tb) in overlay.blocks.iter_mut().zip(blocks.iter()) {
        let (src_text, src_ranges) = tb.translation_text_with_styles();
        pb.source_style_spans =
            translator_core::ocr::style_spans_from_styles(src_text.len(), &src_ranges);
        pb.source_text = src_text;
    }
    let overlay_ms = t_overlay.elapsed().as_secs_f32() * 1000.0;
    log::info!(
        "finalize_image_overlay: {} blocks — translate={:.1}ms overlay_prep={:.1}ms",
        blocks.len(),
        translate_ms,
        overlay_ms,
    );
    Ok(overlay)
}

type BlockStyles = Vec<translator_core::ocr::StyleRange>;

/// Emphasis colour ranges for one line: a `Color` [`StyleRange`] for each word whose ink colour is
/// an outlier from the line's dominant ink. Colour-head models read the predicted F field
/// directly (per-word α²-pooled, in strip space — no source mapping needed); legacy models
/// sample source pixels through `src_map`, so `None` `src_map` yields nothing there.
fn line_emphasis_colors(
    strip: &crate::ppocr::InkStrip,
    source: &image::RgbaImage,
    text: &str,
    firings: &[(char, f32)],
) -> Vec<translator_core::ocr::StyleRange> {
    let spans = match strip.fg.as_ref() {
        Some(fg) => translator_raster::text_metrics::word_emphasis_colors_model(
            text,
            firings,
            strip.color_pool_alpha(),
            fg,
        ),
        None => {
            let Some(src_map) = strip.src_map.as_ref() else {
                return Vec::new();
            };
            translator_raster::text_metrics::word_emphasis_colors(
                text,
                firings,
                &strip.matte,
                src_map,
                source,
            )
        }
    };
    spans
        .into_iter()
        .map(|(start, end, argb)| translator_core::ocr::StyleRange {
            start,
            end,
            kind: translator_core::ocr::StyleKind::Color(argb),
        })
        .collect()
}

/// Remap a block's source style ranges onto its translation, one [`StyleKind`] at a time so the
/// alignment remap's within-call merge never fuses ranges of different kinds (a bold range and an
/// underline range — or two differently-coloured emphasis runs — over the same translated word
/// must stay distinct). Iterates the distinct kinds actually present, so open-ended
/// `Color(u32)` kinds are each remapped on their own.
fn remap_block_styles(
    src: &[translator_core::ocr::StyleRange],
    twa: &translator_translate::translate::TranslationWithAlignment,
) -> BlockStyles {
    let mut kinds: Vec<translator_core::ocr::StyleKind> = Vec::new();
    for r in src {
        if !kinds.contains(&r.kind) {
            kinds.push(r.kind);
        }
    }
    let mut out = BlockStyles::new();
    for kind in kinds {
        let ranges: Vec<(u32, u32)> = src
            .iter()
            .filter(|r| r.kind == kind)
            .map(|r| (r.start, r.end))
            .collect();
        out.extend(
            translator_translate::translate::remap_byte_ranges_through_alignment(&ranges, twa)
                .into_iter()
                .map(|(start, end)| translator_core::ocr::StyleRange { start, end, kind }),
        );
    }
    out
}

/// Style ranges overlapping `range`, clipped to it and rebased to its start.
fn styles_within(
    styles: &[translator_core::ocr::StyleRange],
    range: &std::ops::Range<usize>,
) -> BlockStyles {
    let (start, end) = (range.start as u32, range.end as u32);
    styles
        .iter()
        .filter(|r| r.start < end && r.end > start)
        .map(|r| translator_core::ocr::StyleRange {
            start: r.start.max(start) - start,
            end: r.end.min(end) - start,
            kind: r.kind,
        })
        .collect()
}

fn styles_shifted(styles: BlockStyles, offset: usize) -> BlockStyles {
    styles
        .into_iter()
        .map(|r| translator_core::ocr::StyleRange {
            start: r.start + offset as u32,
            end: r.end + offset as u32,
            kind: r.kind,
        })
        .collect()
}

/// Translate each block piece by piece, one model batch per source language, and stitch every
/// block back together with its kept pieces verbatim.
fn translate_block_texts(
    engine: &mut TranslationEngine,
    snapshot: &CatalogSnapshot,
    target_code: &LanguageCode,
    blocks: &[TextBlock],
    block_pieces: &[Vec<BlockPiece>],
) -> Result<(Vec<String>, Vec<BlockStyles>), TranslatorError> {
    assert_eq!(block_pieces.len(), blocks.len(), "one piece list per block");
    let sources: Vec<(String, BlockStyles)> = blocks
        .iter()
        .map(TextBlock::translation_text_with_styles)
        .collect();

    // The translated core of a piece excludes its surrounding whitespace, which stays in place.
    let core_of = |text: &str, range: &std::ops::Range<usize>| {
        let piece = &text[range.clone()];
        let start = range.start + (piece.len() - piece.trim_start().len());
        start..start + piece.trim().len()
    };
    let mut groups: Vec<(&LanguageCode, Vec<(usize, usize)>)> = Vec::new();
    for (bi, pieces) in block_pieces.iter().enumerate() {
        for (pi, piece) in pieces.iter().enumerate() {
            let PieceTranslation::From(code) = &piece.translation else {
                continue;
            };
            match groups.iter_mut().find(|(c, _)| *c == code) {
                Some((_, members)) => members.push((bi, pi)),
                None => groups.push((code, vec![(bi, pi)])),
            }
        }
    }
    let mut translated: std::collections::HashMap<(usize, usize), (String, BlockStyles)> =
        std::collections::HashMap::new();
    for (code, members) in groups {
        let group_sources: Vec<(String, BlockStyles)> = members
            .iter()
            .map(|&(bi, pi)| {
                let (text, styles) = &sources[bi];
                let core = core_of(text, &block_pieces[bi][pi].range);
                (text[core.clone()].to_string(), styles_within(styles, &core))
            })
            .collect();
        let (texts, styles) =
            translate_from_sources(engine, snapshot, code, target_code, &group_sources)?;
        for ((member, text), style) in members.into_iter().zip(texts).zip(styles) {
            translated.insert(member, (text, style));
        }
    }

    let mut translated_blocks = Vec::with_capacity(blocks.len());
    let mut target_styles = Vec::with_capacity(blocks.len());
    for (bi, pieces) in block_pieces.iter().enumerate() {
        let (text, styles) = &sources[bi];
        let mut out = String::new();
        let mut out_styles = BlockStyles::new();
        for (pi, piece) in pieces.iter().enumerate() {
            match translated.remove(&(bi, pi)) {
                Some((piece_text, piece_styles)) => {
                    let core = core_of(text, &piece.range);
                    out.push_str(&text[piece.range.start..core.start]);
                    out_styles.extend(styles_shifted(piece_styles, out.len()));
                    out.push_str(&piece_text);
                    out.push_str(&text[core.end..piece.range.end]);
                }
                None => {
                    out_styles.extend(styles_shifted(
                        styles_within(styles, &piece.range),
                        out.len(),
                    ));
                    out.push_str(&text[piece.range.clone()]);
                }
            }
        }
        translated_blocks.push(out);
        target_styles.push(out_styles);
    }
    Ok((translated_blocks, target_styles))
}

/// Translate each block's source text and remap its source-space style ranges onto the result.
/// `sources` is `(source_text, source_style_ranges)` per block. Shared by the initial overlay build
/// (ranges from the OCR blocks) and `retranslate` (ranges recovered from the cached overlay).
fn translate_from_sources(
    engine: &mut TranslationEngine,
    snapshot: &CatalogSnapshot,
    source_code: &LanguageCode,
    target_code: &LanguageCode,
    sources: &[(String, BlockStyles)],
) -> Result<(Vec<String>, Vec<BlockStyles>), TranslatorError> {
    let block_texts: Vec<String> = sources.iter().map(|(t, _)| t.clone()).collect();
    let non_empty_indices = block_texts
        .iter()
        .enumerate()
        .filter_map(|(index, text)| (!text.trim().is_empty()).then_some(index))
        .collect::<Vec<_>>();

    if non_empty_indices.is_empty() {
        return Err(TranslatorError::ocr("No text found in image"));
    }

    // Identity: no model runs, so the source style ranges already index the output text.
    if source_code == target_code {
        let styles = sources.iter().map(|(_, b)| b.clone()).collect();
        return Ok((block_texts, styles));
    }

    let texts_to_translate = non_empty_indices
        .iter()
        .map(|&index| block_texts[index].clone())
        .collect::<Vec<_>>();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let on_progress = |_: usize, _: usize| {};
    let ctx = translator_translate::engine::TranslateCtx {
        cancel: &cancel,
        on_progress: &on_progress,
    };
    let aligned = Translator::new(engine, snapshot).translate_texts_with_alignment_ctx(
        source_code,
        target_code,
        &texts_to_translate,
        &ctx,
    )?;

    let mut translated_blocks = block_texts;
    let mut target_styles: Vec<BlockStyles> = vec![Vec::new(); sources.len()];
    match aligned {
        Some(results) => {
            for (slot, &bi) in non_empty_indices.iter().enumerate() {
                let twa = &results[slot];
                target_styles[bi] = remap_block_styles(&sources[bi].1, twa);
                translated_blocks[bi] = twa.translated_text.clone();
            }
        }
        None => {
            // No alignment plan for this pair — translate plainly and drop per-word style.
            let translated = Translator::new(engine, snapshot).translate_texts(
                source_code,
                target_code,
                &texts_to_translate,
            )?;
            for (slot, &bi) in non_empty_indices.iter().enumerate() {
                translated_blocks[bi] = translated[slot].clone();
            }
        }
    }
    Ok((translated_blocks, target_styles))
}

/// Re-translate a cached overlay to a new language in place, re-remapping the styles. Recovers each
/// block's source-language style ranges from `source_style_spans` (carried for exactly this) and
/// runs them through a fresh alignment, so emphasis/bold/decoration follow the new translation
/// instead of staying at the previous language's byte offsets.
pub fn retranslate_overlay(
    engine: &Mutex<TranslationEngine>,
    snapshot: &CatalogSnapshot,
    overlay: &mut PreparedImageOverlay,
    source_code: &LanguageCode,
    target_code: &LanguageCode,
) -> Result<(), TranslatorError> {
    let sources: Vec<(String, BlockStyles)> = overlay
        .blocks
        .iter()
        .map(|b| {
            (
                b.source_text.clone(),
                translator_core::ocr::style_ranges_from_spans(&b.source_style_spans),
            )
        })
        .collect();
    let (translated_blocks, target_styles) = {
        let mut engine_guard = engine.lock().expect("translation engine lock poisoned");
        translate_from_sources(
            &mut engine_guard,
            snapshot,
            source_code,
            target_code,
            &sources,
        )?
    };
    for (block, (text, styles)) in overlay
        .blocks
        .iter_mut()
        .zip(translated_blocks.into_iter().zip(target_styles))
    {
        block.style_spans = translator_core::ocr::style_spans_from_styles(text.len(), &styles);
        block.translated_text = text;
    }
    overlay.translated_text = overlay
        .blocks
        .iter()
        .map(|b| b.translated_text.clone())
        .collect::<Vec<_>>()
        .join("\n");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(lines: &[&[(PpocrScriptClass, f32)]]) -> Vec<PpocrScript> {
        let lines: Vec<LineScripts> = lines.iter().map(|line| LineScripts::new(line)).collect();
        route_line_scripts(&lines, |class| {
            recognizers_for_class(class)
                .iter()
                .find(|script| **script != PpocrScript::Th)
                .copied()
        })
        .expect("routed")
    }

    #[test]
    fn a_rare_script_on_a_sign_keeps_its_own_recognizer() {
        use PpocrScriptClass::{Armenian, Cyrillic, Latin};
        let latin: &[(PpocrScriptClass, f32)] = &[(Latin, 0.9)];
        let mut lines = vec![latin; 10];
        lines.extend([&[(Armenian, 0.9)][..], &[(Cyrillic, 0.8)][..]]);
        let routed = route(&lines);
        assert!(routed[..10].iter().all(|s| *s == PpocrScript::Latin));
        assert_eq!(routed[10..], [PpocrScript::Armenian, PpocrScript::Cyrillic]);
    }

    #[test]
    fn the_rest_of_the_photo_settles_mixed_and_unsure_lines() {
        use PpocrScriptClass::{Cyrillic, Greek, Latin, Thai};
        let routed = route(&[
            &[(Cyrillic, 0.9)],
            &[(Latin, 0.65), (Cyrillic, 0.3)],
            &[(Greek, 0.4), (Cyrillic, 0.35)],
            &[(Latin, 0.7), (Greek, 0.3)],
            &[(Cyrillic, 0.9)],
            &[],
            &[(Thai, 0.9)],
        ]);
        let cyrillic = PpocrScript::Cyrillic;
        assert_eq!(
            routed,
            [
                cyrillic,
                cyrillic,
                cyrillic,
                PpocrScript::Latin,
                cyrillic,
                cyrillic,
                cyrillic
            ]
        );
    }

    #[test]
    fn plain_words_on_a_vietnamese_sign_go_with_the_rest_of_it() {
        use PpocrScriptClass::{Latin, Vietnamese};
        let routed = route(&[
            &[(Vietnamese, 0.9)],
            &[(Latin, 0.7), (Vietnamese, 0.3)],
            &[(Latin, 0.9), (Vietnamese, 0.1)],
        ]);
        assert_eq!(
            routed,
            [
                PpocrScript::Vietnamese,
                PpocrScript::Vietnamese,
                PpocrScript::Latin
            ]
        );
    }

    fn languages(list: &[(&str, Script)]) -> Vec<ScriptedLanguage> {
        list.iter()
            .map(|(code, script)| ScriptedLanguage {
                code: LanguageCode::from(*code),
                script: *script,
            })
            .collect()
    }

    fn texts(list: &[&str]) -> Vec<String> {
        list.iter().map(|t| t.to_string()).collect()
    }

    fn en() -> LanguageCode {
        LanguageCode::from("en")
    }

    #[test]
    fn mixed_language_page_routes_each_block_to_its_own_language() {
        let available = languages(&[
            ("ru", Script::Cyrillic),
            ("fr", Script::Latin),
            ("en", Script::Latin),
        ]);
        let blocks = texts(&[
            "Они сказали тебе результаты экзамена после того, как банк закрылся.",
            "Actuellement, je travaille sur un projet qui se déroule en fait à Paris.",
            "They told you the results of the exam after the bank closed.",
        ]);
        let routes = plan_piece_sources(&blocks, &available, &en(), |_| true);
        assert_eq!(
            routes,
            vec![
                PieceSource::Translate(LanguageCode::from("ru")),
                PieceSource::Translate(LanguageCode::from("fr")),
                PieceSource::Target,
            ]
        );
    }

    #[test]
    fn short_block_takes_the_language_of_its_scripts_text() {
        let available = languages(&[
            ("fr", Script::Latin),
            ("es", Script::Latin),
            ("en", Script::Latin),
        ]);
        let blocks = texts(&[
            "Sortie",
            "La sortie de secours se trouve au bout du couloir, à côté de l'ascenseur.",
        ]);
        let routes = plan_piece_sources(&blocks, &available, &en(), |_| true);
        let fr = PieceSource::Translate(LanguageCode::from("fr"));
        assert_eq!(routes, vec![fr.clone(), fr]);
    }

    #[test]
    fn untranslatable_language_is_reported_missing_when_nothing_else_translates() {
        let available = languages(&[("de", Script::Latin), ("en", Script::Latin)]);
        let blocks = texts(&["Der Notausgang befindet sich am Ende des Flurs neben dem Aufzug."]);
        let routes = plan_piece_sources(&blocks, &available, &en(), |_| false);
        assert_eq!(
            routes,
            vec![PieceSource::NotInstalled(LanguageCode::from("de"))]
        );
        let err = image_source_code(&blocks, &routes, &en()).unwrap_err();
        assert!(err.is_missing_asset());
        assert!(err.message.contains("de->en"), "{}", err.message);
    }

    #[test]
    fn image_source_is_the_translated_language_with_most_text() {
        let blocks = texts(&[
            "короткий",
            "a much longer french block of text",
            "hello there",
        ]);
        let routes = vec![
            PieceSource::Translate(LanguageCode::from("ru")),
            PieceSource::Translate(LanguageCode::from("fr")),
            PieceSource::Target,
        ];
        assert_eq!(
            image_source_code(&blocks, &routes, &en()).unwrap(),
            LanguageCode::from("fr")
        );
    }

    #[test]
    fn image_already_in_target_reads_as_target() {
        let blocks = texts(&["hello there", "1234"]);
        let routes = vec![PieceSource::Target, PieceSource::Undetected];
        assert_eq!(image_source_code(&blocks, &routes, &en()).unwrap(), en());
    }

    #[test]
    fn stray_letter_of_an_uninstalled_language_is_not_reported_missing() {
        let blocks = texts(&["Spanish Italian English", "ස"]);
        let routes = vec![
            PieceSource::Target,
            PieceSource::NotInstalled(LanguageCode::from("si")),
        ];
        assert_eq!(image_source_code(&blocks, &routes, &en()).unwrap(), en());
    }

    #[test]
    fn short_text_of_an_uninstalled_language_is_reported_missing() {
        for (code, pieces) in [
            ("si", ["සිං", "හල"]),
            ("he", ["ש", "לום"]),
            ("zh", ["口", "1"]),
        ] {
            let blocks = texts(&["Spanish Italian English", pieces[0], pieces[1]]);
            let missing = PieceSource::NotInstalled(LanguageCode::from(code));
            let routes = vec![PieceSource::Target, missing.clone(), missing];
            let err = image_source_code(&blocks, &routes, &en()).unwrap_err();
            assert!(err.is_missing_asset(), "{code}: {}", err.message);
        }
    }

    #[test]
    fn image_with_no_detectable_text_is_an_error() {
        let blocks = texts(&["1234", "--"]);
        let routes =
            plan_piece_sources(&blocks, &languages(&[("en", Script::Latin)]), &en(), |_| {
                true
            });
        assert_eq!(
            routes,
            vec![PieceSource::Undetected, PieceSource::Undetected]
        );
        assert!(image_source_code(&blocks, &routes, &en()).is_err());
    }

    fn pieces(text: &str) -> Vec<&str> {
        split_script_pieces(text)
            .into_iter()
            .map(|r| &text[r])
            .collect()
    }

    #[test]
    fn splits_a_russian_sentence_from_its_english_gloss() {
        assert_eq!(
            pieces(
                "Past Tense & Cases: Они сказали тебе результаты, как банк закрылся. (They told you the results.)"
            ),
            vec![
                "Past Tense & Cases:",
                " Они сказали тебе результаты, как банк закрылся. ",
                "(They told you the results.)",
            ]
        );
    }

    #[test]
    fn splits_at_a_spaced_dash_and_keeps_same_script_clauses_together() {
        assert_eq!(
            pieces("Я иду в парк (Ya idu v park) – Je marche au parc"),
            vec!["Я иду в парк ", "(Ya idu v park) – Je marche au parc"]
        );
    }

    #[test]
    fn another_script_inside_a_clause_stays_part_of_it() {
        assert_eq!(pieces("купи iPhone сегодня"), vec!["купи iPhone сегодня"]);
        assert_eq!(
            pieces("пишите на info@example.com: ответим"),
            vec!["пишите на info@example.com: ответим"]
        );
    }

    #[test]
    fn pieces_cover_the_text_exactly() {
        let text = "«Привет», said he. — Да! (yes) 3.5 kg";
        assert_eq!(pieces(text).concat(), text);
    }
}
