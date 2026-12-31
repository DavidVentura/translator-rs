use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;

use crate::bergamot::BergamotEngine;
use crate::tinytranslate_engine::TinyTranslateEngine;
use crate::translate::{
    StepModel, TokenAlignment, TranslationPlan, TranslationStep, TranslationWithAlignment,
    TranslationWithAlternatives,
};

/// Per-call cancellation + progress, plumbed from the document layer down to
/// the engine. `cancel` is polled by the engine's worker threads, which abort
/// within ~one batch once it is set. `on_progress` is invoked from those
/// worker threads as each input completes, with `(bytes_done, bytes_total)`
/// weighted by source length — longer inputs cost proportionally more decode
/// time, so a length-weighted fraction climbs at a near-constant rate rather
/// than decelerating as the batcher drains short→long. It must be cheap and
/// non-blocking (bump an atomic / post to the UI; no contended lock).
pub struct TranslateCtx<'a> {
    pub cancel: &'a AtomicBool,
    pub on_progress: &'a (dyn Fn(usize, usize) + Sync),
}

const DEFAULT_WORKERS: NonZeroUsize = NonZeroUsize::new(4).unwrap();

pub(crate) fn configured_workers() -> NonZeroUsize {
    std::env::var("TRANSLATOR_WORKERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_WORKERS)
}

/// Runs translation plans, sending each hop to the engine its model is for.
pub struct TranslationEngine {
    slimt: BergamotEngine,
    tinytranslate: TinyTranslateEngine,
}

impl TranslationEngine {
    pub fn new() -> Self {
        let workers = configured_workers();
        Self {
            slimt: BergamotEngine::with_workers(workers),
            tinytranslate: TinyTranslateEngine::new(workers),
        }
    }

    pub fn load(&mut self, plan: &TranslationPlan) -> Result<(), String> {
        for step in &plan.steps {
            match &step.model {
                StepModel::Slimt(paths) => {
                    self.slimt.load_model_into_cache(paths, &step.cache_key)?
                }
                StepModel::TinyTranslate(paths) => {
                    self.tinytranslate.load(paths, &step.cache_key)?
                }
            }
        }
        Ok(())
    }

    pub fn evict_involving(&mut self, language_code: &str) {
        self.slimt.evict_involving(language_code);
        self.tinytranslate.evict_involving(language_code);
    }

    pub fn translate(
        &mut self,
        plan: &TranslationPlan,
        texts: &[String],
    ) -> Result<Vec<String>, String> {
        uncancellable(|ctx| self.translate_ctx(plan, texts, ctx))
    }

    /// Cancellable, progress-reporting [`Self::translate`]. `Ok(None)` means the
    /// run was cancelled.
    pub fn translate_ctx(
        &mut self,
        plan: &TranslationPlan,
        texts: &[String],
        ctx: &TranslateCtx,
    ) -> Result<Option<Vec<String>>, String> {
        self.load(plan)?;
        match plan.steps.as_slice() {
            [step] => self.hop(step, texts, ctx),
            [first, second] if both_slimt(first, second) => {
                self.slimt
                    .pivot_multiple_ctx(&first.cache_key, &second.cache_key, texts, ctx)
            }
            [first, second] => {
                let Some(pivot) =
                    with_half_progress(ctx, Half::First, |ctx| self.hop(first, texts, ctx))?
                else {
                    return Ok(None);
                };
                with_half_progress(ctx, Half::Second, |ctx| self.hop(second, &pivot, ctx))
            }
            _ => Ok(Some(Vec::new())),
        }
    }

    pub fn translate_with_alignment(
        &mut self,
        plan: &TranslationPlan,
        texts: &[String],
    ) -> Result<Vec<TranslationWithAlignment>, String> {
        for (i, text) in texts.iter().enumerate() {
            log::trace!("[translate in {i}/{}] {text:?}", texts.len());
        }
        let result = uncancellable(|ctx| self.translate_with_alignment_ctx(plan, texts, ctx))?;
        for (i, translation) in result.iter().enumerate() {
            log::trace!(
                "[translate out {i}/{}] {:?}",
                result.len(),
                translation.translated_text
            );
        }
        Ok(result)
    }

    /// Cancellable, progress-reporting [`Self::translate_with_alignment`].
    /// `Ok(None)` means the run was cancelled.
    pub fn translate_with_alignment_ctx(
        &mut self,
        plan: &TranslationPlan,
        texts: &[String],
        ctx: &TranslateCtx,
    ) -> Result<Option<Vec<TranslationWithAlignment>>, String> {
        self.load(plan)?;
        match plan.steps.as_slice() {
            [step] => self.hop_with_alignment(step, texts, ctx),
            [first, second] if both_slimt(first, second) => self
                .slimt
                .pivot_multiple_with_alignment_ctx(&first.cache_key, &second.cache_key, texts, ctx),
            [first, second] => {
                let Some(to_pivot) = with_half_progress(ctx, Half::First, |ctx| {
                    self.hop_with_alignment(first, texts, ctx)
                })?
                else {
                    return Ok(None);
                };
                let pivot = to_pivot
                    .iter()
                    .map(|translation| translation.translated_text.clone())
                    .collect::<Vec<_>>();
                let from_pivot = with_half_progress(ctx, Half::Second, |ctx| {
                    self.hop_with_alignment(second, &pivot, ctx)
                })?;
                Ok(from_pivot.map(|from_pivot| {
                    to_pivot
                        .into_iter()
                        .zip(from_pivot)
                        .map(|(first, second)| TranslationWithAlignment {
                            source_text: first.source_text,
                            translated_text: second.translated_text,
                            alignments: compose_alignments(&first.alignments, &second.alignments),
                        })
                        .collect()
                }))
            }
            _ => Ok(Some(Vec::new())),
        }
    }

    /// For a pivoted plan the alternatives come from the final hop, so they are
    /// in the target language. Empty when that hop's engine offers none.
    pub fn translate_with_alternatives(
        &mut self,
        plan: &TranslationPlan,
        texts: &[String],
    ) -> Result<Vec<TranslationWithAlternatives>, String> {
        self.load(plan)?;
        let Some((last, inputs)) = self.run_up_to_last_hop(plan, texts)? else {
            return Ok(Vec::new());
        };
        match &last.model {
            StepModel::Slimt(_) => self
                .slimt
                .translate_multiple_with_alternatives(&inputs, &last.cache_key),
            StepModel::TinyTranslate(_) => {
                let translated = uncancellable(|ctx| self.hop(last, &inputs, ctx))?;
                Ok(inputs
                    .into_iter()
                    .zip(translated)
                    .map(
                        |(source_text, translated_text)| TranslationWithAlternatives {
                            source_text,
                            translated_text,
                            alternatives: Vec::new(),
                        },
                    )
                    .collect())
            }
        }
    }

    /// Re-translate `source` forcing `forced_prefix` on the final hop. The
    /// result keeps the original `source`, so a follow-up steer routes the same
    /// way.
    pub fn steer(
        &mut self,
        plan: &TranslationPlan,
        source: &str,
        forced_prefix: &str,
    ) -> Result<TranslationWithAlternatives, String> {
        self.load(plan)?;
        let Some((last, inputs)) = self.run_up_to_last_hop(plan, &[source.to_string()])? else {
            return Err("cannot steer an empty translation plan".to_string());
        };
        let StepModel::Slimt(_) = &last.model else {
            return Err(format!(
                "cannot steer {}: its engine offers no alternatives",
                last.cache_key
            ));
        };
        let result = self
            .slimt
            .steer(&inputs.concat(), forced_prefix, &last.cache_key)?;
        Ok(TranslationWithAlternatives {
            source_text: source.to_string(),
            ..result
        })
    }

    /// The final hop of the plan and the texts to feed it. `None` for a plan
    /// without hops.
    fn run_up_to_last_hop<'p>(
        &mut self,
        plan: &'p TranslationPlan,
        texts: &[String],
    ) -> Result<Option<(&'p TranslationStep, Vec<String>)>, String> {
        let Some((last, earlier)) = plan.steps.split_last() else {
            return Ok(None);
        };
        let inputs = earlier.iter().try_fold(texts.to_vec(), |texts, step| {
            uncancellable(|ctx| self.hop(step, &texts, ctx))
        })?;
        Ok(Some((last, inputs)))
    }

    fn hop(
        &mut self,
        step: &TranslationStep,
        texts: &[String],
        ctx: &TranslateCtx,
    ) -> Result<Option<Vec<String>>, String> {
        match &step.model {
            StepModel::Slimt(_) => self
                .slimt
                .translate_multiple_ctx(texts, &step.cache_key, ctx),
            StepModel::TinyTranslate(_) => {
                let translated = self.tinytranslate.translate(texts, &step.cache_key, ctx)?;
                Ok(translated.map(|translated| {
                    translated
                        .into_iter()
                        .map(|translation| translation.translated_text)
                        .collect()
                }))
            }
        }
    }

    fn hop_with_alignment(
        &mut self,
        step: &TranslationStep,
        texts: &[String],
        ctx: &TranslateCtx,
    ) -> Result<Option<Vec<TranslationWithAlignment>>, String> {
        match &step.model {
            StepModel::Slimt(_) => {
                self.slimt
                    .translate_multiple_with_alignment_ctx(texts, &step.cache_key, ctx)
            }
            StepModel::TinyTranslate(_) => {
                self.tinytranslate.translate(texts, &step.cache_key, ctx)
            }
        }
    }
}

impl Default for TranslationEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// slimt pivots in a single call, which keeps all its workers busy across both
/// hops.
fn both_slimt(first: &TranslationStep, second: &TranslationStep) -> bool {
    matches!(
        (&first.model, &second.model),
        (StepModel::Slimt(_), StepModel::Slimt(_))
    )
}

fn uncancellable<T>(
    run: impl FnOnce(&TranslateCtx) -> Result<Option<T>, String>,
) -> Result<T, String> {
    let ctx = TranslateCtx {
        cancel: &AtomicBool::new(false),
        on_progress: &|_, _| {},
    };
    run(&ctx).map(|result| result.expect("a run nobody can cancel was cancelled"))
}

#[derive(Clone, Copy)]
enum Half {
    First,
    Second,
}

/// Runs one of two hops, reporting its progress as half of the whole. The hops
/// count bytes of different texts, so their totals can't be added up.
fn with_half_progress<T>(
    ctx: &TranslateCtx,
    half: Half,
    run: impl FnOnce(&TranslateCtx) -> T,
) -> T {
    let on_progress = |done: usize, total: usize| {
        let finished_before = match half {
            Half::First => 0,
            Half::Second => total,
        };
        (ctx.on_progress)(finished_before + done, total * 2);
    };
    run(&TranslateCtx {
        cancel: ctx.cancel,
        on_progress: &on_progress,
    })
}

/// Chains source→pivot and pivot→target alignments: a target span maps to the
/// source range covered by everything that aligned to its pivot span.
fn compose_alignments(
    to_pivot: &[TokenAlignment],
    from_pivot: &[TokenAlignment],
) -> Vec<TokenAlignment> {
    from_pivot
        .iter()
        .filter_map(|second| {
            let sources = || {
                to_pivot.iter().filter(|first| {
                    first.tgt_begin < second.src_end && first.tgt_end > second.src_begin
                })
            };
            Some(TokenAlignment {
                src_begin: sources().map(|first| first.src_begin).min()?,
                src_end: sources().map(|first| first.src_end).max()?,
                tgt_begin: second.tgt_begin,
                tgt_end: second.tgt_end,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn align(src_begin: u64, src_end: u64, tgt_begin: u64, tgt_end: u64) -> TokenAlignment {
        TokenAlignment {
            src_begin,
            src_end,
            tgt_begin,
            tgt_end,
        }
    }

    #[test]
    fn composing_words_with_words_follows_reordering() {
        let to_pivot = [align(0, 4, 5, 9), align(5, 9, 0, 4)];
        let from_pivot = [align(0, 4, 0, 6), align(5, 9, 7, 9)];

        assert_eq!(
            compose_alignments(&to_pivot, &from_pivot),
            [align(5, 9, 0, 6), align(0, 4, 7, 9)]
        );
    }

    #[test]
    fn composing_words_with_a_sentence_covers_the_sentence() {
        let to_pivot = [align(0, 4, 0, 4), align(5, 9, 5, 9), align(10, 14, 10, 14)];
        let from_pivot = [align(0, 9, 0, 20), align(10, 14, 21, 30)];

        assert_eq!(
            compose_alignments(&to_pivot, &from_pivot),
            [align(0, 9, 0, 20), align(10, 14, 21, 30)]
        );
    }

    #[test]
    fn composing_drops_targets_whose_pivot_aligned_to_nothing() {
        assert_eq!(
            compose_alignments(&[align(0, 4, 0, 4)], &[align(5, 9, 5, 9)]),
            []
        );
    }

    #[test]
    fn chained_hops_report_one_climb() {
        let seen = Mutex::new(Vec::new());
        let on_progress = |done, total| {
            seen.lock().unwrap().push(done as f64 / total as f64);
        };
        let ctx = TranslateCtx {
            cancel: &AtomicBool::new(false),
            on_progress: &on_progress,
        };

        with_half_progress(&ctx, Half::First, |ctx| {
            (ctx.on_progress)(5, 10);
            (ctx.on_progress)(10, 10);
        });
        with_half_progress(&ctx, Half::Second, |ctx| {
            (ctx.on_progress)(2, 4);
            (ctx.on_progress)(4, 4);
        });

        assert_eq!(*seen.lock().unwrap(), [0.25, 0.5, 0.75, 1.0]);
    }
}
