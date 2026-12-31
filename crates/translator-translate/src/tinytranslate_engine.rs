use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use tinytranslate::{SharedCore, TranslateOptions, Translator};

use crate::engine::TranslateCtx;
use crate::split_plan::{AlignedSentence, SplitPlan};
use crate::translate::{TinyTranslatePaths, TokenAlignment, TranslationWithAlignment};

struct LoadedModel {
    translator: Translator,
    threads_per_sentence: usize,
}

pub(crate) struct TinyTranslateEngine {
    workers: NonZeroUsize,
    /// Owned by the loaded models, so evicting the last one frees it.
    core: Weak<SharedCore>,
    models: HashMap<String, LoadedModel>,
}

impl TinyTranslateEngine {
    pub(crate) fn new(workers: NonZeroUsize) -> Self {
        Self {
            workers,
            core: Weak::new(),
            models: HashMap::new(),
        }
    }

    pub(crate) fn load(&mut self, paths: &TinyTranslatePaths, key: &str) -> Result<(), String> {
        if self.models.contains_key(key) {
            return Ok(());
        }
        let core = match self.core.upgrade() {
            Some(core) => core,
            None => Arc::new(SharedCore::from_file(&paths.core)?),
        };
        self.core = Arc::downgrade(&core);
        let translator = Translator::load_with_core(
            core,
            &paths.src_embedding,
            &paths.src_encoder,
            &paths.tgt_embedding,
            &paths.tgt_decoder,
        )?;
        self.models.insert(
            key.to_string(),
            LoadedModel {
                translator,
                threads_per_sentence: 1,
            },
        );
        Ok(())
    }

    pub(crate) fn evict_involving(&mut self, language_code: &str) {
        self.models.retain(|_, model| {
            model.translator.src_lang() != language_code
                && model.translator.tgt_lang() != language_code
        });
    }

    /// `Ok(None)` means cancelled. The model reports no word alignments, so each
    /// sentence is aligned as a whole.
    pub(crate) fn translate(
        &mut self,
        inputs: &[String],
        key: &str,
        ctx: &TranslateCtx,
    ) -> Result<Option<Vec<TranslationWithAlignment>>, String> {
        let model = self
            .models
            .get_mut(key)
            .ok_or_else(|| format!("Model not loaded for key: {key}"))?;
        let plan = SplitPlan::build(inputs);
        let sentences = &plan.sentences;

        // Independent sentences scale far better than threads within a sentence,
        // so those are only worth it when there aren't enough sentences.
        let workers = self.workers.get();
        let (concurrent_sentences, threads_per_sentence) = if sentences.len() < workers {
            (1, workers)
        } else {
            (workers, 1)
        };
        if model.threads_per_sentence != threads_per_sentence {
            model.translator.set_threads(threads_per_sentence);
            model.threads_per_sentence = threads_per_sentence;
        }

        let translator = &model.translator;
        let total_bytes = sentences.iter().map(String::len).sum::<usize>();
        let next = AtomicUsize::new(0);
        let done_bytes = AtomicUsize::new(0);
        let run_worker = || {
            let mut translated = Vec::new();
            while !ctx.cancel.load(Ordering::Relaxed) {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(sentence) = sentences.get(index) else {
                    break;
                };
                let target =
                    translator.translate_with_options(sentence, TranslateOptions::default());
                translated.push((index, target));
                let done = done_bytes.fetch_add(sentence.len(), Ordering::Relaxed);
                (ctx.on_progress)(done + sentence.len(), total_bytes);
            }
            translated
        };
        let mut translated = std::thread::scope(|scope| {
            let workers = (0..concurrent_sentences)
                .map(|_| scope.spawn(run_worker))
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().expect("tinytranslate worker panicked"))
                .collect::<Vec<_>>()
        });
        if translated.len() < sentences.len() {
            return Ok(None);
        }
        translated.sort_unstable_by_key(|(index, _)| *index);

        let aligned = sentences
            .iter()
            .zip(translated)
            .map(|(source, (_, target))| AlignedSentence {
                alignments: vec![TokenAlignment {
                    src_begin: 0,
                    src_end: source.chars().count() as u64,
                    tgt_begin: 0,
                    tgt_end: target.chars().count() as u64,
                }],
                target,
            })
            .collect();
        Ok(Some(plan.recombine_with_alignment(inputs, aligned)))
    }
}
