use std::num::NonZeroUsize;

use crate::engine::TranslateCtx;
use crate::translate::{TinyTranslatePaths, TranslationWithAlignment};

const UNSUPPORTED: &str = "this build has no `tinytranslate` feature";

pub(crate) struct TinyTranslateEngine;

impl TinyTranslateEngine {
    pub(crate) fn new(_workers: NonZeroUsize) -> Self {
        Self
    }

    pub(crate) fn load(&mut self, _paths: &TinyTranslatePaths, _key: &str) -> Result<(), String> {
        Err(UNSUPPORTED.to_string())
    }

    pub(crate) fn evict_involving(&mut self, _language_code: &str) {}

    pub(crate) fn translate(
        &mut self,
        _inputs: &[String],
        _key: &str,
        _ctx: &TranslateCtx,
    ) -> Result<Option<Vec<TranslationWithAlignment>>, String> {
        Err(UNSUPPORTED.to_string())
    }
}
