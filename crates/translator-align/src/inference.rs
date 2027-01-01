use std::num::NonZeroUsize;
use std::path::Path;

use mnn_rs::engine::{Config, Cores, Engine, Memory, Precision};

use translator_core::api::{TranslatorError, TranslatorErrorKind};

pub(crate) const MODEL_INPUT_NAME: &str = "img";
pub(crate) const POINTS_OUTPUT_NAME: &str = "points";
pub(crate) const HAS_OBJ_OUTPUT_NAME: &str = "has_obj";

pub(crate) fn load_doc_align_engine(
    model_path: &Path,
    inference_threads: NonZeroUsize,
) -> Result<Engine, TranslatorError> {
    // Corner regression is sensitive, so keep 32-bit floats and expanded weights rather than
    // the 16-bit and 8-bit modes the OCR models use.
    let config = Config {
        threads: inference_threads,
        cores: Cores::Fastest,
        precision: Precision::Full,
        memory: Memory::Large,
    };
    Engine::from_file(model_path, config).map_err(|error| {
        TranslatorError::new(
            TranslatorErrorKind::Internal,
            format!(
                "failed to load MNN doc-align model at {}: {error}",
                model_path.display()
            ),
        )
    })
}
