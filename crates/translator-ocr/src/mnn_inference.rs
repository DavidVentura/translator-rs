use std::num::NonZeroUsize;
use std::path::Path;

use mnn_rs::engine::{Config, Cores, Engine, Memory, Precision};

use translator_core::api::{TranslatorError, TranslatorErrorKind};

pub struct MnnSession {
    engine: Engine,
}

/// How a session spreads its work over cores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threading {
    /// Every layer split across this many threads, pinned to the fastest
    /// cores so no thread lands on an efficiency core the others wait for.
    Pinned(NonZeroUsize),
    /// One thread the scheduler places, for sessions that run side by side in
    /// a pool and never wait on each other, so slower cores still add work.
    Single,
}

impl Threading {
    fn config(self) -> Config {
        match self {
            Self::Pinned(threads) => Config {
                cores: Cores::Fastest,
                ..Config::new(threads)
            },
            Self::Single => Config::new(NonZeroUsize::MIN),
        }
    }
}

impl MnnSession {
    pub fn load(model_path: &Path, threading: Threading) -> Result<Self, TranslatorError> {
        Self::load_with_memory(model_path, threading, Memory::Small)
    }

    /// Load with `Memory::Large`: fully expands quantized weights at load. Right for conv-only
    /// models (e.g. the ink matte), which gain more from Winograd than from 8-bit products.
    pub fn load_conv(model_path: &Path, threading: Threading) -> Result<Self, TranslatorError> {
        Self::load_with_memory(model_path, threading, Memory::Large)
    }

    fn load_with_memory(
        model_path: &Path,
        threading: Threading,
        memory: Memory,
    ) -> Result<Self, TranslatorError> {
        let config = Config {
            precision: Precision::Half,
            memory,
            ..threading.config()
        };
        let engine = Engine::from_file(model_path, config).map_err(|error| {
            TranslatorError::new(
                TranslatorErrorKind::Internal,
                format!(
                    "failed to load MNN model at {}: {error}",
                    model_path.display()
                ),
            )
        })?;
        Ok(Self { engine })
    }

    pub fn run(
        &self,
        input: &[f32],
        input_shape: &[usize],
    ) -> Result<(Vec<f32>, Vec<usize>), TranslatorError> {
        let output = self.engine.run(input, input_shape).map_err(|e| {
            TranslatorError::new(
                TranslatorErrorKind::Internal,
                format!("MNN inference failed: {e}"),
            )
        })?;
        Ok((output.data, output.shape))
    }
}
