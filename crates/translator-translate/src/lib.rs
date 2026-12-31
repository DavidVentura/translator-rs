pub mod document_translator;
#[cfg(feature = "uniffi")]
uniffi::setup_scaffolding!();

pub mod bergamot;
pub mod engine;
mod han_variant;
pub mod language_detect;
pub mod routing;
pub mod sentence_split;
mod split_plan;
#[cfg(feature = "tinytranslate")]
mod tinytranslate_engine;
#[cfg(not(feature = "tinytranslate"))]
#[path = "tinytranslate_engine_disabled.rs"]
mod tinytranslate_engine;
pub mod translate;

#[cfg(feature = "dom-translate")]
pub mod dom_translate;
#[cfg(feature = "html")]
pub mod html_translate;
