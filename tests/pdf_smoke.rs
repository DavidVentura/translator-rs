//! Reads, translates and rewrites a digital PDF with a real model.

mod common;
#[path = "common/pdf.rs"]
mod pdf;

use std::path::PathBuf;

use translator::LanguageCode;
use translator::font_provider::{FontHandle, FontRequest};
use translator::pdf_text::extract_text;
use translator::pdf_translate::translate_pdf;
use translator::pdf_write::write_translated_pdf;

const TEXT: &str = "The cat eats fish in the garden.";
const FONT: &str = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";

fn text_of(pdf: &[u8]) -> String {
    extract_text(pdf)
        .expect("extract text")
        .iter()
        .flat_map(|page| &page.fragments)
        .map(|fragment| fragment.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn extracts_the_text_of_a_page() {
    let text = text_of(&pdf::with_text(TEXT));
    assert!(text.contains(TEXT), "{text}");
}

#[test]
fn writes_the_translation_into_the_page() {
    let install = common::Install::new("pdf", &["translate-en-es"]);
    let session = install.session();
    let language = |code: &str| {
        session
            .scripted_language(&LanguageCode::from(code))
            .expect("language is in the catalog")
    };
    let input = pdf::with_text(TEXT);

    let pages = translate_pdf(
        &session,
        &input,
        Some("en"),
        &language("es"),
        &[language("en"), language("es")],
    )
    .expect("translate");
    let fonts = |_: &FontRequest| vec![FontHandle::from(PathBuf::from(FONT))];
    let output = write_translated_pdf(&input, &pages, &fonts).expect("write");

    let text = text_of(&output);
    assert!(text.contains("gato"), "{text}");
    assert!(!text.contains("The cat"), "{text}");
}
