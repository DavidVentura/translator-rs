//! Translates a page that is only a picture of text, the way a scan is.

mod common;
#[path = "common/pdf.rs"]
mod pdf;

use std::path::PathBuf;

use translator::LanguageCode;
use translator::font_provider::{FontHandle, FontProvider, FontRequest};
use translator::pdf_image_translate::{
    pages_without_extractable_text, translate_pdf_images_in_place,
    translate_pdf_pages_as_raster_in_place,
};

const MAX_IMAGE_SIZE: u32 = 1500;

#[test]
fn translates_the_picture_of_a_scanned_page() {
    let install = common::Install::new(
        "pdf-image",
        &["translate-en-es", "ocr-ppocr-detector", "ocr-ppocr-latin"],
    );
    let session = install.session();
    let target = session
        .scripted_language(&LanguageCode::from("es"))
        .expect("spanish is in the catalog");
    let input = pdf::with_picture_of("The cat eats fish in the garden.");
    let scanned = pages_without_extractable_text(&input);
    assert_eq!(scanned.len(), 1);
    let never = || false;

    let pictures = translate_pdf_images_in_place(
        &input,
        &session,
        MAX_IMAGE_SIZE,
        "en",
        "es",
        &HostFonts,
        &scanned,
        &never,
        |_, _| {},
    )
    .expect("translate pictures");
    let raster_pages = scanned
        .difference(&pictures.translated_pages)
        .copied()
        .collect();
    let output = translate_pdf_pages_as_raster_in_place(
        &pictures.bytes,
        &session,
        MAX_IMAGE_SIZE,
        "en",
        &target,
        &HostFonts,
        &raster_pages,
        &never,
        |_, _| {},
    )
    .expect("translate pages");

    assert_ne!(output, input, "nothing was translated");
}

#[derive(Default)]
struct HostFonts;

impl FontProvider for HostFonts {
    fn locate(&self, req: &FontRequest) -> Vec<FontHandle> {
        let mut chain: Vec<FontHandle> = Vec::new();
        let dejavu_dir = PathBuf::from("/usr/share/fonts/truetype/dejavu");
        if dejavu_dir.is_dir() {
            let leaf = match (req.monospace, req.bold, req.italic) {
                (true, true, true) => "DejaVuSansMono-BoldOblique.ttf",
                (true, true, false) => "DejaVuSansMono-Bold.ttf",
                (true, false, true) => "DejaVuSansMono-Oblique.ttf",
                (true, false, false) => "DejaVuSansMono.ttf",
                (false, true, true) => "DejaVuSans-BoldOblique.ttf",
                (false, true, false) => "DejaVuSans-Bold.ttf",
                (false, false, true) => "DejaVuSans-Oblique.ttf",
                (false, false, false) => "DejaVuSans.ttf",
            };
            chain.push(FontHandle::from(dejavu_dir.join(leaf)));
        }
        chain
    }
}
