//! Translates an ODT package with a real model.

mod common;

use std::io::{Cursor, Read, Write};

use translator::LanguageCode;
use translator::odt::translate_odt;
use zip::write::SimpleFileOptions;
use zip::{ZipArchive, ZipWriter};

const MIMETYPE: &str = "application/vnd.oasis.opendocument.text";

fn odt(body: &str) -> Vec<u8> {
    let content = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" office:version="1.3"><office:body><office:text>{body}</office:text></office:body></office:document-content>"#
    );
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    let stored = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    for (name, data) in [("mimetype", MIMETYPE), ("content.xml", &content)] {
        zip.start_file(name, stored).expect("start entry");
        zip.write_all(data.as_bytes()).expect("write entry");
    }
    zip.finish().expect("finish package").into_inner()
}

fn entry(package: &[u8], name: &str) -> String {
    let mut archive = ZipArchive::new(Cursor::new(package)).expect("output is a zip");
    let mut text = String::new();
    archive
        .by_name(name)
        .expect("entry exists")
        .read_to_string(&mut text)
        .expect("entry is text");
    text
}

#[test]
fn translates_paragraphs_and_keeps_the_package() {
    let install = common::Install::new("odt", &["translate-en-es"]);
    let session = install.session();
    let languages: Vec<_> = ["en", "es"]
        .into_iter()
        .map(|code| {
            session
                .scripted_language(&LanguageCode::from(code))
                .expect("language is in the catalog")
        })
        .collect();
    let input = odt(
        r#"<text:h text:outline-level="1">The garden</text:h><text:p>The cat eats fish in the garden.</text:p>"#,
    );

    let output = translate_odt(&session, &input, Some("en"), "es", &languages).expect("translate");

    assert_eq!(entry(&output, "mimetype"), MIMETYPE);
    let content = entry(&output, "content.xml");
    assert!(content.contains("gato"), "{content}");
    assert!(content.contains("<text:h"), "{content}");
    assert!(!content.contains("The cat"), "{content}");
}
