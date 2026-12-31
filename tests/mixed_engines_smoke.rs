//! Drives one `TranslatorSession` over a catalog that serves Spanish through
//! slimt and Kazakh through tinytranslate, pivoting between the two.

mod common;

use translator::Feature;
use translator::api::LanguageCode;
use translator::bergamot::{BergamotEngine, ModelPaths};

const EN: &str = "The hospital has been closed since Monday. Please send me the invoice.";
const ES: &str = "El hospital está cerrado desde el lunes. Por favor, envíeme la factura.";
const PACKS: [&str; 4] = [
    "translate-en-es",
    "translate-es-en",
    "translate-en-kk",
    "translate-kk-en",
];

fn is_cyrillic(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic());
    let (cyrillic, other): (Vec<_>, Vec<_>) =
        letters.partition(|c| ('\u{0400}'..='\u{04FF}').contains(c));
    cyrillic.len() > other.len() * 4
}

#[test]
fn each_language_translates_through_its_own_engine_and_across_engines() {
    let install = common::Install::new("mixed-translate", &PACKS);
    let session = install.session();
    let translate = |from: &str, to: &str, text: &str| {
        let out = session
            .translate_text(from, to, text)
            .unwrap_or_else(|error| panic!("{from}->{to}: {error:?}"));
        eprintln!("{from}->{to}: {out}");
        out
    };

    let kk = translate("en", "kk", EN);
    assert!(is_cyrillic(&kk), "{kk}");
    assert!(translate("kk", "en", &kk).to_lowercase().contains("monday"));
    let kk_from_es = translate("es", "kk", ES);
    assert!(is_cyrillic(&kk_from_es), "{kk_from_es}");
    let es_from_kk = translate("kk", "es", &kk).to_lowercase();
    assert!(es_from_kk.contains("lunes"), "{es_from_kk}");
}

#[test]
fn slimt_output_is_the_bare_engines() {
    let install = common::Install::new("mixed-slimt", &PACKS);
    let bin = install.dir.join("bin");
    let mut slimt = BergamotEngine::new();
    for pair in ["enes", "esen"] {
        let paths = ModelPaths {
            model: bin.join(format!("model.{pair}.intgemm.alphas.bin")),
            vocabulary: bin.join(format!("vocab.{pair}.spm")),
            shortlist: Some(bin.join(format!("lex.50.50.{pair}.s2t.bin"))),
            target_vocabulary: None,
        };
        slimt.load_model_into_cache(&paths, pair).expect("load");
    }
    let session = install.session();

    for (from, to, key, text) in [("en", "es", "enes", EN), ("es", "en", "esen", ES)] {
        let bare = slimt.translate_multiple(&[text.to_string()], key).unwrap();
        assert_eq!(session.translate_text(from, to, text).unwrap(), bare[0]);

        let bare = slimt
            .translate_multiple_with_alternatives(&[text.to_string()], key)
            .unwrap();
        let through_session = session
            .translate_text_with_alternatives(from, to, text)
            .unwrap();
        assert_eq!(through_session.alternatives, bare[0].alternatives);
    }
}

#[test]
fn alternatives_come_only_from_a_final_slimt_hop() {
    let install = common::Install::new("mixed-alternatives", &PACKS);
    let session = install.session();

    let kk = session
        .translate_text_with_alternatives("en", "kk", EN)
        .unwrap();
    assert!(is_cyrillic(&kk.translated_text));
    assert!(kk.alternatives.is_empty());
    assert!(session.steer("en", "kk", EN, "Аурухана").is_err());

    let es = session
        .translate_text_with_alternatives("kk", "es", &kk.translated_text)
        .unwrap();
    assert_eq!(es.source_text, kk.translated_text);
    let steered = session
        .steer("kk", "es", &kk.translated_text, "La clínica")
        .unwrap();
    assert!(
        steered.translated_text.starts_with("La clínica"),
        "{}",
        steered.translated_text
    );
}

#[test]
fn html_keeps_its_structure_and_never_splits_a_word() {
    let install = common::Install::new("mixed-html", &PACKS);
    let session = install.session();
    let html = r#"<p>The <a href="/x">hospital</a> is closed. <strong>Please send me the invoice.</strong></p>"#;

    for (from, to, source) in [("en", "kk", html), ("es", "kk", html)] {
        let out = session
            .translate_html_fragments(from, to, &[source.to_string()])
            .unwrap()
            .remove(0);
        eprintln!("{from}->{to}: {out}");
        assert!(
            out.starts_with("<p>") && out.ends_with("</strong></p>"),
            "{out}"
        );
        assert!(out.contains(r#"<a href="/x">"#), "{out}");
        let before_strong = out.split("<strong>").next().unwrap();
        assert!(before_strong.trim_end().ends_with(['.', '>']), "{out}");
    }
}

#[test]
fn deleting_a_language_unloads_and_removes_its_engine_files() {
    let install = common::Install::new("mixed-delete", &PACKS);
    let session = install.session();
    session.translate_text("en", "kk", EN).unwrap();

    let engine_files = ["core", "en", "en_in", "en_out", "kk", "kk_in", "kk_out"]
        .map(|name| install.dir.join(format!("bin/tinytranslate/{name}.ttpack")));
    assert!(engine_files.iter().all(|file| file.exists()));
    let plan = session.prepare_delete("kk", Feature::Core);
    session.apply_delete_plan(&plan);
    assert!(engine_files.iter().all(|file| !file.exists()));

    assert!(session.translate_text("en", "kk", EN).is_err());
    assert!(session.translate_text("en", "es", EN).is_ok());
    let (en, kk) = (LanguageCode::from("en"), LanguageCode::from("kk"));
    assert!(!session.snapshot().can_translate(&en, &kk));
}
