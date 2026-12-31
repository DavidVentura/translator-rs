//! Drives one `TranslatorSession` over a catalog that serves Spanish through
//! slimt and Kazakh through tinytranslate, pivoting between the two.
//!
//! Needs `TRANSLATOR_TEST_TINYTRANSLATE` (a directory with the uncompressed
//! core, en and kk `.ttpack` files) and the es/en models installed under
//! `~/.local/share/dev.davidv.translator`. Skipped when either is missing.

use std::path::{Path, PathBuf};

use translator::api::LanguageCode;
use translator::bergamot::{BergamotEngine, ModelPaths};
use translator::catalog::FsPackInstallChecker;
use translator::cpu::read_cpu_topology;
use translator::{Feature, TranslatorSession};

const EN: &str = "The hospital has been closed since Monday. Please send me the invoice.";
const ES: &str = "El hospital está cerrado desde el lunes. Por favor, envíeme la factura.";

struct Install {
    dir: PathBuf,
}

impl Drop for Install {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).expect("remove test install");
    }
}

fn install(test: &str) -> Option<Install> {
    let tinytranslate = PathBuf::from(std::env::var_os("TRANSLATOR_TEST_TINYTRANSLATE")?);
    let slimt =
        PathBuf::from(std::env::var_os("HOME")?).join(".local/share/dev.davidv.translator/bin");
    if !tinytranslate.is_dir() || !slimt.is_dir() {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("mixed-engines-{test}-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("bin")).expect("create test install");
    let link = |source: &Path, name: &str| {
        std::os::unix::fs::symlink(source.join(name), dir.join("bin").join(name))
            .expect("link model file");
    };
    for pair in ["enes", "esen"] {
        for name in slimt_files(pair) {
            link(&slimt, &name);
        }
    }
    link(&tinytranslate, "core.ttpack");
    for name in ["en", "kk"].into_iter().flat_map(tinytranslate_files) {
        link(&tinytranslate, &name);
    }
    Some(Install { dir })
}

fn slimt_files(pair: &str) -> [String; 3] {
    [
        format!("model.{pair}.intgemm.alphas.bin"),
        format!("lex.50.50.{pair}.s2t.bin"),
        format!("vocab.{pair}.spm"),
    ]
}

fn tinytranslate_files(code: &str) -> [String; 3] {
    [
        format!("{code}.ttpack"),
        format!("{code}_in.ttpack"),
        format!("{code}_out.ttpack"),
    ]
}

fn catalog_json() -> String {
    let files = |names: &[String], roles: &[&str]| {
        names
            .iter()
            .zip(roles)
            .map(|(name, role)| {
                format!(
                    r#"{{"name":"{name}","sizeBytes":1,"installPath":"bin/{name}",
                        "url":"https://example.invalid/{name}","role":"{role}","priority":0}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    let slimt = |from: &str, to: &str| {
        format!(
            r#""translate-{from}-{to}":{{"feature":"translation","engine":"slimt","from":"{from}","to":"{to}",
                "files":[{}]}}"#,
            files(
                &slimt_files(&format!("{from}{to}")),
                &["model", "lex", "vocab"]
            )
        )
    };
    let component = |code: &str| {
        format!(
            r#""tinytranslate-{code}":{{"feature":"tinytranslateComponent","language":"{code}",
                "files":[{}]}}"#,
            files(
                &tinytranslate_files(code),
                &["languageEmbedding", "encoder", "decoder"]
            )
        )
    };
    let tinytranslate = |from: &str, to: &str| {
        format!(
            r#""translate-{from}-{to}":{{"feature":"translation","engine":"tinytranslate",
                "from":"{from}","to":"{to}","files":[],
                "dependsOn":["tinytranslate-core","tinytranslate-{from}","tinytranslate-{to}"]}}"#
        )
    };
    let language = |code: &str, script: &str, packs: &str| {
        format!(
            r#""{code}":{{"meta":{{"code":"{code}","name":"{code}","shortName":"{code}",
                "script":"{script}"}},"assets":{{"translate":[{packs}]}}}}"#
        )
    };
    format!(
        r#"{{"formatVersion":8,"generatedAt":0,"dictionaryVersion":1,
            "sources":{{"languageIndexVersion":1,"languageIndexUpdatedAt":0,
                        "dictionaryIndexVersion":1,"dictionaryIndexUpdatedAt":0}},
            "languages":{{{},{},{}}},
            "packs":{{"tinytranslate-core":{{"feature":"tinytranslateComponent","files":[{}]}},
                {},{},{},{},{},{}}}}}"#,
        language("en", "Latn", ""),
        language("es", "Latn", r#""translate-es-en","translate-en-es""#),
        language("kk", "Cyrl", r#""translate-kk-en","translate-en-kk""#),
        files(&["core.ttpack".to_string()], &["sharedCore"]),
        slimt("en", "es"),
        slimt("es", "en"),
        component("en"),
        component("kk"),
        tinytranslate("en", "kk"),
        tinytranslate("kk", "en"),
    )
}

fn session(install: &Install) -> TranslatorSession {
    let base = install.dir.to_str().expect("utf-8 temp dir").to_string();
    TranslatorSession::open(
        &catalog_json(),
        None,
        base.clone(),
        &FsPackInstallChecker::new(&base),
        read_cpu_topology().expect("cpu topology"),
    )
    .expect("open session")
}

fn is_cyrillic(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic());
    let (cyrillic, other): (Vec<_>, Vec<_>) =
        letters.partition(|c| ('\u{0400}'..='\u{04FF}').contains(c));
    cyrillic.len() > other.len() * 4
}

#[test]
fn each_language_translates_through_its_own_engine_and_across_engines() {
    let Some(install) = install("translate") else {
        eprintln!("model files missing; skipping");
        return;
    };
    let session = session(&install);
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
    let Some(install) = install("slimt") else {
        eprintln!("model files missing; skipping");
        return;
    };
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
    let session = session(&install);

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
    let Some(install) = install("alternatives") else {
        eprintln!("model files missing; skipping");
        return;
    };
    let session = session(&install);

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
    let Some(install) = install("html") else {
        eprintln!("model files missing; skipping");
        return;
    };
    let session = session(&install);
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
    let Some(install) = install("delete") else {
        eprintln!("model files missing; skipping");
        return;
    };
    let session = session(&install);
    session.translate_text("en", "kk", EN).unwrap();

    let plan = session.prepare_delete("kk", Feature::Core);
    assert_eq!(plan.file_paths.len(), 7);
    session.apply_delete_plan(&plan);

    assert!(session.translate_text("en", "kk", EN).is_err());
    assert!(session.translate_text("en", "es", EN).is_ok());
    let (en, kk) = (LanguageCode::from("en"), LanguageCode::from("kk"));
    assert!(!session.snapshot().can_translate(&en, &kk));
}
