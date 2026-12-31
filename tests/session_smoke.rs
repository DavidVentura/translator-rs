//! Drives one `TranslatorSession` over a real install: translation and speech
//! from two threads at once, voices from engines that do and don't phonemize
//! with eSpeak, and a voice deletion while the session stays open.

mod common;

use std::sync::Arc;
use std::thread;

use translator::TranslatorSession;

const KOKORO_ES: &str = "tts-kokoro_mnn-es-es-ef-dora-kokoro-mnn-v1.0";
const PIPER_ES: &str = "tts-piper-es-es-davefx-medium";
const MMS_AZ: &str = "tts-mms-az-az-north-latin-mms";
const PACKS: [&str; 5] = [
    "translate-es-en",
    "translate-en-es",
    KOKORO_ES,
    PIPER_ES,
    MMS_AZ,
];

fn speak(session: &TranslatorSession, language: &str, pack_id: &str, voice: Option<&str>) -> usize {
    let text = match language {
        "az" => "Bu gün hava çox gözəldir.",
        _ => "Hola, hoy hace muy buen tiempo en Madrid.",
    };
    let chunks = session
        .plan_speech_chunks(
            language,
            text,
            Some(pack_id),
            translator::tts::UrlsAndHashtags::Read,
        )
        .unwrap_or_else(|err| panic!("plan speech for `{pack_id}`: {err:?}"));
    assert!(!chunks.is_empty(), "`{pack_id}` planned no chunks");
    chunks
        .iter()
        .map(|chunk| {
            session
                .synthesize_pcm(
                    language,
                    &chunk.content,
                    1.0,
                    voice,
                    chunk.is_phonemes,
                    Some(pack_id),
                )
                .unwrap_or_else(|err| panic!("synthesize `{pack_id}`: {err:?}"))
                .pcm_samples
                .len()
        })
        .sum()
}

#[test]
fn one_session_translates_and_speaks_from_several_threads() {
    let install = common::Install::new("session", &PACKS);
    let session = Arc::new(install.session());

    let translator = {
        let session = Arc::clone(&session);
        thread::spawn(move || {
            (0..3)
                .map(|_| {
                    session
                        .translate_text("es", "en", "Hoy hace muy buen tiempo en Madrid.")
                        .expect("translate es→en")
                })
                .collect::<Vec<_>>()
        })
    };

    let kokoro_dora = speak(&session, "es", KOKORO_ES, Some("ef_dora"));
    let kokoro_alex = speak(&session, "es", KOKORO_ES, Some("em_alex"));
    let piper = speak(&session, "es", PIPER_ES, None);
    let mms = speak(&session, "az", MMS_AZ, None);
    // Back to an eSpeak voice after one that never opened it.
    let kokoro_again = speak(&session, "es", KOKORO_ES, Some("ef_dora"));

    for samples in [kokoro_dora, kokoro_alex, piper, mms] {
        assert!(samples > 0);
    }
    assert_eq!(kokoro_again, kokoro_dora);
    assert_ne!(
        kokoro_alex, kokoro_dora,
        "em_alex must not fall back to ef_dora"
    );

    for translation in translator.join().expect("translation thread") {
        assert!(
            translation.to_lowercase().contains("weather"),
            "{translation}"
        );
    }

    session.prepare_delete_tts_pack(PIPER_ES);
    assert!(speak(&session, "es", KOKORO_ES, Some("ef_dora")) > 0);
}
