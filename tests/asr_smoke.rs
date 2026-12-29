//! Streams speech through an install made from the download bucket's gzipped files.
//!
//! Needs `TRANSLATOR_TEST_INDEX` (a catalog JSON) and, to transcribe,
//! `TRANSLATOR_TEST_BUCKET` (a local mirror of the download bucket) and `ffmpeg`.
//! Skipped when a variable is missing.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use translator::asr::{
    PushError, SAMPLE_RATE, TranscribedWord, TranscriptionError, TranscriptionEvent,
    TranscriptionListener, Utterance, transcript_text,
};
use translator::catalog::{FsPackInstallChecker, TaskInstall};
use translator::{DownloadEncoding, DownloadPlan, Feature, StageTarget, TranslatorSession};

const EVENT_TIMEOUT: Duration = Duration::from_secs(60);
const CHUNK_SAMPLES: usize = SAMPLE_RATE as usize / 50;

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("asr-smoke-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove temp dir");
    }
}

struct Events(mpsc::Sender<TranscriptionEvent>);

impl TranscriptionListener for Events {
    fn on_event(&self, event: TranscriptionEvent) {
        // The receiver is gone once a test has seen all it needs.
        let _ = self.0.send(event);
    }
}

fn listener() -> (Arc<Events>, mpsc::Receiver<TranscriptionEvent>) {
    let (sender, receiver) = mpsc::channel();
    (Arc::new(Events(sender)), receiver)
}

fn open_session(base: &Path) -> Option<TranslatorSession> {
    let index = std::env::var_os("TRANSLATOR_TEST_INDEX")?;
    let json = fs::read_to_string(index).expect("read catalog");
    let session = TranslatorSession::open(
        &json,
        None,
        base.display().to_string(),
        &FsPackInstallChecker::new(base),
        translator::cpu::read_cpu_topology().expect("read cpu topology"),
    )
    .expect("catalog parses");
    Some(session)
}

fn install_from_bucket(session: &TranslatorSession, bucket: &Path, plan: DownloadPlan) {
    let tasks = plan.tasks.clone();
    let installation = session.begin_install(plan).expect("begin install");
    for task in &tasks {
        let StageTarget::File {
            path,
            encoding: DownloadEncoding::Gzip,
        } = installation.stage_target(task).expect("stage target")
        else {
            panic!("{} is not staged as gzip", task.install_path);
        };
        let (_, bucket_path) = task
            .url
            .split_once("://")
            .and_then(|(_, rest)| rest.split_once('/'))
            .expect("catalog urls are absolute");
        let compressed = File::open(bucket.join(bucket_path)).expect("open bucket file");
        let mut target = File::create(path).expect("create staged file");
        std::io::copy(&mut flate2::read::GzDecoder::new(compressed), &mut target)
            .expect("decompress bucket file");
        installation.mark_staged(task).expect("mark staged");
    }
    session
        .commit_install(&installation)
        .expect("commit install");
}

fn sample(path: &str) -> Vec<f32> {
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
        .args([
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            &SAMPLE_RATE.to_string(),
            "-",
        ])
        .output()
        .expect("run ffmpeg");
    assert!(output.status.success(), "ffmpeg failed on {path}");
    output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
        .collect()
}

fn next_event(events: &mpsc::Receiver<TranscriptionEvent>) -> TranscriptionEvent {
    events.recv_timeout(EVENT_TIMEOUT).expect("an event")
}

fn normalized(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace())
        .collect()
}

#[test]
fn english_plan_unzips_the_model_and_its_dependencies() {
    let base = TempDir::new("plan");
    let Some(session) = open_session(&base.0) else {
        return;
    };

    let plan = session
        .plan_download("en", Feature::Asr, None)
        .expect("en has speech recognition");

    let tasks = plan
        .tasks
        .iter()
        .map(|task| (task.install_path.as_str(), task.install.clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        tasks,
        [
            ("bin/asr/tinyasr/en-ru-uk.tzf", TaskInstall::Gunzip),
            ("bin/asr/silero_vad.onnx", TaskInstall::Gunzip),
            ("bin/asr/tinylid.bin", TaskInstall::Gunzip),
        ]
    );
    let speaking = session
        .language_overview()
        .into_iter()
        .filter(|row| row.asr.is_some())
        .count();
    assert!(speaking > 0);
}

#[test]
fn transcribes_speech_around_a_pause_from_a_gzip_install() {
    let base = TempDir::new("live");
    let Some(session) = open_session(&base.0) else {
        return;
    };
    let Some(bucket) = std::env::var_os("TRANSLATOR_TEST_BUCKET").map(PathBuf::from) else {
        return;
    };
    let (unheard, _) = listener();
    let missing = session
        .start_transcription("en", unheard)
        .err()
        .expect("nothing is installed yet");
    assert!(missing.is_missing_asset());
    let plan = session
        .plan_download("en", Feature::Asr, None)
        .expect("en has speech recognition");
    install_from_bucket(&session, &bucket, plan);
    assert!(
        session
            .plan_download("en", Feature::Asr, None)
            .expect("en has speech recognition")
            .tasks
            .is_empty()
    );

    commits_before_the_end_and_flushes_on_finish(&session);
    hears_when_the_speaker_is_done(&session);
    cancelling_silences_the_listener(&session);
    a_corrupt_model_fails_through_the_listener(&session, &base.0);
}

fn commits_before_the_end_and_flushes_on_finish(session: &TranslatorSession) {
    let speech = sample("samples/en/hfc_female_medium.wav");
    let pause = vec![0.0; 4 * SAMPLE_RATE as usize];
    let (listener, events) = listener();
    let live = session.start_transcription("en", listener).expect("start");
    let mut partials = 0;
    let mut wait_for_commit = |events: &mpsc::Receiver<TranscriptionEvent>| loop {
        match next_event(events) {
            TranscriptionEvent::Committed { words } => return words,
            TranscriptionEvent::Partial { .. } => partials += 1,
            other => panic!("ended early: {other:?}"),
        }
    };

    for chunk in speech
        .iter()
        .chain(&pause)
        .copied()
        .collect::<Vec<_>>()
        .chunks(CHUNK_SAMPLES)
    {
        live.push(chunk).expect("accepts audio");
    }
    let first = wait_for_commit(&events);
    assert!(partials > 0, "no partial words before the first commit");

    // Without its trailing silence the second sentence stays open until finish.
    let spoken = speech.len() - SAMPLE_RATE as usize;
    for chunk in speech[..spoken].chunks(CHUNK_SAMPLES) {
        live.push(chunk).expect("accepts audio");
    }
    live.finish();
    assert_eq!(live.push(&[0.0]), Err(PushError::Ended));
    drop(live);

    let mut flushed: Vec<TranscribedWord> = Vec::new();
    loop {
        match next_event(&events) {
            TranscriptionEvent::Committed { words } => flushed.extend(words),
            TranscriptionEvent::Partial { .. } | TranscriptionEvent::LanguageDetected { .. } => {}
            TranscriptionEvent::Finished => break,
            TranscriptionEvent::Failed { error } => panic!("{error}"),
        }
    }

    let first = normalized(&transcript_text(&first));
    let flushed_text = normalized(&transcript_text(&flushed));
    assert!(
        first.contains("a rainbow is a meteorological phenomenon"),
        "{first}"
    );
    assert!(first.contains("light appearing in the sky"), "{first}");
    assert!(
        flushed_text.contains("a rainbow is a meteorological phenomenon"),
        "{flushed_text}"
    );
    let pause_end = (speech.len() + pause.len()) as f32 / SAMPLE_RATE as f32;
    assert!(
        flushed[0].start_seconds > pause_end - 0.5,
        "{:?}",
        flushed[0]
    );
}

fn hears_when_the_speaker_is_done(session: &TranslatorSession) {
    let speech = sample("samples/en/hfc_female_medium.wav");
    let silence = vec![0.0; 10 * SAMPLE_RATE as usize];
    let heard = |audio: &[f32]| {
        let mut endpointer = session.speech_endpointer("en").expect("vad is installed");
        audio
            .chunks(CHUNK_SAMPLES)
            .map(|chunk| endpointer.hear(chunk))
            .collect::<Vec<_>>()
    };

    let spoken = heard(&[speech.as_slice(), &silence].concat());
    assert_eq!(spoken[0], Utterance::Awaited);
    let over_at = spoken
        .iter()
        .position(|utterance| *utterance == Utterance::Over)
        .expect("the speaker stops");
    assert!(over_at * CHUNK_SAMPLES > speech.len() - SAMPLE_RATE as usize);
    assert!(over_at * CHUNK_SAMPLES < speech.len() + 3 * SAMPLE_RATE as usize);

    assert_eq!(heard(&silence).last(), Some(&Utterance::NeverStarted));
}

fn cancelling_silences_the_listener(session: &TranslatorSession) {
    let (listener, events) = listener();
    let live = session.start_transcription("en", listener).expect("start");
    live.push(&sample("samples/en/hfc_female_medium.wav"))
        .expect("accepts audio");
    live.cancel();
    assert_eq!(live.push(&[0.0]), Err(PushError::Ended));
    // The worker drops the listener, and with it the sender, when it exits.
    assert_eq!(
        events.recv_timeout(EVENT_TIMEOUT),
        Err(mpsc::RecvTimeoutError::Disconnected)
    );
}

fn a_corrupt_model_fails_through_the_listener(session: &TranslatorSession, base: &Path) {
    fs::write(base.join("bin/asr/tinyasr/en-ru-uk.tzf"), "not a model").expect("corrupt model");
    let (listener, events) = listener();
    let live = session.start_transcription("en", listener).expect("start");
    assert!(matches!(
        next_event(&events),
        TranscriptionEvent::Failed {
            error: TranscriptionError::ModelLoad { .. }
        }
    ));
    while live.push(&[0.0]).is_ok() {
        thread::yield_now();
    }
}

#[test]
fn detects_which_installed_language_is_spoken() {
    let base = TempDir::new("detect");
    let Some(session) = open_session(&base.0) else {
        return;
    };
    let Some(bucket) = std::env::var_os("TRANSLATOR_TEST_BUCKET").map(PathBuf::from) else {
        return;
    };
    for language in ["en", "fr"] {
        let plan = session
            .plan_download(language, Feature::Asr, None)
            .expect("has speech recognition");
        install_from_bucket(&session, &bucket, plan);
    }

    let silence = vec![0.0; 10 * SAMPLE_RATE as usize];
    let after_silence = |path: &str| {
        silence
            .iter()
            .copied()
            .chain(sample(path))
            .collect::<Vec<_>>()
    };

    let french = detect_and_transcribe(&session, &after_silence("samples/fr/siwis_medium.wav"));
    assert_eq!(
        french.first(),
        Some(&TranscriptionEvent::LanguageDetected {
            language_code: "fr".to_string()
        })
    );
    assert_eq!(french.last(), Some(&TranscriptionEvent::Finished));
    let words = french
        .iter()
        .filter_map(|event| match event {
            TranscriptionEvent::Committed { words } => Some(words),
            _ => None,
        })
        .flatten()
        .collect::<Vec<_>>();
    let text = normalized(&transcript_text(words.iter().copied()));
    // The sample opens with this, so nothing heard while detecting was lost.
    assert!(text.starts_with("un arcenciel"), "{text}");
    assert!(words[0].start_seconds >= 9.5, "{:?}", words[0]);

    let mut french_then_english = sample("samples/fr/siwis_medium.wav");
    french_then_english.truncate(SAMPLE_RATE as usize * 850 / 1000);
    french_then_english.extend(sample("samples/en/hfc_female_medium.wav"));
    let corrected = detect_and_transcribe(&session, &french_then_english);
    let guesses = corrected
        .iter()
        .filter_map(|event| match event {
            TranscriptionEvent::LanguageDetected { language_code } => Some(language_code.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(guesses, ["fr", "en"]);
    let text = normalized(&committed_text(&corrected));
    assert!(text.contains("is a meteorological phenomenon"), "{text}");
    assert_eq!(corrected.last(), Some(&TranscriptionEvent::Finished));

    let spanish = detect_and_transcribe(&session, &after_silence("samples/es/davefx_medium.wav"));
    assert_eq!(
        spanish,
        [TranscriptionEvent::Failed {
            error: TranscriptionError::NoModelForLanguage {
                language: Some("es".to_string())
            }
        }]
    );
}

// Only what follows the last detected language counts.
fn committed_text(events: &[TranscriptionEvent]) -> String {
    let start = events
        .iter()
        .rposition(|event| matches!(event, TranscriptionEvent::LanguageDetected { .. }))
        .expect("a language was detected");
    transcript_text(
        events[start..]
            .iter()
            .filter_map(|event| match event {
                TranscriptionEvent::Committed { words } => Some(words),
                _ => None,
            })
            .flatten(),
    )
}

fn detect_and_transcribe(session: &TranslatorSession, speech: &[f32]) -> Vec<TranscriptionEvent> {
    let (listener, events) = listener();
    let live = session
        .start_transcription_detecting("en", &["fr".to_string()], listener)
        .expect("start");
    for chunk in speech.chunks(CHUNK_SAMPLES) {
        // A refused language ends the input early.
        if live.push(chunk).is_err() {
            break;
        }
    }
    live.finish();
    std::iter::from_fn(|| events.recv_timeout(EVENT_TIMEOUT).ok()).collect()
}
