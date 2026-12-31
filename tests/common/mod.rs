//! Model files and fixtures for the integration tests. A missing one fails the test:
//! `TRANSLATOR_TEST_BUCKET` must point at a local mirror of the download bucket, with zips
//! unpacked next to themselves, and the photos live in `files/`, outside git.
#![allow(dead_code)]

use std::collections::HashSet;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::Command;

use translator::TranslatorSession;
use translator::catalog::{AssetFileV2, FsPackInstallChecker, parse_language_catalog};

pub fn bucket() -> PathBuf {
    let dir = PathBuf::from(
        std::env::var_os("TRANSLATOR_TEST_BUCKET")
            .expect("set TRANSLATOR_TEST_BUCKET to a local mirror of the download bucket"),
    );
    assert!(dir.is_dir(), "no bucket at {}", dir.display());
    dir
}

pub fn catalog_json() -> String {
    fs::read_to_string(bucket().join("index_v8.json")).expect("read catalog")
}

fn existing(path: PathBuf) -> PathBuf {
    assert!(path.exists(), "{} is missing", path.display());
    path
}

pub fn ocr_model(name: &str) -> PathBuf {
    existing(bucket().join("ocr/1/PP-OCRv5").join(name))
}

pub fn fixture(path: &str) -> PathBuf {
    existing(Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
}

pub fn bucket_path(url: &str) -> PathBuf {
    let (_, path) = url
        .split_once("://")
        .and_then(|(_, rest)| rest.split_once('/'))
        .expect("catalog urls are absolute");
    bucket().join(path)
}

/// The file as an install holds it. Unzipped files are kept between runs.
fn unpacked(file: &AssetFileV2) -> PathBuf {
    let source = existing(bucket_path(&file.url));
    if source.extension().is_none_or(|ext| ext != "gz") {
        return source;
    }
    let size = fs::metadata(&source).expect("stat bucket file").len();
    let target = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("models")
        .join(size.to_string())
        .join(&file.install_path);
    if target.exists() {
        return target;
    }
    let dir = target.parent().expect("install paths have a parent");
    fs::create_dir_all(dir).expect("create model cache");
    let partial = target.with_extension(format!("{:?}", std::thread::current().id()));
    let mut out = File::create(&partial).expect("create cached model");
    let gz = File::open(&source).expect("open bucket file");
    std::io::copy(&mut flate2::read::GzDecoder::new(gz), &mut out).expect("unzip model");
    fs::rename(&partial, &target).expect("publish cached model");
    target
}

pub struct Install {
    pub dir: PathBuf,
}

impl Drop for Install {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).expect("remove test install");
    }
}

impl Install {
    /// Lays the packs and all they depend on out the way the app's installer leaves them.
    pub fn new(test: &str, packs: &[&str]) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("installs")
            .join(format!("{test}-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create test install");
        let install = Self { dir };
        let catalog = parse_language_catalog(&catalog_json()).expect("catalog parses");
        let mut pending: Vec<String> = packs.iter().map(|id| id.to_string()).collect();
        let mut seen = HashSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            let pack = catalog
                .pack(&id)
                .unwrap_or_else(|| panic!("catalog has no pack `{id}`"));
            // Archives first, so a file landing inside one finds its directory.
            let mut files: Vec<_> = pack.files.iter().collect();
            files.sort_by_key(|file| file.archive.is_none());
            for file in files {
                install.add(file);
            }
            pending.extend(pack.depends_on.iter().cloned());
        }
        install
    }

    fn add(&self, file: &AssetFileV2) {
        let Some(archive) = &file.archive else {
            return link(&unpacked(file), &self.dir.join(&file.install_path));
        };
        let marker = self.dir.join(&archive.marker.path);
        let target = marker.parent().expect("markers sit in their directory");
        let source = existing(bucket_path(&file.url).with_extension(""));
        for entry in fs::read_dir(source).expect("read unpacked archive") {
            let entry = entry.expect("archive entry");
            link(&entry.path(), &target.join(entry.file_name()));
        }
        translator::catalog::write_install_marker(&self.dir, &archive.marker)
            .expect("write install marker");
    }

    pub fn session(&self) -> TranslatorSession {
        TranslatorSession::open(
            &catalog_json(),
            None,
            self.dir.display().to_string(),
            &FsPackInstallChecker::new(&self.dir),
            translator::cpu::read_cpu_topology().expect("read cpu topology"),
        )
        .expect("open session")
    }
}

fn link(source: &Path, target: &Path) {
    if target.exists() {
        return;
    }
    fs::create_dir_all(target.parent().expect("install paths have a parent"))
        .expect("create install directory");
    // A hard link gives each install its own path, which tests that look for a model in
    // /proc/self/maps rely on. The bucket can be on another filesystem.
    let linked = if source.starts_with(env!("CARGO_TARGET_TMPDIR")) {
        fs::hard_link(source, target)
    } else {
        std::os::unix::fs::symlink(source, target)
    };
    linked.expect("link install file");
}

/// Mono samples of one of the bucket's voice samples, such as `en/hfc_female_medium`.
pub fn voice_sample(name: &str, sample_rate: u32) -> Vec<f32> {
    let path = existing(bucket().join(format!("samples_ogg/{name}.opus")));
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "f32le", "-ac", "1", "-ar"])
        .arg(sample_rate.to_string())
        .arg("-")
        .output()
        .expect("run ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed on {}",
        path.display()
    );
    output
        .stdout
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four bytes")))
        .collect()
}
