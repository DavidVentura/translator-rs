//! Batch det+dewarp strip extractor for building real training data from image corpora
//! (e.g. the OTR train split). Loads the PP-OCR detector once per worker thread and, for every
//! image in a directory, runs the production detect → contour-dewarp path and writes each box's
//! 48-natural strip PNG + per-pixel source coordmap (`box-NNN.png` / `box-NNN.map`), exactly the
//! artifacts the ink pipeline consumes. The matte label (warp the text-removed `gt` through the
//! coordmap, diff, filter by ink coverage) is done downstream in Python.
//!
//!     cargo run --release --features viz --bin extract_strips -- \
//!         --images <dir-of-pngs> --det <PP-OCRv5_mobile_det.mnn> --out <dir> [--threads N]
//!
//! Output: <out>/<image-stem>/box-NNN.png + box-NNN.map per detection.

use std::path::{Path, PathBuf};
use std::{env, fs, thread};

use translator::ppocr::{PpocrEngine, PpocrProfile, dewarp_contour_to_strip_rgb_with_map};

fn write_coordmap(path: &Path, width: u32, height: u32, map: &[(f32, f32)]) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(8 + map.len() * 8);
    buf.extend_from_slice(&width.to_le_bytes());
    buf.extend_from_slice(&height.to_le_bytes());
    for &(sx, sy) in map {
        buf.extend_from_slice(&sx.to_le_bytes());
        buf.extend_from_slice(&sy.to_le_bytes());
    }
    fs::write(path, &buf)
}

/// Detect + dewarp one image; returns the number of strips written.
fn process_one(engine: &PpocrEngine, path: &Path, out_root: &Path) -> Result<usize, String> {
    let img = image::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let rgb = img.to_rgb8();
    let boxes = engine
        .detect_only_image(&img, PpocrProfile::Still)
        .map_err(|e| format!("detect {}: {e:?}", path.display()))?;
    if boxes.is_empty() {
        return Ok(0);
    }
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("img");
    let odir = out_root.join(stem);
    fs::create_dir_all(&odir).map_err(|e| format!("mkdir {}: {e}", odir.display()))?;
    let mut n = 0;
    for (i, b) in boxes.iter().enumerate() {
        if b.contour.len() < 6 || b.contour.len() % 2 != 0 {
            continue; // need a real polygon
        }
        let contour: Vec<(f32, f32)> = b.contour.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        if let Some((strip, map)) = dewarp_contour_to_strip_rgb_with_map(&rgb, &contour, None, 0.0)
        {
            let png = odir.join(format!("box-{i:03}.png"));
            if let Err(e) = strip.save(&png) {
                eprintln!("save {}: {e}", png.display());
                continue;
            }
            if let Err(e) = write_coordmap(
                &odir.join(format!("box-{i:03}.map")),
                strip.width(),
                strip.height(),
                &map,
            ) {
                eprintln!("coordmap: {e}");
                continue;
            }
            n += 1;
        }
    }
    Ok(n)
}

fn main() {
    let mut images: Option<PathBuf> = None;
    let mut det: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        let mut next = || args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--images" => images = Some(PathBuf::from(next())),
            "--det" => det = Some(PathBuf::from(next())),
            "--out" => out = Some(PathBuf::from(next())),
            "--threads" => threads = next().parse().expect("--threads int"),
            other => panic!("unknown arg {other}"),
        }
    }
    let images = images.expect("--images required");
    let det = det.expect("--det required");
    let out = out.expect("--out required");
    fs::create_dir_all(&out).expect("mkdir out");

    let mut paths: Vec<PathBuf> = fs::read_dir(&images)
        .expect("read images dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase)
                    .as_deref(),
                Some("png" | "jpg" | "jpeg")
            )
        })
        .collect();
    paths.sort();
    let threads = threads.clamp(1, paths.len().max(1));
    eprintln!("extracting {} images with {threads} threads", paths.len());

    // One detector per worker thread (det run isn't shared across threads); intra=1 since the
    // parallelism is across images. Each thread owns a contiguous slice of the path list.
    let total: usize = thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let slice: Vec<PathBuf> = paths.iter().skip(t).step_by(threads).cloned().collect();
                let det = det.clone();
                let out = out.clone();
                scope.spawn(move || {
                    let engine = PpocrEngine::load(
                        &det,
                        None,
                        None,
                        vec![],
                        std::num::NonZeroUsize::new(1).expect("non-zero thread count"),
                        None,
                    )
                    .expect("load detector");
                    let mut n = 0;
                    for p in &slice {
                        match process_one(&engine, p, &out) {
                            Ok(k) => n += k,
                            Err(e) => eprintln!("{e}"),
                        }
                    }
                    n
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    println!(
        "wrote {total} strips from {} images -> {}",
        paths.len(),
        out.display()
    );
}
