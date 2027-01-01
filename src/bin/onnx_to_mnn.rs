use std::path::{Path, PathBuf};

use mnn_convert::{Bits, Options, Start, WeightFormat, convert};

fn quantized(bits: Bits) -> WeightFormat {
    WeightFormat::Quantized {
        bits,
        block: None,
        start: Start::Least,
    }
}

// An interrupted run must not leave a truncated `.mnn` in the bucket, where the
// index would take it for a finished conversion.
fn replace(path: &Path, content: &[u8]) -> std::io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".tmp");
    std::fs::write(&part, content)?;
    std::fs::rename(&part, path)
}

// Stage a `.mnn` blob into the bucket for a new model. The public index rewrites
// each model `.onnx` to its sibling `.mnn` and requires the `.mnn` to already
// exist, so new models must be converted before `generate_index.py --mode
// public`.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: onnx_to_mnn IN.onnx OUT.mnn [weight_quant_bits|none]  (default: 8)");
        std::process::exit(2);
    }
    let onnx = PathBuf::from(&args[1]);
    let mnn = PathBuf::from(&args[2]);
    let weights = match args.get(3).map(String::as_str) {
        None => quantized(Bits::EIGHT),
        Some("none") => WeightFormat::Real,
        Some(bits) => match bits.parse().ok().and_then(Bits::new) {
            Some(bits) => quantized(bits),
            None => {
                eprintln!("bad weight_quant_bits `{bits}`");
                std::process::exit(2);
            }
        },
    };
    let options = Options {
        weights,
        exceptions: Vec::new(),
    };

    let model = match std::fs::read(&onnx) {
        Ok(model) => model,
        Err(err) => {
            eprintln!("failed to read `{}`: {err}", onnx.display());
            std::process::exit(1);
        }
    };
    let converted = match convert(&model, &options) {
        Ok(converted) => converted,
        Err(err) => {
            eprintln!("failed to convert `{}`: {err}", onnx.display());
            std::process::exit(1);
        }
    };
    if let Err(err) = replace(&mnn, &converted) {
        eprintln!("failed to write `{}`: {err}", mnn.display());
        std::process::exit(1);
    }
    println!("wrote {}", mnn.display());
}
