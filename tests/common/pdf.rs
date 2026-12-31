//! Small PDFs for the document tests.
#![allow(dead_code)]

use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use image::{Rgb, RgbImage};

const FONT: &str = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf";

fn stream(dictionary: &str, data: &[u8]) -> Vec<u8> {
    let head = format!("<< {dictionary} /Length {} >>\nstream\n", data.len());
    [head.as_bytes(), data, b"\nendstream"].concat()
}

/// One A4 page that draws `content` with the named resource.
fn document(content: &str, resource_kind: &str, resource: Vec<u8>) -> Vec<u8> {
    let objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] \
             /Resources << /{resource_kind} << /R 4 0 R >> >> /Contents 5 0 R >>"
        )
        .into_bytes(),
        resource,
        stream("", content.as_bytes()),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend(format!("{} 0 obj\n", index + 1).bytes());
        out.extend(object);
        out.extend(b"\nendobj\n");
    }
    let xref = out.len();
    let entries: String = offsets
        .iter()
        .map(|offset| format!("{offset:010} 00000 n \n"))
        .collect();
    let size = objects.len() + 1;
    out.extend(
        format!(
            "xref\n0 {size}\n0000000000 65535 f \n{entries}\
             trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .bytes(),
    );
    out
}

pub fn with_text(text: &str) -> Vec<u8> {
    document(
        &format!("BT /R 20 Tf 72 700 Td ({text}) Tj ET"),
        "Font",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    )
}

/// A page whose text is only in a picture, as in a scan.
pub fn with_picture_of(text: &str) -> Vec<u8> {
    let picture = draw(text);
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95)
        .encode_image(&picture)
        .expect("encode picture");
    let (width, height) = picture.dimensions();
    document(
        &format!("q 480 0 0 {} 57 600 cm /R Do Q", 480 * height / width),
        "XObject",
        stream(
            &format!(
                "/Type /XObject /Subtype /Image /Width {width} /Height {height} \
                 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode"
            ),
            &jpeg,
        ),
    )
}

fn draw(text: &str) -> RgbImage {
    let data = std::fs::read(FONT).unwrap_or_else(|error| panic!("{FONT}: {error}"));
    let font = FontRef::try_from_slice(&data).expect("parse font");
    let font = font.as_scaled(PxScale::from(48.0));
    let mut image = RgbImage::from_pixel(1200, 160, Rgb([255; 3]));
    let mut x = 40.0;
    for character in text.chars() {
        let id = font.glyph_id(character);
        let glyph = id.with_scale_and_position(font.scale(), point(x, 95.0));
        x += font.h_advance(id);
        let Some(outline) = font.font.outline_glyph(glyph) else {
            continue;
        };
        let bounds = outline.px_bounds();
        outline.draw(|px, py, coverage| {
            let shade = (255.0 * (1.0 - coverage)) as u8;
            image.put_pixel(
                px + bounds.min.x as u32,
                py + bounds.min.y as u32,
                Rgb([shade; 3]),
            );
        });
    }
    image
}
