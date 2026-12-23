use encoding_rs::{BIG5, Encoding, GBK, SHIFT_JIS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HanVariant {
    Simplified,
    Traditional,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HanWriting {
    /// Has characters Japanese doesn't use. `None` when every character is
    /// written the same way in both variants.
    Chinese(Option<HanVariant>),
    /// Every character is also used in Japanese.
    PossiblyJapanese,
}

/// The national character sets already record which characters each region
/// writes, so membership in them stands in for a hand-kept table.
pub(crate) fn classify_han(text: &str) -> HanWriting {
    let double_bytes = |encoding: &'static Encoding, c: char| -> Option<[u8; 2]> {
        let mut utf8 = [0u8; 4];
        let (bytes, _, unmappable) = encoding.encode(c.encode_utf8(&mut utf8));
        if unmappable {
            return None;
        }
        bytes.as_ref().try_into().ok()
    };
    let han: Vec<char> = text
        .chars()
        .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
        .collect();
    if han.iter().all(|&c| double_bytes(SHIFT_JIS, c).is_some()) {
        return HanWriting::PossiblyJapanese;
    }

    let mut simplified = 0usize;
    let mut traditional = 0usize;
    for c in han {
        // GBK extends GB 2312 with traditional characters outside this range.
        let gb2312_lead = double_bytes(GBK, c)
            .filter(|[lead, trail]| (0xB0..=0xF7).contains(lead) && *trail >= 0xA1)
            .map(|[lead, _]| lead);
        // The first level of each set holds the characters in everyday use. The second level of
        // Big5 also lists rare characters that simplified writing reuses for common words.
        let simplified_common = gb2312_lead.is_some_and(|lead| lead <= 0xD7);
        let traditional_common =
            double_bytes(BIG5, c).is_some_and(|[lead, _]| (0xA4..=0xC6).contains(&lead));
        if simplified_common && !traditional_common {
            simplified += 1;
        } else if traditional_common && gb2312_lead.is_none() {
            traditional += 1;
        }
    }
    HanWriting::Chinese(match simplified.cmp(&traditional) {
        std::cmp::Ordering::Greater => Some(HanVariant::Simplified),
        std::cmp::Ordering::Less => Some(HanVariant::Traditional),
        std::cmp::Ordering::Equal => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tells_variants_apart_in_short_text() {
        for text in ["谢谢", "你好吗", "图书馆", "国际机场", "台北车站"] {
            assert_eq!(
                classify_han(text),
                HanWriting::Chinese(Some(HanVariant::Simplified)),
                "{text}"
            );
        }
        for text in ["火車站在哪裡", "請問洗手間在哪裡", "你們需要幫忙嗎"] {
            assert_eq!(
                classify_han(text),
                HanWriting::Chinese(Some(HanVariant::Traditional)),
                "{text}"
            );
        }
    }

    #[test]
    fn text_without_variant_characters_names_neither() {
        assert_eq!(classify_han("你好"), HanWriting::Chinese(None));
    }

    #[test]
    fn kanji_only_text_stays_possibly_japanese() {
        for text in ["東京都庁舎", "営業時間", "株式会社", "立入禁止", "出口"] {
            assert_eq!(classify_han(text), HanWriting::PossiblyJapanese, "{text}");
        }
    }
}
