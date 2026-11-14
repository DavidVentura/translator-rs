use std::ops::Range;

const BRACKET_PAIRS: [(char, char); 11] = [
    ('(', ')'),
    ('[', ']'),
    ('{', '}'),
    ('<', '>'),
    ('«', '»'),
    ('‹', '›'),
    ('"', '"'),
    ('\'', '\''),
    ('“', '”'),
    ('‘', '’'),
    ('„', '“'),
];

// A link written at the end of a sentence or inside brackets is followed by
// punctuation that belongs to the prose, not to the link.
const TRAILING_PUNCTUATION: [char; 23] = [
    '.', ',', ';', ':', '!', '?', ')', ']', '}', '>', '»', '›', '"', '\'', '”', '’', '“', '…',
    '。', '，', '、', '！', '？',
];

/// Removes links and hashtags along with brackets that only enclosed them,
/// keeping the surrounding text and its line structure intact.
pub fn strip_urls_and_hashtags(text: &str) -> String {
    let spans = link_spans(text);
    let spans = merge_spans(text, spans);
    let spans = spans
        .into_iter()
        .map(|span| expand_to_enclosing_brackets(text, span))
        .collect();
    let spans = merge_spans(text, spans);
    remove_spans(text, &spans)
}

fn link_spans(text: &str) -> Vec<Range<usize>> {
    tokens(text)
        .into_iter()
        .filter_map(|(offset, token)| {
            link_in_token(token).map(|span| offset + span.start..offset + span.end)
        })
        .collect()
}

fn tokens(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = None;
    for (index, c) in text.char_indices() {
        match (c.is_whitespace(), start) {
            (true, Some(token_start)) => {
                out.push((token_start, &text[token_start..index]));
                start = None;
            }
            (false, None) => start = Some(index),
            _ => {}
        }
    }
    if let Some(token_start) = start {
        out.push((token_start, &text[token_start..]));
    }
    out
}

fn link_in_token(token: &str) -> Option<Range<usize>> {
    let core_start = token
        .find(|c: char| !is_opening_bracket(c))
        .unwrap_or(token.len());
    let core = &token[core_start..];
    if let Some(len) = hashtag_len(core) {
        return Some(core_start..core_start + len);
    }

    // ASCII lowercasing keeps byte offsets, so positions found in `lower` index `token`.
    let lower = token.to_ascii_lowercase();
    let start = ["https://", "http://"]
        .iter()
        .filter_map(|scheme| lower.find(scheme))
        .min()
        .or_else(|| is_schemeless_link(core).then_some(core_start))?;
    let end = start + trim_trailing_punctuation(&token[start..]).len();
    Some(start..end)
}

fn hashtag_len(core: &str) -> Option<usize> {
    let body = core.strip_prefix('#').or_else(|| core.strip_prefix('＃'))?;
    let tag_len: usize = body
        .chars()
        .take_while(|&c| c == '_' || !(c.is_ascii_punctuation() || is_punctuation(c)))
        .map(char::len_utf8)
        .sum();
    // "#1" reads as "number one", so a tag needs at least one letter.
    let tag = &body[..tag_len];
    tag.chars()
        .any(char::is_alphabetic)
        .then_some(core.len() - body.len() + tag_len)
}

// A bare domain is often a name ("Booking.com") that should be read, so without
// a scheme only `www.` hosts and hosts followed by a path count as links.
fn is_schemeless_link(core: &str) -> bool {
    let link = trim_trailing_punctuation(core);
    let (host, path) = match link.split_once('/') {
        Some((host, path)) => (host, Some(path)),
        None => (link, None),
    };
    let has_www = host.to_ascii_lowercase().starts_with("www.");
    (has_www || path.is_some()) && is_host(host)
}

fn is_host(host: &str) -> bool {
    let name = match host.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => name,
        _ => host,
    };
    let labels: Vec<&str> = name.split('.').collect();
    let Some(tld) = labels.last() else {
        return false;
    };
    labels.len() >= 2
        && labels.iter().all(|label| {
            !label.is_empty() && label.chars().all(|c| c.is_alphanumeric() || c == '-')
        })
        && tld.chars().count() >= 2
        && tld.chars().all(char::is_alphabetic)
}

fn trim_trailing_punctuation(link: &str) -> &str {
    let mut end = link.len();
    while let Some(c) = link[..end].chars().next_back() {
        if !TRAILING_PUNCTUATION.contains(&c) {
            break;
        }
        // Keep a closing bracket that pairs with one inside the link, as in
        // https://en.wikipedia.org/wiki/Mercury_(planet).
        let pairs_inside = opening_bracket_for(c).is_some_and(|open| {
            open != c && link[..end].matches(open).count() >= link[..end].matches(c).count()
        });
        if pairs_inside {
            break;
        }
        end -= c.len_utf8();
    }
    &link[..end]
}

fn expand_to_enclosing_brackets(text: &str, span: Range<usize>) -> Range<usize> {
    let before = text[..span.start].trim_end();
    let after = text[span.end..].trim_start();
    let (Some(open), Some(close)) = (before.chars().next_back(), after.chars().next()) else {
        return span;
    };
    if !BRACKET_PAIRS.contains(&(open, close)) {
        return span;
    }
    let expanded = before.len() - open.len_utf8()..text.len() - after.len() + close.len_utf8();
    expand_to_enclosing_brackets(text, expanded)
}

fn merge_spans(text: &str, mut spans: Vec<Range<usize>>) -> Vec<Range<usize>> {
    spans.sort_by_key(|span| span.start);
    spans
        .into_iter()
        .fold(Vec::new(), |mut merged: Vec<Range<usize>>, span| {
            match merged.last_mut() {
                Some(last)
                    if span.start <= last.end || text[last.end..span.start].trim().is_empty() =>
                {
                    last.end = last.end.max(span.end);
                }
                _ => merged.push(span),
            }
            merged
        })
}

fn remove_spans(text: &str, spans: &[Range<usize>]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for span in spans {
        let kept = &text[cursor..span.start];
        let before = kept.trim_end();
        let rest = &text[span.end..];
        let after = rest.trim_start();
        out.push_str(before);
        out.push_str(joining_whitespace(
            out.is_empty(),
            &kept[before.len()..],
            &rest[..rest.len() - after.len()],
            after,
        ));
        cursor = text.len() - after.len();
    }
    out.push_str(&text[cursor..]);
    out
}

/// Picks the whitespace that replaces a removed link, preferring line breaks
/// so paragraph boundaries survive, and gluing trailing punctuation back onto
/// the preceding word.
fn joining_whitespace<'a>(
    at_text_start: bool,
    gap_before: &'a str,
    gap_after: &'a str,
    following: &str,
) -> &'a str {
    let newlines_before = gap_before.matches('\n').count();
    let newlines_after = gap_after.matches('\n').count();
    if at_text_start || following.is_empty() {
        return "";
    }
    if newlines_before == 0 && newlines_after == 0 {
        let punctuation_follows = following
            .chars()
            .next()
            .is_some_and(|c| TRAILING_PUNCTUATION.contains(&c));
        return if punctuation_follows {
            ""
        } else {
            gap_before.max(gap_after)
        };
    }
    if newlines_after > newlines_before {
        gap_after
    } else {
        gap_before
    }
}

fn is_opening_bracket(c: char) -> bool {
    BRACKET_PAIRS.iter().any(|&(open, _)| open == c)
}

fn opening_bracket_for(c: char) -> Option<char> {
    BRACKET_PAIRS
        .iter()
        .find(|&&(_, close)| close == c)
        .map(|&(open, _)| open)
}

fn is_punctuation(c: char) -> bool {
    TRAILING_PUNCTUATION.contains(&c) || is_opening_bracket(c)
}

#[cfg(test)]
mod tests {
    use super::strip_urls_and_hashtags;

    #[test]
    fn strips_urls_and_hashtags_keeping_surrounding_words() {
        let input = "Check https://example.com/path now #cool and www.foo.org too";
        assert_eq!(strip_urls_and_hashtags(input), "Check now and too");
    }

    #[test]
    fn keeps_plain_text_untouched() {
        assert_eq!(
            strip_urls_and_hashtags("just plain words"),
            "just plain words"
        );
    }

    #[test]
    fn keeps_hash_only_when_not_leading() {
        assert_eq!(strip_urls_and_hashtags("C# is fine"), "C# is fine");
    }

    #[test]
    fn strips_links_wrapped_in_brackets_and_quotes() {
        assert_eq!(
            strip_urls_and_hashtags("Voir (https://example.com/a). Fin"),
            "Voir. Fin"
        );
        assert_eq!(
            strip_urls_and_hashtags("Le lien « https://exemple.fr/page » est là"),
            "Le lien est là"
        );
        assert_eq!(
            strip_urls_and_hashtags("Read \"https://example.com\" now"),
            "Read now"
        );
        assert_eq!(
            strip_urls_and_hashtags("Tagged (#news) today"),
            "Tagged today"
        );
    }

    #[test]
    fn strips_scheme_glued_to_the_previous_word() {
        assert_eq!(
            strip_urls_and_hashtags("Voir:https://exemple.fr/page ici"),
            "Voir: ici"
        );
    }

    #[test]
    fn strips_schemeless_links_with_a_path() {
        assert_eq!(
            strip_urls_and_hashtags("See example.com/article and t.co/AbC12 now"),
            "See and now"
        );
    }

    #[test]
    fn keeps_bare_domains_and_unspaced_sentences() {
        let input = "I booked on Booking.com today.Then left, and/or stayed at 1.5/2 speed";
        assert_eq!(strip_urls_and_hashtags(input), input);
    }

    #[test]
    fn keeps_bracket_that_belongs_to_the_link_target() {
        assert_eq!(
            strip_urls_and_hashtags("See https://en.wikipedia.org/wiki/Mercury_(planet) now"),
            "See now"
        );
    }

    #[test]
    fn keeps_paragraph_breaks_around_removed_links() {
        assert_eq!(
            strip_urls_and_hashtags("First paragraph.\n\nhttps://example.com\n\nSecond one."),
            "First paragraph.\n\nSecond one."
        );
        assert_eq!(
            strip_urls_and_hashtags("Line one #tag\nLine two"),
            "Line one\nLine two"
        );
    }

    #[test]
    fn strips_hashtags_in_any_script_but_not_numbers() {
        assert_eq!(
            strip_urls_and_hashtags("Song #हिन्दी and ＃日本 here"),
            "Song and here"
        );
        assert_eq!(strip_urls_and_hashtags("The #1 hit"), "The #1 hit");
    }
}
