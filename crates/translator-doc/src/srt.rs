//! SubRip (`.srt`) subtitle translation.
//!
//! Cue numbers and timing lines are structure, so they are parsed into typed
//! cues and written back verbatim; only the subtitle text reaches the
//! translator. A cue's text lines are display wraps of one utterance, so they
//! are joined into a single unit and the translation is re-wrapped into the
//! same number of lines. Dialogue cues (every line starts with `-`, one line
//! per speaker) are the exception: each line is its own unit.
//!
//! Tags at the start or end of a line (`<i>`, `<font color=…>`, `{\an8}`) are
//! kept on the corresponding output line. Tags in the middle of a line cannot
//! be placed in the translation without alignment, so they are dropped.

use std::fmt;

use translator_translate::document_translator::DocumentTranslator;

#[derive(Debug)]
pub enum SrtTranslateError {
    Parse(SrtParseError),
    Translation(String),
    Cancelled,
}

impl fmt::Display for SrtTranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SrtTranslateError::Parse(error) => write!(f, "{error}"),
            SrtTranslateError::Translation(message) => f.write_str(message),
            SrtTranslateError::Cancelled => f.write_str("cancelled"),
        }
    }
}

/// `line` is 1-based, counted in the input after BOM and CR removal.
#[derive(Debug, PartialEq, Eq)]
pub enum SrtParseError {
    InvalidIndex { line: usize },
    MissingTiming { line: usize },
    InvalidTiming { line: usize },
}

impl fmt::Display for SrtParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SrtParseError::InvalidIndex { line } => {
                write!(f, "line {line}: expected a subtitle number")
            }
            SrtParseError::MissingTiming { line } => {
                write!(f, "line {line}: subtitle has no timing line")
            }
            SrtParseError::InvalidTiming { line } => {
                write!(f, "line {line}: expected `HH:MM:SS,mmm --> HH:MM:SS,mmm`")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Timestamp {
    hours: u32,
    minutes: u8,
    seconds: u8,
    millis: u16,
}

impl Timestamp {
    /// Accepts `.` as the millisecond separator because many encoders emit it;
    /// output always uses the standard `,`.
    fn parse(text: &str) -> Option<Self> {
        let (clock, millis) = text.split_once([',', '.'])?;
        let mut fields = clock.split(':');
        let hours = fields.next()?;
        let minutes = fields.next()?;
        let seconds = fields.next()?;
        if fields.next().is_some() {
            return None;
        }
        let all_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if ![hours, minutes, seconds, millis]
            .into_iter()
            .all(all_digits)
        {
            return None;
        }
        if millis.len() > 3 {
            return None;
        }
        let minutes: u8 = minutes.parse().ok()?;
        let seconds: u8 = seconds.parse().ok()?;
        // A short fraction is a decimal, so `.5` is 500 ms.
        let millis: u16 = format!("{millis:0<3}").parse().ok()?;
        if minutes >= 60 || seconds >= 60 {
            return None;
        }
        Some(Timestamp {
            hours: hours.parse().ok()?,
            minutes,
            seconds,
            millis,
        })
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:02}:{:02}:{:02},{:03}",
            self.hours, self.minutes, self.seconds, self.millis
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Timing {
    start: Timestamp,
    end: Timestamp,
    /// Non-standard trailing positioning (`X1:… Y1:…`), carried verbatim.
    settings: String,
}

impl Timing {
    fn parse(line: &str) -> Option<Self> {
        let (start, rest) = line.split_once("-->")?;
        let rest = rest.trim_start();
        let (end, settings) = rest.split_once(char::is_whitespace).unwrap_or((rest, ""));
        Some(Timing {
            start: Timestamp::parse(start.trim())?,
            end: Timestamp::parse(end)?,
            settings: settings.trim().to_owned(),
        })
    }
}

impl fmt::Display for Timing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} --> {}", self.start, self.end)?;
        if !self.settings.is_empty() {
            write!(f, " {}", self.settings)?;
        }
        Ok(())
    }
}

/// One subtitle line split into the markup that frames it and the text in
/// between. `open` also holds a dialogue dash, so it survives translation.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CueLine {
    open: String,
    text: String,
    close: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CueText {
    /// One utterance wrapped over `lines.len()` display lines.
    Utterance(Vec<CueLine>),
    /// One speaker per line, each translated on its own.
    Dialogue(Vec<CueLine>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cue {
    index: u32,
    timing: Timing,
    text: CueText,
}

pub fn translate_srt_with_progress(
    translator: &dyn DocumentTranslator,
    text: &str,
    source_code: &str,
    target_code: &str,
    on_progress: impl Fn(f32) + Sync,
) -> Result<String, SrtTranslateError> {
    translator.begin_document_translation();
    let cues = parse(text).map_err(SrtTranslateError::Parse)?;
    let units = translation_units(&cues);
    let translated = if units.is_empty() || source_code == target_code {
        units
    } else {
        let report = |done: usize, total: usize| {
            if total > 0 {
                on_progress(done as f32 / total as f32);
            }
        };
        translator
            .translate_texts_ctx(source_code, target_code, &units, &report)
            .map_err(|error| {
                if error.is_cancelled() {
                    SrtTranslateError::Cancelled
                } else {
                    SrtTranslateError::Translation(error.message)
                }
            })?
    };
    Ok(render(&cues, translated))
}

fn parse(text: &str) -> Result<Vec<Cue>, SrtParseError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let lines: Vec<(usize, &str)> = text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .enumerate()
        .map(|(i, line)| (i + 1, line))
        .collect();
    lines
        .split(|(_, line)| line.trim().is_empty())
        .filter(|block| !block.is_empty())
        .map(parse_cue)
        .collect()
}

fn parse_cue(block: &[(usize, &str)]) -> Result<Cue, SrtParseError> {
    let (index_line, index_text) = block[0];
    let index: u32 = index_text
        .trim()
        .parse()
        .map_err(|_| SrtParseError::InvalidIndex { line: index_line })?;
    let Some(&(timing_line, timing_text)) = block.get(1) else {
        return Err(SrtParseError::MissingTiming { line: index_line });
    };
    let timing =
        Timing::parse(timing_text).ok_or(SrtParseError::InvalidTiming { line: timing_line })?;
    let raw_lines: Vec<&str> = block[2..].iter().map(|&(_, line)| line).collect();
    Ok(Cue {
        index,
        timing,
        text: classify(&raw_lines),
    })
}

fn classify(raw_lines: &[&str]) -> CueText {
    let lines = balance_edge_tags(raw_lines.iter().map(|line| split_markup(line)).collect());
    let is_dialogue = lines.len() >= 2 && lines.iter().all(|line| line.text.starts_with('-'));
    if !is_dialogue {
        return CueText::Utterance(lines);
    }
    let lines = lines
        .into_iter()
        .map(|line| {
            let speech = line.text.trim_start_matches('-').trim_start();
            let dash_len = line.text.len() - speech.len();
            CueLine {
                open: format!("{}{}", line.open, &line.text[..dash_len]),
                text: speech.to_owned(),
                close: line.close,
            }
        })
        .collect();
    CueText::Dialogue(lines)
}

/// Peel tags off both ends of `line` and drop tags left in the middle.
fn split_markup(line: &str) -> CueLine {
    let mut rest = line.trim();
    let mut open = String::new();
    while let Some(tag_len) = leading_tag_len(rest) {
        open.push_str(&rest[..tag_len]);
        rest = rest[tag_len..].trim_start();
    }
    let mut close_parts = Vec::new();
    while let Some(tag_len) = trailing_tag_len(rest) {
        close_parts.push(&rest[rest.len() - tag_len..]);
        rest = rest[..rest.len() - tag_len].trim_end();
    }
    let close: String = close_parts.into_iter().rev().collect();
    CueLine {
        open,
        text: strip_inner_tags(rest),
        close,
    }
}

/// Dropping a mid-line tag orphans its partner if that partner sat on a line
/// edge (`Very <b>loud</b>` keeps `</b>`), so edge tags are re-paired across
/// the whole cue and any HTML tag left without a partner is dropped. ASS
/// override blocks are not paired and always stay.
fn balance_edge_tags(lines: Vec<CueLine>) -> Vec<CueLine> {
    #[derive(Clone, Copy)]
    enum Edge {
        Open,
        Close,
    }
    let mut tokens: Vec<(usize, Edge, String, bool)> = Vec::new();
    for (line_index, line) in lines.iter().enumerate() {
        for (edge, markup) in [(Edge::Open, &line.open), (Edge::Close, &line.close)] {
            for tag in split_tags(markup) {
                tokens.push((line_index, edge, tag.to_owned(), false));
            }
        }
    }
    let mut stack: Vec<(usize, String)> = Vec::new();
    for position in 0..tokens.len() {
        let tag = tokens[position].2.clone();
        match html_tag_name(&tag) {
            None => tokens[position].3 = true,
            Some((name, false)) => stack.push((position, name)),
            Some((name, true)) => {
                if let Some(depth) = stack.iter().rposition(|(_, open)| *open == name) {
                    let (open_position, _) = stack.remove(depth);
                    tokens[open_position].3 = true;
                    tokens[position].3 = true;
                }
            }
        }
    }
    let mut lines = lines;
    for line in &mut lines {
        line.open.clear();
        line.close.clear();
    }
    for (line_index, edge, tag, keep) in tokens {
        if !keep {
            continue;
        }
        match edge {
            Edge::Open => lines[line_index].open.push_str(&tag),
            Edge::Close => lines[line_index].close.push_str(&tag),
        }
    }
    lines
}

fn split_tags(markup: &str) -> Vec<&str> {
    let mut tags = Vec::new();
    let mut rest = markup;
    while let Some(tag_len) = leading_tag_len(rest) {
        tags.push(&rest[..tag_len]);
        rest = rest[tag_len..].trim_start();
    }
    debug_assert!(rest.is_empty(), "edge markup holds only tags");
    tags
}

/// Lower-cased name and whether it is a closing tag; `None` for ASS blocks.
fn html_tag_name(tag: &str) -> Option<(String, bool)> {
    let body = tag.strip_prefix('<')?.strip_suffix('>')?;
    let (body, closing) = match body.strip_prefix('/') {
        Some(body) => (body, true),
        None => (body, false),
    };
    let name = body
        .split(|c: char| c.is_whitespace() || c == '=')
        .next()
        .unwrap_or("");
    Some((name.to_ascii_lowercase(), closing))
}

fn strip_inner_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(position) = rest.find(['<', '{']) {
        out.push_str(&rest[..position]);
        let candidate = &rest[position..];
        match leading_tag_len(candidate) {
            Some(tag_len) => rest = &candidate[tag_len..],
            None => {
                out.push_str(&candidate[..1]);
                rest = &candidate[1..];
            }
        }
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

const SRT_TAGS: [&str; 4] = ["i", "b", "u", "font"];

/// Byte length of the SRT tag `text` starts with: an HTML-style
/// `<i>`/`</i>`/`<font …>` or an ASS override block `{\…}`. Anything else
/// (`<3`, `{sic}`) is text.
fn leading_tag_len(text: &str) -> Option<usize> {
    if text.starts_with("{\\") {
        return text.find('}').map(|end| end + 1);
    }
    if !text.starts_with('<') {
        return None;
    }
    let tag_len = text.find('>')? + 1;
    let (name, _) = html_tag_name(&text[..tag_len])?;
    SRT_TAGS.contains(&name.as_str()).then_some(tag_len)
}

fn trailing_tag_len(text: &str) -> Option<usize> {
    let start = if text.ends_with('>') {
        text.rfind('<')?
    } else if text.ends_with('}') {
        text.rfind("{\\")?
    } else {
        return None;
    };
    (leading_tag_len(&text[start..]) == Some(text.len() - start)).then_some(text.len() - start)
}

fn translation_units(cues: &[Cue]) -> Vec<String> {
    cues.iter()
        .flat_map(|cue| match &cue.text {
            CueText::Utterance(lines) => {
                let joined = lines
                    .iter()
                    .map(|line| line.text.as_str())
                    .filter(|text| !text.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ");
                if joined.is_empty() {
                    vec![]
                } else {
                    vec![joined]
                }
            }
            CueText::Dialogue(lines) => lines
                .iter()
                .filter(|line| !line.text.is_empty())
                .map(|line| line.text.clone())
                .collect(),
        })
        .collect()
}

fn render(cues: &[Cue], translated: Vec<String>) -> String {
    let mut translated = translated.into_iter();
    let mut out = String::new();
    for cue in cues {
        out.push_str(&format!("{}\n{}\n", cue.index, cue.timing));
        let lines: Vec<String> = match &cue.text {
            CueText::Utterance(lines) => {
                let has_text = lines.iter().any(|line| !line.text.is_empty());
                let wrapped = if has_text {
                    let text = translated.next().expect("one translation per utterance");
                    wrap_into(&text, lines.len())
                } else {
                    vec![String::new(); lines.len()]
                };
                frame(lines, wrapped)
            }
            CueText::Dialogue(lines) => lines
                .iter()
                .map(|line| {
                    let text = if line.text.is_empty() {
                        String::new()
                    } else {
                        translated
                            .next()
                            .expect("one translation per dialogue line")
                    };
                    format!("{}{}{}", line.open, text, line.close)
                })
                .collect(),
        };
        for line in lines {
            out.push_str(&line);
            out.push('\n');
        }
        out.push('\n');
    }
    assert!(translated.next().is_none(), "unconsumed SRT translations");
    out
}

/// Put each source line's markup around the wrapped translation. If the
/// translation wrapped into fewer lines, the closing markup of the dropped
/// lines lands on the last line so every tag stays balanced.
fn frame(lines: &[CueLine], wrapped: Vec<String>) -> Vec<String> {
    let count = wrapped.len();
    wrapped
        .into_iter()
        .enumerate()
        .map(|(i, text)| {
            let close = if i + 1 == count {
                lines[i..].iter().map(|line| line.close.as_str()).collect()
            } else {
                lines[i].close.clone()
            };
            format!("{}{}{}", lines[i].open, text, close)
        })
        .collect()
}

/// Split `text` into at most `count` lines of balanced width. Breaks at
/// spaces; Chinese and Japanese, which have none, break between characters.
/// Other space-less text (Thai, Khmer) stays on one line because a break
/// between code points could split a grapheme cluster.
fn wrap_into(text: &str, count: usize) -> Vec<String> {
    if count <= 1 {
        return vec![text.to_owned()];
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let (tokens, separator): (Vec<String>, &str) = if words.len() > 1 {
        (words.iter().map(|w| (*w).to_owned()).collect(), " ")
    } else if text.chars().any(is_han_or_kana) {
        (text.chars().map(String::from).collect(), "")
    } else {
        return vec![text.to_owned()];
    };
    let count = count.min(tokens.len()).max(1);
    let total: usize = tokens.iter().map(|t| t.chars().count()).sum::<usize>()
        + separator.len() * tokens.len().saturating_sub(1);
    let mut lines = Vec::with_capacity(count);
    let mut current: Vec<&str> = Vec::new();
    let mut consumed = 0usize;
    for (i, token) in tokens.iter().enumerate() {
        let remaining_tokens = tokens.len() - i;
        let remaining_lines = count - lines.len();
        let target = total * (lines.len() + 1) / count;
        let must_break = remaining_tokens < remaining_lines;
        let past_target = consumed + token.chars().count() / 2 >= target;
        if !current.is_empty() && remaining_lines > 1 && (must_break || past_target) {
            lines.push(current.join(separator));
            current.clear();
        }
        current.push(token);
        consumed += token.chars().count() + separator.len();
    }
    lines.push(current.join(separator));
    lines
}

fn is_han_or_kana(c: char) -> bool {
    matches!(c,
        '\u{3040}'..='\u{30ff}'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{ff00}'..='\u{ffef}'
        | '\u{20000}'..='\u{2fa1f}')
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "1\n00:00:00,000 --> 00:00:00,960\nHello John.\n\n2\n00:00:01,120 --> 00:00:03,360\nHi Alex.\n\n3\n00:00:03,440 --> 00:00:06,000\nGoodbye.\n";

    fn identity(text: &str) -> String {
        let cues = parse(text).unwrap();
        let units = translation_units(&cues);
        render(&cues, units)
    }

    #[test]
    fn identity_round_trip_keeps_structure() {
        assert_eq!(identity(SAMPLE), format!("{SAMPLE}\n"));
    }

    #[test]
    fn only_subtitle_text_is_sent_for_translation() {
        let cues = parse(SAMPLE).unwrap();
        assert_eq!(
            translation_units(&cues),
            vec!["Hello John.", "Hi Alex.", "Goodbye."]
        );
    }

    #[test]
    fn translation_never_touches_the_timing_arrow() {
        let cues = parse(SAMPLE).unwrap();
        let translated = vec!["Hola -> John.".into(), "Hola Alex.".into(), "Adiós.".into()];
        let out = render(&cues, translated);
        assert!(out.contains("00:00:00,000 --> 00:00:00,960\nHola -> John.\n"));
    }

    #[test]
    fn crlf_bom_and_dot_millis_are_normalised() {
        let input = "\u{feff}1\r\n00:00:01.5 --> 00:00:02.250\r\nHi\r\n";
        assert_eq!(identity(input), "1\n00:00:01,500 --> 00:00:02,250\nHi\n\n");
    }

    #[test]
    fn extra_blank_lines_between_cues_are_tolerated() {
        let input =
            "\n\n1\n00:00:01,000 --> 00:00:02,000\nA\n\n\n\n2\n00:00:03,000 --> 00:00:04,000\nB";
        assert_eq!(parse(input).unwrap().len(), 2);
    }

    #[test]
    fn timing_settings_are_preserved() {
        let input = "1\n00:00:01,000 --> 00:00:02,000 X1:10 X2:20\nA\n";
        assert!(identity(input).contains("00:00:01,000 --> 00:00:02,000 X1:10 X2:20\n"));
    }

    #[test]
    fn malformed_cues_are_reported_with_their_line() {
        assert_eq!(
            parse("one\n00:00:01,000 --> 00:00:02,000\nA"),
            Err(SrtParseError::InvalidIndex { line: 1 })
        );
        assert_eq!(
            parse("1\n00:00:01,000 -> 00:00:02,000\nA"),
            Err(SrtParseError::InvalidTiming { line: 2 })
        );
        assert_eq!(
            parse("1\n00:00:01,000 --> 00:00:02,000\nA\n\n2"),
            Err(SrtParseError::MissingTiming { line: 5 })
        );
    }

    #[test]
    fn multi_line_utterance_is_one_unit_rewrapped_to_same_line_count() {
        let input = "1\n00:00:01,000 --> 00:00:02,000\nI think we should\ngo home now.\n";
        let cues = parse(input).unwrap();
        assert_eq!(
            translation_units(&cues),
            vec!["I think we should go home now."]
        );
        let out = render(&cues, vec!["Creo que deberíamos irnos a casa ya.".into()]);
        assert!(out.ends_with("Creo que deberíamos\nirnos a casa ya.\n\n"));
    }

    #[test]
    fn dialogue_lines_are_translated_separately_keeping_dashes() {
        let input = "1\n00:00:01,000 --> 00:00:02,000\n- Who?\n-Me.\n";
        let cues = parse(input).unwrap();
        assert_eq!(translation_units(&cues), vec!["Who?", "Me."]);
        let out = render(&cues, vec!["¿Quién?".into(), "Yo.".into()]);
        assert!(out.ends_with("- ¿Quién?\n-Yo.\n\n"));
    }

    #[test]
    fn edge_tags_are_kept_and_inner_tags_dropped() {
        let input = "1\n00:00:01,000 --> 00:00:02,000\n{\\an8}<i>Very <b>loud</b>\nnoise</i>\n";
        let cues = parse(input).unwrap();
        assert_eq!(translation_units(&cues), vec!["Very loud noise"]);
        let out = render(&cues, vec!["Ruido muy fuerte".into()]);
        assert!(out.ends_with("{\\an8}<i>Ruido muy\nfuerte</i>\n\n"));
    }

    #[test]
    fn edge_tag_whose_partner_was_mid_line_is_dropped() {
        let input = "1\n00:00:01,000 --> 00:00:02,000\n<b>Very</b> loud\n";
        let cues = parse(input).unwrap();
        let out = render(&cues, vec!["Muy fuerte".into()]);
        assert!(out.ends_with("\nMuy fuerte\n\n"));
    }

    #[test]
    fn non_tag_angle_brackets_are_text() {
        let input = "1\n00:00:01,000 --> 00:00:02,000\nI <3 you {sic}\n";
        let cues = parse(input).unwrap();
        assert_eq!(translation_units(&cues), vec!["I <3 you {sic}"]);
    }

    #[test]
    fn closing_tags_of_dropped_lines_stay_balanced() {
        let lines = vec![
            CueLine {
                open: "<i>".into(),
                text: "a".into(),
                close: String::new(),
            },
            CueLine {
                open: String::new(),
                text: "b".into(),
                close: "</i>".into(),
            },
        ];
        assert_eq!(frame(&lines, vec!["x".into()]), vec!["<i>x</i>"]);
    }

    #[test]
    fn spaceless_translation_wraps_between_characters() {
        assert_eq!(
            wrap_into("日本語のテキスト", 2),
            vec!["日本語の", "テキスト"]
        );
    }

    #[test]
    fn short_translation_uses_fewer_lines() {
        assert_eq!(wrap_into("Sí", 2), vec!["Sí"]);
        assert_eq!(wrap_into("Ok yes", 3), vec!["Ok", "yes"]);
    }

    #[test]
    fn cue_without_text_round_trips() {
        let input = "1\n00:00:01,000 --> 00:00:02,000\n\n2\n00:00:03,000 --> 00:00:04,000\nB\n";
        let cues = parse(input).unwrap();
        assert_eq!(translation_units(&cues), vec!["B"]);
    }
}
