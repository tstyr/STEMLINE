//! What karaoke shows when: lyric rows with readings, and pages of the melody.
//!
//! The browser draws the preview from the same data as the video.
use super::readings::readings;
use crate::model::{lyrics::{LyricLine, Lyrics}, music::Note};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

/// A character with the time in which it is sung.
pub type Glyph = (char, f64, f64);

/// One row of lyrics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Phrase {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub glyphs: Vec<Glyph>,
    /// Small text above the characters from the first up to the second index.
    pub readings: Vec<(usize, usize, String)>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scene {
    pub notes: Vec<Note>,
    pub lines: Vec<Phrase>,
    pub pages: Vec<(f64, f64)>,
    #[serde(default = "layout", skip_deserializing)]
    layout: Value,
}

/// Areas on a canvas of 1280 × 720, as left, top, right and bottom.
pub const PITCH: [f64; 4] = [34., 25., 1246., 210.];
pub const PITCH_INNER: [f64; 4] = [54., 52., 1226., 186.];
/// Left and right edge, and the middle of the upper and lower row.
pub const LYRICS: [f64; 4] = [76., 1204., 511., 635.];
/// Seconds that a row appears before and stays after its singing.
pub const LEAD: f64 = 4.5;
pub const HOLD: f64 = 0.54;
fn layout() -> Value {
    json!({"pitch": PITCH, "pitch_inner": PITCH_INNER, "lyrics": LYRICS, "lead": LEAD, "hold": HOLD})
}

/// White space as Python's `str.isspace` sees it.
fn is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}
/// Whether a character fills a whole square, as Chinese characters and kana do.
fn is_wide(c: char) -> bool {
    unicode_width::UnicodeWidthChar::width(c) == Some(2)
}

/// Text with the time in which it is sung: words with known times, otherwise characters with
/// estimated ones.
fn units(line: &LyricLine) -> Vec<(String, f64, f64)> {
    let even = |text: &str, start: f64, end: f64| {
        let step = (end - start) / text.chars().count().max(1) as f64;
        text.chars().enumerate().map(|(i, c)| (c.to_string(), start + i as f64 * step, start + (i + 1) as f64 * step)).collect::<Vec<_>>()
    };
    if line.needs_review && line.word_timing == "none" {
        return vec![(line.text.clone(), line.end, line.end)];
    }
    let solid = |text: &str| text.chars().filter(|c| !is_space(*c)).collect::<String>();
    if line.words.is_empty() || line.words.iter().map(|w| solid(&w.text)).collect::<String>() != solid(&line.text) {
        return even(&line.text, line.start, line.end);
    }
    line.words.iter().flat_map(|word| {
        if line.word_timing != "manual" && word.text.chars().any(is_wide) {
            even(&word.text, word.start, word.end)
        } else {
            vec![(word.text.clone(), word.start, word.end)]
        }
    }).collect()
}

fn glyphs(line: &LyricLine) -> Vec<Glyph> {
    let mut timed = units(line).into_iter().flat_map(|(text, start, end)| {
        let step = (end - start) / text.chars().count().max(1) as f64;
        text.chars().enumerate().filter(|(_, c)| !is_space(*c)).map(|(i, c)| (c, start + i as f64 * step, start + (i + 1) as f64 * step)).collect::<Vec<_>>()
    });
    let mut last = line.start;
    line.text.trim_matches(is_space).chars().map_while(|c| {
        if is_space(c) {
            return Some((' ', last, last));
        }
        let (_, start, end) = timed.next()?;
        last = end;
        Some((c, start, end))
    }).collect()
}

/// Rows of at most about 21 wide characters, divided at natural places but never inside a word
/// that has a reading.
fn phrases(line: &LyricLine, language: &str) -> Vec<Phrase> {
    let chars = glyphs(line);
    let count = chars.len();
    let reading = if !line.ruby.is_empty() && count <= 21 {
        vec![(0, count, line.ruby.clone())]
    } else if language == "ja" {
        readings(&chars.iter().map(|c| c.0).collect::<Vec<_>>())
    } else {
        Vec::new()
    };
    let inside: BTreeSet<usize> = reading.iter().flat_map(|(a, b, _)| a + 1..*b).collect();
    let width = |glyphs: &[Glyph]| glyphs.iter().fold(0., |sum, g| sum + if is_wide(g.0) { 1. } else { 0.63 });
    let mut cuts = vec![0];
    let mut start = 0;
    for index in 0..count.saturating_sub(1) {
        if width(&chars[start..=index]) < 21. {
            continue;
        }
        let possible: Vec<usize> = ((start + 9).max(index.saturating_sub(6))..=index).filter(|i| !inside.contains(i)).collect();
        let natural = possible.iter().rfind(|i| " 、。！？,.;!?".contains(chars[**i - 1].0));
        let stop = *natural.or(possible.last()).unwrap_or(&(index + 1));
        if chars[stop..].iter().all(|c| c.0 == ' ') {
            break;
        }
        cuts.push(stop);
        start = stop;
    }
    cuts.push(count);
    cuts.windows(2).filter_map(|cut| {
        let (a, b) = (cut[0], cut[1]);
        let part = chars.get(a..b).filter(|p| !p.is_empty())?;
        let start = if a == 0 { line.start } else { part[0].1 };
        let end = if b == count { line.end } else { part[part.len() - 1].2 };
        (end > start).then(|| Phrase {
            start, end, text: part.iter().map(|c| c.0).collect(), glyphs: part.to_vec(),
            readings: reading.iter().filter(|(left, right, _)| a <= *left && *right <= b).map(|(left, right, word)| (left - a, right - a, word.clone())).collect(),
        })
    }).collect()
}

/// Time spans of the melody display that prefer to change where a line starts or a singer breathes.
fn pages(notes: &[Note], lines: &[Phrase], span: f64, duration: f64) -> Vec<(f64, f64)> {
    if duration <= span {
        return vec![(0., span)];
    }
    let mut bounds: Vec<f64> = lines.iter().map(|l| l.start - 0.18).collect();
    let mut previous = 0f64;
    for note in notes {
        if note.start - previous >= 0.25 {
            bounds.push(note.start - 0.12);
        }
        previous = previous.max(note.end);
    }
    bounds.sort_by(f64::total_cmp);
    let (mut pages, mut start) = (Vec::new(), 0.);
    while duration - start > span * 1.2 {
        let near = bounds.iter().filter(|b| (start + span * 0.72..=start + span * 1.22).contains(*b));
        let end = near.min_by(|a, b| (*a - start - span).abs().total_cmp(&(*b - start - span).abs())).map_or(start + span, |b| *b);
        pages.push((start, end));
        start = end;
    }
    pages.push((start, (start + span * 0.55).max(duration)));
    pages
}

impl Scene {
    pub fn new(notes: &[Note], lyrics: Option<&Lyrics>, window: f64, duration: f64) -> Self {
        let mut notes = notes.to_vec();
        notes.sort_by(|a, b| a.start.total_cmp(&b.start));
        let mut segments: Vec<&LyricLine> = lyrics.iter().flat_map(|l| &l.segments).collect();
        segments.sort_by(|a, b| (a.start, a.end).partial_cmp(&(b.start, b.end)).unwrap());
        let lines: Vec<Phrase> = segments.iter().flat_map(|line| phrases(line, lyrics.map_or("", |l| &l.language))).collect();
        Self { pages: pages(&notes, &lines, window, duration), notes, lines, layout: layout() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::parse;

    fn lyrics(segments: Value) -> Lyrics {
        parse(json!({"mode": "align", "language": "en", "model": "manual", "source": "vocals", "segments": segments})).unwrap()
    }

    #[test]
    fn characters_follow_the_times_of_their_words() {
        let mut line = json!({"text": "歌声", "start": 0.3, "end": 1.1, "words": [{"text": "歌声", "start": 0.5, "end": 0.75}]});
        let times = |line: &Value| glyphs(&lyrics(json!([line])).segments[0]).iter().map(|g| (g.1, g.2)).collect::<Vec<_>>();
        assert_eq!(times(&line), [(0.5, 0.625), (0.625, 0.75)]);
        // Words of another text do not count.
        line["text"] = "新声".into();
        assert_eq!(times(&line)[0].0, 0.3);
        // Without known times a line is painted at once, at its end.
        (line["word_timing"], line["needs_review"], line["words"]) = ("none".into(), true.into(), json!([]));
        assert_eq!(times(&line), [(1.1, 1.1); 2]);
    }

    #[test]
    fn long_lines_and_songs_are_divided_where_singers_breathe() {
        let text = "夜明けの風がとても静かに吹いている。遠くの街の明かりを数えて帰ろう";
        let lyrics = lyrics(json!([{"text": text, "start": 1, "end": 8}, {"text": "約束", "ruby": "やくそく", "start": 8.3, "end": 9.3}]));
        let note = |start: f64, end: f64| Note { start, end, ..serde_json::from_value(json!({"instrument": "voice", "pitch": 65, "start": 0, "end": 1})).unwrap() };
        let scene = Scene::new(&[note(6.03, 6.7), note(1.1, 1.7)], Some(&lyrics), 6., 15.);
        assert_eq!(scene.lines.iter().map(|l| &*l.text).collect::<Vec<_>>(), [&text[..54], &text[54..], "約束"]
);
        assert_eq!((scene.lines[0].end, &scene.lines[2].readings), (scene.lines[1].start, &vec![(0, 2, "やくそく".to_owned())]));
        assert_eq!((scene.notes[0].start, scene.pages[0]), (1.1, (0., 6.03 - 0.12)));
        assert!(scene.pages.windows(2).all(|p| p[0].1 == p[1].0) && scene.pages.last().unwrap().1 >= 15.);

    }
}
