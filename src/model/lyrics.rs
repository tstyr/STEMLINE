//! Timed lyrics and subtitle files.
use super::{Checked, Model, at_most, lax, limit, one_of, require, within};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LyricWord {
    #[serde(deserialize_with = "lax")]
    pub start: f64,
    #[serde(deserialize_with = "lax")]
    pub end: f64,
    pub text: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LyricLine {
    #[serde(deserialize_with = "lax")]
    pub start: f64,
    #[serde(deserialize_with = "lax")]
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub ruby: String,
    #[serde(default)]
    pub words: Vec<LyricWord>,
    #[serde(default = "estimated")]
    pub word_timing: String,
    #[serde(default, deserialize_with = "lax")]
    pub needs_review: bool,
}
fn estimated() -> String {
    "estimated".into()
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lyrics {
    pub mode: String,
    pub language: String,
    pub model: String,
    pub source: String,
    #[serde(default)]
    pub segments: Vec<LyricLine>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default, deserialize_with = "lax")]
    pub edited: bool,
}

impl Model for LyricLine {
    fn check(&mut self) -> Checked {
        within(self.start, 0. ..=1200., "start")?;
        limit(self.end > 0. && self.end <= 1201., "end")?;
        limit(!self.text.is_empty() && self.words.len() <= 1000, "text")?;
        at_most(&self.text, 2000, "text")?;
        at_most(&self.ruby, 500, "ruby")?;
        one_of(&self.word_timing, &["estimated", "manual", "none"], "word_timing")?;
        for word in &self.words {
            within(word.start, 0. ..=1201., "start")?;
            within(word.end, 0. ..=1201., "end")?;
            at_most(&word.text, 1000, "text")?;
            require(word.end >= word.start, "単語の終了時刻が開始より前です")?;
        }
        require(self.end > self.start, "歌詞の終了時刻は開始より後にしてください")?;
        require(self.words.iter().all(|w| w.start >= self.start - 0.05 && w.end <= self.end + 0.05), "単語時刻が行の範囲を超えています")
    }
}
impl Model for Lyrics {
    fn check(&mut self) -> Checked {
        one_of(&self.mode, &["extract", "align", "demo"], "mode")?;
        one_of(&self.source, &["original", "vocals", "demo"], "source")?;
        at_most(&self.language, 30, "language")?;
        at_most(&self.model, 100, "model")?;
        limit(self.segments.len() <= 10000 && self.warnings.len() <= 20, "segments")?;
        self.segments.iter_mut().try_for_each(Model::check)
    }
}

fn timestamp(seconds: f64, separator: char) -> String {
    let ms = (seconds * 1000.).round_ties_even().max(0.) as u64;
    format!("{:02}:{:02}:{:02}{separator}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

pub const FORMATS: [&str; 5] = ["lrc", "srt", "vtt", "txt", "json"];

impl Lyrics {
    /// Text of a subtitle file whose times are moved by `offset` seconds.
    pub fn export(&self, format: &str, offset: f64) -> String {
        let mut data = self.clone();
        for line in &mut data.segments {
            line.start += offset;
            line.end += offset;
            for word in &mut line.words {
                word.start += offset;
                word.end += offset;
            }
        }
        if format == "json" {
            let mut value = super::dump(&data);
            value["time_origin"] = if offset != 0. { "original" } else { "clip" }.into();
            value["offset_seconds"] = offset.into();
            return serde_json::to_string_pretty(&value).expect("plain data");
        }
        let mut lines = data.segments;
        lines.sort_by(|a, b| a.start.total_cmp(&b.start));
        match format {
            "txt" => lines.iter().map(|l| &*l.text).collect::<Vec<_>>().join("\n") + "\n",
            "lrc" => lines.iter().map(|line| {
                let cs = (line.start * 100.).round_ties_even().max(0.) as u64;
                format!("[{:02}:{:02}.{:02}]{}", cs / 6000, cs / 100 % 60, cs % 100, line.text.replace('\r', "").replace('\n', " "))
            }).collect::<Vec<_>>().join("\n") + "\n",
            _ => {
                let separator = if format == "srt" { ',' } else { '.' };
                let header = (format == "vtt").then(|| "WEBVTT\n".to_owned());
                header.into_iter().chain(lines.iter().enumerate().map(|(i, line)| {
                    let text = line.text.replace('\r', "").replace("\n\n", "\n").replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
                    format!("{}\n{} --> {}\n{text}\n", i + 1, timestamp(line.start, separator), timestamp(line.end, separator))
                })).collect::<Vec<_>>().join("\n")
            }
        }
    }
}
