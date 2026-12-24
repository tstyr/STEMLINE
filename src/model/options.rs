//! Settings of one analysis.
use super::{Checked, Model, at_most, lax, limit, music, one_of, require, within, yes};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Instruments that dedicated models can transcribe, by separated part.
pub const EXPERTS: [(&str, &[&str]); 2] = [("drums", &["drums"]), ("bass", &["electric_bass", "acoustic_bass"])];

/// Whether a dedicated model exists for the chosen instruments (none chosen means all).
pub fn experts_cover(instruments: &[String]) -> bool {
    instruments.is_empty() || EXPERTS.iter().any(|(_, names)| instruments.iter().any(|i| names.contains(&&**i)))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub model: String,
    pub device: String,
    pub mode: String,
    pub instruments: Vec<String>,
    #[serde(deserialize_with = "lax")]
    pub start: f64,
    #[serde(deserialize_with = "lax")]
    pub duration: f64,
    pub backend: String,
    #[serde(deserialize_with = "lax")]
    pub remote_consent: bool,
    pub task: String,
    pub lyrics_mode: String,
    pub lyrics_text: String,
    pub lyrics_language: String,
    pub lyrics_model: String,
    pub lyrics_source: String,
    pub lyrics_quality: String,
    #[serde(deserialize_with = "lax")]
    pub karaoke_lookup: bool,
    pub pitch_backend: String,
    pub karaoke_separation_model: String,
    pub separation_quality: String,
    #[serde(deserialize_with = "lax")]
    pub refine_other: bool,
    #[serde(deserialize_with = "lax")]
    pub accompaniment_auto: bool,
    #[serde(deserialize_with = "lax")]
    pub skip_silence: bool,
    #[serde(deserialize_with = "lax")]
    pub silence_db: f64,
    #[serde(deserialize_with = "lax")]
    pub specialists: bool,
    #[serde(deserialize_with = "lax")]
    pub auto_select: bool,
    pub experts: String,
    #[serde(deserialize_with = "lax")]
    pub memory_safe: bool,
    #[serde(deserialize_with = "lax")]
    pub use_cache: bool,
    #[serde(deserialize_with = "lax")]
    pub chunk_seconds: i64,
    #[serde(deserialize_with = "lax")]
    pub remote_hourly_usd: f64,
    #[serde(deserialize_with = "lax")]
    pub remote_estimated_seconds: i64,
    #[serde(deserialize_with = "lax")]
    pub remote_max_seconds: i64,
}
impl Default for Options {
    fn default() -> Self {
        let s = str::to_owned;
        Self {
            model: s("small"), device: s("auto"), mode: s("separated"), instruments: Vec::new(), start: 0., duration: 60., backend: s("local"),
            remote_consent: false, task: s("midi"), lyrics_mode: s("extract"), lyrics_text: String::new(), lyrics_language: s("auto"), lyrics_model: s("small"),
            lyrics_source: s("original"), lyrics_quality: s("standard"), karaoke_lookup: false, pitch_backend: s("yin"), karaoke_separation_model: s("htdemucs"),
            separation_quality: s("standard"), refine_other: false, accompaniment_auto: yes(), skip_silence: true, silence_db: -80., specialists: false,
            auto_select: false, experts: s("auto"), memory_safe: true, use_cache: true, chunk_seconds: 0, remote_hourly_usd: 0., remote_estimated_seconds: 300, remote_max_seconds: 3600,
        }
    }
}

pub const LANGUAGES: [&str; 10] = ["auto", "ja", "en", "ko", "zh", "fr", "de", "es", "it", "pt"];
pub const LYRIC_MODELS: [&str; 5] = ["tiny", "base", "small", "medium", "large-v3"];

impl Model for Options {
    fn check(&mut self) -> Checked {
        for (value, allowed, name) in [
            (&self.model, &["small", "medium", "large"][..], "model"), (&self.device, &["auto", "cpu", "cuda"], "device"),
            (&self.mode, &["separated", "direct", "compare"], "mode"), (&self.backend, &["local", "runpod", "http"], "backend"),
            (&self.task, &["midi", "lyrics", "both", "karaoke"], "task"), (&self.lyrics_mode, &["extract", "align"], "lyrics_mode"),
            (&self.lyrics_language, &LANGUAGES, "lyrics_language"), (&self.lyrics_model, &LYRIC_MODELS, "lyrics_model"),
            (&self.lyrics_source, &["original", "vocals"], "lyrics_source"), (&self.lyrics_quality, &["standard", "quality"], "lyrics_quality"),
            (&self.pitch_backend, &["yin", "rmvpe"], "pitch_backend"), (&self.karaoke_separation_model, &["htdemucs", "htdemucs_ft"], "karaoke_separation_model"),
            (&self.separation_quality, &["fast", "standard", "quality"], "separation_quality"), (&self.experts, &["auto", "off", "only"], "experts"),
        ] {
            one_of(value, allowed, name)?;
        }
        limit(self.instruments.len() <= 35, "instruments")?;
        within(self.start, 0. ..=86400., "start")?;
        within(self.duration, 0.1..=1200., "duration")?;
        at_most(&self.lyrics_text, 20000, "lyrics_text")?;
        within(self.silence_db, -120. ..=-40., "silence_db")?;
        limit([0, 30, 60].contains(&self.chunk_seconds), "chunk_seconds")?;
        within(self.remote_hourly_usd, 0. ..=100., "remote_hourly_usd")?;
        limit((1..=3600).contains(&self.remote_estimated_seconds), "remote_estimated_seconds")?;
        limit((60..=3600).contains(&self.remote_max_seconds), "remote_max_seconds")?;
        require(self.task != "karaoke" || self.is_local(), "カラオケ制作はローカル処理を選択してください")?;
        require(self.instruments.iter().all(|i| music::is_instrument(i)), "楽器を確認してください")?;
        if self.experts == "only" && self.wants_midi() {
            require(self.is_local(), "「専門モデルだけで採譜」はローカル処理でのみ使えます")?;
            require(experts_cover(&self.instruments), "「専門モデルだけで採譜」ではドラムかベースを選択してください")?;
        }
        if self.wants_lyrics() && self.lyrics_mode == "align" {
            require(!self.lyrics_text.trim().is_empty() && self.lyrics_language != "auto", "歌詞の同期には入力歌詞と言語指定が必要です")
        } else {
            // Do not retain or transmit unused pasted lyrics.
            self.lyrics_text.clear();
            Ok(())
        }
    }
}

impl Options {
    pub fn is_local(&self) -> bool {
        self.backend == "local"
    }
    pub fn wants_midi(&self) -> bool {
        matches!(&*self.task, "midi" | "both")
    }
    pub fn wants_lyrics(&self) -> bool {
        matches!(&*self.task, "lyrics" | "both" | "karaoke")
    }
    pub fn needs_stems(&self) -> bool {
        self.task == "karaoke"
            || self.wants_midi() && (self.mode != "direct" || self.experts == "only" || self.specialists || self.auto_select || self.refine_other)
            || matches!(&*self.task, "lyrics" | "both") && self.lyrics_source == "vocals"
    }
    /// Settings of a stored analysis.  Demos and very old jobs lack most of them.
    pub fn stored(value: &Value) -> Self {
        serde_json::from_value(value.clone()).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Invalid, parse};
    use serde_json::json;

    #[test]
    fn refuses_what_cannot_run() {
        let error = |v| parse::<Options>(v).unwrap_err();
        assert_eq!(error(json!({"experts": "only", "instruments": ["voice"]})), Invalid::Rule("「専門モデルだけで採譜」ではドラムかベースを選択してください".into()));
        assert_eq!(error(json!({"task": "lyrics", "lyrics_mode": "align", "lyrics_language": "ja"})), Invalid::Rule("歌詞の同期には入力歌詞と言語指定が必要です".into()));
        assert!(matches!(error(json!({"model": "huge"})), Invalid::Shape(_)));
        assert!(matches!(error(json!({"duration": "NaN"})), Invalid::Shape(_)));
        let accepted: Options = parse(json!({"duration": "30", "chunk_seconds": "30", "lyrics_text": "unused"})).unwrap();
        assert_eq!((accepted.duration, accepted.chunk_seconds, &*accepted.lyrics_text), (30., 30, ""));
        assert!(accepted.needs_stems());
    }
}
