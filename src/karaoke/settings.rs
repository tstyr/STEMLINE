//! Appearance and mix of a karaoke project, and the identity of its generated audio.
use super::STEMS;
use crate::{install::hex, json, model::{Checked, Model, at_most, lax, limit, music::Note, one_of, within}, store};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, time::UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub backing: String,
    #[serde(deserialize_with = "lax")]
    pub backing_volume: f64,
    pub vst_run: Option<String>,
    #[serde(deserialize_with = "lax")]
    pub guide: f64,
    pub tone: String,
    pub vst_instrument: String,
    #[serde(deserialize_with = "lax")]
    pub octave: i64,
    #[serde(deserialize_with = "lax")]
    pub vocals: f64,
    pub pitch_motion: String,
    #[serde(deserialize_with = "lax")]
    pub background_brightness: f64,
    pub lyric_sung: String,
    #[serde(deserialize_with = "lax")]
    pub furigana: bool,
    #[serde(deserialize_with = "lax")]
    pub window: f64,
    pub accent: String,
    pub background: String,
    pub background_mode: String,
    pub lyric_color: String,
    pub font: String,
    #[serde(deserialize_with = "lax")]
    pub font_size: i64,
    #[serde(deserialize_with = "lax")]
    pub show_pitch: bool,
    #[serde(deserialize_with = "lax")]
    pub show_lyrics: bool,
    #[serde(deserialize_with = "lax")]
    pub grid: bool,
    pub height: i64,
    pub fps: i64,
    #[serde(deserialize_with = "lax")]
    pub bitrate: i64,
    pub encoder: String,
}
impl Default for Settings {
    fn default() -> Self {
        let s = str::to_owned;
        Self {
            backing: s("auto"), backing_volume: 1., vst_run: None, guide: 0.3, tone: s("soft"), vst_instrument: s("acoustic_piano"), octave: 0, vocals: 0.,
            pitch_motion: s("phrase"), background_brightness: 0.76, lyric_sung: s("#174dbb"), furigana: true, window: 6., accent: s("#e5ba73"), background: s("#111419"),
            background_mode: s("solid"), lyric_color: s("#f0f2f5"), font: s("gothic"), font_size: 64, show_pitch: true, show_lyrics: true, grid: true,
            height: 1080, fps: 60, bitrate: 12000, encoder: s("auto"),
        }
    }
}
impl Model for Settings {
    fn check(&mut self) -> Checked {
        one_of(&self.backing, &["auto", "sum", "subtract", "vst"], "backing")?;
        within(self.backing_volume, 0. ..=2., "backing_volume")?;
        limit(self.vst_run.as_deref().is_none_or(store::is_identifier), "vst_run")?;
        within(self.guide, 0. ..=2., "guide")?;
        one_of(&self.tone, &["soft", "sine", "triangle", "piano", "vst"], "tone")?;
        at_most(&self.vst_instrument, 50, "vst_instrument")?;
        limit((-2..=2).contains(&self.octave), "octave")?;
        within(self.vocals, 0. ..=2., "vocals")?;
        one_of(&self.pitch_motion, &["phrase", "scroll"], "pitch_motion")?;
        within(self.background_brightness, 0.15..=1., "background_brightness")?;
        within(self.window, 2. ..=12., "window")?;
        for (value, field) in [(&self.lyric_sung, "lyric_sung"), (&self.accent, "accent"), (&self.background, "background"), (&self.lyric_color, "lyric_color")] {
            limit(color(value).is_some(), field)?;
        }
        one_of(&self.background_mode, &["solid", "image", "video"], "background_mode")?;
        one_of(&self.font, &["gothic", "rounded", "serif"], "font")?;
        limit((24..=86).contains(&self.font_size), "font_size")?;
        limit([720, 1080, 1440, 2160].contains(&self.height), "height")?;
        limit([30, 60].contains(&self.fps), "fps")?;
        limit((1000..=60000).contains(&self.bitrate), "bitrate")?;
        one_of(&self.encoder, &["auto", "cpu"], "encoder")
    }
}
impl Settings {
    /// Width of the video for its height.
    pub fn width(&self) -> i64 {
        self.height * 16 / 9
    }
}

/// `#rrggbb`
pub fn color(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#').filter(|d| d.len() == 6 && d.bytes().all(|b| b.is_ascii_hexdigit()))?;
    let value = u32::from_str_radix(digits, 16).ok()?;
    Some([(value >> 16) as u8, (value >> 8) as u8, value as u8])
}

/// Name of the folder for guide, accompaniment and mix: a hash of everything that changes them.
/// `extra` are files of virtual instruments that take part.
pub fn audio_key(folder: &Path, settings: &Settings, notes: &[Note], extra: &[&Path]) -> Result<String> {
    let mut files = Vec::new();
    let stems = STEMS.map(|name| folder.join(format!("stem_{name}.wav")));
    for path in [folder.join("audio.wav")].iter().chain(&stems).map(|p| &**p).chain(extra.iter().copied()).filter(|p| p.is_file()) {
        let data = fs::metadata(path)?;
        let modified = data.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos() as u64;
        files.push(json!([path.file_name().unwrap_or_default().to_string_lossy(), data.len(), modified]));
    }
    let key = |volume: Value, vocals: Value| {
        let options = json!({"backing": settings.backing, "backing_volume": volume, "guide": settings.guide, "tone": settings.tone, "octave": settings.octave,
            "vocals": vocals, "vst_run": settings.vst_run, "vst_instrument": settings.vst_instrument});
        let text = json::python(&json!([3, options, notes, files]), json::Style { sorted: true, ascii: false, compact: false });
        hex(&Sha256::digest(text))[..32].to_owned()
    };
    let current = key(settings.backing_volume.into(), settings.vocals.into());
    // Earlier versions wrote the defaults as whole numbers until settings were saved, and so
    // found the audio only before or only after that.
    let earlier = (settings.backing_volume == 1. && settings.vocals == 0.).then(|| key(1.into(), 0.into()));
    let exists = |key: &String| folder.join("karaoke/audio").join(key).join("mix.wav").is_file();
    Ok(earlier.filter(|earlier| !exists(&current) && exists(earlier)).unwrap_or(current))
}
