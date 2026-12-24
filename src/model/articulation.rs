//! Playing techniques of guitar and bass notes.
use super::{Checked, Model, lax, limit, one_of, require, within};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub const STRINGS: [&str; 5] = ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar", "acoustic_bass", "electric_bass"];
pub const BASSES: [&str; 2] = ["acoustic_bass", "electric_bass"];
pub const KINDS: [&str; 11] = ["palm_mute", "staccato", "harmonic", "hammer_on", "pull_off", "slide", "bend", "vibrato", "slap", "pop", "dead_note"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Articulation {
    pub kind: String,
    #[serde(default, deserialize_with = "lax")]
    pub semitones: Option<f64>,
    #[serde(default, deserialize_with = "lax")]
    pub target_pitch: Option<i64>,
    #[serde(default = "transition", deserialize_with = "lax")]
    pub transition_seconds: f64,
    #[serde(default = "rate", deserialize_with = "lax")]
    pub rate_hz: f64,
    /// Keeps the phase of a curve when a held note is cropped.
    #[serde(default, deserialize_with = "lax")]
    pub offset_seconds: f64,
}
fn transition() -> f64 {
    0.12
}
fn rate() -> f64 {
    5.
}

impl Model for Articulation {
    fn check(&mut self) -> Checked {
        one_of(&self.kind, &KINDS, "kind")?;
        limit(self.semitones.is_none_or(|v| (-12. ..=12.).contains(&v)), "semitones")?;
        limit(self.target_pitch.is_none_or(|v| (0..=127).contains(&v)), "target_pitch")?;
        within(self.transition_seconds, 0.01..=2., "transition_seconds")?;
        within(self.rate_hz, 0.1..=12., "rate_hz")?;
        within(self.offset_seconds, 0. ..=1201., "offset_seconds")?;
        require(self.kind != "slide" || self.target_pitch.is_some(), "スライドの到達音高を指定してください")?;
        require(self.kind == "slide" || self.target_pitch.is_none(), "到達音高はスライド専用です")?;
        require(self.semitones.is_none_or(|v| matches!(&*self.kind, "bend" | "vibrato") && v != 0.), "半音幅はベンド・ビブラートに0以外で指定してください")
    }
}

impl Articulation {
    /// Only the values that differ from their defaults, as stored in projects and MIDI files.
    pub fn compact(&self) -> Value {
        let mut out = Map::new();
        out.insert("kind".into(), self.kind.clone().into());
        if let Some(v) = self.semitones {
            out.insert("semitones".into(), v.into());
        }
        if let Some(v) = self.target_pitch {
            out.insert("target_pitch".into(), v.into());
        }
        for (name, value, default) in [("transition_seconds", self.transition_seconds, transition()), ("rate_hz", self.rate_hz, rate()), ("offset_seconds", self.offset_seconds, 0.)] {
            if value != default {
                out.insert(name.into(), value.into());
            }
        }
        out.into()
    }
}
