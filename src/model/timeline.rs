//! Tempo map in quarter notes.  Quantization is explicit and never alters raw candidates.
use super::{Checked, Model, at_most, lax, limit, music::Note, require, within};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TempoPoint {
    #[serde(deserialize_with = "lax")]
    pub time: f64,
    #[serde(deserialize_with = "lax")]
    pub bpm: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Timeline {
    #[serde(deserialize_with = "lax")]
    pub bpm: f64,
    #[serde(deserialize_with = "lax")]
    pub numerator: i64,
    #[serde(deserialize_with = "lax")]
    pub denominator: i64,
    #[serde(deserialize_with = "lax")]
    pub first_downbeat: f64,
    pub changes: Vec<TempoPoint>,
    #[serde(deserialize_with = "lax")]
    pub beats: Vec<f64>,
    pub method: String,
    pub warnings: Vec<String>,
}
impl Default for Timeline {
    fn default() -> Self {
        Self { bpm: 120., numerator: 4, denominator: 4, first_downbeat: 0., changes: Vec::new(), beats: Vec::new(), method: "manual".into(), warnings: Vec::new() }
    }
}
impl Model for Timeline {
    fn check(&mut self) -> Checked {
        within(self.bpm, 20. ..=400., "bpm")?;
        limit((1..=12).contains(&self.numerator), "numerator")?;
        within(self.first_downbeat, 0. ..=1200., "first_downbeat")?;
        limit(self.changes.len() <= 5000 && self.beats.len() <= 10000 && self.warnings.len() <= 20, "timeline")?;
        for point in &self.changes {
            within(point.time, 0. ..=1200., "time")?;
            within(point.bpm, 20. ..=400., "bpm")?;
        }
        at_most(&self.method, 80, "method")?;
        require([2, 4, 8, 16].contains(&self.denominator), "拍子の分母を確認してください")?;
        require(self.changes.windows(2).all(|p| p[0].time < p[1].time), "テンポ変更は時刻順・重複なしで指定してください")?;
        require(self.beats.iter().all(|t| (0. ..=1200.).contains(t)), "拍位置を確認してください")
    }
}

pub struct BeatMap {
    pub times: Vec<f64>,
    pub bpms: Vec<f64>,
    beats: Vec<f64>,
}
impl BeatMap {
    pub fn new(timeline: &Timeline) -> Self {
        let (mut times, mut bpms) = (vec![0.], vec![timeline.bpm]);
        for point in &timeline.changes {
            if point.time == 0. {
                bpms[0] = point.bpm;
            } else {
                times.push(point.time);
                bpms.push(point.bpm);
            }
        }
        let mut beats = vec![0.];
        for i in 1..times.len() {
            beats.push(beats[i - 1] + (times[i] - times[i - 1]) * bpms[i - 1] / 60.);
        }
        Self { times, bpms, beats }
    }
    pub fn to_beats(&self, seconds: f64) -> f64 {
        let i = self.times.partition_point(|t| *t <= seconds).saturating_sub(1);
        self.beats[i] + (seconds - self.times[i]) * self.bpms[i] / 60.
    }
    pub fn to_seconds(&self, beats: f64) -> f64 {
        let i = self.beats.partition_point(|b| *b <= beats).saturating_sub(1);
        self.times[i] + (beats - self.beats[i]) * 60. / self.bpms[i]
    }
}

pub fn quantize(notes: &mut [Note], timeline: &Timeline, subdivisions: i64, strength: f64) {
    let map = BeatMap::new(timeline);
    let origin = map.to_beats(timeline.first_downbeat);
    let grid = subdivisions as f64;
    for note in notes {
        let snap = |time: f64| {
            let target = ((map.to_beats(time) - origin) * grid).round_ties_even() / grid + origin;
            (time + strength * (map.to_seconds(target) - time)).max(0.)
        };
        (note.start, note.end) = (snap(note.start), snap(note.end));
        note.end = note.end.max(note.start + 0.01);
    }
}
