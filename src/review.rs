//! Bounded review of notes that never changes them.  Scores order the checks; they are no
//! probabilities of an error.
use crate::{dsp::wav, model::music::Note};
use anyhow::Result;
use realfft::{RealFftPlanner, RealToComplex};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::{collections::{HashMap, HashSet}, path::{Path, PathBuf}, rc::Rc, sync::Arc};

const WINDOW: usize = 8192;
/// Notes of candidates that are compared at most.
const INDEXED: usize = 200_000;

#[derive(Serialize)]
struct Reason {
    code: &'static str,
    label: &'static str,
    weight: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    related_index: Option<usize>,
}
struct Reasons(Vec<Vec<Reason>>);
impl Reasons {
    /// Each code appears once per note, with the latest related note.
    fn flag(&mut self, index: usize, code: &'static str, label: &'static str, weight: i64, related_index: Option<usize>) {
        let reason = Reason { code, label, weight, related_index };
        match self.0[index].iter_mut().find(|r| r.code == code) {
            Some(known) => *known = reason,
            None => self.0[index].push(reason),
        }
    }
    fn weight(&self, index: usize) -> i64 {
        self.0[index].iter().map(|r| r.weight).sum()
    }
    fn sort(&self, order: &mut [usize], notes: &[Note]) {
        order.sort_by(|a, b| self.weight(*b).cmp(&self.weight(*a)).then(notes[*a].start.total_cmp(&notes[*b].start)).then(a.cmp(b)));
    }
}

/// Separated part in which an instrument should be heard.
pub fn stem_for(instrument: &str, folder: &Path, available: &[&str]) -> Option<PathBuf> {
    let present = |stem: &str| available.contains(&stem).then(|| folder.join(format!("stem_{stem}.wav"))).filter(|p| p.is_file());
    let own = match instrument {
        "voice" => "vocals",
        "acoustic_bass" | "electric_bass" => "bass",
        "drums" => "drums",
        "acoustic_piano" | "electric_piano" => "piano",
        "acoustic_guitar" | "clean_electric_guitar" | "distorted_electric_guitar" => "guitar",
        _ => return present("accompaniment").or_else(|| present("other")),
    };
    present(own).or_else(|| if matches!(own, "piano" | "guitar") { present("other") } else { None })
}

/// How clearly a pitch is heard in a part.
#[derive(Clone, Serialize)]
struct Heard {
    support: f64,
    harmonic_power: f64,
    rms: f64,
    stem: String,
}
/// Power spectrum and level around one moment.
struct Spectrum {
    power: Vec<f64>,
    rms: f64,
}
/// Reads short windows on demand, never a whole song.
struct Evidence {
    files: HashMap<PathBuf, wav::Reader>,
    /// The latest windows, most recent last.
    windows: Vec<((PathBuf, i64), Rc<Spectrum>)>,
    fft: Arc<dyn RealToComplex<f64>>,
}
impl Evidence {
    fn new() -> Self {
        Self { files: HashMap::new(), windows: Vec::new(), fft: RealFftPlanner::new().plan_fft_forward(WINDOW) }
    }
    fn measure(&mut self, path: &Path, note: &Note) -> Result<Heard> {
        if !self.files.contains_key(path) {
            self.files.insert(path.into(), wav::Reader::open(path)?);
        }
        let rate = self.files[path].rate as f64;
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().replacen("stem_", "", 1);
        let mut best = Heard { support: 0., harmonic_power: 0., rms: 0., stem };
        let step = 1. / (WINDOW as f64 * (1. / rate));
        for fraction in [0.25, 0.75] {
            let center = note.start + (note.end - note.start) * fraction;
            let Some(spectrum) = self.window(path, (center * 25.).round_ties_even() as i64)? else { continue };
            let sum = |wanted: &dyn Fn(f64) -> bool| spectrum.power.iter().enumerate().filter(|(k, _)| wanted(*k as f64 * step)).map(|(_, p)| p).sum::<f64>();
            let total = sum(&|f| f >= 20.).max(1e-15);
            let pitch = 440. * 2f64.powf((note.pitch - 69) as f64 / 12.);
            let harmonic: f64 = [(1., 1.), (2., 0.5), (3., 0.25)].iter().map(|(multiple, weight)| {
                let target = pitch * multiple;
                let width = (rate / WINDOW as f64).max(target * (2f64.powf(1. / 24.) - 1.));
                weight * sum(&|f| (f - target).abs() <= width)
            }).sum();
            let support = (harmonic / total).min(1.);
            if support > best.support {
                best = Heard { support, harmonic_power: harmonic, rms: spectrum.rms, stem: best.stem };
            }
        }
        Ok(best)
    }
    /// Window number `frame`, 25 per second; `None` behind the end of the file.
    fn window(&mut self, path: &Path, frame: i64) -> Result<Option<Rc<Spectrum>>> {
        if let Some(at) = self.windows.iter().position(|(key, _)| key.1 == frame && key.0 == path) {
            self.windows[at..].rotate_left(1);
            return Ok(self.windows.last().map(|w| w.1.clone()));
        }
        let Some(file) = self.files.get_mut(path) else { return Ok(None) };
        let start = ((frame as f64 / 25. * file.rate as f64).round_ties_even() as usize).saturating_sub(WINDOW / 2);
        let samples = file.read(start, WINDOW)?;
        if samples.is_empty() || samples.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        let channels = file.channels;
        let count = samples.len() / channels;
        let rms = (samples.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
        let mut power = vec![0.; WINDOW / 2 + 1];
        let mut bins = self.fft.make_output_vec();
        for channel in 0..channels {
            let signal = || samples.iter().skip(channel).step_by(channels);
            let mean = signal().sum::<f32>() / count as f32;
            let mut input = vec![0.; WINDOW];
            for (k, (slot, value)) in input.iter_mut().zip(signal()).enumerate() {
                let hann = if count == 1 { 1. } else { 0.5 - 0.5 * (std::f64::consts::TAU * k as f64 / (count - 1) as f64).cos() };
                *slot = (value - mean) as f64 * hann;
            }
            self.fft.process(&mut input, &mut bins)?;
            power.iter_mut().zip(&bins).for_each(|(sum, bin)| *sum += bin.norm_sqr() / channels as f64);
        }
        let spectrum = Rc::new(Spectrum { power, rms });
        self.windows.push(((path.into(), frame), spectrum.clone()));
        if self.windows.len() > 256 {
            self.windows.remove(0);
        }
        Ok(Some(spectrum))
    }
}

/// The part of a stored note that identifies it.
#[derive(Deserialize)]
struct Sound<'a> {
    instrument: &'a str,
    pitch: i64,
    start: f64,
    end: f64,
}
impl<'a> Sound<'a> {
    fn list(candidate: &'a Value) -> Result<Vec<Self>> {
        Ok(candidate.get("notes").map(Vec::deserialize).transpose()?.unwrap_or_default())
    }
    fn identity(&self) -> (&'a str, i64, u64, u64) {
        (self.instrument, self.pitch, self.start.to_bits(), self.end.to_bits())
    }
}

/// Indices per key in the order of their start; keys in order of appearance.
fn groups<'a, K: PartialEq + std::hash::Hash + Eq + Copy>(notes: &'a [Note], key: impl Fn(&'a Note) -> K) -> Vec<(K, Vec<usize>)> {
    let mut known = HashMap::new();
    let mut out: Vec<(K, Vec<usize>)> = Vec::new();
    for (i, note) in notes.iter().enumerate() {
        let key = key(note);
        let at = *known.entry(key).or_insert(out.len());
        if at == out.len() {
            out.push((key, Vec::new()));
        }
        out[at].1.push(i);
    }
    out.iter_mut().for_each(|(_, list)| list.sort_by(|a, b| notes[*a].start.total_cmp(&notes[*b].start)));
    out
}

/// Notes worth checking, most suspicious first.  `stems` names the separated parts of the job.
pub fn review(notes: &[Note], candidates: &Map<String, Value>, folder: &Path, limit: usize, audio_budget: usize, stems: &[&str]) -> Result<Value> {
    let mut reasons = Reasons(notes.iter().map(|_| Vec::new()).collect());
    let mut pairs = Vec::new();
    for (i, note) in notes.iter().enumerate() {
        if note.instrument != "drums" && note.end - note.start < 0.05 {
            reasons.flag(i, "short", "短すぎる音の候補", 10, None);
        }
        let range = if note.instrument.contains("bass") { 23..=67 } else if note.instrument == "voice" { 40..=88 } else { 0..=127 };
        if !range.contains(&note.pitch) {
            reasons.flag(i, "range", "楽器の一般的な音域から離れた音", 10, None);
        }
    }
    for (_, list) in groups(notes, |n| n.pitch) {
        for (position, i) in list.iter().enumerate() {
            // Eight neighbours per note keep dense unisons cheap.
            for other in &list[position.saturating_sub(8)..position] {
                let (n, p) = (&notes[*i], &notes[*other]);
                let overlap = n.end.min(p.end) - n.start.max(p.start);
                if n.start - p.start > 0.08 || overlap <= 0. {
                    continue;
                }
                if n.instrument == p.instrument && n.start - p.start < 0.03 {
                    reasons.flag(*i, "duplicate", "同じ楽器の重複候補", 25, Some(*other));
                } else if n.instrument != "drums" && p.instrument != "drums" && n.instrument != p.instrument && overlap / (n.end - n.start).min(p.end - p.start) >= 0.6 {
                    for (a, b) in [(*i, *other), (*other, *i)] {
                        reasons.flag(a, "unison", "別パートと同時・同音高（ユニゾンの可能性あり）", 15, Some(b));
                    }
                    if pairs.len() < 20000 {
                        pairs.push((*i, *other));
                    }
                }
            }
        }
    }

    let candidates: Vec<(&str, Vec<Sound>)> = candidates.iter().map(|(key, c)| Ok((&**key, Sound::list(c)?))).collect::<Result<_>>()?;
    let sources: HashSet<_> = candidates.iter().filter(|(key, _)| !matches!(*key, "band" | "auto")).flat_map(|(_, list)| list.iter().map(Sound::identity)).collect();
    let (mut indexed, mut count) = (Vec::new(), 0);
    for (key, list) in &candidates {
        // The combined candidate repeats notes of its sources; a copy is no second vote.
        let own: Vec<_> = list.iter().filter(|s| *key != "band" || !sources.contains(&s.identity())).take(INDEXED - count).collect();
        count += own.len();
        let mut starts: HashMap<_, Vec<f64>> = HashMap::new();
        own.iter().for_each(|s| starts.entry((s.instrument, s.pitch)).or_default().push(s.start));
        starts.values_mut().for_each(|v| v.sort_by(f64::total_cmp));
        if !starts.is_empty() {
            indexed.push(starts);
        }
    }
    for (_, list) in groups(notes, |n| &*n.instrument).into_iter().filter(|g| g.0 != "drums") {
        for (position, i) in list.iter().enumerate() {
            for other in &list[position.saturating_sub(8)..position] {
                if notes[*i].start - notes[*other].start <= 0.08 && (notes[*i].pitch - notes[*other].pitch).abs() == 12 {
                    reasons.flag(*i, "octave", "同時に並ぶオクターブ音の候補", 15, Some(*other));
                }
            }
        }
    }
    for (i, note) in notes.iter().enumerate().filter(|_| indexed.len() >= 2) {
        let votes = indexed.iter().filter_map(|starts| starts.get(&(&*note.instrument, note.pitch))).filter(|starts| {
            let at = starts.partition_point(|s| *s < note.start);
            starts[at.saturating_sub(1)..(at + 1).min(starts.len())].iter().any(|s| (s - note.start).abs() <= 0.08)
        }).count();
        if votes < 2 {
            reasons.flag(i, "disagreement", "採譜候補間で一致が少ない音", 15, None);
        }
    }

    // Structural suspects first, then ordinary notes to find those that are hardly heard.
    let mut order: Vec<usize> = (0..notes.len()).collect();
    reasons.sort(&mut order, notes);
    let mut heard: Vec<Option<Heard>> = vec![None; notes.len()];
    let mut reader = Evidence::new();
    for i in order.iter().copied().take(audio_budget).filter(|i| notes[*i].instrument != "drums") {
        let Some(path) = stem_for(&notes[i].instrument, folder, stems) else { continue };
        // A damaged part only means that there is no evidence.
        let Ok(value) = reader.measure(&path, &notes[i]) else { continue };
        if value.support < 0.025 {
            reasons.flag(i, "weak_support", "対応stemの音高支持が弱い音", 20, None);
        }
        heard[i] = Some(value);
    }
    for (i, other) in pairs {
        let (Some(a), Some(b)) = (&heard[i], &heard[other]) else { continue };
        let difference = 10. * ((a.harmonic_power + 1e-15) / (b.harmonic_power + 1e-15)).log10();
        let (weak, related, value) = if difference >= 10. { (other, i, b) } else { (i, other, a) };
        if a.stem != b.stem && difference.abs() >= 10. && value.support < 0.12 {
            reasons.flag(weak, "leakage", "別stemからの音漏れ疑い（音高成分に10dB以上の差）", 35, Some(related));
        }
    }
    let mut ranked: Vec<usize> = (0..notes.len()).filter(|i| !reasons.0[*i].is_empty()).collect();
    reasons.sort(&mut ranked, notes);
    Ok(json!({
        "items": ranked.iter().take(limit).map(|i| json!({"index": i, "note": notes[*i], "priority": reasons.weight(*i), "reasons": reasons.0[*i], "audio_evidence": heard[*i]})).collect::<Vec<_>>(),
        "note_count": notes.len(), "flagged_count": ranked.len(), "audio_checked_count": heard.iter().flatten().count(),
        "audio_budget": audio_budget, "audio_truncated": notes.len() > audio_budget,
        "candidate_index_truncated": count >= INDEXED, "modified_notes": false,
        "method": "review-priority-v1", "score_is_probability": false,
        "notice": "確認順を示す候補です。ユニゾンや弱い音も含むため、自動削除は行いません。",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn note(instrument: &str, pitch: i64) -> Note {
        crate::model::parse(json!({"instrument": instrument, "pitch": pitch, "start": 0.2, "end": 0.6})).unwrap()
    }
    /// One second of a stem with an A4 of the given level in noise.
    fn stem(folder: &Path, name: &str, level: f64, noise: f64) {
        let mut random = 1u32;
        let samples: Vec<f32> = (0..16000).map(|i| {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            (level * (TAU * 440. * i as f64 / 16000.).sin() + noise * (random as f64 / u32::MAX as f64 - 0.5)) as f32
        }).collect();
        let mut writer = wav::Writer::create(&folder.join(format!("stem_{name}.wav")), 16000, 1, wav::Format::Float32).unwrap();
        writer.write(&samples).unwrap();
        writer.finish().unwrap();
    }
    fn codes(result: &Value, index: usize) -> Vec<&str> {
        let item = result["items"].as_array().unwrap().iter().find(|i| i["index"] == index);
        item.map_or(vec![], |i| i["reasons"].as_array().unwrap().iter().filter_map(|r| r["code"].as_str()).collect())
    }

    #[test]
    fn a_leak_differs_from_a_unison() {
        let (folder, notes) = (tempfile::tempdir().unwrap(), [note("voice", 69), note("acoustic_piano", 69)]);
        let check = || review(&notes, &Map::new(), folder.path(), 100, 1000, &["other", "vocals"]).unwrap();
        stem(folder.path(), "other", 0.3, 0.);
        stem(folder.path(), "vocals", 0.3, 0.);
        let unison = check();
        assert!((0..2).all(|i| codes(&unison, i) == ["unison"]), "{unison}");
        stem(folder.path(), "vocals", 0.0003, 0.3);
        let leak = check();
        assert!(leak["items"][0]["index"] == 0 && codes(&leak, 0).contains(&"leakage") && !codes(&leak, 1).contains(&"leakage"), "{leak}");
    }

    #[test]
    fn stems_of_older_settings_are_ignored() {
        let folder = tempfile::tempdir().unwrap();
        for name in ["other", "piano"] {
            stem(folder.path(), name, 0.3, 0.);
        }
        let found = |instrument: &str, stems: &[&str]| stem_for(instrument, folder.path(), stems).map(|p| p.file_name().unwrap().to_owned());
        assert_eq!(found("acoustic_piano", &["other"]), Some("stem_other.wav".into()));
        assert_eq!(found("acoustic_piano", &["other", "piano"]), Some("stem_piano.wav".into()));
        assert_eq!(found("voice", &[]), None);
    }
}
