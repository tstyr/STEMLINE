//! Chooses between transcription candidates by agreement and support in the audio.  The scores
//! are heuristics, not probabilities, and every decision is reported with its reason.
use crate::{dsp::{constant_q, resample::load_sharp, spectrum}, engine::cache::Cache, install::digest, model::options::EXPERTS};
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, path::{Path, PathBuf}};

const RATE: usize = 16000;
const HOP: usize = 256;
/// MIDI keys covered by the constant-Q transform.
const KEYS: std::ops::Range<i64> = 24..116;

struct Heard<'a> {
    value: &'a Value,
    instrument: &'a str,
    pitch: i64,
    start: f64,
    end: f64,
    /// Equal for a note and its copy in the combined candidate.
    origin: usize,
}

/// The notes of every candidate.  The combined candidate consists of notes of the direct and the
/// separated one, except for instruments that were transcribed by a model of their own.
fn notes(candidates: &Map<String, Value>) -> Result<Vec<(&str, Vec<Heard<'_>>)>> {
    let mut count = 0;
    let mut out = Vec::new();
    for (name, candidate) in candidates {
        out.push((&**name, candidate["notes"].as_array().context("採譜候補の形式が不正です")?.iter().map(|value| {
            count += 1;
            Some(Heard { value, instrument: value["instrument"].as_str()?, pitch: value["pitch"].as_i64()?, start: value["start"].as_f64()?, end: value["end"].as_f64()?, origin: count })
        }).collect::<Option<Vec<_>>>().context("採譜候補の形式が不正です")?));
    }
    let replaced = |instrument: &str| EXPERTS.iter().any(|(name, group)| group.contains(&instrument) && candidates["band"]["experts"].as_array().is_some_and(|e| e.iter().any(|e| e == name)));
    if let Some(at) = out.iter().position(|(name, _)| *name == "band") {
        let (band, mut sources) = (out[at].1.iter().map(|n| n.value.to_string()).collect::<Vec<_>>(), HashMap::<String, Vec<usize>>::new());
        for source in ["separated", "direct"] {
            for note in out.iter().filter(|(name, _)| *name == source).flat_map(|(_, notes)| notes).rev() {
                sources.entry(note.value.to_string()).or_default().push(note.origin);
            }
        }
        for (note, text) in out[at].1.iter_mut().zip(band).filter(|(note, _)| !replaced(note.instrument)) {
            note.origin = sources.get_mut(&text).and_then(Vec::pop).unwrap_or(note.origin);
        }
    }
    Ok(out)
}

/// Strength of every key (or drum: kick, snare, cymbals) over time, relative to the strongest.
struct Support {
    rows: usize,
    /// (time, row)
    values: Vec<f32>,
}
impl Support {
    fn hear(path: &Path, drums: bool, cache: &Cache) -> Result<Self> {
        let settings = json!({"source_sha256": digest(path)?, "drums": drums, "sr": RATE, "hop": HOP});
        let rows = if drums { 3 } else { (KEYS.end - KEYS.start) as usize };
        if let Some(saved) = cache.get_bytes("selection-features", &settings) {
            let values: Vec<f32> = saved.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            return Ok(Self { rows, values });
        }
        let audio = load_sharp(path, RATE)?;
        let mut curves = if drums { spectrum::bands(&audio, RATE, 1024, HOP, [180., 5000.]) } else { constant_q::magnitudes(&audio, RATE, HOP, KEYS.start as usize, rows) };
        if drums {
            for curve in &mut curves {
                *curve = curve.iter().scan(0., |before, now| Some((now - std::mem::replace(before, *now)).max(0.))).collect();
            }
        }
        let mut values: Vec<f32> = (0..curves[0].len()).flat_map(|at| curves.iter().map(move |curve| curve[at])).collect();
        for frame in values.chunks_exact_mut(rows) {
            let highest = frame.iter().copied().fold(1e-8, f32::max);
            frame.iter_mut().for_each(|v| *v /= highest);
        }
        cache.put_bytes("selection-features", &settings, bytemuck::cast_slice(&values))?;
        Ok(Self { rows, values })
    }
    /// Highest value of one row within a frame of `seconds`.
    fn at(&self, row: Option<usize>, seconds: f64) -> f64 {
        let Some(row) = row.filter(|row| *row < self.rows) else { return 0. };
        let last = self.values.len() / self.rows - 1;
        let frame = ((seconds * RATE as f64 / HOP as f64).round_ties_even().max(0.) as usize).min(last);
        (frame.saturating_sub(1)..=(frame + 1).min(last)).map(|at| self.values[at * self.rows + row]).fold(0f32, f32::max) as f64
    }
}

/// The best candidate of every instrument, compared on the separated part it belongs to.
pub fn select(candidates: &Map<String, Value>, audio: &Path, baseline: &str, parts: &BTreeMap<String, PathBuf>, cache: &Cache) -> Result<Value> {
    if let (1, Some(only)) = (candidates.len(), candidates.get(baseline)) {
        return Ok(json!({"label": "自動選択（候補1件）", "notes": only["notes"], "method": "single-candidate", "accuracy_verified": false}));
    }
    let heard = notes(candidates)?;
    let instruments: BTreeSet<&str> = heard.iter().flat_map(|(_, notes)| notes).map(|n| n.instrument).collect();
    let mut features = HashMap::<(&Path, bool), Support>::new();
    let (mut selected, mut decisions) = (Vec::<&Value>::new(), Map::new());
    for instrument in instruments {
        // Parts can be missing, for example from compact remote results.
        let path = parts.get(instrument).map(PathBuf::as_path).filter(|p| p.is_file()).unwrap_or(audio);
        let drums = instrument == "drums";
        if !features.contains_key(&(path, drums)) {
            features.insert((path, drums), Support::hear(path, drums, cache)?);
        }
        let support = &features[&(path, drums)];
        let variants: Vec<(&str, Vec<&Heard>)> = heard.iter().map(|(name, notes)| (*name, notes.iter().filter(|n| n.instrument == instrument).collect())).collect();
        let usual = variants.iter().find(|(name, _)| *name == baseline).map_or(0, |(_, notes)| notes.len());
        // A specialist alone must not create an unsupported new instrument track.
        if usual == 0 && variants.iter().filter(|(_, notes)| !notes.is_empty()).count() < 2 {
            continue;
        }
        let mut scores = Map::new();
        let mut best: Option<(f64, &str, &Vec<&Heard>)> = None;
        for (name, notes) in variants.iter().filter(|(_, notes)| !notes.is_empty()) {
            let mut others = HashMap::<i64, Vec<(f64, usize)>>::new();
            variants.iter().filter(|(other, _)| other != name).flat_map(|(_, notes)| notes).for_each(|n| others.entry(n.pitch).or_default().push((n.start, n.origin)));
            others.values_mut().for_each(|list| list.sort_by(|a, b| a.0.total_cmp(&b.0)));
            let agreed = notes.iter().filter(|n| others.get(&n.pitch).is_some_and(|list| {
                list[list.partition_point(|o| o.0 < n.start - 0.08)..].iter().take_while(|o| o.0 < n.start + 0.08).any(|o| o.1 != n.origin)
            })).count();
            let supported: f64 = notes.iter().map(|n| if drums {
                support.at(match n.pitch { 35 | 36 => Some(0), 38 | 40 => Some(1), 42 | 44 | 46 => Some(2), _ => None }, n.start)
            } else {
                support.at(usize::try_from(n.pitch - KEYS.start).ok(), (n.start + n.end) / 2.)
            }).sum();
            let (count, usual) = (notes.len() as f64, usual.max(1) as f64);
            let score = 0.45 * (agreed as f64 / count) + 0.35 * (supported / count) + 0.2 * (count / usual).min(usual / count);
            scores.insert(name.to_string(), score.into());
            if best.is_none_or(|(highest, ..)| score > highest) {
                best = Some((score, *name, notes));
            }
        }
        let Some(mut best) = best else { continue };
        if let Some((name, notes)) = variants.iter().find(|(name, _)| *name == baseline && scores.contains_key(*name)) {
            let score = scores[*name].as_f64().unwrap_or(0.);
            if best.0 < score + 0.1 {
                best = (score, name, notes);
            }
        }
        selected.extend(best.2.iter().map(|n| n.value));
        decisions.insert(instrument.into(), json!({"source": best.1, "scores": scores, "support_audio": path.file_name().map(|n| n.to_string_lossy()),
            "reason": "対応stemの音高・打点支持、他候補との一致、音数の均衡。小差は基準候補を維持。"}));
    }
    Ok(json!({"label": "自動選択（実験的）", "notes": selected, "decisions": decisions,
        "method": "stem-agreement-support-coverage-v3", "baseline": baseline, "accuracy_verified": false}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::wav::temporary;
    use std::f64::consts::TAU;

    fn note(pitch: i64, start: f64) -> Value {
        json!({"instrument": "voice", "pitch": pitch, "start": start, "end": start + 0.5, "velocity": 80})
    }
    fn candidates(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[test]
    fn separated_part_decides_against_louder_instruments() {
        let tone = |hz: f64, level: f64| temporary(16000, (0..16000).map(move |i| level * (TAU * hz * i as f64 / 16000.).sin()));
        let ((folder, original), (_other, stem)) = (tone(440., 1.), tone(261.6256, 0.2));
        let cache = Cache::new(folder.path(), true).unwrap();
        let found = candidates(json!({"separated": {"notes": [note(69, 0.)]}, "specialist": {"notes": [note(60, 0.)]}}));
        for _ in 0..2 {
            // The second time with features from the cache.
            let result = select(&found, &original, "separated", &[("voice".to_owned(), stem.clone())].into(), &cache).unwrap();
            assert_eq!((&result["decisions"]["voice"]["source"], &result["notes"][0]["pitch"]), (&json!("specialist"), &json!(60)));
        }
        assert_eq!(cache.hits.get(), 1);
    }

    #[test]
    fn copied_notes_are_no_second_opinion() {
        let (folder, path) = temporary(16000, (0..16000).map(|_| 0.));
        let cache = Cache::new(folder.path(), false).unwrap();
        let agreement = |found: Value, name: &str| {
            let result = select(&candidates(found), &path, "band", &BTreeMap::new(), &cache).unwrap();
            result["decisions"]["voice"]["scores"][name].as_f64().unwrap() - 0.2
        };
        let (a, b) = (json!([note(60, 0.)]), json!([note(64, 0.)]));
        assert_eq!(agreement(json!({"separated": {"notes": b}, "direct": {"notes": a}, "band": {"notes": a, "experts": []}}), "band"), 0.);
        assert!((agreement(json!({"separated": {"notes": a}, "direct": {"notes": a}, "band": {"notes": a, "experts": []}}), "band") - 0.45).abs() < 1e-9);
    }
}
