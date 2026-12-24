//! Drums and bass transcribed by models of their own, and how all transcriptions are combined.
//!
//! Each of these models hears only the separated part of its instrument.  Its notes replace
//! that instrument in the general transcription; all others stay as the general model wrote them.
use super::{activity::Activity, cache::Cache, checkpoint::sort, emit, resources};
use crate::{dsp::resample, install::digest, model::{music::Note, options::{EXPERTS, Options}}, models, nn::{self, Device, bass, drums}};
use anyhow::Result;
use serde_json::{Value, json};
use std::{cell::RefCell, collections::{BTreeMap, HashSet}, path::Path};

/// Median lateness of detected bass attacks: 15 ms on RWC-P, 15-19 ms on MulTTiPop (docs/band-experts.md).
const BASS_LAG: f64 = 0.015;
/// Seconds; the measured excerpts were 9 to 27 seconds long.
const WINDOW: f64 = 30.;

pub type Results = BTreeMap<&'static str, Vec<Note>>;

/// One note at a time: keep the more certain of two simultaneous attacks, trim overlaps.
fn monophonic(mut notes: Vec<bass::Found>) -> Vec<bass::Found> {
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(b.confidence.total_cmp(&a.confidence)));
    let mut kept: Vec<bass::Found> = Vec::new();
    for note in notes {
        if let Some(last) = kept.last_mut() {
            if note.start - last.start < 0.04 {
                if note.confidence > last.confidence {
                    *last = note;
                }
                continue;
            }
            last.end = last.end.min(note.start);
        }
        kept.push(note);
    }
    kept
}

fn hear_drums(path: &Path, weights: &Path) -> Result<Vec<Note>> {
    let audio = resample::load_mono(path, drums::RATE)?;
    let curves = drums::Model::load(weights)?.activations(&audio)?;
    let duration = audio.len() as f64 / drums::RATE as f64;
    let envelope = drums::loudness(&audio);
    let mut notes = Vec::new();
    for (class, (pitch, threshold)) in drums::CLASSES.into_iter().enumerate() {
        let curve: Vec<f32> = curves.iter().skip(class).step_by(drums::CLASSES.len()).copied().collect();
        let frames = drums::pick(&curve, threshold);
        for (frame, velocity) in frames.iter().zip(drums::velocities(&envelope[class], &frames, class)) {
            let start = *frame as f64 / drums::FPS as f64;
            if start < duration {
                notes.push(Note { instrument: "drums".into(), pitch: pitch.into(), start, end: duration.min(start + 0.06), velocity: velocity.into(), articulation: None });
            }
        }
    }
    notes.retain(|n| n.end > n.start);
    Ok(notes)
}
fn hear_bass(path: &Path, weights: &Path, device: &Device, instrument: &str, report: impl FnMut(f64, usize) -> Result<()>) -> Result<Vec<Note>> {
    let audio = resample::load_mono(path, bass::RATE)?;
    let curves = bass::Model::load(weights, device)?.transposed(&audio, report)?;
    // A bass line is monophonic, so weak attacks can be admitted without stacking wrong notes.
    let mut found = bass::decode(&curves, 0.12, 0.3, 0.05);
    found.iter_mut().for_each(|n| n.start = (n.start - BASS_LAG).max(0.));
    Ok(monophonic(found).into_iter().map(|n| Note { instrument: instrument.into(), pitch: n.pitch.into(), start: n.start, end: n.end, velocity: n.velocity.into(), articulation: None }).collect())
}

/// Notes of every installed model whose part is present and wanted.
///
/// Unless `required`, a model that fails, or hears nothing in an audible part, is left out so
/// that the general model's notes for that instrument stay.
pub fn transcribe(folder: &Path, options: &Options, stems: &[String], cache: &Cache, device: &Device, activity: &BTreeMap<String, Activity>, (begin, end): (f64, f64),
                  required: bool, events: &RefCell<Vec<Value>>) -> Result<Results> {
    let installed = models::band_installed();
    let chosen = |name: &str| options.instruments.is_empty() || options.instruments.iter().any(|i| i == name);
    let jobs: Vec<_> = EXPERTS.iter().filter(|(name, _)| installed.contains(name) && stems.iter().any(|s| s == name))
        .filter_map(|(name, instruments)| instruments.iter().find(|i| chosen(i)).map(|i| (*name, *i))).collect();
    let mut results = Results::new();
    for (index, (name, instrument)) in jobs.iter().enumerate() {
        let part = |done: f64| begin + (end - begin) * (index as f64 + done) / jobs.len() as f64;
        let label = if *name == "drums" { "ドラム" } else { "ベース" };
        let path = folder.join(format!("stem_{name}.wav"));
        if activity.get(*name).is_some_and(|a| a.silent) {
            results.insert(name, Vec::new());
            continue;
        }
        let stage = format!("expert-{name}");
        let weights = &models::BAND.iter().find(|(n, _)| n == name).unwrap().1;
        let settings = json!({"instrument": instrument, "weights": weights.sha256, "source_sha256": digest(&path)?});
        let notes = match cache.get(&stage, &settings) {
            Some(notes) => notes,
            None => {
                emit(part(0.), &format!("{label}を専門モデルで採譜しています"));
                let run = |device: &Device| {
                    let weights = models::band(name)?;
                    if *name == "drums" {
                        return hear_drums(&path, &weights);
                    }
                    hear_bass(&path, &weights, device, instrument, |done, total| {
                        emit(part(done / total as f64), &format!("{label}の専門採譜 · {:.0}/{total}", done.floor()));
                        Ok(())
                    })
                };
                // These models are small enough for the CPU, so a busy GPU never fails the job.
                let outcome = run(device).or_else(|error| {
                    if !device.is_gpu() || !resources::is_gpu_failure(&error) {
                        return Err(error);
                    }
                    events.borrow_mut().push(json!({"kind": "out_of_memory", "stage": "expert", "automatic_retry": true, "recovered": true, "message": "GPUメモリが不足したため、専門モデルをCPUで実行しました。"}));
                    run(&nn::Device::Cpu)
                });
                match outcome {
                    Ok(notes) => {
                        cache.put(&stage, &settings, &notes)?;
                        notes
                    }
                    Err(error) if required => return Err(error),
                    Err(error) => {
                        let reason: String = format!("{error:#}").chars().take(200).collect();
                        events.borrow_mut().push(json!({"kind": "expert_failed", "stage": stage, "automatic_retry": false, "recovered": true,
                            "message": format!("{label}の専門モデルを使えなかったため、通常の採譜結果を使いました（{reason}）")}));
                        continue;
                    }
                }
            }
        };
        if !notes.is_empty() || required {
            results.insert(name, notes);
        }
        emit(part(1.), &format!("{label}の専門採譜が完了しました"));
    }
    Ok(results)
}

/// Replace only the instruments that a dedicated model transcribed.
pub fn merge(base: &[Note], results: &Results) -> Vec<Note> {
    let group = |name: &str| EXPERTS.iter().find(|(n, _)| *n == name).map_or(&[][..], |(_, instruments)| *instruments);
    let replaced: HashSet<&str> = results.keys().flat_map(|name| group(name)).copied().collect();
    let mut notes: Vec<Note> = base.iter().filter(|n| !replaced.contains(&*n.instrument)).cloned().collect();
    for (name, found) in results {
        // The model knows the pitches, the general one the kind of bass: keep its label.
        let count = |instrument: &str| base.iter().filter(|n| n.instrument == instrument).count();
        let label = group(name).iter().rev().max_by_key(|i| count(i)).filter(|i| count(i) > 0);
        notes.extend(found.iter().cloned().map(|n| Note { instrument: label.map_or(n.instrument, |l| l.to_string()), ..n }));
    }
    sort(&mut notes);
    notes
}

/// Notes of the original mix, plus separated notes of a family of instruments wherever the mix
/// has none of it for a while.
///
/// On real recordings guitars and keyboards are heard better in the original mix than in a
/// separated accompaniment, but are sometimes missed altogether (docs/band-experts.md).
pub fn combine(direct: &[Note], separated: &[Note], families: &[&[&str]]) -> Vec<Note> {
    let window = |n: &Note| (n.start / WINDOW).floor() as i64;
    let mut notes = direct.to_vec();
    for family in families {
        let heard: HashSet<i64> = direct.iter().filter(|n| family.contains(&&*n.instrument)).map(window).collect();
        notes.extend(separated.iter().filter(|n| family.contains(&&*n.instrument) && !heard.contains(&window(n))).cloned());
    }
    sort(&mut notes);
    notes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(instrument: &str, pitch: i64, start: f64) -> Note {
        Note { instrument: instrument.into(), pitch, start, end: start + 1., velocity: 80, articulation: None }
    }

    #[test]
    fn merging() {
        let base = [n("acoustic_bass", 40, 0.), n("acoustic_bass", 41, 1.), n("electric_bass", 42, 2.), n("voice", 60, 0.5)];
        let results = Results::from([("bass", vec![n("electric_bass", 28, 0.2)])]);
        assert_eq!(merge(&base, &results), [n("acoustic_bass", 28, 0.2), n("voice", 60, 0.5)]);
        // Nothing known about the kind of bass: the wished instrument stays.
        assert_eq!(merge(&base[3..], &results), [n("electric_bass", 28, 0.2), n("voice", 60, 0.5)]);
        // A dedicated model that heard silence removes wrong notes.
        assert_eq!(merge(&base, &Results::from([("bass", vec![])])), [n("voice", 60, 0.5)]);
    }

    #[test]
    fn filling_gaps() {
        let guitar: &[&str] = &["acoustic_guitar", "clean_electric_guitar"];
        let direct = [n("acoustic_guitar", 50, 1.), n("voice", 60, 40.)];
        let separated = [n("clean_electric_guitar", 51, 2.), n("clean_electric_guitar", 52, 35.), n("voice", 61, 36.)];
        assert_eq!(combine(&direct, &separated, &[guitar]), [n("acoustic_guitar", 50, 1.), n("clean_electric_guitar", 52, 35.), n("voice", 60, 40.)]);
    }

    #[test]
    fn one_note_at_a_time() {
        let f = |start, end, confidence| bass::Found { start, end, pitch: 30, velocity: 80, confidence };
        let kept = monophonic(vec![f(0., 2., 0.5), f(0.02, 1., 0.9), f(0.5, 1., 0.2)]);
        assert_eq!(kept.iter().map(|n| (n.start, n.end)).collect::<Vec<_>>(), [(0.02, 0.5), (0.5, 1.)]);
    }
}
