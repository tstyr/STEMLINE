//! Experimental signal-processing transcription of voice, bass and drums: careful about what
//! has a pitch, and independent for each frequency band of the drums.
use crate::{dsp::{onsets, pyin, resample::load_sharp, spectrum, stats}, engine::{activity::Activity, cache::Cache}, install::digest, model::music::Note};
use anyhow::Result;
use serde_json::json;
use std::{collections::BTreeMap, path::Path};

const HOP: usize = 256;

fn note(instrument: &str, pitch: i64, start: f64, end: f64, velocity: i64) -> Note {
    Note { instrument: instrument.into(), pitch, start, end, velocity: velocity.clamp(1, 127), articulation: None }
}

/// A part that sounds one note at a time.
fn monophonic(path: &Path, instrument: &str) -> Result<Vec<Note>> {
    const RATE: usize = 16000;
    const SIZE: usize = 2048;
    let audio = load_sharp(path, RATE)?;
    if audio.iter().all(|v| *v == 0.) {
        return Ok(Vec::new());
    }
    // The voicing threshold below opens late.  Median lag against aligned RWC-P references.
    let (range, lag) = if instrument.contains("bass") { ((23, 67), 0.1) } else { ((40, 88), 0.04) };
    let voice = pyin::track(&audio, RATE, range, HOP);
    let level: Vec<f32> = (0..voice.len()).map(|frame| {
        let window = &audio[(frame * HOP).saturating_sub(SIZE / 2)..audio.len().min(frame * HOP + SIZE / 2)];
        (window.iter().map(|v| v * v).sum::<f32>() / SIZE as f32).sqrt()
    }).collect();
    // Smooth continuous pitch before quantizing; keep unvoiced frames as rests.
    let key = |hz: f64| 12. * (hz.log2() - 440f64.log2()) + 69.;
    let smooth = stats::median_filter(&voice.iter().map(|v| key(v.hz.unwrap_or(1.))).collect::<Vec<_>>(), 3);
    let mut pitch: Vec<Option<i64>> = voice.iter().zip(&level).zip(smooth).map(|((v, level), smooth)| {
        (v.hz.is_some() && v.voiced >= 0.5 && *level as f64 >= 1e-5).then(|| smooth.round_ties_even() as i64).filter(|p| *p >= 0)
    }).collect();
    // Close only holes of up to two frames between the same pitch.
    for i in 1..pitch.len().saturating_sub(1) {
        if let (Some(before), None) = (pitch[i - 1], pitch[i]) {
            let end = i + if pitch[i + 1].is_none() { 2 } else { 1 };
            if pitch.get(end) == Some(&Some(before)) {
                pitch[i..end].fill(Some(before));
            }
        }
    }
    let attacks = onsets::detect(&audio, RATE, HOP);
    let seconds = |frame: usize| (frame * HOP) as f64 / RATE as f64;
    let loudest = level.iter().copied().fold(0f32, f32::max).max(1e-8) as f64;
    let (mut notes, mut begin) = (Vec::<Note>::new(), 0);
    for i in 1..=pitch.len() {
        let repeated = attacks.binary_search(&i).is_ok() && seconds(i - begin) >= 0.08;
        if i < pitch.len() && pitch[i] == pitch[begin] && !repeated {
            continue;
        }
        let (start, end) = (seconds(begin), seconds(i).min(audio.len() as f64 / RATE as f64));
        if let Some(pitch) = pitch[begin].filter(|_| end - start >= 0.06) {
            let start = (start - lag).max(notes.last().map_or(0., |last| last.start + 0.06)).max(0.);
            if let Some(last) = notes.last_mut() {
                last.end = last.end.min(start);
            }
            let strength = level[begin..i].iter().copied().fold(0f32, f32::max) as f64 / loudest;
            notes.push(note(instrument, pitch, start, end, (45. + 65. * strength.sqrt()) as i64));
        }
        begin = i;
    }
    Ok(notes)
}

/// Kick, snare and closed hi-hat by sudden energy in three frequency bands.
fn drums(path: &Path) -> Result<Vec<Note>> {
    const RATE: usize = 22050;
    let audio = load_sharp(path, RATE)?;
    let bands = spectrum::bands(&audio, RATE, 1024, HOP, [180., 5000.]);
    let highest = |curve: &[f32]| curve.iter().copied().fold(0f32, f32::max);
    let loudest = bands.iter().map(|band| highest(band)).fold(0f32, f32::max) as f64;
    let seconds = audio.len() as f64 / RATE as f64;
    let mut notes = Vec::new();
    for (pitch, band) in [36, 38, 42].into_iter().zip(&bands) {
        if (highest(band) as f64) < (loudest * 0.03).max(1e-10) {
            continue;
        }
        // Independent rises permit simultaneous kick, snare and hi-hat.
        let rise: Vec<f32> = band.iter().scan(0., |before, now| Some((now - std::mem::replace(before, *now)).max(0.))).collect();
        let scale = highest(&rise).max(1e-10);
        let padded: Vec<f64> = [0.].into_iter().chain(rise.iter().map(|v| (v / scale) as f64)).chain([0.]).collect();
        let apart = (0.045 * RATE as f64 / HOP as f64).round_ties_even() as usize;
        for frame in stats::peaks(&padded, 0.15, 0.12, apart).into_iter().map(|at| at - 1) {
            let start = (frame * HOP) as f64 / RATE as f64;
            let end = seconds.min(start + 0.06);
            if end > start {
                notes.push(note("drums", pitch, start, end, (45. + 65. * (rise[frame] / scale).sqrt()) as i64));
            }
        }
    }
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.pitch.cmp(&b.pitch)));
    Ok(notes)
}

/// Notes of the chosen instruments from the separated parts in `folder`.
pub fn generate(folder: &Path, chosen: &[String], cache: &Cache, activity: &BTreeMap<String, Activity>) -> Result<Vec<Note>> {
    let wanted = |name: &str| chosen.is_empty() || chosen.iter().any(|i| i == name);
    let bass = if wanted("electric_bass") { "electric_bass" } else { "acoustic_bass" };
    let mut notes = Vec::new();
    for (stem, instrument) in [("vocals", "voice"), ("bass", bass), ("drums", "drums")] {
        if !wanted(instrument) || activity.get(stem).is_some_and(|a| a.silent) {
            continue;
        }
        let path = folder.join(format!("stem_{stem}.wav"));
        let (stage, settings) = (format!("specialist-{stem}"), json!({"instrument": instrument, "method": "dsp-v3", "source_sha256": digest(&path)?}));
        let found = match cache.get(&stage, &settings) {
            Some(found) => found,
            None => {
                let found = if stem == "drums" { drums(&path) } else { monophonic(&path, instrument) }?;
                cache.put(&stage, &settings, &found)?;
                found
            }
        };
        notes.extend::<Vec<Note>>(found);
    }
    Ok(notes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::wav::temporary;
    use std::f64::consts::TAU;

    // Expected notes from the Python version with librosa 0.11.
    #[test]
    fn bass_line() {
        let mut phase = 0.;
        let (_folder, path) = temporary(16000, (0..38400).map(|i| i as f64 / 16000.).map(|t| {
            let (hz, level) = match t { ..0.6 => (55., 0.3), ..1.2 => (82.4, 0.2), ..1.4 => (0., 0.), ..1.9 => (73.4, 0.3), _ => (73.4, 0.3 * ((t - 1.9) * 200.).min(1.)) };
            phase += TAU * hz * (1. + 0.01 * (TAU * 5. * t).sin()) / 16000.;
            level * (phase.sin() + 0.5 * (2. * phase).sin())
        }));
        let found = |instrument| monophonic(&path, instrument).unwrap().into_iter().map(|n| (n.pitch, (n.start * 16000.).round() as i64, (n.end * 16000.).round() as i64, n.velocity)).collect::<Vec<_>>();
        assert_eq!(found("electric_bass"), [(33, 0, 8896, 109), (40, 8896, 19200, 98), (38, 21952, 29120, 110), (38, 29120, 38144, 109)]);
        // The lowest string is below the range of a voice.
        assert_eq!(found("voice"), [(40, 9856, 19200, 98)]);
    }

    #[test]
    fn simultaneous_drums() {
        let hit = |t: f64, at: f64| if t < at { 0. } else { (-40. * (t - at)).exp() };
        let (_folder, path) = temporary(22050, (0..22050).map(|i| i as f64 / 22050.).map(|t| hit(t, 0.2) * ((TAU * 80. * t).sin() + 0.5 * (TAU * 7000. * t).sin()) + 0.7 * hit(t, 0.6) * (TAU * 1000. * t).sin()));
        let found: Vec<_> = drums(&path).unwrap().into_iter().map(|n| (n.pitch, (n.start * 22050. / 256.).round() as i64, n.velocity)).collect();
        assert_eq!(found, [(36, 17, 110), (42, 17, 110), (38, 52, 110)]);
    }

    #[test]
    fn silence() {
        let (_folder, path) = temporary(44100, (0..13230).map(|_| 0.));
        assert!(monophonic(&path, "voice").unwrap().is_empty() && drums(&path).unwrap().is_empty());
    }
}
