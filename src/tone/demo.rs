//! Demo of found sounds: plugins play the notes, and their levels follow the recording:
//! `stemline run-demo <folder of the run>`.  Of the recording, only vocals can be heard.
use super::audio::{RATE, ReferenceMatcher, Stereo, band_features, master, rms, stereo};
use crate::{dsp::wav::{self, Format}, model::{music::Note, parse}, store, vst::{chain::Chain, profile::Profile}};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

pub fn run(folder: &Path) -> Result<()> {
    let request = store::read_json(&folder.join("request.json"))?;
    let number = |value: &Value| value.as_f64().context("request.json");
    let samples = |seconds: f64| (seconds * RATE as f64).round_ties_even() as usize;
    let count = samples(number(&request["end"])? - number(&request["start"])?);
    let read = |name: &str| -> Result<Stereo> {
        let (rate, audio) = wav::read(&folder.join(name))?;
        ensure!(rate == RATE && audio[0].len() == count, "デモ用音声の長さ・サンプルレートが一致しません");
        stereo(&audio)
    };
    let layers = request["layers"].as_array().context("layers")?;
    let mut sounds = Vec::new();
    // Layers with the same recording, in order of their first one.
    let mut groups: Vec<(&str, Vec<usize>)> = Vec::new();
    for (i, layer) in layers.iter().enumerate() {
        sounds.push(play(layer, count, samples(number(&layer["preroll"])?))?);
        let source = layer["source"].as_str().context("source")?;
        match groups.iter_mut().find(|g| g.0 == source) {
            Some(group) => group.1.push(i),
            None => groups.push((source, vec![i])),
        }
        store::write_json(&folder.join("progress.json"), &json!({"completed_layers": i + 1, "total_layers": layers.len()}))?;
    }

    let silence = || -> Stereo { [vec![0.; count], vec![0.; count]] };
    let (mut instruments, mut reference, mut before, mut details) = (silence(), silence(), silence(), Vec::new());
    let (strength, widen) = (number(&request["strength"])?, request["stereo"] == true);
    for (source, members) in groups {
        let target = read(&format!("reference-{source}.wav"))?;
        add(&mut reference, &target, 1.);
        let wanted = band_features(&target);
        let weights: Vec<f32> = wanted.iter().map(|v| 1. / v.max(0.0001).powf(0.3)).collect();
        let weighted = |levels: &[f32]| -> Vec<f64> { levels.iter().zip(&weights).map(|(v, w)| (v * w) as f64).collect() };
        let columns: Vec<Vec<f64>> = members.iter().map(|i| weighted(&band_features(&sounds[*i]))).collect();
        // Fitted together, so that parts in one recording do not count its energy twice.
        let gains = fit(&columns, &weighted(&wanted));
        let mut combined = silence();
        members.iter().zip(&gains).for_each(|(i, gain)| add(&mut combined, &sounds[*i], *gain));
        add(&mut before, &combined, 1.);
        add(&mut instruments, &ReferenceMatcher::new(target).apply(&combined, strength, widen)?, 1.);
        details.push(json!({"source": source, "layers": members, "layer_gains": gains}));
    }
    let comparison = json!({
        "before": difference(&before, &reference), "after": difference(&instruments, &reference), "metric": "32-band-spectrum-envelope-v1", "vocals_excluded": true,
        "note": "原音の帯域別の強弱への適合指標です。知覚上の類似率・再現率ではありません。",
    });
    let vocals = if request["include_vocals"] == true {
        let gain = 10f64.powf(number(&request["vocal_gain_db"])? / 20.) as f32;
        Some(read("vocals.wav")?.map(|c| c.iter().map(|v| v * gain).collect()))
    } else { None };
    let (mix, alone, gain) = master(&instruments, vocals.as_ref())?;
    for (name, audio) in [("mix", &mix), ("instrumental", &alone), ("reference", &master(&reference, vocals.as_ref())?.0)] {
        wav::write(&folder.join(format!("{name}.wav")), RATE, audio, Format::Pcm24)?;
    }
    let origins: Vec<Value> = layers.iter().map(|l| json!({"instrument": l["instrument"], "run_id": l["run_id"], "candidate": l["candidate"], "source": l["source"]})).collect();
    store::write_json(&folder.join("result.json"), &json!({
        "method": "local-vst-demo-v1", "duration_seconds": count as f64 / RATE as f64, "include_vocals": request["include_vocals"], "strength": request["strength"],
        "original_instrumental_audio_in_mix": false, "reference_phase_copied": false, "accuracy_verified": false, "comparison": comparison, "groups": details, "layers": origins,
        "mix_gain": gain, "peak": mix.iter().flatten().fold(0f32, |peak, v| peak.max(v.abs())),
        "processing": "VST再演奏・32帯域の音量追従・VST由来の左右差。元の楽器音声は混ぜません。",
    }))
}

/// Sound of one layer at a common level, without the `lead` samples before the demo.
fn play(layer: &Value, count: usize, lead: usize) -> Result<Stereo> {
    let profile: Profile = parse(layer["profile"].clone())?;
    let notes: Vec<Note> = serde_json::from_value(layer["notes"].clone())?;
    let mut audio = Chain::new(profile)?.render(&[], &notes, (count + lead) as f64 / RATE as f64, Some(&layer["settings"]))?;
    ensure!((1..=2).contains(&audio.len()) && audio.iter().all(|c| c.len() + 2 >= count + lead), "VST出力の長さが不足しています");
    for channel in &mut audio {
        channel.resize(count + lead, 0.);
        channel.drain(..lead);
    }
    let mut audio = stereo(&audio)?;
    let level = rms(&audio);
    ensure!(level >= 1e-8, "デモのVST出力が無音です");
    audio.iter_mut().flatten().for_each(|v| *v *= (0.12 / level) as f32);
    Ok(audio)
}
fn add(sum: &mut Stereo, audio: &Stereo, gain: f64) {
    sum.iter_mut().flatten().zip(audio.iter().flatten()).for_each(|(s, v)| *s += v * gain as f32);
}
/// How much the bands of two sounds differ, regardless of their level.
fn difference(a: &Stereo, b: &Stereo) -> f64 {
    let levels = |audio: &Stereo| {
        let gain = 1. / rms(audio).max(1e-8) as f32;
        band_features(&audio.clone().map(|c| c.iter().map(|v| v * gain).collect()))
    };
    let (a, b) = (levels(a), levels(b));
    a.iter().zip(&b).map(|(a, b)| ((20. * a).ln_1p() - (20. * b).ln_1p()).abs() as f64).sum::<f64>() / a.len() as f64
}

/// Gains of at least zero for which the `columns` add up closest to `target` (Lawson and Hanson,
/// "Solving Least Squares Problems", 1974).
fn fit(columns: &[Vec<f64>], target: &[f64]) -> Vec<f64> {
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    let size = columns.len();
    let products: Vec<Vec<f64>> = columns.iter().map(|a| columns.iter().map(|b| dot(a, b)).collect()).collect();
    let wanted: Vec<f64> = columns.iter().map(|c| dot(c, target)).collect();
    let largest = columns.iter().map(|c| c.iter().map(|v| v.abs()).sum::<f64>()).fold(0., f64::max);
    let tolerance = 10. * target.len().max(size) as f64 * f64::EPSILON * largest;
    let (mut gains, mut used) = (vec![0.; size], vec![false; size]);
    for _ in 0..3 * size {
        let slope: Vec<f64> = (0..size).map(|i| wanted[i] - dot(&products[i], &gains)).collect();
        let Some(next) = (0..size).filter(|&i| !used[i] && slope[i] > tolerance).max_by(|a, b| slope[*a].total_cmp(&slope[*b])) else { break };
        used[next] = true;
        loop {
            let best = solve(&products, &wanted, &used);
            // Gains that would become negative stop at zero and leave the solution.
            let step = (0..size).filter(|&i| used[i] && best[i] <= 0.).map(|i| gains[i] / (gains[i] - best[i])).fold(1., f64::min);
            (0..size).for_each(|i| gains[i] += step * (best[i] - gains[i]));
            if step == 1. {
                break;
            }
            for i in 0..size {
                if used[i] && gains[i] <= tolerance {
                    (gains[i], used[i]) = (0., false);
                }
            }
        }
    }
    gains
}
/// Least squares for the `used` columns only; the others stay at zero.
fn solve(products: &[Vec<f64>], wanted: &[f64], used: &[bool]) -> Vec<f64> {
    let set: Vec<usize> = (0..used.len()).filter(|i| used[*i]).collect();
    let mut rows: Vec<Vec<f64>> = set.iter().map(|&i| set.iter().map(|&j| products[i][j]).chain([wanted[i]]).collect()).collect();
    for at in 0..set.len() {
        let pivot = (at..set.len()).max_by(|a, b| rows[*a][at].abs().total_cmp(&rows[*b][at].abs())).unwrap();
        rows.swap(at, pivot);
        let row = rows[at].clone();
        for (_, other) in rows.iter_mut().enumerate().filter(|(i, _)| *i != at) {
            let factor = other[at] / row[at];
            other.iter_mut().zip(&row).for_each(|(o, r)| *o -= factor * r);
        }
    }
    let mut out = vec![0.; used.len()];
    set.iter().zip(rows.iter().enumerate()).for_each(|(i, (at, row))| out[*i] = row[set.len()] / row[at]);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn gains_are_never_negative() {
        // Expected values from `scipy.optimize.nnls`.
        let columns = [vec![1., 2., 0., 1.], vec![0., 1., 3., 1.], vec![1., 0.5, 2., 4.]];
        let close = |target: [f64; 4], expected: [f64; 3]| super::fit(&columns, &target).iter().zip(expected).for_each(|(a, b)| assert!((a - b).abs() < 1e-9, "{a} {b}"));
        close([2., 5., 3., 3.], [2., 1., 0.]);
        close([1., 2., -3., 1.], [1., 0., 0.]);
        close([-1., 1., 4., 0.5], [0., 1.2272727272727273, 0.]);
        close([-1., -2., -1., -1.], [0.; 3]);
    }
}
