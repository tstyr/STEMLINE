//! Search for the settings of a plugin chain that sound most like a recording:
//! `stemline run-tones <folder of the run>`.
use super::features::{Features, distance, features};
use crate::{dsp::{pcg64::Generator, wav}, model::{Invalid, music::Note, parse}, store, vst::{chain::Chain, host::RATE, profile::Profile}};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeSet, fs, path::Path};

/// Index of a value for every parameter; `None` keeps the configured one.
type Choice = Vec<Option<usize>>;

struct Candidate {
    id: String,
    loss: f64,
    choice: Choice,
}

/// The settings to try next: as configured, then random, then changes of the best ones.
fn proposal(best: Option<&Candidate>, sizes: &[usize], trial: usize, random: &mut Generator) -> Choice {
    match (trial, best) {
        (0, _) => vec![None; sizes.len()],
        (8.., _) => {
            let mut choice = best.map_or_else(|| vec![None; sizes.len()], |b| b.choice.clone());
            let changed = random.below(sizes.len());
            choice[changed] = Some(random.below(sizes[changed]));
            choice
        }
        _ => anywhere(sizes, random),
    }
}
fn anywhere(sizes: &[usize], random: &mut Generator) -> Choice {
    sizes.iter().map(|size| Some(random.below(*size))).collect()
}

pub fn run(folder: &Path) -> Result<()> {
    let request = store::read_json(&folder.join("request.json"))?;
    let profile: Profile = parse(request["profile"].clone())?;
    let notes: Vec<Note> = serde_json::from_value(request["notes"].clone())?;
    let trials = request["trials"].as_u64().context("trials")? as usize;
    let (rate, reference) = wav::read(&folder.join("reference.wav"))?;
    ensure!(rate == RATE, "比較音声は44100Hzで用意してください");
    let drums = notes.iter().all(|n| n.instrument == "drums");
    let length = reference[0].len();
    let target = features(&reference, RATE, drums)?;
    let sizes: Vec<usize> = profile.chain.iter().flat_map(|p| &p.search).map(|s| s.values.len()).collect();
    let mut chain = Chain::new(profile)?;
    let mut random = Generator::new();
    let (mut seen, mut top, mut configured) = (BTreeSet::new(), Vec::<Candidate>::new(), None);
    for trial in 0..trials {
        let mut choice = proposal(top.first(), &sizes, trial, &mut random);
        // There may be fewer different settings than trials.
        for _ in 0..30 {
            if !seen.contains(&choice) {
                break;
            }
            choice = anywhere(&sizes, &mut random);
        }
        if !seen.insert(choice.clone()) {
            break;
        }
        let mut audio = chain.render(&choice, &notes, length as f64 / RATE as f64, None)?;
        ensure!((1..=2).contains(&audio.len()) && audio.iter().all(|c| c.len() >= length), "プラグインが必要な長さのモノラル／ステレオ音声を返しませんでした");
        audio.iter_mut().for_each(|c| c.truncate(length));
        ensure!(audio.iter().flatten().all(|v| v.is_finite()), "プラグインの出力に有限でない値があります");
        let Some(loss) = compare(&target, &audio, drums)? else { continue };
        if trial == 0 {
            configured = Some(loss);
        }
        if top.len() < 3 || loss < top[2].loss {
            let id = format!("candidate-{trial}");
            let destination = folder.join(&id);
            fs::create_dir(&destination)?;
            chain.save(&destination)?;
            preview(&audio, &destination.join("preview.wav"))?;
            top.insert(top.partition_point(|c| c.loss <= loss), Candidate { id, loss, choice });
            for removed in top.drain(3.min(top.len())..) {
                fs::remove_dir_all(folder.join(removed.id))?;
            }
        }
        store::write_json(&folder.join("progress.json"), &json!({"completed_trials": trial + 1, "total_trials": trials}))?;
    }
    ensure!(!top.is_empty(), "音の出る設定がありません。初期state・サンプル・音域を確認してください");
    let candidates: Vec<Value> = top.iter().map(|c| json!({"id": c.id, "loss": c.loss, "choice": c.choice.iter().map(|v| v.map_or(-1, |v| v as i64)).collect::<Vec<_>>()})).collect();
    store::write_json(&folder.join("result.json"), &json!({
        "method": "local-vst-search-v1", "accuracy_verified": false,
        "metric": if drums { "multires-spectrum-drum-attacks-v1" } else { "multires-spectrum-envelope-v1" },
        "evaluated": seen.len(), "baseline_loss": configured, "candidates": candidates,
        "note": "lossは比較指標（小さいほど近い）です。類似率・精度の保証ではありません。",
    }))
}
/// Distance to the target, or `None` for silence: some valid settings mute an oscillator.
fn compare(target: &Features, audio: &[Vec<f32>], drums: bool) -> Result<Option<f64>> {
    match features(audio, RATE, drums) {
        Ok(found) => distance(target, &found).map(Some),
        Err(error) if error.is::<Invalid>() => Ok(None),
        Err(error) => Err(error),
    }
}
/// For listening, all candidates have about the same level.  This is not part of the comparison.
fn preview(audio: &[Vec<f32>], path: &Path) -> Result<()> {
    let samples = || audio.iter().flatten().map(|v| *v as f64);
    let level = (samples().map(|v| v * v).sum::<f64>() / samples().count() as f64).sqrt();
    let gain = (0.12 / level.max(1e-9)).min(0.95 / samples().fold(1e-9f64, |peak, v| peak.max(v.abs())));
    wav::write(path, RATE, &audio.iter().map(|c| c.iter().map(|v| v * gain as f32).collect()).collect::<Vec<_>>(), wav::Format::Pcm16)
}
