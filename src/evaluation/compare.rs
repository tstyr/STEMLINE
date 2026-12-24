//! Notes of this program against MIDI files saved from the public web service.
use super::{Args, matching::{Counts, MEASURES, add, count, describe, f1, metrics, pick, score}, notes, songs};
use crate::{dsp::{pcg64::Generator, stats::{mean, quantile}}, json, model::music::Note, store};
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};
use std::{collections::{BTreeMap, BTreeSet}, fs, path::Path};

const SOURCES: [&str; 2] = ["baseline", "candidate"];
const SEED: u32 = 20261031;

pub fn main(args: Args) -> Result<()> {
    let output = if args.has("output") { args.path("output")? } else { std::path::absolute("report.json")? };
    let report = evaluate(&args.path("")?, 10000)?;
    fs::write(&output, json::pretty(&report, 2))?;
    println!("onset micro F1差: {:+.4}", report["onset_micro_f1_gain"].as_f64().unwrap_or(0.));
    println!("自動指標ゲート: {}", if report["automatic_metric_gate_pass"] == true { "合格" } else { "未達" });
    println!("レポート: {}", output.display());
    Ok(())
}

/// Range that holds 95 % of the mean gains if the songs are drawn again at random.
fn interval(gains: &[f64], samples: usize) -> [f64; 2] {
    // `numpy.random.default_rng(SEED)`
    let mut random = Generator::with(0xc234714d5769893fbcb259c6c56c13df, 0x962c7f461f377f3bd6bce745303f9b7d);
    let means: Vec<f64> = (0..samples).map(|_| mean(&gains.iter().map(|_| gains[random.below(gains.len())]).collect::<Vec<_>>())).collect();
    [quantile(&means, 0.025), quantile(&means, 0.975)]
}

fn evaluate(path: &Path, samples: usize) -> Result<Value> {
    let manifest = store::read_json(path)?;
    let folder = path.parent().context("ファイルの場所が不正です")?;
    let songs = songs(&manifest).context("音源IDを重複のないリストで指定してください")?;
    let mut totals = [[[0; 3]; MEASURES.len()]; 2];
    // Counts of both sources, and the number of songs in which the instrument is expected.
    let mut parts: BTreeMap<String, ([Counts; 2], usize)> = BTreeMap::new();
    let (mut rows, mut deltas) = (Vec::new(), Vec::new());
    for song in songs {
        let read = |field: &str| notes(&super::file(folder, song, field)?);
        let reference = read("reference")?;
        ensure!(!reference.is_empty(), "正解MIDIが空です: {}", song["id"].as_str().unwrap_or_default());
        let expected: Vec<&Note> = reference.iter().collect();
        let instruments: BTreeSet<&str> = reference.iter().map(|n| &*n.instrument).collect();
        for name in &instruments {
            parts.entry(name.to_string()).or_default().1 += 1;
        }
        let mut row = json!({"id": song["id"], "audio_sha256": song["audio_sha256"]});
        let mut quality = [0.; 2];
        for (side, source) in SOURCES.into_iter().enumerate() {
            let predicted = read(source)?;
            let found: Vec<&Note> = predicted.iter().collect();
            let counts = score(&expected, &found);
            totals[side].iter_mut().zip(counts).for_each(|(total, counts)| add(total, counts));
            quality[side] = f1(counts[0]);
            row[source] = describe(counts).into();
            for name in instruments.iter().copied().chain(found.iter().map(|n| &*n.instrument)).collect::<BTreeSet<_>>() {
                add(&mut parts.entry(name.into()).or_default().0[side], count(&pick(&expected, name), &pick(&found, name), true, false));
            }
        }
        rows.push(row);
        deltas.push(quality[1] - quality[0]);
    }
    let interval = interval(&deltas, samples);
    let regressions: Vec<&String> = parts.iter().filter(|(_, ([baseline, candidate], appearances))| {
        baseline[1] >= 100 && *appearances >= 3 && f1(*candidate) < f1(*baseline) - 0.02 - 1e-12
    }).map(|(name, _)| name).collect();
    let [[before, _, before_ends], [after, _, after_ends]] = totals.map(|counts| counts.map(f1));
    let gain = after - before;
    let ends_kept = after_ends >= before_ends;
    let web = manifest["baseline"]["source"].as_str().is_some_and(|s| s.trim_end_matches('/') == "https://muscriptor.kyutai.org");
    let automatic = manifest["candidate"]["kind"] == "automatic";
    let enough = songs.len() >= 20;
    let pass = gain >= 0.03 - 1e-12 && interval[0] > 0. && ends_kept && regressions.is_empty() && automatic && web && enough;
    let by_source = |counts: [Counts; 2]| -> Map<String, Value> { SOURCES.iter().zip(counts).map(|(name, counts)| (name.to_string(), metrics(counts))).collect() };
    let aggregate: Map<String, Value> = SOURCES.iter().zip(totals).map(|(name, counts)| (name.to_string(), describe(counts).into())).collect();
    let by_instrument: Map<String, Value> = parts.iter().map(|(name, (counts, _))| (name.clone(), by_source(*counts).into())).collect();
    Ok(json!({"goal": "MuScriptor公開Webサービスの採譜精度を超える", "song_count": songs.len(),
        "baseline_metadata": manifest["baseline"], "candidate_metadata": manifest["candidate"],
        "aggregate": aggregate, "by_instrument": by_instrument, "songs": rows,
        "onset_micro_f1_gain": gain, "paired_song_f1_delta_mean": mean(&deltas), "paired_song_f1_delta_95ci": interval, "bootstrap_seed": SEED,
        "large_regressions": regressions, "offset_non_regression": ends_kept, "minimum_20_test_songs": enough,
        "automatic_output_declared": automatic, "public_web_baseline_declared": web, "automatic_metric_gate_pass": pass,
        "final_goal_achieved": false,
        "limitations": ["公開Webサービス出力の出所と音源分割は利用者の記録に依存します", "編集時間と処理PCの実機試験は別途必要です", "CC64のペダル効果は展開しません"]}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{music::midi, parse, timeline::Timeline};

    #[test]
    fn the_interval_repeats_numpy() {
        let gains: Vec<f64> = (0..9).map(|i| (i * i) as f64 * 0.013 - 0.7).collect();
        assert_eq!(interval(&gains, 500), [-0.5844444444444444, -0.20405000000000043]);
    }

    #[test]
    fn a_synthetic_success_is_not_the_goal() {
        let folder = tempfile::tempdir().unwrap();
        for (name, pitch) in [("truth.mid", 60), ("bad.mid", 70)] {
            let note: Note = parse(json!({"instrument": "acoustic_piano", "pitch": pitch, "start": 0.5, "end": 1.5})).unwrap();
            fs::write(folder.path().join(name), midi(&[note], &Timeline::default(), None)).unwrap();
        }
        let songs: Vec<Value> = (0..3).map(|i| json!({"id": format!("synthetic-{i}"), "reference": "truth.mid", "baseline": "bad.mid", "candidate": "truth.mid"})).collect();
        let manifest = json!({"baseline": {"source": "https://muscriptor.kyutai.org/"}, "candidate": {"kind": "automatic"}, "songs": songs});
        let path = folder.path().join("songs.json");
        fs::write(&path, manifest.to_string()).unwrap();
        let report = evaluate(&path, 100).unwrap();
        assert_eq!((&report["onset_micro_f1_gain"], &report["paired_song_f1_delta_95ci"]), (&json!(1.), &json!([1., 1.])));
        assert!(report["public_web_baseline_declared"] == true && report["automatic_output_declared"] == true);
        // Fewer than 20 songs.
        assert!(report["automatic_metric_gate_pass"] == false && report["final_goal_achieved"] == false);
    }
}
