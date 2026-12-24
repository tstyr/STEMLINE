//! Direct against stem-first transcription on identical clips of licensed recordings.
//!
//! This measures the local pipeline; it never claims to beat a public web service.
use super::{Args, analyse, clip, file, matching::{Counts, MEASURES, add, describe, f1, pick, score}, notes, songs};
use crate::{dsp::wav::Reader, install::digest, json, model::{dump, music::Note, options::Options, parse}, store};
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};
use std::{collections::{BTreeMap, BTreeSet}, fs, path::Path};

pub fn main(args: Args) -> Result<()> {
    let (model, device) = (args.choice("model", &["small", "medium", "large"], "small")?, args.choice("device", &["auto", "cpu", "cuda"], "auto")?);
    let chunk: i64 = args.choice("chunk-seconds", &["0", "30", "60"], "0")?.parse()?;
    let experts = args.choice("experts", &["auto", "off", "only"], "off")?;
    let warm = args.choice("cache-mode", &["cold", "warm"], "cold")? == "warm";
    let common = json!({"model": model, "device": device, "use_cache": warm});
    let with = |more: Value| {
        let mut options = common.clone();
        options.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
        anyhow::Ok(dump(&parse::<Options>(options)?))
    };
    let mut settings = vec![("direct".to_owned(), with(json!({"mode": "direct"}))?)];
    for quality in args.choices("qualities", &["fast", "standard", "quality"], &["standard"])? {
        let options = with(json!({"separation_quality": quality, "refine_other": args.has("refine-other"), "accompaniment_auto": !args.has("legacy-accompaniment"),
            "experts": experts, "specialists": args.has("specialists"), "auto_select": args.has("auto-select"), "chunk_seconds": chunk}))?;
        settings.push((quality, options));
    }
    let report = benchmark(&args.path("")?, &args.path("output")?, &settings, &analyse)?;
    for (name, delta) in report["delta_vs_direct"].as_object().into_iter().flatten() {
        let value = |field: &str| delta[field].as_f64().unwrap_or(0.);
        println!("{name}: onset F1差 {:+.4}, offset F1差 {:+.4}, 時間差 {:+.2}s", value("onset_f1"), value("offset_f1"), value("seconds"));
    }
    Ok(())
}

/// Sums over all songs for one variant.
#[derive(Default)]
struct Total {
    counts: [Counts; MEASURES.len()],
    seconds: f64,
    parts: BTreeMap<String, [Counts; MEASURES.len()]>,
}

/// Run every variant of the `settings` on every song.  The first one is what the others are compared with.
fn benchmark(path: &Path, output: &Path, settings: &[(String, Value)], execute: &dyn Fn(&Path, &Value) -> Result<(Value, f64)>) -> Result<Value> {
    let manifest = store::read_json(path)?;
    let folder = path.parent().context("ファイルの場所が不正です")?;
    // Check everything before spending time on a model or writing partial results.
    let songs = songs(&manifest).context("重複しない音源IDを1件以上指定してください")?.iter().map(|song| {
        let or = |field: &str, default: Value| song.get(field).cloned().unwrap_or(default);
        let part = json!({"start": or("start", 0.into()), "duration": or("duration", 60.into()), "instruments": or("instruments", json!([]))});
        let options: Options = parse(part.clone())?;
        Ok((song["id"].as_str().unwrap_or_default(), file(folder, song, "audio")?, file(folder, song, "reference")?, part, options))
    }).collect::<Result<Vec<_>>>()?;
    ensure!(!fs::read_dir(output).is_ok_and(|mut files| files.next().is_some()), "出力先は空のディレクトリを指定してください（過去の計測を上書きしません）");
    fs::create_dir_all(output)?;
    let mut rows: Vec<Value> = Vec::new();
    let mut totals: Vec<Total> = settings.iter().map(|_| Total::default()).collect();
    for (index, (id, original, midi, part, Options { start, duration, .. })) in songs.into_iter().enumerate() {
        let folder = output.join(format!("{index:03}"));
        fs::create_dir(&folder)?;
        // All variants read exactly the same samples.
        let audio = folder.join("clip.wav");
        clip(&original, &audio, Some((start, duration)))?;
        let duration = Reader::open(&audio).map(|a| a.frames as f64 / a.rate as f64)?;
        let reference: Vec<Note> = notes(&midi)?.into_iter().filter(|n| n.end > start && n.start < start + duration)
            .map(|n| Note { start: (n.start - start).max(0.), end: (n.end - start).min(duration), ..n }).collect();
        ensure!(!reference.is_empty(), "{id}: 選択区間の正解MIDIが空です");
        let expected: Vec<&Note> = reference.iter().collect();
        let mut variants = Map::new();
        for ((name, options), total) in settings.iter().zip(&mut totals) {
            let folder = folder.join(name);
            fs::create_dir(&folder)?;
            fs::copy(&audio, folder.join("audio.wav"))?;
            let mut options = options.clone();
            (options["start"], options["duration"], options["instruments"]) = (part["start"].clone(), duration.into(), part["instruments"].clone());
            let prime = if options["use_cache"] == true { Some(execute(&folder, &options)?.1) } else { None };
            let (mut result, seconds) = execute(&folder, &options)?;
            let chosen = result["default_candidate"].as_str().unwrap_or("direct").to_owned();
            let predicted: Vec<Note> = serde_json::from_value(result["candidates"][chosen]["notes"].take()).context("採譜結果の形式が不正です")?;
            let predicted: Vec<Note> = predicted.into_iter().filter(|n| (0. ..duration).contains(&n.start) && n.end > n.start).map(|n| Note { end: n.end.min(duration), ..n }).collect();
            let found: Vec<&Note> = predicted.iter().collect();
            let counts = score(&expected, &found);
            total.counts.iter_mut().zip(counts).for_each(|(total, counts)| add(total, counts));
            total.seconds += seconds;
            let mut parts = Map::new();
            for instrument in expected.iter().chain(&found).map(|n| &*n.instrument).collect::<BTreeSet<_>>() {
                let counts = score(&pick(&expected, instrument), &pick(&found, instrument));
                total.parts.entry(instrument.into()).or_default().iter_mut().zip(counts).for_each(|(total, counts)| add(total, counts));
                parts.insert(instrument.into(), describe(counts).into());
            }
            variants.insert(name.clone(), json!({"metrics": describe(counts), "by_instrument": parts, "seconds": seconds, "real_time_factor": seconds / duration,
                "prime_seconds": prime, "options": options, "cache_hits": result["cache"]["hits"].as_u64().unwrap_or(0), "runtime": result["runtime"],
                "resources": result["resources"], "recovery_events": result["recovery_events"].as_array().cloned().unwrap_or_default(), "cache_revision": result["cache"]["revision"]}));
        }
        rows.push(json!({"id": id, "audio_sha256": digest(&original)?, "clip_sha256": digest(&audio)?, "reference_sha256": digest(&midi)?, "duration": duration, "variants": variants}));
        // Keep finished measurements if a later song fails.
        fs::write(output.join("measurements.json"), json::pretty(&rows.clone().into(), 2))?;
    }
    let mut aggregate = Map::new();
    for ((name, _), total) in settings.iter().zip(&totals) {
        let mut entry = describe(total.counts);
        entry.insert("seconds".into(), total.seconds.into());
        entry.insert("by_instrument".into(), total.parts.iter().map(|(name, counts)| (name.clone(), Value::from(describe(*counts)))).collect::<Map<_, _>>().into());
        aggregate.insert(name.clone(), entry.into());
    }
    let [direct, others @ ..] = &totals[..] else { unreachable!("there is always a variant to compare with") };
    let deltas: Map<String, Value> = settings[1..].iter().zip(others).map(|((name, _), total)| {
        let gain = |measure: usize| f1(total.counts[measure]) - f1(direct.counts[measure]);
        (name.clone(), json!({"onset_f1": gain(0), "offset_f1": gain(2), "seconds": total.seconds - direct.seconds}))
    }).collect();
    let common = &settings[0].1;
    let report = json!({"kind": "local-pipeline-comparison", "dataset_kind": manifest["dataset_kind"].as_str().unwrap_or("unspecified"),
        "cache_mode": if common["use_cache"] == true { "warm" } else { "cold" }, "source_sha256": digest(&std::env::current_exe()?)?,
        "model": common["model"], "device": common["device"], "songs": rows, "aggregate": aggregate, "delta_vs_direct": deltas, "accuracy_improvement_verified": false,
        "limitations": ["実曲での優位性はデータセットと楽器別指標を確認して判断してください", "公開Webサービスとの比較・最終目標の達成判定ではありません", "初回取得やウォームアップも処理時間に影響します"]});
    fs::write(output.join("report.json"), json::pretty(&report, 2))?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dsp::wav, model::{music, timeline::Timeline}};
    use std::cell::RefCell;

    #[test]
    fn variants_hear_the_same_clip_and_are_scored_by_instrument() {
        let folder = tempfile::tempdir().unwrap();
        let at = |name: &str| folder.path().join(name);
        let tone: Vec<f32> = (0..88200).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        wav::write(&at("song.wav"), 44100, &[tone.clone(), tone], wav::Format::Pcm16).unwrap();
        let note: Note = parse(json!({"instrument": "voice", "pitch": 60, "start": 0.6, "end": 1.2})).unwrap();
        fs::write(at("truth.mid"), music::midi(&[note], &Timeline::default(), None)).unwrap();
        fs::write(at("songs.json"), json!({"dataset_kind": "synthetic-test-only", "songs": [{"id": "synthetic", "audio": "song.wav", "reference": "truth.mid", "start": 0.5, "duration": 1}]}).to_string()).unwrap();
        let settings = ["direct", "separated"].map(|mode| (mode.to_owned(), dump(&Options { mode: mode.into(), use_cache: false, ..Options::default() })));
        let heard = RefCell::new(Vec::new());
        let engine = |folder: &Path, options: &Value| {
            heard.borrow_mut().push(fs::read(folder.join("audio.wav"))?);
            let notes = if options["mode"] == "direct" { json!([]) } else { json!([{"instrument": "voice", "pitch": 60, "start": 0.1, "end": 0.7, "velocity": 80}]) };
            Ok((json!({"candidates": {"test": {"notes": notes}}, "default_candidate": "test"}), 0.1))
        };
        let report = benchmark(&at("songs.json"), &at("out"), &settings, &engine).unwrap();
        let heard = heard.take();
        assert!(heard.len() == 2 && heard[0] == heard[1]);
        assert_eq!(report["songs"][0]["duration"], 1.);
        assert_eq!(report["delta_vs_direct"]["separated"]["onset_f1"], 1.);
        assert_eq!(report["aggregate"]["separated"]["by_instrument"]["voice"]["onset_offset_pitched"]["f1"], 1.);
        assert_eq!(report["accuracy_improvement_verified"], false);
        assert!(at("out/report.json").is_file());
        let again = benchmark(&at("songs.json"), &at("out"), &settings, &engine).unwrap_err();
        assert!(again.to_string().starts_with("出力先は空"));
    }
}
