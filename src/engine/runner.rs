//! The stages of an analysis: separation, transcription candidates, and lyrics.
use super::{activity::{Activity, analyze}, cache::Cache, checkpoint::{Engine, Settings, Task, sort}, device, emit, experts, resources::{self, ensure, plan, snapshot}, save, saved};
use crate::{dsp::wav, install::digest, karaoke, lyrics, model::{music::{self, Note}, options::Options}, models, nn::{self, Device}, paths, selection, separation::{self, Wanted}, specialists, store};
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::{cell::RefCell, collections::BTreeMap, path::Path};

const PIANO: [&str; 2] = ["acoustic_piano", "electric_piano"];
const GUITAR: [&str; 3] = ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"];
const BASS: [&str; 2] = ["acoustic_bass", "electric_bass"];

/// Instruments expected in each separated part.
fn group(stem: &str) -> Vec<&'static str> {
    let other = || music::instruments().filter(|n| !["voice", "drums"].contains(n) && !BASS.contains(n));
    match stem {
        "vocals" => vec!["voice"],
        "drums" => vec!["drums"],
        "bass" => BASS.to_vec(),
        "piano" => PIANO.to_vec(),
        "guitar" => GUITAR.to_vec(),
        "accompaniment" => other().filter(|n| !PIANO.contains(n) && !GUITAR.contains(n)).collect(),
        _ => other().collect(),
    }
}

struct Run<'a> {
    folder: &'a Path,
    options: &'a Options,
    device: &'a Device,
    cache: &'a Cache,
    plan: &'a Value,
    events: RefCell<Vec<Value>>,
    report: RefCell<Value>,
}
impl Run<'_> {
    /// Note memory use after a stage.
    fn observe(&self, stage: &str) -> Result<()> {
        let mut entry = snapshot(Some(self.device));
        (entry["stage"], entry["time"]) = (stage.into(), store::now().into());
        let mut report = self.report.borrow_mut();
        report["observations"].as_array_mut().unwrap().push(entry);
        store::write_json(&self.folder.join("resources.json"), &*report)
    }
    fn device_name(&self) -> &'static str {
        if self.device.is_gpu() { "cuda" } else { "cpu" }
    }
}

pub fn run(folder: &Path, stored: &Value) -> Result<()> {
    if stored["task"] == "karaoke" {
        return karaoke::audio::initial(folder, stored);
    }
    let options = &Options::stored(stored);
    let duration = wav::Reader::open(&folder.join("audio.wav")).map(|a| a.frames as f64 / a.rate as f64)?;
    let device = &device(&options.device)?;
    let plan = &plan(duration, options, &snapshot(Some(device)), resources::free_disk(folder));
    let cache = &Cache::new(folder, options.use_cache)?;
    let run = Run { folder, options, device, cache, plan, events: RefCell::default(), report: RefCell::new(json!({"plan": plan, "observations": []})) };
    run.observe("開始前")?;
    ensure(plan)?;
    if options.wants_midi() && !device.is_gpu() && options.model == "large" && options.experts != "only" {
        bail!("largeのCPU実行は無効です");
    }
    nn::load(&paths::runtime()).context("推論エンジンが未導入です。scripts/Install-Engine.ps1 を実行してください")?;
    let lyrics_wanted = matches!(&*options.task, "lyrics" | "both");
    let mut result = match saved(folder, stored) {
        Some(result) => {
            emit(0.75, "保存済みの採譜を復元しました");
            result
        }
        None => {
            let result = run.notes()?;
            if options.wants_midi() && lyrics_wanted {
                save(folder, stored, &result)?;
            }
            result
        }
    };
    if lyrics_wanted {
        let settings: Map<String, Value> = stored.as_object().into_iter().flatten().filter(|(name, _)| name.starts_with("lyrics_")).map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut settings = json!({"options": settings, "clip_start": stored["start"], "device": run.device_name()});
        if options.lyrics_source == "vocals" {
            settings["vocals_sha256"] = digest(&folder.join("stem_vocals.wav"))?.into();
        }
        let found = match cache.get("lyrics", &settings) {
            Some(found) => found,
            None => {
                let found = lyrics::extract(folder, stored, device, &mut |done, stage| emit(0.76 + 0.22 * done, stage))?;
                cache.put("lyrics", &settings, &found)?;
                found
            }
        };
        result["lyrics"] = found;
    }
    emit(0.98, "解析結果を保存しています");
    let chunk = &plan["effective_chunk_seconds"];
    result["cache"] = json!({"hits": cache.hits.get(), "audio_sha256": cache.audio, "revision": Cache::revision(), "chunk_seconds": chunk, "requested_chunk_seconds": options.chunk_seconds});
    let mut warnings: Vec<Value> = Vec::new();
    if *chunk != 0 {
        warnings.push("区間再開モードは5秒の重複を設けますが、境界をまたぐ長い音の精度は別途確認が必要です。".into());
    }
    warnings.extend(result["recovery_events"].as_array().into_iter().flatten().filter(|e| e["kind"] == "expert_failed").map(|e| e["message"].clone()));
    result["warnings"] = warnings.into();
    run.observe("完了")?;
    result["resources"] = run.report.take();
    store::write_json(&folder.join("result.json"), &result)?;
    emit(1., "完了");
    Ok(())
}

impl Run<'_> {
    /// Separate `source` with a named model, or reuse an earlier separation.
    fn separate(&self, stage: &str, source: &str, model: &str, wanted: Wanted, names: &[&str], label: &str, (begin, end): (f64, f64)) -> Result<Vec<String>> {
        let mut settings = separation::Settings::preset(&self.options.separation_quality, Some(model));
        settings.window_seconds = self.plan["separation_window_seconds"].as_u64().unwrap_or(0) as usize;
        let source = self.folder.join(source);
        let key = json!({"device": self.device_name(), "settings": settings, "input_sha256": digest(&source)?});
        if let Some(names) = self.cache.restore_stems(stage, &key, names) {
            return Ok(names);
        }
        let weights = models::separation(model, |text| { emit(begin, text); Ok(()) })?;
        let names = separation::separate(&source, self.folder, &weights, self.device, &settings, wanted, |(start, stop, duration, index, total)| {
            emit(begin + (end - begin) * start / duration, &format!("{label} · 区間 {index}/{total}（{start:.0}〜{stop:.1}秒）"));
            Ok(())
        })?;
        self.cache.save_stems(stage, &key, &names)?;
        Ok(names)
    }

    fn notes(&self) -> Result<Value> {
        let (options, folder) = (self.options, self.folder);
        let (midi, need_stems) = (options.wants_midi(), options.needs_stems());
        let chosen = |name: &str| options.instruments.is_empty() || options.instruments.iter().any(|i| i == name);
        let mut stems: Vec<String> = Vec::new();
        if need_stems {
            emit(0.03, "音源分離・キャッシュを確認しています");
            stems = self.separate("stems", "audio.wav", "htdemucs", Wanted::All, &["vocals", "bass", "drums", "other"], "4パート分離", (0.03, 0.12))?;
        }
        self.observe("4パート分離後")?;
        let audible = |stem: &str| -> Result<bool> { Ok(!options.skip_silence || !analyze(&folder.join(format!("stem_{stem}.wav")), options.silence_db)?.silent) };
        let refined = midi && options.refine_other && group("other").into_iter().any(chosen) && audible("other")?;
        if refined {
            emit(0.12, "伴奏をピアノ・ギター・残りの伴奏に追加分離しています");
            stems.extend(self.separate("refined-stems", "stem_other.wav", "htdemucs_6s", Wanted::Refined, &["piano", "guitar", "accompaniment"], "伴奏の追加分離", (0.12, 0.2))?);
        }
        // A refined accompaniment replaces the undivided one.
        let used = |stem: &str| !(refined && stem == "other");
        let mut activity = BTreeMap::<String, Activity>::new();
        if options.skip_silence {
            for stem in &stems {
                activity.insert(stem.clone(), analyze(&folder.join(format!("stem_{stem}.wav")), options.silence_db)?);
            }
        }
        let silent = |stem: &str| activity.get(stem).is_some_and(|a| a.silent);
        let mut candidates = Map::new();
        if midi {
            candidates = self.candidates(&stems, &used, &activity, &silent, &chosen, refined)?;
        } else {
            candidates.insert("direct".into(), json!({"label": "歌詞のみ", "notes": []}));
        }
        let direct = options.mode == "direct";
        let order = if direct { ["auto", "direct", "band", "separated"] } else { ["auto", "band", "separated", "direct"] };
        let default = order.into_iter().find(|name| candidates.contains_key(*name)).context("採譜候補がありません")?;
        let separation = need_stems.then(|| {
            let mut settings = json!(separation::Settings::preset(&options.separation_quality, None));
            settings["window_seconds"] = self.plan["separation_window_seconds"].clone();
            settings["refine_other"] = options.refine_other.into();
            settings
        });
        Ok(json!({"candidates": candidates, "default_candidate": default, "device": self.device_name(), "model": if midi { &*options.model } else { "none" }, "stems": stems,
            "separation": separation, "activity": activity, "runtime": self.runtime(), "recovery_events": *self.events.borrow(),
            "note": "伴奏の楽器を自動判別してから振り分けます。分離候補と原曲候補の優劣は音源で変わるため、比較モードも確認してください。"}))
    }
    fn runtime(&self) -> Value {
        let gpu = if let Device::Gpu(adapter) = self.device { json!(adapter.name) } else { Value::Null };
        json!({"device": self.device_name(), "gpu": gpu, "engine": crate::install::RUNTIME, "version": env!("CARGO_PKG_VERSION")})
    }

    fn candidates(&self, stems: &[String], used: &dyn Fn(&str) -> bool, activity: &BTreeMap<String, Activity>, silent: &dyn Fn(&str) -> bool, chosen: &dyn Fn(&str) -> bool, refined: bool) -> Result<Map<String, Value>> {
        let (options, folder, cache) = (self.options, self.folder, self.cache);
        let only = options.experts == "only";
        let weights = if only { Default::default() } else {
            let mut shown = 0;
            models::notes(&options.model, |done, total| {
                let percent = done * 100 / total.max(1);
                if percent != shown {
                    shown = percent;
                    emit(0.2, &format!("採譜モデル {} を取得しています · {percent}%", options.model));
                }
                Ok(())
            })?
        };
        let runtime = if only { Value::Null } else { json!({"model": options.model, "device": self.device_name(), "half": Engine::half(&weights), "weights": models::stamp(&weights)?}) };
        let engine = Engine {
            cache, device: self.device, weights, model: options.model.clone(), loaded: RefCell::new(None), events: &self.events,
            settings: Settings { runtime, chunk_seconds: self.plan["effective_chunk_seconds"].as_i64().unwrap_or(0), retry: options.memory_safe, skip_silence: options.skip_silence, silence_db: options.silence_db },
        };
        let mut out = Map::new();
        let mut candidate = |name: &str, label: &str, notes: &[Note]| { out.insert(name.into(), json!({"label": label, "notes": notes})); };
        let mut separated: Vec<Note> = Vec::new();
        if !stems.is_empty() && !only {
            let targets: Vec<(&String, Vec<String>)> = stems.iter().filter(|s| used(s) && !silent(s))
                .map(|s| (s, group(s).into_iter().filter(|n| chosen(n)).map(str::to_owned).collect::<Vec<_>>())).filter(|(_, instruments)| !instruments.is_empty()).collect();
            for (i, (stem, instruments)) in targets.iter().enumerate() {
                // A long list of instruments is a hint to the model, not just an output filter, and
                // can suppress guitars or invent parts.  Let it find the instruments first.
                let automatic = options.accompaniment_auto && matches!(&***stem, "other" | "accompaniment") && options.instruments.is_empty();
                let at = |i: usize| 0.21 + i as f64 * 0.29 / targets.len() as f64;
                let notes = engine.transcribe(&Task { path: &folder.join(format!("stem_{stem}.wav")), instruments: if automatic { &[] } else { instruments }, stage: &format!("{stem}の採譜"), begin: at(i), end: at(i + 1), activity: activity.get(*stem) })?;
                separated.extend(notes.into_iter().filter(|n| instruments.contains(&n.instrument)));
                self.observe(&format!("{stem}採譜後"))?;
            }
            sort(&mut separated);
            candidate("separated", "音源分離後に採譜", &separated);
            if options.specialists {
                let piano: Vec<String> = PIANO.into_iter().filter(|n| chosen(n)).map(str::to_owned).collect();
                let stem = if refined { "piano" } else { "other" };
                if !piano.is_empty() && !silent(stem) {
                    let notes = engine.transcribe(&Task { path: &folder.join(format!("stem_{stem}.wav")), instruments: &piano, stage: "鍵盤の楽器指定採譜", begin: 0.5, end: 0.54, activity: None })?;
                    candidate("piano_focused", "鍵盤指定（実験的）", &notes);
                }
            }
        }
        let mut direct: Vec<Note> = Vec::new();
        if options.mode != "separated" && !only {
            direct = engine.transcribe(&Task { path: &folder.join("audio.wav"), instruments: &options.instruments, stage: "原曲の採譜", begin: 0.54, end: 0.67, activity: None })?;
            candidate("direct", "原曲から直接採譜（比較用）", &direct);
        }
        // Free the memory of the note model for the following ones.
        drop(engine);
        let both = options.mode == "compare" && !only;
        let mut results = experts::Results::new();
        if !stems.is_empty() && options.experts != "off" {
            results = experts::transcribe(folder, options, stems, cache, self.device, activity, (0.67, 0.68), only, &self.events)?;
            if only && results.is_empty() {
                bail!("指定した楽器に対応する専門モデルがありません。ベース・ドラムを含めるか、通常の採譜を選んでください");
            }
        }
        if !results.is_empty() || both {
            let base = if both { experts::combine(&direct, &separated, &[&GUITAR, &PIANO]) } else { separated };
            let label = match (only, both, results.is_empty()) {
                (true, ..) => "楽器専門モデルのみ",
                (_, true, false) => "分離・原曲・専門モデルを統合",
                (_, true, true) => "分離と原曲を統合",
                _ => "楽器専門モデルを統合",
            };
            candidate("band", label, &experts::merge(&base, &results));
            out["band"]["experts"] = results.keys().copied().collect();
            self.observe("専門モデル採譜後")?;
        }
        if options.specialists {
            emit(0.68, "ボーカル・ベース・ドラムの専門処理を比較しています");
            out.insert("specialist".into(), json!({"label": "専門DSP（実験的）", "notes": specialists::generate(folder, &options.instruments, cache, activity)?}));
        }
        if options.auto_select {
            emit(0.72, "採譜候補の一致と音源支持を確認しています");
            let baseline = ["band", "separated"].into_iter().find(|n| out.contains_key(*n)).unwrap_or("direct");
            let paths = stems.iter().filter(|s| used(s)).flat_map(|s| group(s).into_iter().map(move |i| (i.to_owned(), folder.join(format!("stem_{s}.wav"))))).collect();
            let chosen = selection::select(&out, &folder.join("audio.wav"), baseline, &paths, cache)?;
            out.insert("auto".into(), chosen);
        }
        Ok(out)
    }
}
