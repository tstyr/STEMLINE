//! New transcriptions of a section, reviewed before they replace notes, with conflict detection and undo.
use super::{Body, Error, Reply, answer, blocking, budget, created, jobs::{add, detail, probe, working}, refuse, remote, studio::Child};
use crate::{dsp::{resample, wav::{Format, Reader, Writer}}, install::hex, json, model::{Checked, Invalid, Model, dump, lax, limit, music::{self, Note}, one_of, options::{Options, experts_cover}, parse, require, within, yes}, store::{self, Job}};
use anyhow::{Context, ensure};
use axum::{Router, extract::Path, routing::post};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub fn routes() -> Router {
    Router::new()
        .route("/api/jobs/{id}/notes/retranscribe", post(retranscribe))
        .route("/api/jobs/{id}/notes/preview-merge", post(preview))
        .route("/api/jobs/{id}/notes/merge", post(merge))
        .route("/api/jobs/{id}/notes/undo-merge", post(undo))
}

/// Identity of a list of notes as stored; earlier versions wrote the same.
fn fingerprint(notes: &Value) -> String {
    hex(&Sha256::digest(json::python(notes, json::Style { sorted: true, ascii: false, compact: true })))
}

/// Copy a section of an analysis as input for a new one and return its length.
pub fn crop(source: &std::path::Path, target: &std::path::Path, start: f64, end: f64) -> anyhow::Result<f64> {
    let mut source = Reader::open(source)?;
    let frames = |seconds: f64| (seconds * source.rate as f64).round_ties_even() as usize;
    let (first, count) = (frames(start), frames(end - start));
    ensure!(first <= source.frames, "区間が音声の外にあります");
    let (mut audio, mut rate, mut channels) = (source.read(first, count)?, source.rate, source.channels);
    if (rate, channels) == (22050, 1) {
        // Demos of version 0.3 have this form; everything else expects stereo at 44.1 kHz.
        // Steps are rounded down, as libsndfile does, to get the same section as before.
        audio = resample::poly(&audio, 2, 1).into_iter().map(|v| (v * 32768.).floor() / 32768.).flat_map(|v| [v, v]).collect();
        (rate, channels) = (44100, 2);
    }
    let mut writer = Writer::create(target, rate, channels, Format::Pcm16)?;
    writer.write(&audio)?;
    writer.finish()?;
    Ok((audio.len() / channels) as f64 / rate as f64)
}
/// Refuse a new job while three are waiting.
pub fn room() -> Result<(), Error> {
    let waiting: i64 = store::db()?.query_row("SELECT COUNT(*) FROM jobs WHERE status IN ('running','queued')", [], |r| r.get(0))?;
    if waiting >= 3 { Err(refuse(429, "処理待ちが3件あります")) } else { Ok(()) }
}

#[derive(Serialize, Deserialize)]
struct Request {
    #[serde(deserialize_with = "lax")]
    start: f64,
    #[serde(deserialize_with = "lax")]
    end: f64,
    instruments: Vec<String>,
    #[serde(default = "small")]
    model: String,
    #[serde(default = "separated")]
    mode: String,
    #[serde(default = "standard")]
    separation_quality: String,
    #[serde(default, deserialize_with = "lax")]
    refine_other: bool,
    #[serde(default = "yes", deserialize_with = "lax")]
    memory_safe: bool,
    #[serde(default = "yes", deserialize_with = "lax")]
    skip_silence: bool,
    #[serde(default = "quiet", deserialize_with = "lax")]
    silence_db: f64,
    #[serde(default = "auto")]
    device: String,
    #[serde(default = "local")]
    backend: String,
    #[serde(default, deserialize_with = "lax")]
    remote_consent: bool,
    #[serde(default, deserialize_with = "lax")]
    remote_hourly_usd: f64,
    #[serde(default = "minutes", deserialize_with = "lax")]
    remote_estimated_seconds: i64,
    #[serde(default = "hour", deserialize_with = "lax")]
    remote_max_seconds: i64,
}
fn small() -> String { "small".into() }
fn separated() -> String { "separated".into() }
fn standard() -> String { "standard".into() }
fn quiet() -> f64 { -80. }
fn auto() -> String { "auto".into() }
fn local() -> String { "local".into() }
fn minutes() -> i64 { 300 }
fn hour() -> i64 { 3600 }
impl Model for Request {
    fn check(&mut self) -> Checked {
        within(self.start, 0. ..=1200., "start")?;
        limit(self.end > 0. && self.end <= 1200., "end")?;
        limit((1..=35).contains(&self.instruments.len()), "instruments")?;
        one_of(&self.model, &["small", "medium", "large"], "model")?;
        one_of(&self.mode, &["separated", "direct", "compare"], "mode")?;
        one_of(&self.separation_quality, &["fast", "standard", "quality"], "separation_quality")?;
        within(self.silence_db, -120. ..=-40., "silence_db")?;
        one_of(&self.device, &["auto", "cpu", "cuda"], "device")?;
        one_of(&self.backend, &["local", "runpod", "http"], "backend")?;
        within(self.remote_hourly_usd, 0. ..=100., "remote_hourly_usd")?;
        limit((1..=3600).contains(&self.remote_estimated_seconds), "remote_estimated_seconds")?;
        limit((60..=3600).contains(&self.remote_max_seconds), "remote_max_seconds")?;
        let names: BTreeSet<&String> = self.instruments.iter().collect();
        require(self.end - self.start >= 0.1 && names.len() == self.instruments.len() && names.iter().all(|i| music::is_instrument(i)), "区間と楽器の指定を確認してください")
    }
}

fn section_options(parent: &Value, request: &Request) -> Result<Options, Invalid> {
    let mut options = parent.clone();
    let section = dump(request);
    for (name, value) in section.as_object().into_iter().flatten() {
        options[name] = value.clone();
    }
    // The section may ask for something that the dedicated models alone cannot do.
    if options["experts"] == "only" && (request.backend != "local" || !experts_cover(&request.instruments)) {
        options["experts"] = "auto".into();
    }
    let start = parent["start"].as_f64().unwrap_or(0.) + request.start;
    for (name, value) in [("task", json!("midi")), ("specialists", json!(false)), ("auto_select", json!(false)), ("start", json!(start)), ("duration", json!(request.end - request.start))] {
        options[name] = value;
    }
    parse(options)
}
fn preflight(options: &Options) -> Result<(), Error> {
    if !options.is_local() {
        if !options.remote_consent {
            return Err(refuse(422, "区間の外部送信・新規課金を確認してください"));
        }
        remote::configuration(&options.backend).map_err(|e| refuse(503, e.to_string()))?;
        return if options.duration > 300. { Err(refuse(422, "外部GPUの区間は300秒までです")) } else { Ok(()) };
    }
    let info = probe(false);
    let (only, gpu) = (options.experts == "only", info["device"] == "cuda");
    let problems = [
        (only && info["band_models"].as_array().is_none_or(Vec::is_empty), 503, "楽器専門モデルが未導入です"),
        (!only && info["engine_ready"] != true, 503, "採譜エンジンが未導入です"),
        (options.needs_stems() && info["demucs"] != true, 503, "音源分離エンジンが未導入です"),
        (options.device == "cuda" && !gpu, 422, "GPUを利用できません"),
        (options.model == "large" && !only && (options.device == "cpu" || options.device == "auto" && !gpu), 422, "largeには動作確認済みGPUが必要です"),
    ];
    problems.into_iter().find(|p| p.0).map_or(Ok(()), |(_, status, text)| Err(refuse(status, text)))
}
async fn retranscribe(Path(id): Path<String>, Body(body): Body<Request>) -> Reply {
    blocking(|| {
        let edit = store::EDIT.lock();
        let (job, data) = detail(&id)?;
        if job.status != "done" || body.end > job.duration {
            return Err(refuse(422, "完了した解析と、音声内の区間を指定してください"));
        }
        let options = section_options(&job.options, &body).map_err(|_| refuse(422, "再採譜の区間・開始位置・解析設定を確認してください"))?;
        preflight(&options)?;
        let mut options = dump(&options);
        options["retranscribe"] = json!({"parent": id, "start": body.start, "end": body.end, "instruments": body.instruments, "parent_fingerprint": fingerprint(&working(&data["result"], data.get("edited")))});
        drop(edit);
        let child = store::identifier();
        add(&child, |folder| {
            let duration = crop(&job.folder().join("audio.wav"), &folder.join("audio.wav"), body.start, body.end)?;
            store::write_json(&folder.join("options.json"), &options)?;
            budget::enqueue(&child, &format!("{} · 部分再採譜", job.name), &options, duration, job.demo)
        })?;
        created(json!({"id": child, "parent": id}))
    })
}

/// The result of taking over a section, before it is stored.
struct Plan {
    parent: Job,
    bpm: Value,
    before: Value,
    merged: Value,
    info: Value,
}
/// Tempo stored with edited notes.
fn tempo(edited: Option<&Value>) -> Value {
    edited.and_then(|e| e.get("bpm")).cloned().unwrap_or_else(|| 120.into())
}
fn prepare(id: &str, child: &str) -> Result<Plan, Error> {
    let ((parent, data), (child, new)) = (detail(id)?, detail(child)?);
    if parent.status != "done" || child.status != "done" {
        return Err(refuse(409, "元の曲と部分再採譜の完了を待ってください"));
    }
    let section = &child.options["retranscribe"];
    if section["parent"] != *id {
        return Err(refuse(422, "この曲の部分再採譜ではありません"));
    }
    let before = working(&data["result"], data.get("edited"));
    if section["parent_fingerprint"] != fingerprint(&before) {
        return Err(refuse(409, "再採譜の開始後に元の音符が変更されています。上書きを避けるため、反映を停止しました"));
    }
    let (merged, replaced, added) = merged(&before, &working(&new["result"], new.get("edited")), section)?;
    if merged.len() > 100_000 {
        return Err(refuse(422, "反映後のノート数が上限を超えます"));
    }
    let info = json!({"start": section["start"], "end": section["end"], "instruments": section["instruments"], "replaced_notes": replaced, "new_notes": added});
    Ok(Plan { parent, bpm: tempo(data.get("edited")), before, merged: merged.into(), info })
}
/// Notes with those of a section replaced, and how many were removed and added.
fn merged(before: &Value, new: &Value, section: &Value) -> anyhow::Result<(Vec<Value>, usize, usize)> {
    let (start, end) = section["start"].as_f64().zip(section["end"].as_f64()).context("区間がありません")?;
    let parts = section["instruments"].as_array().context("楽器がありません")?;
    let list = |notes: &Value| notes.as_array().cloned().context("ノートがありません");
    let time = |note: &Value, name: &str| note[name].as_f64().context("ノートの時刻がありません");
    let (mut merged, mut replaced, mut added) = (Vec::new(), 0, 0);
    for note in list(before)? {
        let (from, to) = (time(&note, "start")?, time(&note, "end")?);
        if !parts.contains(&note["instrument"]) || to <= start || from >= end {
            merged.push(note);
            continue;
        }
        replaced += 1;
        // Keep the parts of a held note outside the section.
        if from < start {
            let mut left = note.clone();
            left["end"] = start.into();
            merged.push(left);
        }
        if to > end {
            let mut right = note;
            right["start"] = end.into();
            if right["articulation"].is_object() {
                right["articulation"]["offset_seconds"] = (right["articulation"]["offset_seconds"].as_f64().unwrap_or(0.) + end - from).into();
            }
            merged.push(right);
        }
    }
    for mut note in list(new)? {
        let (from, to) = (time(&note, "start")?, time(&note, "end")?);
        if parts.contains(&note["instrument"]) && from < end - start {
            note["start"] = (from + start).into();
            note["end"] = end.min(to + start).into();
            merged.push(dump(&parse::<Note>(note)?));
            added += 1;
        }
    }
    let key = |note: &Value| (note["start"].as_f64().unwrap_or(0.), note["instrument"].as_str().unwrap_or("").to_owned(), note["pitch"].as_i64().unwrap_or(0));
    merged.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal));
    Ok((merged, replaced, added))
}

async fn preview(Path(id): Path<String>, Body(body): Body<Child>) -> Reply {
    blocking(|| {
        let _edit = store::EDIT.lock();
        let Plan { merged, mut info, .. } = prepare(&id, &body.child_id)?;
        info["merged_note_count"] = merged.as_array().map_or(0, Vec::len).into();
        info["note"] = "対象楽器・区間内の音符を置き換えます。境界をまたぐ音符は区間外の部分を残します。".into();
        answer(info)
    })
}
fn revisions(path: &std::path::Path) -> Result<Vec<Value>, Error> {
    Ok(store::read_optional(path)?.and_then(|v| v.as_array().cloned()).unwrap_or_default())
}
async fn merge(Path(id): Path<String>, Body(body): Body<Child>) -> Reply {
    blocking(|| {
        let _edit = store::EDIT.lock();
        let Plan { parent, bpm, before, merged, mut info } = prepare(&id, &body.child_id)?;
        let path = parent.folder().join("note_merges.json");
        let mut history = revisions(&path)?;
        if history.iter().any(|h| h["child"] == *body.child_id) {
            return Err(refuse(409, "この部分再採譜は反映済みです"));
        }
        let mut revision = json!({"child": body.child_id, "before": before, "after_fingerprint": fingerprint(&merged)});
        for (name, value) in info.as_object().into_iter().flatten() {
            revision[name] = value.clone();
        }
        history.push(revision);
        store::write_json(&path, &history[history.len().saturating_sub(10)..].to_vec())?;
        store::write_json(&parent.folder().join("edited.json"), &json!({"notes": merged, "bpm": bpm}))?;
        info["ok"] = true.into();
        answer(info)
    })
}
async fn undo(Path(id): Path<String>) -> Reply {
    blocking(|| {
        let _edit = store::EDIT.lock();
        let (job, data) = detail(&id)?;
        let path = job.folder().join("note_merges.json");
        let mut history = revisions(&path)?;
        let last = history.pop().ok_or_else(|| refuse(409, "取り消せる部分再採譜の反映がありません"))?;
        if last["after_fingerprint"] != fingerprint(&working(&data["result"], data.get("edited"))) {
            return Err(refuse(409, "反映後に音符が変更されています。編集を保護するため取り消せません"));
        }
        store::write_json(&path, &history)?;
        store::write_json(&job.folder().join("edited.json"), &json!({"notes": last["before"], "bpm": tempo(data.get("edited"))}))?;
        answer(json!({"ok": true}))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_is_copied_without_loss() {
        let folder = tempfile::tempdir().unwrap();
        let (source, target) = (folder.path().join("a.wav"), folder.path().join("b.wav"));
        let samples: Vec<f32> = (0..44100 * 2).map(|i| (i % 65536 - 32768) as f32 / 32768.).collect();
        let mut writer = Writer::create(&source, 44100, 2, Format::Pcm16).unwrap();
        writer.write(&samples).unwrap();
        writer.finish().unwrap();
        assert_eq!(crop(&source, &target, 0.25, 0.75).unwrap(), 0.5);
        let mut copy = Reader::open(&target).unwrap();
        assert_eq!(copy.read(0, 44100).unwrap(), samples[22050..66150]);
        // The end of the audio limits the section.
        assert_eq!(crop(&source, &target, 0.9, 1.5).unwrap(), 0.1);
        assert!(crop(&source, &target, 1.1, 1.5).is_err());
    }

    #[test]
    fn mono_audio_of_old_demos_becomes_stereo() {
        let folder = tempfile::tempdir().unwrap();
        let (source, target) = (folder.path().join("a.wav"), folder.path().join("b.wav"));
        let mut writer = Writer::create(&source, 22050, 1, Format::Pcm16).unwrap();
        writer.write(&(0..22050).map(|i| (i as f32 * 0.06).sin() * 0.5).collect::<Vec<_>>()).unwrap();
        writer.finish().unwrap();
        assert_eq!(crop(&source, &target, 0.5, 1.).unwrap(), 0.5);
        let mut copy = Reader::open(&target).unwrap();
        assert_eq!((copy.rate, copy.channels, copy.format), (44100, 2, Format::Pcm16));
        let samples = copy.read(0, 22050).unwrap();
        assert!(samples.chunks(2).enumerate().skip(200).take(20000).all(|(i, s)| s[0] == s[1] && (s[0] - ((11025. + i as f32 / 2.) * 0.06).sin() * 0.5).abs() < 0.003));
    }

    #[test]
    fn held_notes_keep_their_parts_outside_the_section() {
        let note = |instrument: &str, start: f64, end: f64| json!({"instrument": instrument, "pitch": 60, "start": start, "end": end, "velocity": 80});
        let mut bend = note("electric_bass", 0., 5.);
        bend["articulation"] = json!({"kind": "vibrato"});
        let section = json!({"start": 1., "end": 3., "instruments": ["electric_bass"]});
        let (merged, replaced, added) = merged(&json!([bend, note("voice", 1., 2.)]), &json!([note("electric_bass", 0.5, 9.), note("electric_bass", 2.5, 3.), note("voice", 0., 1.)]), &section).unwrap();
        let times: Vec<_> = merged.iter().map(|n| (n["instrument"].as_str().unwrap(), n["start"].as_f64().unwrap(), n["end"].as_f64().unwrap())).collect();
        assert_eq!(times, [("electric_bass", 0., 1.), ("voice", 1., 2.), ("electric_bass", 1.5, 3.), ("electric_bass", 3., 5.)]);
        assert_eq!((replaced, added, &merged[3]["articulation"]["offset_seconds"]), (1, 1, &json!(3.)));
    }

    #[test]
    fn sections_fall_back_from_dedicated_models() {
        let request = |more: Value| -> Request {
            let mut value = json!({"start": 2, "end": 5, "instruments": ["voice"]});
            value.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            parse(value).unwrap()
        };
        let parent = json!({"experts": "only", "instruments": ["drums"], "start": 10, "task": "both", "lyrics_mode": "align", "auto_select": true, "specialists": true});
        let options = section_options(&parent, &request(json!({}))).unwrap();
        assert_eq!((&*options.experts, options.start, options.duration, &*options.task, options.specialists, options.auto_select), ("auto", 12., 3., "midi", false, false));
        assert_eq!(section_options(&parent, &request(json!({"instruments": ["drums"]}))).unwrap().experts, "only");
        assert_eq!(section_options(&parent, &request(json!({"instruments": ["drums"], "backend": "http"}))).unwrap().experts, "auto");
        assert!(section_options(&json!({"start": 86399}), &request(json!({}))).is_err());
    }
}
