//! Analyses: creating, watching, editing and downloading them.
use super::{Archive, Body, Error, Form, MaybeBody, Reply, answer, attachment, blocking, budget, created, file, missing, queue, refuse, remote};
use crate::{engine, karaoke, media, model::{Checked, Invalid, Model, dump, lax, limit, lyrics::{FORMATS, Lyrics}, music::{self, Note, midi}, one_of, options::Options, parse, timeline::Timeline, within, yes}, models, store::{self, Job}};
use anyhow::{Context, Result};
use axum::{extract::{ConnectInfo, Multipart, Path, Query, Request}, http::HeaderMap, response::Response};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{collections::BTreeSet, fs, net::SocketAddr, sync::Mutex, time::{Duration, Instant}};

/// What this computer can run, kept for a minute.
pub fn probe(force: bool) -> Value {
    static CACHE: Mutex<Option<(Instant, Value)>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, value)) = cache.as_ref().filter(|(time, _)| !force && time.elapsed() < Duration::from_secs(60)) {
        return value.clone();
    }
    let value = engine::probe();
    *cache = Some((Instant::now(), value.clone()));
    value
}

pub async fn system(ConnectInfo(peer): ConnectInfo<SocketAddr>, headers: HeaderMap) -> Reply {
    let port = super::setup::port();
    blocking(|| answer(json!({
        "engine": probe(false), "instruments": music::instruments().map(|n| json!({"id": n, "label": music::label(n)})).collect::<Vec<_>>(),
        "providers": remote::providers(), "local_access": super::access::local(&headers, peer),
        "local_large": models::local_notes("large").is_some(), "karaoke_rmvpe": karaoke::pitch::installed().is_some(),
        "connection": {"scheme": format!("Tailscale Serve → 127.0.0.1:{port}"), "port": port}, "accuracy_verified": false,
    })))
}

pub async fn list() -> Reply {
    blocking(|| {
        let db = store::db()?;
        let mut rows = db.prepare("SELECT id,name,status,progress,stage,created,duration,demo FROM jobs ORDER BY created DESC LIMIT 100")?;
        let rows = rows.query_map([], |r| Ok(json!({
            "id": r.get::<_, String>(0)?, "name": r.get::<_, Option<String>>(1)?, "status": r.get::<_, String>(2)?, "progress": r.get::<_, Option<f64>>(3)?, "stage": r.get::<_, Option<String>>(4)?,
            "created": r.get::<_, f64>(5)?, "duration": r.get::<_, Option<f64>>(6)?, "demo": r.get::<_, Option<i64>>(7)?,
        })))?.collect::<Result<Vec<_>, _>>()?;
        answer(rows)
    })
}

/// A job with its results, as the browser sees it.
pub fn detail(id: &str) -> Result<(Job, Map<String, Value>), Error> {
    let job = Job::load(id)?.ok_or_else(missing)?;
    let mut out = job.to_json();
    let error = job.error.as_deref().unwrap_or("");
    if job.options["model"] == "large" && (error.contains("ModelDownloadError") || error.contains("large の取得権限")) {
        out.insert("model_access_error".into(), true.into());
        out.insert("error".into(), "large の取得権限がありません。mediumで再実行するか、Hugging Faceでlargeの利用条件を確認してください。".into());
    }
    let folder = job.folder();
    if job.status == "done" {
        let mut result = store::read_json(&folder.join("result.json"))?;
        // Older versions could name a default that was not there.
        let known = |name: &str| result["candidates"].get(name).is_some();
        if let Some(first) = result["candidates"].as_object().and_then(|c| c.keys().next()).filter(|_| !known(result["default_candidate"].as_str().unwrap_or("direct"))).cloned() {
            result["default_candidate"] = first.into();
        }
        out.insert("result".into(), result);
        for (name, path) in [("edited", "edited.json"), ("lyrics_edited", "lyrics_edited.json")] {
            if let Some(value) = store::read_optional(&folder.join(path))? {
                out.insert(name.into(), value);
            }
        }
    }
    let live = (job.status == "running").then_some(("live_roll", "live-roll.json"));
    for (name, path) in [("resources", "resources.json"), ("recovery", "recovery.json")].into_iter().chain(live) {
        // These are replaced while the job runs; a missed one only delays the display.
        if let Ok(Some(value)) = store::read_optional(&folder.join(path)) {
            out.insert(name.into(), value);
        }
    }
    if let Some(state) = remote::state(&folder)? {
        out.insert("remote".into(), json!({"provider": state["provider"], "id": state["id"], "status": state["status"]}));
    }
    Ok((job, out))
}
pub async fn show(Path(id): Path<String>) -> Reply {
    blocking(|| answer(detail(&id)?.1))
}

/// A finished analysis with the notes and lyrics the user currently works on.
pub struct Finished {
    pub job: Job,
    pub result: Value,
    pub notes: Vec<Note>,
    pub lyrics: Option<Lyrics>,
    pub timeline: Timeline,
}
pub fn finished(id: &str) -> Result<Finished, Error> {
    let (job, mut data) = detail(id)?;
    if job.status != "done" {
        return Err(refuse(409, "解析の完了を待ってください"));
    }
    let result = data.remove("result").unwrap_or_default();
    let edited = data.remove("edited");
    let notes = notes(&working(&result, edited.as_ref()))?;
    let lyrics = data.remove("lyrics_edited").filter(|v| !v.is_null()).or_else(|| result.get("lyrics").cloned()).filter(|v| !v.is_null());
    let lyrics = lyrics.map(parse).transpose().map_err(anyhow::Error::from)?;
    let timeline = timeline(&job, edited.as_ref())?;
    Ok(Finished { job, result, notes, lyrics, timeline })
}
/// Edited notes, or those of the default candidate.
pub fn working(result: &Value, edited: Option<&Value>) -> Value {
    let default = result["default_candidate"].as_str().unwrap_or("direct");
    edited.and_then(|e| e.get("notes")).unwrap_or(&result["candidates"][default]["notes"]).clone()
}
pub fn notes(value: &Value) -> Result<Vec<Note>, Error> {
    value.as_array().context("ノートがありません")?.iter().map(|n| Ok(parse(n.clone()).map_err(anyhow::Error::from)?)).collect()
}
pub fn timeline(job: &Job, edited: Option<&Value>) -> Result<Timeline, Error> {
    Ok(match store::read_optional(&job.folder().join("timeline.json"))? {
        Some(value) => parse(value).map_err(anyhow::Error::from)?,
        None => Timeline { bpm: tempo(edited), ..Timeline::default() },
    })
}
fn tempo(edited: Option<&Value>) -> f64 {
    edited.and_then(|e| e["bpm"].as_f64()).unwrap_or(120.)
}

/// Whether this computer can run `options` right now.
pub fn preflight(options: &Options, band: &str, engine: &str, separation: &str) -> Result<(), Error> {
    let info = probe(false);
    let (midi, only) = (options.wants_midi(), options.experts == "only");
    let gpu = info["device"] == "cuda";
    if midi && only && info["band_models"].as_array().is_none_or(Vec::is_empty) {
        return Err(refuse(503, band));
    }
    if midi && !only && info["engine_ready"] != true {
        return Err(refuse(503, engine));
    }
    if matches!(&*options.task, "lyrics" | "both") && info["lyrics"] != true {
        return Err(refuse(503, "歌詞エンジンが未導入です。Install-Engine.ps1 -WithLyrics を実行してください"));
    }
    if options.needs_stems() && info["demucs"] != true {
        return Err(refuse(503, separation));
    }
    if options.task != "karaoke" && options.device == "cuda" && !gpu {
        return Err(refuse(422, "GPUを利用できません。CPUまたは自動を選択してください"));
    }
    if midi && options.model == "large" && !only && (options.device == "cpu" || options.device == "auto" && !gpu) {
        return Err(refuse(422, "largeには動作確認済みGPUが必要です"));
    }
    Ok(())
}

pub async fn create(parts: Multipart) -> Reply {
    let mut form = Form::read(parts, media::LARGEST, media::TOO_LARGE).await?;
    let upload = form.take("file")?;
    let text = form.fields.remove("options").ok_or_else(|| Invalid::Shape("options: 必須です".into()))?;
    let range = form.fields.remove("analysis_range").unwrap_or_else(|| "segment".into());
    one_of(&range, &["segment", "full", "preview"], "analysis_range")?;
    let selected: Options = serde_json::from_str(&text).map_err(|e| Invalid::Shape(e.to_string())).and_then(parse)
        .map_err(|e| refuse(422, if let Invalid::Rule(text) = e { text } else { "解析設定を確認してください".into() }))?;
    blocking(|| {
        let full = range == "full";
        let longest = if selected.is_local() { 1200. } else { 300. };
        if range == "preview" && selected.duration > 60. {
            return Err(refuse(422, "プレビューは60秒以内にしてください"));
        }
        if selected.is_local() {
            preflight(&selected, "楽器専門モデルが未導入です。Install-Engine.ps1 -WithBandModels を実行してください", "採譜エンジンが未導入です。接続・設定タブを確認してください",
                "分離エンジンが未導入です。Install-Engine.ps1 -WithSeparation を実行してください")?;
        } else {
            if !selected.remote_consent {
                return Err(refuse(422, "外部GPUへ音声・入力歌詞を送信し、料金が発生することを確認してください"));
            }
            remote::configuration(&selected.backend).map_err(|e| refuse(503, e.to_string()))?;
            if !full && selected.duration > longest {
                return Err(refuse(422, "外部GPUは1回300秒以内で指定してください。音声サイズによってはさらに短縮が必要です"));
            }
        }
        let waiting: i64 = store::db()?.query_row("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')", [], |r| r.get(0))?;
        if waiting >= 3 {
            return Err(refuse(429, "解析待ちが3件あります。完了後に追加してください"));
        }
        let (name, _) = media::name(&upload)?;
        if selected.task == "karaoke" && selected.pitch_backend == "rmvpe" && karaoke::pitch::installed().is_none() {
            return Err(refuse(422, "RMVPE DirectMLを導入するか、YINを選択してください"));
        }
        let start = if full { 0. } else { selected.start };
        let id = store::identifier();
        add(&id, |folder| {
            media::normalize(upload.file.path(), &folder.join("audio.wav"), start, if full { longest + 1. } else { selected.duration })?;
            let duration = crate::dsp::wav::Reader::open(&folder.join("audio.wav")).map(|r| r.frames as f64 / r.rate as f64).unwrap_or(0.);
            if duration < 0.1 {
                return Err(refuse(422, "指定した区間に音声がありません"));
            }
            if full && duration > longest {
                return Err(refuse(422, format!("全曲解析は{}分までです。プレビューで区間を指定してください。", longest as i64 / 60)));
            }
            let mut options = dump(&selected);
            if selected.task == "karaoke" {
                let mut metadata = karaoke::catalog::track_metadata(upload.file.path(), &name);
                if full {
                    metadata.entry("duration").or_insert(duration.into());
                }
                options["karaoke_metadata"] = metadata.into();
            }
            options["start"] = start.into();
            options["duration"] = duration.into();
            store::write_json(&folder.join("options.json"), &options)?;
            budget::enqueue(&id, &name, &options, duration, false)
        })?;
        created(json!({"id": id}))
    })
}
/// Fill the folder of a new job, or remove it again.
pub fn add(id: &str, fill: impl FnOnce(&std::path::Path) -> Result<(), Error>) -> Result<(), Error> {
    let folder = store::folder(id);
    fs::create_dir(&folder)?;
    fill(&folder).inspect_err(|_| { let _ = fs::remove_dir_all(&folder); })
}

pub async fn cancel(Path(id): Path<String>) -> Reply {
    blocking(|| {
        let job = Job::load(&id)?.ok_or_else(missing)?;
        if !matches!(&*job.status, "running" | "queued") {
            return answer(json!({"ok": true}));
        }
        store::db()?.execute("UPDATE jobs SET status='cancelled', stage='中止しました' WHERE id=? AND status IN ('running','queued')", [&id])?;
        queue::stop(&id);
        if !job.is_local() {
            match remote::cancel(&job.folder(), job.options["backend"].as_str().unwrap_or("")) {
                Ok(true) => Job::update(&id, &[("stage", &"外部GPUで中止を確認しました")])?,
                Ok(false) if job.status == "running" => Job::update(&id, &[("stage", &"外部GPUの中止を要求中。サービス側も確認してください")])?,
                Ok(false) => (),
                Err(_) => Job::update(&id, &[("stage", &"中止要求の到達を確認できません"), ("error", &"サービス側で停止状況を確認してください。停止まで料金が発生する場合があります。")])?,
            }
        }
        answer(json!({"ok": true}))
    })
}

#[derive(Deserialize)]
pub struct Retry {
    #[serde(default = "yes", deserialize_with = "lax")]
    memory_safe: bool,
    #[serde(default = "half_minute", deserialize_with = "lax")]
    chunk_seconds: Option<i64>,
    #[serde(default)]
    model: Option<String>,
}
fn half_minute() -> Option<i64> {
    Some(30)
}
impl Model for Retry {
    fn check(&mut self) -> Checked {
        limit(self.memory_safe, "memory_safe")?;
        limit(self.chunk_seconds.is_none_or(|v| v == 30 || v == 60), "chunk_seconds")?;
        self.model.as_ref().map_or(Ok(()), |m| one_of(m, &["small", "medium", "large"], "model"))
    }
}
pub async fn retry(Path(id): Path<String>, MaybeBody(body): MaybeBody<Retry>) -> Reply {
    blocking(|| {
        let _edit = store::EDIT.lock();
        let job = Job::load(&id)?.ok_or_else(missing)?;
        let ended = |status: &str| matches!(status, "failed" | "cancelled" | "interrupted");
        let no = || refuse(409, "この解析は再実行できません");
        if !ended(&job.status) {
            return Err(no());
        }
        if body.is_some() && !job.is_local() {
            return Err(refuse(422, "外部GPUは送信済みのジョブを再確認します。設定変更による再送は行いません。"));
        }
        let mut options = job.options.clone();
        if let Some(body) = &body {
            options["memory_safe"] = true.into();
            if let Some(seconds) = body.chunk_seconds {
                options["chunk_seconds"] = seconds.into();
            }
            if let Some(model) = &body.model {
                options["model"] = model.clone().into();
            }
            options = dump(&parse::<Options>(options).map_err(anyhow::Error::from)?);
        }
        let submitted = remote::state(&job.folder())?.is_some();
        let mut db = store::db()?;
        let change = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if !ended(&change.query_row("SELECT status FROM jobs WHERE id=?", [&id], |r| r.get::<_, String>(0))?) {
            return Err(no());
        }
        if !submitted {
            budget::reserve(&change, &id, &Options::stored(&options))?;
        }
        if body.is_some() {
            store::write_json(&job.folder().join("options.json"), &options)?;
        }
        change.execute("UPDATE jobs SET status='queued',progress=0,stage='解析待ち',error=NULL,options=? WHERE id=?", [&options.to_string(), &id])?;
        change.commit()?;
        answer(json!({"ok": true}))
    })
}

#[derive(Deserialize)]
pub struct Edit {
    notes: Vec<Note>,
    #[serde(default = "default_tempo", deserialize_with = "lax")]
    bpm: f64,
}
fn default_tempo() -> f64 {
    120.
}
impl Model for Edit {
    fn check(&mut self) -> Checked {
        limit(self.notes.len() <= 100_000, "notes")?;
        within(self.bpm, 20. ..=400., "bpm")?;
        self.notes.iter_mut().try_for_each(Model::check)
    }
}
pub async fn edit(Path(id): Path<String>, Body(body): Body<Edit>) -> Reply {
    blocking(|| {
        let job = Job::load(&id)?.ok_or_else(missing)?;
        if job.status != "done" {
            return Err(refuse(409, "解析が完了していません"));
        }
        if body.notes.iter().any(|n| n.end > job.duration + 0.1) {
            return Err(refuse(422, "音声区間を超えるノートがあります"));
        }
        store::write_json(&job.folder().join("edited.json"), &json!({"notes": body.notes, "bpm": body.bpm}))?;
        answer(json!({"ok": true}))
    })
}

fn current_lyrics(id: &str) -> Result<(Job, Lyrics), Error> {
    let (job, mut data) = detail(id)?;
    let original = data.get_mut("result").and_then(|r| r.get_mut("lyrics")).map(Value::take).filter(|v| !v.is_null());
    let Some(original) = original.filter(|_| job.status == "done") else { return Err(refuse(409, "歌詞の解析結果がありません")) };
    let lyrics = data.remove("lyrics_edited").filter(|v| !v.is_null()).unwrap_or(original);
    Ok((job, parse(lyrics).map_err(anyhow::Error::from)?))
}
pub async fn edit_lyrics(Path(id): Path<String>, Body(mut data): Body<Lyrics>) -> Reply {
    blocking(|| {
        let (job, previous) = current_lyrics(&id)?;
        if data.segments.iter().any(|l| l.end > job.duration + 0.1) {
            return Err(refuse(422, "歌詞が音声の範囲を超えています"));
        }
        for line in &mut data.segments {
            // A changed line no longer has valid word times; never keep stale karaoke timing.
            if line.word_timing != "manual" {
                line.words = previous.segments.iter().rfind(|p| (p.start, p.end, &p.text) == (line.start, line.end, &line.text)).map(|p| p.words.clone()).unwrap_or_default();
            }
            if line.words.is_empty() {
                line.word_timing = "none".into();
            }
        }
        let data = Lyrics { segments: data.segments, edited: true, ..previous };
        store::write_json(&job.folder().join("lyrics_edited.json"), &data)?;
        answer(json!({"ok": true}))
    })
}

#[derive(Deserialize)]
pub struct LyricsFile {
    format: Option<String>,
    timeline: Option<String>,
}
pub async fn download_lyrics(Path(id): Path<String>, Query(query): Query<LyricsFile>) -> Reply {
    blocking(|| {
        let (job, lyrics) = current_lyrics(&id)?;
        let (format, origin) = (query.format.as_deref().unwrap_or("lrc"), query.timeline.as_deref().unwrap_or("clip"));
        if !FORMATS.contains(&format) || !["clip", "original"].contains(&origin) {
            return Err(refuse(422, "形式・時間の基準を確認してください"));
        }
        let offset = if origin == "original" { job.options["start"].as_f64().unwrap_or(0.) } else { 0. };
        attachment(lyrics.export(format, offset), "text/plain; charset=utf-8", &format!("lyrics.{format}"))
    })
}

#[derive(Deserialize)]
pub struct Stem {
    stem: Option<String>,
}
pub const STEMS: [&str; 7] = ["vocals", "bass", "drums", "other", "piano", "guitar", "accompaniment"];
pub async fn audio(Path(id): Path<String>, Query(query): Query<Stem>, request: Request) -> Reply {
    let job = blocking(|| Job::load(&id))?.ok_or_else(missing)?;
    let stem = query.stem.as_deref().unwrap_or("original");
    if stem != "original" && !STEMS.contains(&stem) {
        return Err(refuse(404, "Not Found"));
    }
    let path = job.folder().join(if stem == "original" { "audio.wav".into() } else { format!("stem_{stem}.wav") });
    if !path.is_file() {
        return Err(refuse(404, "分離音声はまだありません"));
    }
    file(&path, "audio/wav", None, request).await
}

#[derive(Deserialize)]
pub struct Export {
    source: Option<String>,
    #[serde(default, deserialize_with = "lax")]
    bundle: bool,
}
pub async fn download(Path(id): Path<String>, Query(query): Query<Export>) -> Reply {
    blocking(|| {
        let (job, data) = detail(&id)?;
        if job.status != "done" {
            return Err(refuse(409, "解析が完了していません"));
        }
        let (result, edited) = (&data["result"], data.get("edited"));
        let source = query.source.as_deref().unwrap_or("edited");
        let (list, bpm) = if source == "edited" { (working(result, edited), tempo(edited)) } else {
            (result["candidates"].get(source).ok_or_else(|| refuse(404, "候補が見つかりません"))?["notes"].clone(), 120.)
        };
        let list = notes(&list)?;
        let lyrics = data.get("lyrics_edited").filter(|v| !v.is_null()).or(result.get("lyrics").filter(|v| !v.is_null()));
        let lyrics: Option<Lyrics> = lyrics.cloned().map(parse).transpose().map_err(anyhow::Error::from)?;
        let stored = store::read_optional(&job.folder().join("timeline.json"))?;
        let timeline = stored.map(parse).transpose().map_err(anyhow::Error::from)?.unwrap_or(Timeline { bpm, ..Timeline::default() });
        let whole = midi(&list, &timeline, lyrics.as_ref().map(|l| &*l.segments));
        if !query.bundle {
            return attachment(whole, "audio/midi", "transcription.mid");
        }
        let mut archive = Archive::new();
        archive.add("all.mid", &whole)?;
        for instrument in list.iter().map(|n| &n.instrument).collect::<BTreeSet<_>>() {
            let part: Vec<Note> = list.iter().filter(|n| n.instrument == *instrument).cloned().collect();
            archive.add(&format!("{instrument}.mid"), &midi(&part, &timeline, None))?;
        }
        archive.add("notes.json", &serde_json::to_vec(&list).context("notes")?)?;
        if let Some(lyrics) = &lyrics {
            for format in FORMATS {
                archive.add(&format!("lyrics.{format}"), lyrics.export(format, 0.).as_bytes())?;
            }
        }
        archive.add("provenance.json", json!({"options": job.options, "demo": job.demo, "source": source, "clip_start_seconds": job.options.get("start").unwrap_or(&json!(0)),
            "bpm": bpm, "tempo_is_manual": true, "accuracy_verified": false}).to_string().as_bytes())?;
        attachment(archive.finish()?, "application/zip", "stemline-midi.zip")
    })
}

/// Known synthetic notes for trying the editor; this never calls or imitates a model.
pub async fn demo() -> Result<Response, Error> {
    blocking(|| {
        const RATE: usize = 44100;
        const SECONDS: usize = 12;
        let (mut samples, mut notes) = (vec![0f64; SECONDS * RATE], Vec::new());
        let parts: [(&str, &[i64], f64, f64); 2] = [("acoustic_piano", &[60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65], 0.75, 0.6), ("electric_bass", &[36, 36, 38, 38, 41, 41], 1.5, 1.2)];
        for (instrument, pitches, spacing, length) in parts {
            for (i, pitch) in pitches.iter().enumerate() {
                let start = 0.5 + i as f64 * spacing;
                notes.push(json!({"instrument": instrument, "pitch": pitch, "start": start, "end": start + length, "velocity": 80}));
                let (count, first) = ((length * RATE as f64) as usize, (start * RATE as f64) as usize);
                let frequency = 440. * 2f64.powf((pitch - 69) as f64 / 12.);
                for (k, out) in samples[first..first + count].iter_mut().enumerate() {
                    let t = k as f64 / RATE as f64;
                    let fade = (k.min(count - 1 - k) as f64 / 99.).min(1.);
                    *out += 0.13 * (std::f64::consts::TAU * frequency * t).sin() * (-3. * t / length).exp() * fade;
                }
            }
        }
        let id = store::identifier();
        add(&id, |folder| {
            let mut audio = crate::dsp::wav::Writer::create(&folder.join("audio.wav"), RATE, 2, crate::dsp::wav::Format::Pcm16)?;
            audio.write(&samples.iter().flat_map(|v| [((v * 32767.).trunc() / 32768.) as f32; 2]).collect::<Vec<_>>())?;
            audio.finish()?;
            store::write_json(&folder.join("result.json"), &json!({"candidates": {"direct": {"label": "操作デモ（合成音・既知のノート）", "notes": notes}},
                "model": "none", "device": "none", "lyrics": {
                    "mode": "demo", "language": "ja", "model": "none", "source": "demo", "warnings": ["字幕表示の例です。音声には歌唱を含みません。"],
                    "segments": [
                        {"start": 0.5, "end": 3, "text": "字幕表示の操作デモ", "words": [{"start": 0.5, "end": 1.5, "text": "字幕表示の"}, {"start": 1.5, "end": 3, "text": "操作デモ"}]},
                        {"start": 4, "end": 7, "text": "歌唱・音声認識は含みません", "words": []}
                    ]}}))?;
            store::db()?.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)", rusqlite::params![id, "操作デモ · AI解析ではありません", store::now(), "done", 1,
                "合成音を使った操作デモ", json!({"mode": "demo", "start": 0}).to_string(), SECONDS as f64, None::<String>, 1])?;
            Ok(())
        })?;
        created(json!({"id": id}))
    })
}
