//! Tempo, notation, fingering, lyric alignment, note review and the history of remote jobs.
use super::{Archive, Body, Error, Reply, VERSION, answer, attachment, blocking, budget, created, jobs::{self, Finished, add, finished, probe}, missing, patches::{crop, room}, refuse, remote};
use crate::{dsp::beats, engine::resources, json, model::{Checked, Invalid, Model, at_most, dump, lax, limit, lyrics::{LyricLine, Lyrics}, music::{Note, midi}, one_of, options::Options, parse, timeline::{Timeline, quantize}, within}, paths, review, scores::{self, ScoreSettings, musicxml}, store::{self, Job}, tablature::{BASS, GUITAR, TabSettings, fingerings}};
use anyhow::Context;
use axum::{Router, extract::{Path, Query}, routing::{get, post}};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};

pub fn routes() -> Router {
    Router::new()
        .route("/api/studio/capabilities", get(|| async { answer(json!({"pdf": scores::musescore().is_some(), "musicxml": true, "tab": true})) }))
        .route("/api/jobs/{id}/timeline", get(timeline).put(set_timeline))
        .route("/api/jobs/{id}/timeline/analyze", post(analyze))
        .route("/api/jobs/{id}/quantize", post(quantized))
        .route("/api/jobs/{id}/export", post(export))
        .route("/api/jobs/{id}/fingering", post(fingering))
        .route("/api/jobs/{id}/review", post(reviewed))
        .route("/api/jobs/{id}/lyrics/realign", post(realign))
        .route("/api/jobs/{id}/lyrics/merge", post(merge))
        .route("/api/providers/quote", post(quote))
        .route("/api/providers/history", get(history))
        .route("/api/system/resources/plan", post(plan))
}

fn load(id: &str) -> Result<Job, Error> {
    Job::load(id)?.ok_or_else(missing)
}

async fn timeline(Path(id): Path<String>) -> Reply {
    blocking(|| {
        let (job, data) = jobs::detail(&id)?;
        answer(jobs::timeline(&job, data.get("edited"))?)
    })
}
async fn set_timeline(Path(id): Path<String>, Body(body): Body<Timeline>) -> Reply {
    blocking(|| {
        let job = load(&id)?;
        if body.first_downbeat > job.duration || body.changes.iter().any(|p| p.time > job.duration) {
            return Err(refuse(422, "テンポ設定が解析区間を超えています"));
        }
        store::write_json(&job.folder().join("timeline.json"), &body)?;
        answer(json!({"ok": true}))
    })
}
async fn analyze(Path(id): Path<String>) -> Reply {
    blocking(|| {
        let folder = load(&id)?.folder();
        let timeline = beats::analyze(&folder.join("audio.wav")).map_err(|e| refuse(422, e.to_string()))?;
        store::write_json(&folder.join("timeline.json"), &timeline)?;
        answer(timeline)
    })
}

#[derive(Deserialize)]
struct Quantize {
    notes: Vec<Note>,
    timeline: Timeline,
    #[serde(default = "sixteenths", deserialize_with = "lax")]
    subdivisions: i64,
    #[serde(default = "full", deserialize_with = "lax")]
    strength: f64,
}
fn sixteenths() -> i64 {
    4
}
fn full() -> f64 {
    1.
}
impl Model for Quantize {
    fn check(&mut self) -> Checked {
        limit(self.notes.len() <= 100_000, "notes")?;
        limit([1, 2, 3, 4, 6, 8].contains(&self.subdivisions), "subdivisions")?;
        within(self.strength, 0. ..=1., "strength")?;
        self.timeline.check()?;
        self.notes.iter_mut().try_for_each(Model::check)
    }
}
async fn quantized(Path(id): Path<String>, Body(mut body): Body<Quantize>) -> Reply {
    blocking(|| {
        let length = load(&id)?.duration;
        quantize(&mut body.notes, &body.timeline, body.subdivisions, body.strength);
        for note in &mut body.notes {
            note.start = note.start.min((length - 0.01).max(0.));
            note.end = note.end.max(note.start + 0.01).min(length);
        }
        answer(json!({"notes": body.notes}))
    })
}

const FORMATS: [&str; 9] = ["band-midi", "part-midi", "musicxml", "xml", "pdf", "tab-musicxml", "tab-xml", "tab-pdf", "bundle"];
#[derive(Deserialize)]
#[serde(default)]
struct Export {
    format: String,
    part: Option<String>,
    settings: ScoreSettings,
    #[serde(deserialize_with = "lax")]
    include_pdf: bool,
}
impl Default for Export {
    fn default() -> Self {
        Self { format: "bundle".into(), part: None, settings: ScoreSettings::default(), include_pdf: false }
    }
}
impl Model for Export {
    fn check(&mut self) -> Checked {
        one_of(&self.format, &FORMATS, "format")?;
        self.settings.check()
    }
}
fn has_strings(part: &str) -> bool {
    part.contains("guitar") || part.contains("bass")
}
async fn export(Path(id): Path<String>, Body(body): Body<Export>) -> Reply {
    blocking(|| {
        let mut song = finished(&id)?;
        // An empty name stands for the whole band.
        let part = body.part.as_deref().filter(|p| !p.is_empty());
        song.notes.retain(|n| part.is_none_or(|p| n.instrument == p));
        if song.notes.is_empty() {
            return Err(refuse(422, "出力するパートにノートがありません"));
        }
        let lines = song.lyrics.as_ref().map_or(&[][..], |l| &l.segments);
        match &*body.format {
            "bundle" => attachment(bundle(&song, lines, &body)?, "application/zip", "stemline-export.zip"),
            "part-midi" if part.is_none() => Err(refuse(422, "個別MIDIのパートを指定してください")),
            "band-midi" | "part-midi" => attachment(midi(&song.notes, &song.timeline, Some(lines)), "audio/midi", &format!("{}.mid", part.unwrap_or("band"))),
            format => {
                let tab = format.starts_with("tab-");
                if tab && !part.is_some_and(has_strings) {
                    return Err(refuse(422, "TABにはギターまたはベースを選択してください"));
                }
                let xml = musicxml(&song.notes, &song.timeline, lines, &body.settings, tab).map_err(unusable)?;
                let name = format!("{}{}", part.unwrap_or("full_score"), if tab { "_tab" } else { "" });
                if format.ends_with("pdf") {
                    return attachment(scores::pdf(&xml, &song.job.folder().join("exports")).map_err(unusable)?, "application/pdf", &format!("{name}.pdf"));
                }
                let suffix = if matches!(format, "xml" | "tab-xml") { "xml" } else { "musicxml" };
                attachment(xml, "application/vnd.recordare.musicxml+xml", &format!("{name}.{suffix}"))
            }
        }
    })
}
fn unusable(error: impl std::fmt::Display) -> Error {
    refuse(422, error.to_string())
}
/// Scores, tablature, MIDI and lyrics of the whole song and of each part.
fn bundle(song: &Finished, lines: &[LyricLine], request: &Export) -> Result<Vec<u8>, Error> {
    let mut archive = Archive::new();
    let mut warnings = Vec::new();
    let folder = song.job.folder().join("exports");
    let printer = scores::musescore();
    let add = |name: &str, notes: &[Note], settings: &ScoreSettings, tab: bool, archive: &mut Archive| -> Result<(), Error> {
        let xml = musicxml(notes, &song.timeline, lines, settings, tab).map_err(unusable)?;
        if request.include_pdf && printer.is_some() {
            archive.add(&format!("{name}.pdf"), &scores::pdf(&xml, &folder).map_err(unusable)?)?;
        }
        Ok(archive.add(&format!("{name}.musicxml"), xml.as_bytes())?)
    };
    archive.add("band.mid", &midi(&song.notes, &song.timeline, Some(lines)))?;
    add("full_score", &song.notes, &request.settings, false, &mut archive)?;
    let mut parts: BTreeMap<&str, Vec<Note>> = BTreeMap::new();
    song.notes.iter().for_each(|n| parts.entry(&n.instrument).or_default().push(n.clone()));
    for (part, notes) in parts {
        add(part, &notes, &request.settings, false, &mut archive)?;
        archive.add(&format!("{part}.mid"), &midi(&notes, &song.timeline, (part == "voice").then_some(lines)))?;
        if has_strings(part) {
            let mut settings = request.settings.clone();
            if part.contains("bass") && settings.tab.tuning == GUITAR {
                settings.tab.tuning = BASS.to_vec();
            }
            let places = fingerings(&notes, &settings.tab);
            archive.add(&format!("{part}_fingering.json"), json::python(&dump(&places), json::Style { sorted: false, ascii: false, compact: false }).as_bytes())?;
            warnings.extend(places.warnings);
            add(&format!("{part}_tab"), &notes, &settings, true, &mut archive)?;
        }
    }
    if request.include_pdf && printer.is_none() {
        warnings.push("MuseScoreがないためPDFを含めていません。MusicXMLは出力済みです。".into());
    }
    if let Some(lyrics) = &song.lyrics {
        for format in crate::model::lyrics::FORMATS {
            archive.add(&format!("lyrics.{format}"), lyrics.export(format, 0.).as_bytes())?;
        }
    }
    let pretty = |value: &Value| serde_json::to_vec_pretty(value).context("JSON");
    archive.add("timeline.json", &pretty(&dump(&song.timeline))?)?;
    archive.add("manifest.json", &pretty(&json!({"version": VERSION, "options": song.job.options, "warnings": warnings, "demo": song.job.demo, "accuracy_verified": false, "score_settings": request.settings}))?)?;
    Ok(archive.finish()?)
}

async fn fingering(Path(id): Path<String>, Query(query): Query<HashMap<String, String>>, Body(settings): Body<TabSettings>) -> Reply {
    let part = query.get("part").ok_or_else(|| Invalid::Shape("part: 必須です".into()))?;
    blocking(|| {
        let mut notes = finished(&id)?.notes;
        notes.retain(|n| n.instrument == *part);
        answer(fingerings(&notes, &settings))
    })
}

#[derive(Deserialize)]
#[serde(default)]
struct Review {
    notes: Option<Vec<Note>>,
    #[serde(deserialize_with = "lax")]
    limit: i64,
    #[serde(deserialize_with = "lax")]
    audio_budget: i64,
}
impl Default for Review {
    fn default() -> Self {
        Self { notes: None, limit: 100, audio_budget: 1000 }
    }
}
impl Model for Review {
    fn check(&mut self) -> Checked {
        limit(self.notes.as_ref().is_none_or(|n| n.len() <= 100_000), "notes")?;
        limit((1..=500).contains(&self.limit), "limit")?;
        limit((0..=2000).contains(&self.audio_budget), "audio_budget")?;
        self.notes.iter_mut().flatten().try_for_each(Model::check)
    }
}
async fn reviewed(Path(id): Path<String>, Body(body): Body<Review>) -> Reply {
    blocking(|| {
        let song = finished(&id)?;
        let notes = body.notes.unwrap_or(song.notes);
        if notes.iter().any(|n| n.end > song.job.duration + 0.1) {
            return Err(refuse(422, "音声区間を超えるノートがあります"));
        }
        let candidates = song.result["candidates"].as_object().context("採譜候補がありません")?;
        let stems: Vec<&str> = song.result["stems"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        answer(review::review(&notes, candidates, &song.job.folder(), body.limit as usize, body.audio_budget as usize, &stems)?)
    })
}

#[derive(Deserialize)]
struct Realign {
    #[serde(deserialize_with = "lax")]
    start: f64,
    #[serde(deserialize_with = "lax")]
    end: f64,
    text: String,
    #[serde(default = "japanese")]
    language: String,
    #[serde(default = "local")]
    backend: String,
    #[serde(default, deserialize_with = "lax")]
    remote_consent: bool,
}
fn japanese() -> String {
    "ja".into()
}
fn local() -> String {
    "local".into()
}
impl Model for Realign {
    fn check(&mut self) -> Checked {
        within(self.start, 0. ..=1200., "start")?;
        limit(self.end > 0. && self.end <= 1200., "end")?;
        limit(!self.text.is_empty(), "text")?;
        at_most(&self.text, 20000, "text")?;
        one_of(&self.language, &["ja", "en", "ko", "zh", "fr", "de", "es", "it", "pt"], "language")?;
        one_of(&self.backend, &["local", "runpod", "http"], "backend")
    }
}
/// Find the times of new words for a section, as a job of its own.
async fn realign(Path(id): Path<String>, Body(body): Body<Realign>) -> Reply {
    blocking(|| {
        let song = finished(&id)?;
        if song.lyrics.is_none() || body.end <= body.start || body.end > song.job.duration {
            return Err(refuse(422, "歌詞と再同期する区間を確認してください"));
        }
        if body.backend == "local" {
            if probe(false)["lyrics"] != true {
                return Err(refuse(503, "ローカルの歌詞エンジンが未導入です"));
            }
        } else {
            if !body.remote_consent {
                return Err(refuse(422, "再同期の外部送信・新規課金を確認してください"));
            }
            remote::configuration(&body.backend).map_err(|e| refuse(503, e.to_string()))?;
            if body.end - body.start > 300. {
                return Err(refuse(422, "外部GPUの区間は300秒までです"));
            }
        }
        room()?;
        let mut options = realign_options(&song.job.options, &body).map_err(|_| refuse(422, "再同期の区間・開始位置・解析設定を確認してください"))?;
        options["realign"] = json!({"parent": id, "start": body.start, "end": body.end});
        let child = store::identifier();
        add(&child, |folder| {
            let duration = crop(&song.job.folder().join("audio.wav"), &folder.join("audio.wav"), body.start, body.end)?;
            store::write_json(&folder.join("options.json"), &options)?;
            budget::enqueue(&child, &format!("{} · 歌詞再同期", song.job.name), &options, duration, song.job.demo)
        })?;
        created(json!({"id": child, "parent": id}))
    })
}
fn realign_options(parent: &Value, body: &Realign) -> Result<Value, Invalid> {
    let mut options = parent.clone();
    let start = parent["start"].as_f64().unwrap_or(0.) + body.start;
    for (name, value) in [("mode", json!("direct")), ("task", json!("lyrics")), ("lyrics_mode", json!("align")), ("lyrics_text", json!(body.text)), ("lyrics_language", json!(body.language)),
        ("lyrics_source", json!("original")), ("backend", json!(body.backend)), ("remote_consent", json!(body.remote_consent)), ("start", json!(start)), ("duration", json!(body.end - body.start))] {
        options[name] = value;
    }
    Ok(dump(&parse::<Options>(options)?))
}

#[derive(Deserialize)]
pub struct Child {
    pub child_id: String,
}
impl Model for Child {
    fn check(&mut self) -> Checked {
        Ok(())
    }
}
/// Replace the lines of a section by those of its new alignment.
async fn merge(Path(id): Path<String>, Body(body): Body<Child>) -> Reply {
    blocking(|| {
        let (parent, child) = (finished(&id)?, finished(&body.child_id)?);
        let section = &child.job.options["realign"];
        let (Some(lyrics), Some(new), true) = (parent.lyrics, child.lyrics, section["parent"] == *id) else { return Err(refuse(422, "この曲の再同期結果ではありません")) };
        let (start, end) = section["start"].as_f64().zip(section["end"].as_f64()).context("再同期の区間がありません")?;
        let merged = Lyrics { segments: merged(lyrics.segments, new.segments, start, end), edited: true, ..lyrics };
        store::write_json(&parent.job.folder().join("lyrics_edited.json"), &parse::<Lyrics>(dump(&merged)).map_err(anyhow::Error::from)?)?;
        answer(json!({"ok": true, "parent": id}))
    })
}
fn merged(mut lines: Vec<LyricLine>, new: Vec<LyricLine>, start: f64, end: f64) -> Vec<LyricLine> {
    lines.retain(|line| line.end <= start || line.start >= end);
    lines.extend(new.into_iter().map(|mut line| {
        (line.start, line.end) = (line.start + start, line.end + start);
        line.words.iter_mut().for_each(|word| (word.start, word.end) = (word.start + start, word.end + start));
        line
    }));
    lines.sort_by(|a, b| a.start.total_cmp(&b.start));
    lines
}

async fn quote(Body(options): Body<Options>) -> Reply {
    let price = (options.remote_hourly_usd != 0.).then_some(options.remote_hourly_usd);
    answer(json!({
        "provider": options.backend, "configured": options.is_local() || remote::configuration(&options.backend).is_ok(),
        "hourly_usd": price, "estimated_usd": price.map(|p| p * options.remote_estimated_seconds as f64 / 3600.), "time_limit_seconds": options.remote_max_seconds,
        "note": "利用者が設定した単価と所要時間による概算です。サービスの請求額・課金上限ではありません。",
    }))
}
async fn history() -> Reply {
    blocking(|| {
        let db = store::db()?;
        let mut rows = db.prepare("SELECT id,name,status,created,options,(SELECT amount FROM gpu_reconciliations WHERE job_id=id) FROM (SELECT * FROM jobs ORDER BY created DESC LIMIT 100)")?;
        let mut rows = rows.query([])?;
        let mut out = Vec::new();
        while let Some(row) = rows.next()? {
            let (id, options): (String, String) = (row.get(0)?, row.get(4)?);
            let options: Value = serde_json::from_str(&options).context("options")?;
            let Some(provider) = options["backend"].as_str().filter(|b| *b != "local") else { continue };
            let state = remote::state(&store::folder(&id))?.unwrap_or_default();
            out.push(json!({
                "id": id, "name": row.get::<_, Option<String>>(1)?, "status": row.get::<_, String>(2)?, "created": row.get::<_, f64>(3)?, "provider": provider,
                "remote_id": state["id"], "execution_ms": state["execution_ms"], "hourly_usd": options["remote_hourly_usd"].as_f64().filter(|p| *p != 0.),
                "estimate_usd": state["estimate_usd"], "billing_verified": false, "manual_usd": row.get::<_, Option<f64>>(5)?,
            }));
        }
        answer(out)
    })
}
async fn plan(Body(options): Body<Options>) -> Reply {
    if !options.is_local() {
        return answer(json!({"local": false, "notice": "外部GPUのメモリ状態は処理ワーカーで確認します。ローカルPCの見積もりは適用しません。"}));
    }
    blocking(|| {
        let mut plan = resources::plan(options.duration, &options, &resources::snapshot(None), resources::free_disk(&paths::data()));
        plan["local"] = true.into();
        answer(plan)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_of_lyrics_is_replaced_and_moved() {
        let line = |start: f64, end: f64, text: &str| -> LyricLine { parse(json!({"start": start, "end": end, "text": text, "words": [{"start": start, "end": end, "text": text}]})).unwrap() };
        let lines = merged(vec![line(0., 1., "a"), line(1.5, 2.5, "b"), line(3., 4., "c")], vec![line(0.25, 0.75, "x")], 1., 3.);
        assert_eq!(lines.iter().map(|l| (&*l.text, l.start, l.words[0].end)).collect::<Vec<_>>(), [("a", 0., 1.), ("x", 1.25, 1.75), ("c", 3., 4.)]);
    }

    #[test]
    fn a_new_alignment_keeps_the_place_in_the_song() {
        let body: Realign = parse(json!({"start": 1, "end": 3, "text": "あ"})).unwrap();
        let options = realign_options(&json!({"start": 10, "task": "both", "mode": "compare", "demo": 1}), &body).unwrap();
        assert_eq!((&options["start"], &options["duration"], &options["task"], &options["lyrics_mode"], &options["mode"]), (&json!(11.), &json!(2.), &json!("lyrics"), &json!("align"), &json!("direct")));
        assert!(realign_options(&json!({"start": 86400}), &body).is_err());
    }
}
