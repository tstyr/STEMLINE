//! Karaoke workspace of a finished analysis.
use super::{Body, Error, Form, Reply, answer, attachment, blocking, file, jobs::{self, finished}, queue, refuse, runs};
use crate::{engine::resources::free_disk, karaoke::{STEMS, audio::{aligned, parts, save_melody}, catalog::{self, Refusal}, pitch, scene::Scene, settings::{Settings, audio_key}, video::PICTURE, worker::Request},

    media, model::{Checked, Model, at_most, dump, lax, limit, lyrics::Lyrics, music::{Note, midi}, one_of, parse, timeline::Timeline, within, yes}, npz, process, store::{self, Job, identifier, is_identifier}, vst};
use anyhow::{Result, ensure};
use axum::{Router, extract::{self, Multipart, Path, Query}, http::{HeaderValue, header}, response::IntoResponse, routing::{get, post}};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, fs, path::PathBuf, time::Duration};

pub fn routes() -> Router {
    Router::new()
        .route("/api/jobs/{id}/karaoke", get(show).put(update))
        .route("/api/jobs/{id}/karaoke/raw", get(raw))
        .route("/api/jobs/{id}/karaoke/melody.mid", get(download_melody))
        .route("/api/jobs/{id}/karaoke/lyrics.lrc", get(download_lyrics))
        .route("/api/jobs/{id}/karaoke/lyrics/search", post(search))
        .route("/api/jobs/{id}/karaoke/background", get(background).post(upload_background))
        .route("/api/jobs/{id}/karaoke/audio/{key}/{track}", get(audio))
        .route("/api/jobs/{id}/karaoke/runs", get(history).post(start))
        .route("/api/jobs/{id}/karaoke/runs/{run}", get(status))
        .route("/api/jobs/{id}/karaoke/runs/{run}/cancel", post(cancel))
        .route("/api/jobs/{id}/karaoke/runs/{run}/download", get(download))
}

const RUN: runs::Kind = runs::Kind {
    command: "run-karaoke",
    limit: (Duration::from_secs(10800), "カラオケ処理が3時間の上限に達しました"),
    silent: "カラオケ処理が終了しました",
    refused: (503, "処理を起動できませんでした"),
    exclusive: true,
    clean: |folder| {
        folder.ancestors().nth(2).into_iter().for_each(queue::clean);
        for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
            let name = entry.file_name();
            if name == "audio-work" || name.to_string_lossy().starts_with("lyrics-") {
                let _ = fs::remove_dir_all(entry.path());
            } else if name == "video.tmp.mp4" || name == "ffmpeg.log" {
                let _ = fs::remove_file(entry.path());
            }
        }
    },
};

/// Kinds of backgrounds by extension.
pub const MEDIA: [(&str, &str); 4] = [("png", "image/png"), ("jpg", "image/jpeg"), ("mp4", "video/mp4"), ("webm", "video/webm")];

/// A karaoke project with what the user edited, or what the analysis found.
struct Project {
    job: Job,
    result: Value,
    folder: PathBuf,
    settings: Settings,
    notes: Vec<Note>,
    /// Where the melody comes from.
    source: String,
    lyrics: Option<Lyrics>,
}
impl Project {
    fn load(id: &str) -> Result<Self, Error> {
        let found = finished(id)?;
        let folder = found.job.folder().join("karaoke");
        let stored = |name: &str| store::read_optional(&folder.join(name));
        let settings = parse(stored("settings.json")?.unwrap_or_else(|| json!({}))).map_err(anyhow::Error::from)?;
        let (notes, source) = match stored("melody.json")? {
            Some(take) => (jobs::notes(&take["notes"])?, take["source"].as_str().unwrap_or_default().to_owned()),
            None => (found.notes.into_iter().filter(|n| n.instrument == "voice").collect(), "project".into()),
        };
        let lyrics = stored("lyrics.json")?.map(parse).transpose().map_err(anyhow::Error::from)?.or(found.lyrics);
        Ok(Self { result: found.result, job: found.job, folder, settings, notes, source, lyrics })
    }
    fn stored(&self, name: &str) -> Result<Option<Value>> {
        store::read_optional(&self.folder.join(name))
    }
    fn parent(&self) -> PathBuf {
        self.job.folder()
    }
    fn scene(&self) -> Scene {
        Scene::new(&self.notes, self.lyrics.as_ref(), self.settings.window, self.job.duration)
    }
    /// Input for generated audio, if the chosen instruments and exports are there.
    fn request(&self) -> Result<Request, Error> {
        let mut request = Request { duration: self.job.duration, settings: self.settings.clone(), notes: self.notes.clone(), ..Request::default() };
        if self.settings.backing == "vst" {
            let run = self.settings.vst_run.as_deref().ok_or_else(|| refuse(422, "伴奏に使うVST書き出しを選んでください"))?;
            let folder = self.parent().join("audio-exports").join(run);
            if !folder.join("status.json").is_file() {
                return Err(refuse(404, "書き出しが見つかりません"));
            }
            let archive = folder.join("audio.zip");
            if runs::status(&folder)?["status"] != "done" || !archive.is_file() {
                return Err(refuse(422, "完了したVST書き出しを選んでください"));
            }
            request.vst_zip = Some(archive);
        }
        if matches!(&*self.settings.tone, "piano" | "vst") {
            let part = if self.settings.tone == "piano" { "acoustic_piano" } else { &self.settings.vst_instrument };
            if part == "drums" {
                return Err(refuse(422, "ガイドには音程のあるVST音源を選んでください"));
            }
            let mut chain = vst::chain(part).ok_or_else(|| refuse(422, "VSTのガイド音源を登録してください"))?;
            chain["instrument"] = part.into();
            request.vst_guide = Some(chain);
        }
        request.audio_key = audio_key(&self.parent(), &self.settings, &self.notes, &request.sources())?;
        Ok(request)
    }
    fn metadata(&self) -> Value {
        if let Some(stored) = self.job.options.get("karaoke_metadata").filter(|m| !m.is_null()) {
            return stored.clone();
        }
        let upload = fs::read_dir(self.parent()).into_iter().flatten().flatten().find(|e| e.file_name().to_string_lossy().starts_with("upload."));
        upload.map_or(json!({}), |e| catalog::track_metadata(&e.path(), &self.job.name).into())
    }
    fn to_json(&self) -> Result<Value> {
        let background = self.stored("background.json")?.unwrap_or_default();
        let key = self.request().ok().map(|r| r.audio_key).filter(|key| self.folder.join("audio").join(key).join("mix.wav").is_file());
        let exports: Vec<Value> = runs::history(&self.parent().join("audio-exports"), 12)?.into_iter().filter(|r| r["status"] == "done").map(|r| json!({"id": r["id"], "created": r["created"]})).collect();
        let sung = |candidate: &Value| candidate["notes"].as_array().is_some_and(|notes| notes.iter().any(|n| n["instrument"] == "voice"));
        let candidates: serde_json::Map<_, _> = self.result["candidates"].as_object().into_iter().flatten().filter(|(_, c)| sung(c))
            .map(|(name, c)| (name.clone(), c.get("label").cloned().unwrap_or_else(|| name.as_str().into()))).collect();
        Ok(json!({
            "settings": self.settings, "melody": {"notes": self.notes, "source": self.source}, "lyrics": self.lyrics, "scene": self.scene(), "stems": parts(&self.parent()),
            "duration": self.job.duration, "offset": self.job.options.get("start").unwrap_or(&json!(0)), "name": self.job.name, "metadata": self.metadata(),
            "separation": self.stored("separation.json")?, "production": self.stored("production.json")?, "available_candidates": candidates,
            "raw_available": self.folder.join("f0.npz").is_file(), "background": background["kind"], "background_version": background["version"], "audio_key": key, "vst_exports": exports,
        }))
    }
}

async fn show(Path(id): Path<String>) -> Reply {
    blocking(|| answer(Project::load(&id)?.to_json()?))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Update {
    settings: Option<Settings>,
    notes: Option<Vec<Note>>,
    candidate: Option<String>,
    lyrics: Option<Lyrics>,
}
impl Model for Update {
    fn check(&mut self) -> Checked {
        limit(self.notes.as_ref().is_none_or(|n| n.len() <= 30000), "notes")?;
        at_most(self.candidate.as_deref().unwrap_or(""), 50, "candidate")?;
        self.settings.as_mut().map_or(Ok(()), Model::check)?;
        self.notes.iter_mut().flatten().try_for_each(Model::check)?;
        self.lyrics.as_mut().map_or(Ok(()), Model::check)
    }
}
/// The melody of a karaoke project: only voice, within the audio, in order.
pub fn melody(mut notes: Vec<Note>, duration: f64) -> Result<Vec<Note>, Error> {
    if notes.len() > 30000 {
        return Err(refuse(422, "歌唱ノート数が不正です"));
    }
    if notes.iter().any(|n| n.instrument != "voice" || n.end > duration + 0.001) {
        return Err(refuse(422, "歌唱ノート・区間を確認してください"));
    }
    notes.sort_by(|a, b| (a.start, a.pitch).partial_cmp(&(b.start, b.pitch)).unwrap_or(std::cmp::Ordering::Equal));
    Ok(notes)
}
async fn update(Path(id): Path<String>, Body(body): Body<Update>) -> Reply {
    blocking(|| {
        let project = Project::load(&id)?;
        let _edit = store::EDIT.lock();
        if runs::active(&project.folder) {
            return Err(refuse(409, "実行中のカラオケ処理が完了するまでお待ちください"));
        }
        let duration = project.job.duration;
        let mut take = None;
        if let Some(name) = &body.candidate {
            let candidate = project.result["candidates"].get(name).ok_or_else(|| refuse(422, format!("'{name}'")))?;
            take = Some((melody(jobs::notes(&candidate["notes"])?.into_iter().filter(|n| n.instrument == "voice").collect(), duration)?, "project"));
        }
        if let Some(notes) = body.notes {
            take = Some((melody(notes, duration)?, "edited"));
        }
        let mut lyrics = body.lyrics;
        if let Some(data) = &mut lyrics {
            if data.segments.iter().any(|l| l.end > duration + 0.001) {
                return Err(refuse(422, "歌詞の時刻が音声の範囲を超えています"));
            }
            let previous: Vec<_> = project.lyrics.iter().flat_map(|l| &l.segments).collect();
            for line in &mut data.segments {
                if line.word_timing == "manual" {
                    line.needs_review = false;
                } else {
                    // Word times are only valid for the line they were found for.
                    line.words = previous.iter().rfind(|p| (p.start, p.end, &p.text) == (line.start, line.end, &line.text)).map(|p| p.words.clone()).unwrap_or_default();
                }
                if line.words.is_empty() {
                    line.word_timing = "none".into();
                }
            }
            data.edited = true;
        }
        fs::create_dir_all(&project.folder)?;
        if let Some(settings) = &body.settings {
            store::write_json(&project.folder.join("settings.json"), settings)?;
        }
        if let Some((notes, source)) = take {
            save_melody(&project.folder, &notes, source)?;
        }
        if let Some(lyrics) = &lyrics {
            store::write_json(&project.folder.join("lyrics.json"), lyrics)?;
        }
        answer(Project::load(&id)?.to_json()?)
    })
}

async fn raw(Path(id): Path<String>) -> Reply {
    blocking(|| {
        let project = Project::load(&id)?;
        let path = project.folder.join("f0.npz");
        if !path.is_file() {
            return Err(refuse(404, "生の音程データがありません"));
        }
        answer(json!({"notes": pitch::notes(&npz::read(&path)?, project.job.duration, false, 0.)}))
    })
}
async fn download_melody(Path(id): Path<String>) -> Reply {
    blocking(|| attachment(midi(&Project::load(&id)?.notes, &Timeline::default(), None), "audio/midi", "melody.mid"))
}
async fn download_lyrics(Path(id): Path<String>, Query(query): Query<HashMap<String, String>>) -> Reply {
    let origin = query.get("timeline").map_or("clip", |t| t);
    one_of(origin, &["clip", "original"], "timeline")?;
    blocking(|| {
        let project = Project::load(&id)?;
        let lyrics = project.lyrics.ok_or_else(|| refuse(404, "歌詞がありません"))?;
        let offset = if origin == "original" { project.job.options["start"].as_f64().unwrap_or(0.) } else { 0. };
        attachment(lyrics.export("lrc", offset), "text/plain; charset=utf-8", "lyrics.lrc")
    })
}

/// Options of a run; those of the analysis are used for everything else.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    kind: String,
    #[serde(default = "yes", deserialize_with = "lax")]
    all_stems: bool,
    #[serde(default, deserialize_with = "lax")]
    start: f64,
    #[serde(default, deserialize_with = "lax")]
    end: Option<f64>,
    #[serde(flatten)]
    options: RunOptions,
}
#[derive(Deserialize, serde::Serialize)]
#[serde(default)]
struct RunOptions {
    device: String,
    lyrics_model: String,
    lyrics_quality: String,
    lyrics_language: String,
    lyrics_text: String,
    #[serde(deserialize_with = "lax")]
    karaoke_lookup: bool,
    separation_quality: String,
    karaoke_separation_model: String,
    pitch_backend: String,
}
impl Default for RunOptions {
    fn default() -> Self {
        let s = str::to_owned;
        Self {
            device: s("auto"), lyrics_model: s("medium"), lyrics_quality: s("quality"), lyrics_language: s("ja"), lyrics_text: String::new(), karaoke_lookup: false,
            separation_quality: s("standard"), karaoke_separation_model: s("htdemucs"), pitch_backend: s("yin"),
        }
    }
}
impl Model for Run {
    fn check(&mut self) -> Checked {
        let o = &self.options;
        one_of(&self.kind, &["produce", "prepare", "melody", "lyrics", "guide", "video"], "kind")?;
        within(self.start, 0. ..=1200., "start")?;
        limit(self.end.is_none_or(|end| end > 0. && end <= 1200.), "end")?;
        one_of(&o.device, &["auto", "cpu", "cuda"], "device")?;
        one_of(&o.lyrics_model, &crate::model::options::LYRIC_MODELS, "lyrics_model")?;
        one_of(&o.lyrics_quality, &["standard", "quality"], "lyrics_quality")?;
        one_of(&o.lyrics_language, &["ja", "en", "ko", "zh", "auto"], "lyrics_language")?;
        at_most(&o.lyrics_text, 20000, "lyrics_text")?;
        one_of(&o.separation_quality, &["fast", "standard", "quality"], "separation_quality")?;
        one_of(&o.karaoke_separation_model, &["htdemucs", "htdemucs_ft"], "karaoke_separation_model")?;
        one_of(&o.pitch_backend, &["yin", "rmvpe"], "pitch_backend")
    }
}
async fn start(Path(id): Path<String>, Body(body): Body<Run>) -> Reply {
    blocking(|| {
        let _edit = store::EDIT.lock();
        let project = Project::load(&id)?;
        if runs::busy() || queue::busy()? {
            return Err(refuse(409, "処理PCで別の処理が実行中です"));
        }
        let (kind, folder, duration, options) = (&*body.kind, project.parent(), project.job.duration, &body.options);
        let given = !options.lyrics_text.trim().is_empty();
        let speechless = || if given && options.lyrics_language == "auto" { Err(refuse(422, "同期する歌詞の言語を指定してください")) } else { Ok(()) };
        if matches!(kind, "produce" | "melody") && options.pitch_backend == "rmvpe" && pitch::installed().is_none() {
            return Err(refuse(422, "RMVPE DirectMLを導入するか、YINを選択してください"));
        }
        if kind == "lyrics" {
            if jobs::probe(false)["lyrics"] != true {
                return Err(refuse(503, "stable-ts歌詞エンジンが未導入です"));
            }
            speechless()?;
            if body.end.is_some_and(|end| !(body.start + 0.1..=duration).contains(&end)) {
                return Err(refuse(422, "歌詞を再同期する区間を確認してください"));
            }
        }
        let mut replace = false;
        if matches!(kind, "produce" | "prepare" | "melody" | "lyrics") {
            let all = kind == "prepare" && body.all_stems || kind == "produce" && project.settings.backing == "sum";
            let missing = STEMS.iter().take(if all { 4 } else { 1 }).any(|name| !aligned(&folder.join(format!("stem_{name}.wav")), &folder.join("audio.wav")));
            if kind == "prepare" {
                let previous = project.stored("separation.json")?.and_then(|s| s["model"].as_str().map(str::to_owned));
                replace = options.karaoke_separation_model != previous.as_deref().unwrap_or("htdemucs");
            }
            if (missing || replace) && jobs::probe(false)["demucs"] != true {
                return Err(refuse(503, "Demucs分離エンジンが未導入です"));
            }
        }
        let mut merged = project.job.options.clone();
        let changes = dump(options);
        merged.as_object_mut().ok_or_else(|| anyhow::anyhow!("解析設定が不正です"))?.extend(changes.as_object().cloned().unwrap_or_default());
        merged["lyrics_mode"] = if given { "align" } else { "extract" }.into();
        let sounds = matches!(kind, "produce" | "guide" | "video");
        let mut request = Request { duration, ..Request::default() };
        if sounds {
            let video = if kind == "video" { project.settings.bitrate as f64 * 128. } else { 0. };
            if free_disk(&folder).is_some_and(|free| (free as f64) < duration * (44100. * 18. + video)) {
                return Err(refuse(507, "カラオケ書き出し用の空き容量が不足しています"));
            }
            request = project.request()?;
        }
        (request.kind, request.all_stems, request.replace_stems) = (body.kind.clone(), body.all_stems, replace);
        match kind {
            "lyrics" => if let Some(end) = body.end {
                request.lyrics_range = Some((body.start, end));
                request.lyrics = project.lyrics.clone();
            }
            "produce" => {
                if !project.folder.join("melody.json").is_file() {
                    request.notes.clear();
                }
                request.lyrics = project.lyrics.clone().filter(|l| !l.segments.is_empty());
                if options.karaoke_lookup {
                    merged["karaoke_metadata"] = project.metadata();
                }
                speechless()?;
            }
            "video" => {
                request.scene = Some(project.scene());
                let mode = &project.settings.background_mode;
                if mode != "solid" {
                    let background = project.stored("background.json")?.filter(|b| b["kind"] == **mode);
                    let extension = background.as_ref().and_then(|b| b["ext"].as_str()).ok_or_else(|| refuse(422, "選択した背景メディアをアップロードしてください"))?;
                    request.background = Some(project.folder.join(format!("background.{extension}")));
                }
            }
            _ => (),
        }
        request.options = merged;
        super::created(runs::start(&project.folder.join("runs"), &RUN, json!({"kind": kind, "progress": 0, "stage": "起動中"}), |folder| Ok(store::write_json(&folder.join("request.json"), &request)?))?)
    })
}

fn run_folder(id: &str, run: &str) -> Result<PathBuf, Error> {
    let job = Job::load(id)?.ok_or_else(super::missing)?;
    let folder = job.folder().join("karaoke/runs").join(run);
    if is_identifier(run) && folder.join("status.json").is_file() { Ok(folder) } else { Err(refuse(404, "カラオケ処理が見つかりません")) }
}
async fn history(Path(id): Path<String>) -> Reply {
    blocking(|| answer(runs::history(&Project::load(&id)?.folder.join("runs"), 20)?))
}
async fn status(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(runs::status(&run_folder(&id, &run)?)?))
}
async fn cancel(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(runs::cancel(&run_folder(&id, &run)?)?))
}
async fn download(Path((id, run)): Path<(String, String)>, request: extract::Request) -> Reply {
    let path = blocking(|| -> Result<_, Error> {
        let folder = run_folder(&id, &run)?;
        let path = folder.join("video.mp4");
        if runs::status(&folder)?["status"] == "done" && path.is_file() { Ok(path) } else { Err(refuse(404, "書き出し済みの動画がありません")) }
    })?;
    file(&path, "video/mp4", Some("stemline-karaoke.mp4"), request).await
}
async fn audio(Path((id, key, track)): Path<(String, String, String)>, request: extract::Request) -> Reply {
    one_of(&track, &["mix", "guide", "backing"], "track")?;
    let path = blocking(|| Project::load(&id))?.folder.join("audio").join(&key).join(format!("{track}.wav"));
    if !is_identifier(&key) || !path.is_file() {
        return Err(refuse(404, "ガイド音・ミックスを生成してください"));
    }
    file(&path, "audio/wav", None, request).await
}

/// Whether FFmpeg can show a picture or film, and pictures are not too large.
pub fn check_background(path: &std::path::Path, extension: &str) -> Result<()> {
    let (codecs, image): (&[&str], _) = match extension { "png" => (&["png", "apng"], true), "jpg" => (&["mjpeg"], true), _ => (&[], false) };
    if image {
        let text = media::describe(path)?;
        let (codec, rest) = text.split_once("Video: ").and_then(|(_, t)| t.split_once([',', ' '])).ok_or_else(|| anyhow::anyhow!("画像ではありません"))?;
        let size = |part: &str| -> Option<(u64, u64)> {
            let (width, height) = part.split_whitespace().next()?.split_once('x')?;
            Some((width.parse().ok()?, height.parse().ok()?))
        };
        let (width, height) = rest.split(", ").find_map(size).ok_or_else(|| anyhow::anyhow!("画像の大きさが不明です"))?;
        ensure!(codecs.contains(&codec), "画像の形式が拡張子と異なります");
        ensure!((1..=8192).contains(&width) && (1..=8192).contains(&height) && width * height <= 36_000_000, "背景画像の解像度が上限を超えています");
    } else {
        let mut head = [0; 16];
        std::io::Read::read_exact(&mut fs::File::open(path)?, &mut head)?;
        ensure!(if extension == "mp4" { &head[4..8] == b"ftyp" } else { head.starts_with(b"\x1a\x45\xdf\xa3") }, "背景動画の形式を確認してください");
    }
    let mut command = process::command(media::ffmpeg()?);
    command.args(["-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe"]).args(if image { [&PICTURE[..], &["-c:v", codecs[0]]].concat() } else { Vec::new() }).arg("-i").arg(path).args([
"-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"]);
    // Harmless damage, such as bytes after the end, is reported but does not fail.
    let (status, ..) = process::output(&mut command, Duration::from_secs(20))?;
    ensure!(status.success(), "背景を読み込めませんでした");

    Ok(())
}
async fn upload_background(Path(id): Path<String>, parts: Multipart) -> Reply {
    const LARGE: &str = "背景画像は15MB、動画は100MBまでです";
    let upload = Form::read(parts, 100 << 20, LARGE).await?.take("file")?;
    blocking(|| {
        let project = Project::load(&id)?;
        let suffix = upload.name.rsplit_once('.').map_or(String::new(), |(_, s)| s.to_lowercase());
        let suffix = if suffix == "jpeg" { "jpg" } else { &suffix };
        if !MEDIA.iter().any(|(name, _)| *name == suffix) {
            return Err(refuse(422, "背景はPNG、JPEG、MP4、WebMを選択してください"));
        }
        let image = matches!(suffix, "png" | "jpg");
        if image && upload.file.as_file().metadata()?.len() > 15 << 20 {
            return Err(refuse(413, LARGE));
        }
        let busy = || if runs::active(&project.folder) { Err(refuse(409, "処理中は背景を変更できません")) } else { Ok(()) };
        busy()?;
        let upload = upload.file.into_temp_path();
        check_background(&upload, suffix).map_err(|_| refuse(422, "背景を読み込めませんでした"))?;
        let _edit = store::EDIT.lock();
        busy()?;
        fs::create_dir_all(&project.folder)?;
        store::replace(&upload, &project.folder.join(format!("background.{suffix}")))?;
        let info = json!({"kind": if image { "image" } else { "video" }, "ext": suffix, "version": identifier()});
        store::write_json(&project.folder.join("background.json"), &info)?;
        answer(info)
    })
}
async fn background(Path(id): Path<String>, request: extract::Request) -> Reply {
    let project = blocking(|| Project::load(&id))?;
    let info = project.stored("background.json")?.unwrap_or_default();
    let (suffix, media) = MEDIA.iter().find(|(name, _)| info["ext"] == *name).ok_or_else(|| refuse(404, "背景がありません"))?;
    file(&project.folder.join(format!("background.{suffix}")), media, None, request).await
}

#[derive(Deserialize)]
struct Search {
    track: String,
    #[serde(default)]
    artist: String,
    #[serde(default, deserialize_with = "lax")]
    duration: Option<f64>,
}
impl Model for Search {
    fn check(&mut self) -> Checked {
        limit(!self.track.is_empty(), "track")?;
        at_most(&self.track, 180, "track")?;
        at_most(&self.artist, 180, "artist")?;
        limit(self.duration.is_none_or(|d| d > 0. && d <= 86400.), "duration")
    }
}
async fn search(Path(id): Path<String>, Body(body): Body<Search>) -> Reply {
    blocking(|| {
        Job::load(&id)?.ok_or_else(super::missing)?;
        catalog::search(&body.track, &body.artist, body.duration).map_or_else(|refusal| match refusal {
            Refusal::Early => Err(refuse(429, "LRCLIBの次の検索まで時間を置いてください")),
            Refusal::Failed => Err(refuse(502, "LRCLIBの検索に失敗しました。時間を置くか入力歌詞・自動認識を使ってください")),
            Refusal::Busy(seconds) => {
                let mut response = refuse(429, "LRCLIBが混雑しています。時間を置いて再試行してください").into_response();
                response.headers_mut().insert(header::RETRY_AFTER, HeaderValue::from(seconds));
                Ok(response)
            }
        }, answer)
    })
}
