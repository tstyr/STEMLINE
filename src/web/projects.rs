//! Portable projects: a ZIP file with the audio and everything the user made.
//!
//! An import never starts an analysis and never restores credentials.  Whatever is wrong with a
//! file, the answer is the same.
use super::{Error, Form, Reply, VERSION, blocking, created, file, jobs::{STEMS, add, detail}, karaoke::{MEDIA, check_background, melody}, refuse};
use crate::{dsp::wav::{Format, Reader}, install::{digest, digest_of}, karaoke::{audio::save_melody, settings::Settings}, model::{Invalid, Lax, dump, lyrics::Lyrics, music::Note, options::Options, parse, timeline::Timeline}, npz, paths, store};
use anyhow::{Context, Result, ensure};
use axum::{Router, extract::{Multipart, Path, Query, Request}, routing::{get, post}};
use rusqlite::params;
use serde_json::{Map, Value, json};
use std::{collections::{BTreeSet, HashMap}, fs::{self, File}, io::{Read, Seek, SeekFrom, Write}, path::Path as FilePath};
use tempfile::NamedTempFile;
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

const LARGEST: u64 = 500 << 20;
const LARGEST_EXPANDED: u64 = 1200 << 20;
const LARGEST_DATA: u64 = 32 << 20;

pub fn routes() -> Router {
    Router::new().route("/api/jobs/{id}/project", get(export)).route("/api/projects/import", post(import))
}

fn is_stem(name: &str) -> bool {
    STEMS.iter().any(|stem| name == format!("stem_{stem}.wav"))
}
fn is_background(name: &str) -> bool {
    MEDIA.iter().any(|(extension, _)| name == format!("karaoke/background.{extension}"))
}
/// Names of the separated parts among file names, in order.
fn parts<'a>(names: impl IntoIterator<Item = &'a String>) -> Vec<&'a str> {
    names.into_iter().filter(|n| is_stem(n)).filter_map(|n| n.strip_prefix("stem_")?.strip_suffix(".wav")).collect()
}

/// Notes of a project, which must not exceed the audio.
fn notes(value: &Value, duration: f64) -> Result<Vec<Note>> {
    let notes = value.as_array().filter(|n| n.len() <= 100_000).context("ノート数・形式を確認してください")?;
    let notes = notes.iter().map(|n| Ok(parse(n.clone())?)).collect::<Result<Vec<Note>>>()?;
    ensure!(notes.iter().all(|n| n.end <= duration + 0.1), "音符が音声の範囲を超えています");
    Ok(notes)
}
fn lyrics(value: &Value, duration: f64) -> Result<Lyrics> {
    let lyrics: Lyrics = parse(value.clone())?;
    ensure!(lyrics.segments.iter().all(|l| l.end <= duration + 0.1), "歌詞が音声の範囲を超えています");
    Ok(lyrics)
}
/// The known parts of a result; everything else stays behind.
fn result(value: &Value, duration: f64, stems: &[&str]) -> Result<Value> {
    let candidates = value["candidates"].as_object().filter(|c| (1..=12).contains(&c.len())).context("採譜候補の形式を確認してください")?;
    let mut cleaned = Map::new();
    for (key, candidate) in candidates {
        ensure!((1..=50).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')), "採譜候補の識別名が不正です");
        let label: String = candidate.get("label").map_or(key.clone(), text).chars().take(200).collect();
        cleaned.insert(key.clone(), json!({"notes": notes(&candidate["notes"], duration)?, "label": label}));
    }
    let default = value.get("default_candidate").map_or("direct", |v| v.as_str().unwrap_or(""));
    ensure!(cleaned.contains_key(default), "既定の採譜候補がありません");
    let mut out = json!({"candidates": cleaned, "default_candidate": default, "accuracy_verified": false, "stems": stems});
    if !value["lyrics"].is_null() {
        out["lyrics"] = dump(&lyrics(&value["lyrics"], duration)?);
    }
    Ok(out)
}
fn text(value: &Value) -> String {
    value.as_str().map_or_else(|| value.to_string(), str::to_owned)
}
/// Settings as far as they are known.  Old analyses had no automatic accompaniment.
fn options(value: &Value) -> Result<Options> {
    let mut options = value.as_object().context("解析設定の形式が不正です")?.clone();
    options.entry("accompaniment_auto").or_insert(false.into());
    options.insert("remote_consent".into(), false.into());
    Ok(parse(options.into())?)
}

async fn export(Path(id): Path<String>, Query(query): Query<HashMap<String, String>>, request: Request) -> Reply {
    let stems = query.get("include_stems").map_or(Some(false), |v| bool::lax(v.clone().into())).ok_or_else(|| Invalid::Shape("include_stems: 真偽値が不正です".into()))?;
    let archive = blocking(|| pack(&id, stems))?;
    // The opened file outlives its name, which ends with this function.
    file(archive.path(), "application/zip", Some("stemline-project.zip"), request).await
}
fn pack(id: &str, stems: bool) -> Result<NamedTempFile, Error> {
    let edit = store::EDIT.lock();
    let (job, data) = detail(id)?;
    if job.status != "done" {
        return Err(refuse(409, "完了した解析を選択してください"));
    }
    let folder = job.folder();
    let mut names = BTreeSet::from(["audio.wav".to_owned()]);
    names.extend(STEMS.iter().filter(|_| stems).map(|stem| format!("stem_{stem}.wav")).filter(|name| folder.join(name).is_file()));
    // Only what is listed here leaves the computer: no keys, provider state, logs or models.
    let mut settings = job.options.clone();
    if !matches!(settings["mode"].as_str(), Some("separated" | "direct" | "compare")) {
        settings["mode"] = "direct".into();
    }
    let mut project = json!({
        "format": "stemline-project", "version": 1, "app_version": VERSION, "name": job.name, "duration": job.duration, "demo": job.demo,
        "options": options(&settings)?, "result": result(&data["result"], job.duration, &parts(&names))?,
    });
    if let Some(edited) = data.get("edited") {
        project["edited"] = json!({"notes": notes(&edited["notes"], job.duration)?, "bpm": edited.get("bpm").cloned().unwrap_or(120.into())});
    }
    if let Some(edited) = data.get("lyrics_edited").filter(|v| !v.is_null()) {
        project["lyrics_edited"] = dump(&lyrics(edited, job.duration)?);
    }
    if let Some(timeline) = store::read_optional(&folder.join("timeline.json"))? {
        project["timeline"] = dump(&parse::<Timeline>(timeline).map_err(anyhow::Error::from)?);
    }
    let mut karaoke = Map::new();
    for name in ["settings", "melody", "lyrics", "background"] {
        if let Some(value) = store::read_optional(&folder.join(format!("karaoke/{name}.json")))? {
            karaoke.insert(name.into(), value);
        }
    }
    if folder.join("karaoke/f0.npz").is_file() {
        karaoke.insert("f0".into(), dump(&npz::read(&folder.join("karaoke/f0.npz"))?));
    }
    if !karaoke.is_empty() {
        let background = karaoke.get("background").map_or(String::new(), |b| format!("karaoke/background.{}", text(&b["ext"])));
        if is_background(&background) && folder.join(&background).is_file() {
            names.insert(background);
        } else {
            karaoke.remove("background");
        }
        project["karaoke"] = karaoke.into();
    }
    // Opened files keep their content when others replace them, so that nobody waits for the rest.
    let mut files = names.into_iter().map(|name| Ok((File::open(folder.join(&name))?, name))).collect::<Result<Vec<_>>>()?;
    drop(edit);
    project["sha256"] = files.iter_mut().map(|(file, name)| Ok((name.clone(), digest_of(file)?.into()))).collect::<Result<Map<_, _>>>()?.into();
    let project = serde_json::to_vec(&project).context("project.json")?;
    if project.len() as u64 > LARGEST_DATA {
        return Err(refuse(413, "採譜候補が多すぎるためプロジェクト情報が32MBを超えています"));
    }
    let exports = paths::data().join("project-exports");
    fs::create_dir_all(&exports)?;
    let mut target = tempfile::Builder::new().suffix(".zip").tempfile_in(exports)?;
    write(target.as_file_mut(), &project, files)?;
    if target.as_file().metadata()?.len() > LARGEST {
        return Err(refuse(413, "プロジェクトZIPが500MBを超えます。分離音声を含めずに保存してください"));
    }
    Ok(target)
}
fn write(target: &mut File, project: &[u8], files: Vec<(File, String)>) -> Result<()> {
    let mut archive = ZipWriter::new(target);
    archive.start_file("project.json", SimpleFileOptions::default())?;
    archive.write_all(project)?;
    for (mut file, name) in files {
        archive.start_file(name, SimpleFileOptions::default())?;
        file.rewind()?;
        std::io::copy(&mut file, &mut archive)?;
    }
    archive.finish()?;
    Ok(())
}

async fn import(parts: Multipart) -> Reply {
    let upload = Form::read(parts, LARGEST, "プロジェクトZIPは500MB以内にしてください").await?.take("file")?;
    blocking(|| {
        let id = store::identifier();
        add(&id, |folder| {
            let song = restore(upload.file.path(), folder).map_err(|_| refuse(422, "プロジェクトZIPを復元できません。形式・音声・ハッシュを確認してください"))?;
            store::db()?.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)",
                params![id, song.name, store::now(), "done", 1, "プロジェクトから復元", song.options.to_string(), song.duration, None::<String>, song.demo])?;
            Ok(())
        })?;
        created(json!({"id": id, "submitted": false}))
    })
}

/// Entries in the directory of an archive.  A reader that maps names to entries hides duplicates.
fn entries(file: &mut File, start: u64) -> Result<usize> {
    let mut count = 0;
    file.seek(SeekFrom::Start(start))?;
    let mut file = std::io::BufReader::new(file);
    loop {
        let mut head = [0; 46];
        file.read_exact(&mut head[..4])?;
        if head[..4] != *b"PK\x01\x02" {
            return Ok(count);
        }
        file.read_exact(&mut head[4..])?;
        let length = |at: usize| u16::from_le_bytes([head[at], head[at + 1]]) as i64;
        file.seek_relative(length(28) + length(30) + length(32))?;
        count += 1;
    }
}
/// Check the structure of an archive before anything is unpacked, and return its file names.
fn inspect(archive: &mut ZipArchive<File>, path: &FilePath) -> Result<BTreeSet<String>> {
    let (mut names, mut size) = (BTreeSet::new(), 0u64);
    for i in 0..archive.len() {
        let entry = archive.by_index_raw(i)?;
        let name = entry.name().to_owned();
        ensure!(matches!(&*name, "project.json" | "audio.wav") || is_stem(&name) || is_background(&name), "プロジェクトZIPのファイル構成が不正です");
        ensure!(!entry.encrypted() && !entry.is_symlink(), "プロジェクトZIPの形式が不正です");
        ensure!(name != "project.json" || entry.size() <= LARGEST_DATA, "プロジェクト情報が大きすぎます");
        size = size.saturating_add(entry.size());
        names.insert(name);
    }
    ensure!(names.contains("project.json") && names.contains("audio.wav"), "プロジェクトZIPのファイル構成が不正です");
    ensure!(names.len() == entries(&mut File::open(path)?, archive.central_directory_start())?, "プロジェクトZIPに同じ名前のファイルがあります");
    ensure!(size <= LARGEST_EXPANDED, "プロジェクトZIPの容量が不正です");
    Ok(names)
}
/// Unpack one entry, which must have the size that it claims.
fn unpack(archive: &mut ZipArchive<File>, name: &str, target: &mut impl Write) -> Result<()> {
    let mut entry = archive.by_name(name)?;
    let size = entry.size();
    ensure!(std::io::copy(&mut entry.by_ref().take(size + 1), target)? == size, "ファイルの大きさが一致しません");
    Ok(())
}
/// Seconds of an audio file in one of the accepted `(rate, channels, format)`.
fn seconds(path: &FilePath, accepted: &[(usize, usize, Format)]) -> Result<f64> {
    let audio = Reader::open(path)?;
    let seconds = audio.frames as f64 / audio.rate as f64;
    ensure!(accepted.contains(&(audio.rate, audio.channels, audio.format)) && (0.1..=1200.1).contains(&seconds), "音声の形式が不正です");
    Ok(seconds)
}

struct Song {
    name: String,
    options: Value,
    duration: f64,
    demo: bool,
}
/// Check a project completely and write its files into an empty folder.
fn restore(path: &FilePath, folder: &FilePath) -> Result<Song> {
    let mut archive = ZipArchive::new(File::open(path)?)?;
    let names = inspect(&mut archive, path)?;
    let mut project = Vec::new();
    unpack(&mut archive, "project.json", &mut project)?;
    let project: Value = serde_json::from_slice(&project)?;
    ensure!(project["format"] == "stemline-project" && project["version"].as_i64() == Some(1), "対応するSTEMLINEプロジェクトではありません");
    let options = options(&project["options"])?;
    for name in names.iter().filter(|n| *n != "project.json") {
        let target = folder.join(name);
        fs::create_dir_all(target.parent().context("保存先がありません")?)?;
        unpack(&mut archive, name, &mut File::create(&target)?)?;
        ensure!(project["sha256"][name] == digest(&target)?, "音声のハッシュが一致しません。ZIPが破損しています");
    }
    const STEREO: (usize, usize, Format) = (44100, 2, Format::Pcm16);
    let demo = truthy(&project["demo"]);
    // Demos of version 0.3 are mono.
    let duration = seconds(&folder.join("audio.wav"), if demo { &[STEREO, (22050, 1, Format::Pcm16)] } else { &[STEREO] })?;
    let claimed = f64::lax(project["duration"].clone()).context("音声の長さがありません")?;
    ensure!((duration - claimed).abs() <= 0.01, "音声の長さとプロジェクト情報が一致しません");
    for name in names.iter().filter(|n| is_stem(n)) {
        ensure!((seconds(&folder.join(name), &[STEREO, (44100, 2, Format::Float32)])? - duration).abs() <= 0.1, "分離音声の長さが一致しません");
    }
    let result = result(&project["result"], duration, &parts(&names))?;
    // Where the analysis ran is only a note; the next one needs a new decision.
    let source = options.backend.clone();
    let mut options = dump(&Options { backend: "local".into(), ..options });
    options["restored"] = json!({"source_backend": source, "time": store::now()});
    let save = |name: &str, value: &Value| store::write_json(&folder.join(name), value);
    save("options.json", &options)?;
    save("result.json", &result)?;
    if let Some(edited) = project.get("edited") {
        let bpm = edited.get("bpm").map_or(Some(120.), |v| f64::lax(v.clone())).filter(|v| (20. ..=400.).contains(v)).context("テンポが不正です")?;
        save("edited.json", &json!({"notes": notes(&edited["notes"], duration)?, "bpm": bpm}))?;
    }
    if let Some(edited) = project.get("lyrics_edited") {
        ensure!(result.get("lyrics").is_some(), "元の歌詞がありません");
        save("lyrics_edited.json", &dump(&lyrics(edited, duration)?))?;
    }
    if let Some(timeline) = project.get("timeline") {
        let timeline: Timeline = parse(timeline.clone())?;
        ensure!(timeline.first_downbeat <= duration && timeline.changes.iter().all(|p| p.time <= duration), "テンポ設定が音声を超えています");
        save("timeline.json", &dump(&timeline))?;
    }
    let background = names.iter().filter(|n| is_background(n)).collect::<Vec<_>>();
    if project.get("karaoke").is_some() || !background.is_empty() {
        restore_karaoke(&folder.join("karaoke"), project.get("karaoke").unwrap_or(&json!({})), duration, &background)?;
    }
    let name = project.get("name").map_or("復元プロジェクト".into(), text);
    Ok(Song { name: name.rsplit(['/', '\\']).next().unwrap_or("").chars().take(180).collect(), options, duration, demo })
}
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn restore_karaoke(folder: &FilePath, data: &Value, duration: f64, backgrounds: &[&String]) -> Result<()> {
    ensure!(data.is_object(), "カラオケ制作情報が不正です");
    fs::create_dir_all(folder)?;
    let mut settings: Settings = parse(data.get("settings").cloned().unwrap_or(json!({})))?;
    if settings.backing == "vst" {
        // The rendered accompaniment stays on the computer that made it.
        (settings.backing, settings.vst_run) = ("auto".into(), None);
    }
    if let [background] = backgrounds {
        let (extension, media) = MEDIA.iter().find(|(extension, _)| data["background"]["ext"] == *extension).context("カラオケ背景の形式が不正です")?;
        ensure!(**background == format!("karaoke/background.{extension}"), "カラオケ背景の形式が不正です");
        check_background(&folder.join(format!("background.{extension}")), extension)?;
        store::write_json(&folder.join("background.json"), &json!({"ext": extension, "kind": media.split('/').next()}))?;
    } else {
        ensure!(backgrounds.is_empty(), "カラオケ背景は1つだけです");
        settings.background_mode = "solid".into();
    }
    store::write_json(&folder.join("settings.json"), &settings)?;
    if let Some(take) = data.get("melody") {
        let notes = melody(notes(&take["notes"], duration)?, duration).map_err(|e| anyhow::anyhow!(e.detail))?;
        save_melody(folder, &notes, "restored")?;
    }
    if let Some(edited) = data.get("lyrics") {
        store::write_json(&folder.join("lyrics.json"), &lyrics(edited, duration)?)?;
    }
    if let Some(curve) = data.get("f0") {
        let curve: Vec<[f32; 2]> = serde_json::from_value(curve.clone())?;
        // One row per 10 ms with a frequency in Hz and its probability.
        ensure!(curve.len() as f64 <= (duration / 0.01).ceil() + 1. && curve.iter().all(|[hz, chance]| (0. ..=1200.).contains(hz) && (0. ..=1.).contains(chance)), "歌唱F0が不正です");
        npz::write(&folder.join("f0.npz"), &curve)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::write::ZipWriter;

    /// Written by the Python version, with edits, lyrics, a tempo map and karaoke data.
    const PROJECT: &[u8] = include_bytes!("testdata/project-0.4.bin");
    type Files = Vec<(String, Vec<u8>)>;

    fn files() -> Files {
        let mut archive = ZipArchive::new(std::io::Cursor::new(PROJECT)).unwrap();
        (0..archive.len()).map(|i| {
            let (mut entry, mut content) = (archive.by_index(i).unwrap(), Vec::new());
            entry.read_to_end(&mut content).unwrap();
            (entry.name().to_owned(), content)
        }).collect()
    }
    fn pack(files: &Files) -> Vec<u8> {
        let mut archive = ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, content) in files {
            if name.ends_with(".lnk") {
                archive.add_symlink(name, "/etc/passwd", SimpleFileOptions::default()).unwrap();
            } else {
                archive.start_file(name, SimpleFileOptions::default()).unwrap();
                archive.write_all(content).unwrap();
            }
        }
        archive.finish().unwrap().into_inner()
    }
    fn attempt(archive: &[u8]) -> Result<(tempfile::TempDir, Song)> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("project.zip");
        fs::write(&path, archive)?;
        restore(&path, folder.path()).map(|song| (folder, song))
    }
    fn change(pointer: &str, value: Value) -> Vec<u8> {
        let mut files = files();
        let data = &mut files.iter_mut().find(|f| f.0 == "project.json").unwrap().1;
        let mut project: Value = serde_json::from_slice(data).unwrap();
        *project.pointer_mut(pointer).unwrap() = value;
        *data = serde_json::to_vec(&project).unwrap();
        pack(&files)
    }
    fn replace(content: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
        let mut content = content.to_vec();
        while let Some(at) = content.windows(from.len()).position(|w| w == from) {
            content[at..at + to.len()].copy_from_slice(to);
        }
        content
    }

    #[test]
    fn projects_of_earlier_versions_are_restored() {
        let (folder, song) = attempt(PROJECT).unwrap();
        assert_eq!((&*song.name, song.demo, &song.options["backend"], &song.options["restored"]["source_backend"]), ("曲.wav", false, &json!("local"), &json!("http")));
        assert_eq!((&song.options["accompaniment_auto"], &song.options["remote_consent"]), (&json!(false), &json!(false)));
        let read = |name: &str| store::read_json(&folder.path().join(name)).unwrap();
        assert_eq!(read("result.json")["stems"], json!(["bass"]));
        assert_eq!(read("edited.json"), json!({"notes": [{"instrument": "electric_bass", "pitch": 40, "start": 0.05, "end": 0.15, "velocity": 90, "articulation": {"kind": "slap"}}], "bpm": 95.5}));
        assert_eq!(read("lyrics_edited.json")["segments"][0]["text"], "改");
        assert_eq!(read("timeline.json")["changes"], json!([{"time": 0.1, "bpm": 90.}]));
        // A rendered accompaniment does not travel with the project.
        assert_eq!((&read("karaoke/settings.json")["backing"], &read("karaoke/settings.json")["vst_run"], &read("karaoke/settings.json")["guide"]), (&json!("auto"), &Value::Null, &json!(0.5)));
        assert_eq!((&read("karaoke/melody.json")["source"], &read("karaoke/melody.json")["notes"][0]["pitch"]), (&json!("restored"), &json!(61)));
        assert!(fs::read(folder.path().join("karaoke/melody.mid")).unwrap().starts_with(b"MThd"));
        assert_eq!(npz::read(&folder.path().join("karaoke/f0.npz")).unwrap()[..3], [[0., 0.], [440.1, 0.9], [277.18, 1.]]);
    }

    #[test]
    fn damaged_and_hostile_archives_are_refused() {
        let refused = |archive: &[u8], reason: &str| {
            let error = attempt(archive).err().map_or("accepted".into(), |e| format!("{e:#}"));
            assert!(error.contains(reason), "{error} instead of {reason}");
        };
        assert!(attempt(&pack(&files())).is_ok());
        let with = |name: &str, content: &[u8]| { let mut files = files(); files.push((name.into(), content.to_vec())); pack(&files) };
        for name in ["../audio.wav", "karaoke/../x", "/audio.wav", "C:/x", "karaoke/f0.npz", "run.exe", "stem_kazoo.wav"] {
            refused(&with(name, b"x"), "ファイル構成");
        }
        let without = |name: &str| pack(&files().into_iter().filter(|f| f.0 != name).collect());
        refused(&without("audio.wav"), "ファイル構成");
        refused(&without("project.json"), "ファイル構成");
        // Names are changed after writing, as the writer refuses such archives itself.
        let content = |name: &str| files().into_iter().find(|f| f.0 == name).unwrap().1;
        refused(&replace(&with("audio.waX", &content("audio.wav")), b"audio.waX", b"audio.wav"), "同じ名前");
        let mut link = files();
        link.iter_mut().filter(|f| f.0 == "stem_bass.wav").for_each(|f| f.0 = "stem_bass.lnk".into());
        refused(&replace(&pack(&link), b"stem_bass.lnk", b"stem_bass.wav"), "ZIPの形式");
        // One byte in the directory entry of every file: a flag, or the unpacked size.
        let entry = |at: usize, value: u8| {
            let mut archive = PROJECT.to_vec();
            for start in (0..archive.len() - 46).filter(|i| PROJECT[*i..i + 4] == *b"PK\x01\x02") {
                archive[start + at] = value;
            }
            archive
        };
        refused(&entry(8, 1), "ZIPの形式");
        refused(&entry(24, 1), "大きさが一致しません");
        refused(&entry(27, 0x40), "大きすぎます");
        let mut noisy = files();
        noisy.iter_mut().find(|f| f.0 == "audio.wav").unwrap().1[100] ^= 1;
        refused(&pack(&noisy), "ハッシュ");
        for broken in [&PROJECT[..PROJECT.len() - 40], b"", b"PK\x05\x06"] {
            assert!(attempt(broken).is_err());
        }
    }

    #[test]
    fn implausible_contents_are_refused() {
        assert!(attempt(&change("/name", json!("..\\x/last.wav"))).is_ok_and(|(_, song)| song.name == "last.wav"));
        for (pointer, value) in [
            ("/version", json!(2)), ("/version", json!(true)), ("/version", json!(1.0)), ("/format", json!("other")), ("/duration", json!(0.5)), ("/duration", json!("NaN")), ("/sha256", json!({})), ("/options", json!([])),
            ("/options/model", json!("huge")), ("/result/candidates", json!({})), ("/result/candidates", json!({"../x": {"notes": []}})), ("/result/default_candidate", json!("none")), ("/result/candidates/direct/notes/0/end", json!(3)),
            ("/edited/bpm", json!(1000)), ("/lyrics_edited/segments/0/end", json!(9)), ("/result/lyrics", Value::Null), ("/timeline/first_downbeat", json!(1)), ("/karaoke", json!([])), ("/karaoke/settings/extra", json!(1)),
            ("/karaoke/melody/notes/0/instrument", json!("violin")), ("/karaoke/f0", json!(vec![[1., 1.]; 22])), ("/karaoke/f0/0", json!([1201, 1])), ("/karaoke/f0/0", json!([1, -0.1])), ("/karaoke/f0/0", json!([1])),
        ] {
            let archive = if pointer == "/karaoke/settings/extra" { change("/karaoke/settings", json!({"extra": value})) } else { change(pointer, value.clone()) };
            assert!(attempt(&archive).is_err(), "{pointer} {value}");
        }
        assert!(attempt(&change("/karaoke/f0", json!(vec![[1., 1.]; 21]))).is_ok());
    }
}
