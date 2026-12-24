//! Performances of the parts of a project on local plugins, as audio files.
use super::{Body, Error, Reply, answer, blocking, created, file, jobs::{self, finished}, refuse, runs, tones::{self, claim}};
use crate::{engine::resources::free_disk, model::{Checked, Model, at_most, lax, limit, music::{Note, program}, yes}, paths, performance::{FORMATS, SCRATCH}, review::stem_for, store, vst};
use anyhow::{Result, ensure};
use axum::{Router, body, extract::{Path, Query, Request}, http::header, response::{IntoResponse, Response}, routing::{get, post}};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{collections::{BTreeMap, HashMap}, fs, io::{Seek, SeekFrom}, path::PathBuf, time::Duration};
use tokio::io::AsyncReadExt;

pub fn routes() -> Router {
    Router::new()
        .route("/api/jobs/{id}/audio-exports", get(history).post(create))
        .route("/api/jobs/{id}/audio-exports/{run}", get(status))
        .route("/api/jobs/{id}/audio-exports/{run}/cancel", post(cancel))
        .route("/api/jobs/{id}/audio-exports/{run}/download", get(download))
}

const fn kind(hours: u64, exceeded: &'static str) -> runs::Kind {
    runs::Kind {
        command: "run-export", limit: (Duration::from_secs(3600 * hours), exceeded), silent: "VSTエンジンが終了しました", refused: (409, "VSTエンジンを起動できませんでした"), exclusive: false,
        clean: |folder| SCRATCH.iter().for_each(|name| { let _ = fs::remove_file(folder.join(name)); }),
    }
}
const RUN: runs::Kind = kind(1, "音声書き出しが1時間の上限に達しました");
const RUN_WITH_SEPARATION: runs::Kind = kind(2, "ボーカル分離と音声書き出しが2時間の上限に達しました");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    formats: Vec<String>,
    /// All parts unless one is given.
    #[serde(default)]
    part: Option<String>,
    #[serde(default, deserialize_with = "lax")]
    include_vocals: bool,
    #[serde(default = "yes", deserialize_with = "lax")]
    match_dynamics: bool,
}
impl Model for Export {
    fn check(&mut self) -> Checked {
        self.formats.sort();
        self.formats.dedup();
        limit(!self.formats.is_empty() && self.formats.iter().all(|f| FORMATS.contains(&&**f)), "formats")?;
        at_most(self.part.as_deref().unwrap_or(""), 50, "part")
    }
}

/// Chains for the parts that can be played.
fn chains<'a>(parts: impl Iterator<Item = &'a str>) -> Result<BTreeMap<&'a str, Value>> {
    parts.filter_map(|part| vst::route(part).map(|chain| Some((part, chain?))).transpose()).collect()
}
fn names(chains: &BTreeMap<&str, Value>) -> Map<String, Value> {
    chains.iter().map(|(part, chain)| ((*part).to_owned(), chain["name"].clone())).collect()
}

async fn history(Path(id): Path<String>) -> Reply {
    blocking(|| {
        let found = finished(&id)?;
        let runs = runs::history(&found.job.folder().join("audio-exports"), 12)?;
        answer(json!({"parts": names(&chains(found.notes.iter().map(|n| &*n.instrument)).unwrap_or_default()), "runs": runs}))
    })
}

async fn create(Path(id): Path<String>, Body(body): Body<Export>) -> Reply {
    blocking(|| {
        let found = finished(&id)?;
        if body.include_vocals && body.part.is_some() {
            return Err(refuse(422, "分離ボーカルを重ねるには全パートを選んでください"));
        }
        let (root, duration) = (found.job.folder(), found.job.duration);
        let mut groups = BTreeMap::<&str, Vec<&Note>>::new();
        for note in found.notes.iter().filter(|n| body.part.as_ref().is_none_or(|p| *p == n.instrument) && !(body.include_vocals && n.instrument == "voice")) {
            groups.entry(&note.instrument).or_default().push(note);
        }
        let stems: Vec<&str> = found.result["stems"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        // A stem of the analysis, or the one that an earlier export has separated.
        let vocals = body.include_vocals.then(|| Some(root.join("stem_vocals.wav")).filter(|p| stems.contains(&"vocals") && p.is_file()).unwrap_or_else(|| root.join("export-vocals.wav")));
        let separate = vocals.as_ref().is_some_and(|p| !p.is_file());
        if separate && jobs::probe(false)["demucs"] != true {
            return Err(refuse(409, "処理PCにボーカル分離エンジンがありません"));
        }
        if groups.is_empty() && vocals.is_none() {
            return Err(refuse(422, "書き出すノートがありません"));
        }
        let chains = chains(groups.keys().copied()).ok().filter(|_| groups.keys().all(|part| program(part).is_some())).ok_or_else(|| refuse(409, "処理PCのVST設定を確認してください"))?;
        if groups.keys().any(|part| !chains.contains_key(part)) {
            return Err(refuse(409, "音源が未設定です。処理PCで scripts/Install-AudioExport.ps1 を実行してください"));
        }
        let references: BTreeMap<&str, PathBuf> = chains.keys().filter(|_| body.match_dynamics).filter_map(|part| Some((*part, stem_for(part, &root, &stems)?))).collect();
        // Every part as 24 bit stereo in every format, once more as a working file, and the mix.
        let mixed = body.include_vocals as usize;
        let sizes = 3 * ((chains.len() + 2 * mixed) * body.formats.len() + 1) + 8 * mixed + 4;
        if free_disk(&paths::data()).is_some_and(|free| (duration + 2.) * 44100. * 2. * sizes as f64 > free as f64) {
            return Err(refuse(507, "書き出し先の空き容量を確保してください"));
        }
        let _edit = store::EDIT.lock();
        claim("処理PCで別のVST処理が実行中です", "処理PCのVSTエンジンをセットアップしてください")?;
        let status = json!({
            "formats": body.formats, "include_vocals": body.include_vocals, "matched_parts": references.keys().collect::<Vec<_>>(),
            "phase": if separate { "vocals" } else { "render" }, "parts": names(&chains),
        });
        let tracks: Vec<Value> = chains.iter().map(|(part, chain)| {
            let mut track = chain.clone();
            (track["instrument"], track["notes"], track["reference"]) = ((*part).into(), json!(groups[part]), json!(references.get(part)));
            track
        }).collect();
        created(runs::start(&root.join("audio-exports"), if separate { &RUN_WITH_SEPARATION } else { &RUN }, status, |folder| {
            Ok(store::write_json(&folder.join("request.json"), &json!({"formats": body.formats, "duration": duration, "vocals": vocals, "tracks": tracks}))?)
        })?)
    })
}

fn export_folder(id: &str, run: &str) -> Result<PathBuf, Error> {
    tones::folder(id, "audio-exports", run, "書き出しが見つかりません")
}
async fn status(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(runs::status(&export_folder(&id, &run)?)?))
}
async fn cancel(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(runs::cancel(&export_folder(&id, &run)?)?))
}
async fn download(Path((id, run)): Path<(String, String)>, Query(query): Query<HashMap<String, String>>, request: Request) -> Reply {
    let (archive, data) = blocking(|| -> Result<_, Error> {
        let folder = export_folder(&id, &run)?;
        Ok((folder.join("audio.zip"), runs::status(&folder)?))
    })?;
    if data["status"] != "done" {
        return Err(refuse(409, "書き出しの完了を待ってください"));
    }
    let Some(name) = query.get("file") else { return file(&archive, "application/zip", Some("stemline-performance.zip"), request).await };
    if !data["result"]["files"].as_array().is_some_and(|files| files.iter().any(|f| f == name)) {
        return Err(refuse(404, "演奏ファイルが見つかりません"));
    }
    let media = match name.rsplit('.').next() { Some("flac") => "audio/flac", Some("mp3") => "audio/mpeg", _ => "audio/wav" };
    let (source, size) = blocking(|| -> Result<_> {
        let mut source = fs::File::open(&archive)?;
        let (start, size) = {
            let mut zip = zip::ZipArchive::new(&source)?;
            let entry = zip.by_name(name)?;
            ensure!(entry.compression() == zip::CompressionMethod::Stored, "audio.zip");
            (entry.data_start(), entry.size())
        };
        source.seek(SeekFrom::Start(start))?;
        Ok((source, size))
    })?;
    let blocks = tokio_util::io::ReaderStream::with_capacity(tokio::fs::File::from_std(source).take(size), 256 << 10);
    let mut response: Response = body::Body::from_stream(blocks).into_response();
    response.headers_mut().insert(header::CONTENT_LENGTH, size.into());
    response.headers_mut().insert(header::CONTENT_TYPE, media.parse().unwrap());
    response.headers_mut().insert(header::CONTENT_DISPOSITION, format!("attachment; filename=\"{name}\"").parse().map_err(|_| refuse(404, "演奏ファイルが見つかりません"))?);
    Ok(response)
}
