//! Search for the sound of a part.
use super::{Archive, Body, Error, Reply, answer, attachment, blocking, created, file, jobs::finished, missing, queue, refuse, runs};
use crate::{dsp::{resample::poly, wav::{self, Format, Reader}}, model::{articulation::LEAD, dump, music::{Note, midi}, parse, rule, timeline::Timeline}, store::{self, Job}, tone::{features::features, request::MatchRequest},
    vst::{host::{RATE, ready}, profile::{Profile, profiles}}};
use anyhow::{Context, Result, ensure};
use axum::{Router, extract::{Path, Query, Request}, routing::{get, post}};
use serde_json::{Value, json};
use std::{collections::HashMap, fs, path::PathBuf, time::Duration};

pub fn routes() -> Router {
    Router::new()
        .route("/api/tones/capabilities", get(capabilities))
        .route("/api/jobs/{id}/tones", get(history).post(create))
        .route("/api/jobs/{id}/tones/{run}", get(status))
        .route("/api/jobs/{id}/tones/{run}/cancel", post(cancel))
        .route("/api/jobs/{id}/tones/{run}/audio", get(audio))
        .route("/api/jobs/{id}/tones/{run}/download", get(download))
}

const RUN: runs::Kind = runs::Kind {
    command: "run-tones",
    limit: (Duration::from_secs(300), "音色探索が5分の上限に達しました。区間・探索回数を減らしてください"),
    silent: "音色エンジンが終了しました",
    refused: (409, "音色エンジンを起動できませんでした"),
    exclusive: false,
    clean: |_| (),
};
const README: &str = "探索結果は実験的です。stateはDawDreamer専用形式で、DAW共通プリセットではありません。\n\
    settings.jsonのnormalized_valueは0〜1のホスト値です。実単位・ノブ表示値とは異なります。\n\
    同じプラグイン・バージョンと元のサンプルライブラリが必要です。\n\
    奏法付きplayback.midには0.2秒の準備区間があります（playback.jsonのlead_secondsを参照）。VSTデモでは除去済みです。\n\
    phrase.midは通常のノートと奏法注記、playback.midは音源固有のキースイッチ・CC・ベンドを含みます。\n\
    音源・エフェクト本体は含みません。プロジェクトZIPとは別に保存してください。\n";

async fn capabilities() -> Reply {
    blocking(|| {
        let Ok(profiles) = profiles() else {
            return answer(json!({"ready": false, "profiles": [], "message": "処理PCの音色プロファイル設定を確認してください"}));
        };
        let ready = !profiles.is_empty() && ready();
        let public: Vec<Value> = profiles.iter().map(|p| json!({
            "id": p.id, "name": p.name, "instruments": p.instruments, "articulations": p.articulations.keys().filter(|k| *k != "normal").collect::<Vec<_>>(),
            "pitch_bend_range": p.pitch_bend_range, "available": p.is_available(),
        })).collect();
        let message = if ready { "実験的な音色探索です。処理PC上の音源・エフェクトを使います。" } else { "処理PCで音色エンジンとプロファイルを準備してください。手順：docs/tone-matching.md" };
        answer(json!({"ready": ready && profiles.iter().any(Profile::is_available), "profiles": public, "message": message}))
    })
}

/// Refuse to start unless this computer is free for plugins.  The caller holds [`store::EDIT`].
pub fn claim(occupied: &str, absent: &str) -> Result<(), Error> {
    if runs::busy() || queue::karaoke()? {
        return Err(refuse(409, occupied));
    }
    if ready() { Ok(()) } else { Err(refuse(409, absent)) }
}
/// Part of a separated recording at [`RATE`].
pub fn excerpt(path: &std::path::Path, start: f64, end: f64) -> Result<Vec<Vec<f32>>> {
    let mut reader = Reader::open(path)?;
    let samples = |seconds: f64, rate: usize| (seconds * rate as f64).round_ties_even() as usize;
    let (from, rate) = (reader.rate, reader.rate);
    let sound = reader.read(samples(start, from), samples(end - start, from))?;
    let count = samples(end - start, RATE);
    let mut channels: Vec<Vec<f32>> = (0..reader.channels).map(|c| poly(&sound.iter().skip(c).step_by(reader.channels).copied().collect::<Vec<_>>(), RATE, rate)).collect();
    ensure!(channels.len() <= 2 && channels[0].len() + 2 >= count && sound.iter().all(|v| v.is_finite()), rule("分離音の長さ・形式が不正です"));
    channels.iter_mut().for_each(|c| c.resize(count, 0.));
    Ok(channels)
}

async fn create(Path(id): Path<String>, Body(body): Body<MatchRequest>) -> Reply {
    blocking(|| {
        let found = finished(&id)?;
        if body.end > found.job.duration {
            return Err(refuse(422, "音色探索の区間が音声を超えています"));
        }
        let folder = found.job.folder();
        let prepare = || -> Result<_> {
            let profile = profiles()?.into_iter().find(|p| p.id == body.profile_id && p.plays(&body.instrument)).context("対象楽器に対応する音色プロファイルを選択してください")?;
            ensure!(profile.is_available(), "処理PCにプラグインまたは初期stateがありません");
            let notes = body.notes(&found.notes)?;
            // Unsupported techniques are refused before a plugin is started.
            profile.midi(&notes)?;
            let source = folder.join(format!("stem_{}.wav", body.source));
            ensure!(source.is_file(), "選択した分離音がありません。分離・伴奏の追加分離を実行してください");
            let audio = excerpt(&source, body.start, body.end)?;
            features(&audio, RATE, false)?;
            Ok((profile, notes, audio))
        };
        let (profile, notes, audio) = prepare().map_err(|e| refuse(422, e.to_string()))?;
        let _edit = store::EDIT.lock();
        claim("別の音色探索が動作中です。完了または中止後に開始してください", "処理PCに音色エンジンがありません。docs/tone-matching.mdを確認してください")?;
        let status = json!({"request": body, "profile_name": profile.name, "notes_sha256": body.fingerprint(&found.notes)?});
        created(runs::start(&folder.join("tones"), &RUN, status, |folder| {
            wav::write(&folder.join("reference.wav"), RATE, &audio, Format::Float32)?;
            Ok(store::write_json(&folder.join("request.json"), &json!({"profile": profile, "notes": notes, "trials": body.trials}))?)
        })?)
    })
}

/// Folder of a run of `kind`; `unknown` is the answer if there is none.
pub fn folder(id: &str, kind: &str, run: &str, unknown: &str) -> Result<PathBuf, Error> {
    let folder = Job::load(id)?.ok_or_else(missing)?.folder().join(kind).join(run);
    if store::is_identifier(run) && folder.join("status.json").is_file() { Ok(folder) } else { Err(refuse(404, unknown)) }
}
pub fn run_folder(id: &str, run: &str) -> Result<PathBuf, Error> {
    folder(id, "tones", run, "音色探索が見つかりません")
}
async fn history(Path(id): Path<String>) -> Reply {
    blocking(|| answer(runs::history(&Job::load(&id)?.ok_or_else(missing)?.folder().join("tones"), 20)?))
}
/// State of a run, and whether its notes were edited since then.
fn current(id: &str, run: &str) -> Result<(PathBuf, Value), Error> {
    let folder = run_folder(id, run)?;
    let mut data = runs::status(&folder)?;
    let notes = finished(id)?.notes;
    let same = parse::<MatchRequest>(data["request"].clone()).ok().and_then(|r| r.fingerprint(&notes).ok()).is_some_and(|f| data["notes_sha256"] == f);
    data["stale"] = (!same).into();
    Ok((folder, data))
}
async fn status(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(current(&id, &run)?.1))
}
async fn cancel(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(runs::cancel(&run_folder(&id, &run)?)?))
}
/// Names of the sounds that a finished run has found.
pub fn candidates(data: &Value) -> Vec<&str> {
    let list = data["result"]["candidates"].as_array().filter(|_| data["status"] == "done");
    list.into_iter().flatten().filter_map(|c| c["id"].as_str()).collect()
}
async fn audio(Path((id, run)): Path<(String, String)>, Query(query): Query<HashMap<String, String>>, request: Request) -> Reply {
    let name = query.get("candidate").map_or("reference", |c| c);
    let path = blocking(|| -> Result<_, Error> {
        let folder = run_folder(&id, &run)?;
        Ok(if name == "reference" { folder.join("reference.wav") } else if candidates(&runs::status(&folder)?).contains(&name) { folder.join(name).join("preview.wav") } else {
            return Err(refuse(404, "試聴候補が見つかりません"));
        })
    })?;
    file(&path, "audio/wav", None, request).await
}
async fn download(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| {
        let (folder, data) = current(&id, &run)?;
        if data["status"] != "done" {
            return Err(refuse(409, "音色探索の完了を待ってください"));
        }
        let request = store::read_json(&folder.join("request.json"))?;
        let profile: Profile = parse(request["profile"].clone()).map_err(anyhow::Error::from)?;
        let notes: Vec<Note> = serde_json::from_value(request["notes"].clone()).context("request.json")?;
        let playback = json!({
            "note_map": dump(&profile.note_map), "midi_channel": profile.midi_channel.unwrap_or(if profile.is_drums() { 10 } else { 1 }), "lead_seconds": if profile.performs(&notes) { LEAD } else { 0. },
            "pitch_bend_range": profile.pitch_bend_range, "send_bend_range": profile.send_bend_range, "articulations": profile.articulations,
        });
        let mut archive = Archive::new();
        archive.add("manifest.json", data.to_string().as_bytes())?;
        archive.add_file("reference.wav", &folder.join("reference.wav"))?;
        archive.add("phrase.mid", &midi(&notes, &Timeline::default(), None))?;
        archive.add("playback.mid", &profile.midi(&notes)?)?;
        archive.add("playback.json", playback.to_string().as_bytes())?;
        for candidate in candidates(&data) {
            for entry in fs::read_dir(folder.join(candidate))?.flatten().filter(|e| e.path().is_file()) {
                let name = entry.file_name().to_string_lossy().into_owned();
                let is_state = name.strip_prefix("processor-").and_then(|n| n.strip_suffix(".state")).is_some_and(|n| matches!(n.as_bytes(), [b'0'..=b'4']));
                if is_state || matches!(&*name, "settings.json" | "preview.wav") {
                    archive.add_file(&format!("{candidate}/{name}"), &entry.path())?;
                }
            }
        }
        archive.add("README.txt", README.as_bytes())?;
        attachment(archive.finish()?, "application/zip", "stemline-tones.zip")
    })
}
