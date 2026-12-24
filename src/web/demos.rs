//! Demos that combine sounds found for several parts.
use super::{Body, Error, Reply, answer, blocking, created, file, jobs::finished, missing, refuse, runs, tones::{self, candidates, claim, excerpt, run_folder}};
use crate::{dsp::wav::{self, Format}, model::{dump, parse, rule}, store::{self, Job}, tone::request::DemoRequest, vst::{host::RATE, profile::Profile}};
use anyhow::{Context, Result, ensure};
use axum::{Router, extract::{Path, Query, Request}, routing::{get, post}};
use serde_json::{Value, json};
use std::{collections::HashMap, path::PathBuf, time::Duration};

pub fn routes() -> Router {
    Router::new()
        .route("/api/jobs/{id}/tone-demos", get(history).post(create))
        .route("/api/jobs/{id}/tone-demos/{run}", get(status))
        .route("/api/jobs/{id}/tone-demos/{run}/cancel", post(cancel))
        .route("/api/jobs/{id}/tone-demos/{run}/audio", get(audio))
        .route("/api/jobs/{id}/tone-demos/{run}/download", get(download))
}

const RUN: runs::Kind = runs::Kind {
    command: "run-demo",
    limit: (Duration::from_secs(300), "デモの作成が5分の上限に達しました。区間・パート数を減らしてください"),
    silent: "デモエンジンが終了しました",
    refused: (409, "デモエンジンを起動できませんでした"),
    exclusive: false,
    clean: |_| (),
};

async fn create(Path(id): Path<String>, Body(body): Body<DemoRequest>) -> Reply {
    blocking(|| {
        let found = finished(&id)?;
        if body.end > found.job.duration {
            return Err(refuse(422, "デモ区間が音声を超えています"));
        }
        let root = found.job.folder();
        let (mut layers, mut instruments) = (Vec::new(), Vec::<String>::new());
        let mut sources = Vec::<String>::new();
        for chosen in &body.layers {
            let folder = run_folder(&id, &chosen.run_id)?;
            let mut prepare = || -> Result<Value> {
                let data = runs::status(&folder)?;
                ensure!(candidates(&data).contains(&&*chosen.candidate), "完了した音色候補を選択してください");
                let text = |key: &str| data["request"][key].as_str().map(str::to_owned).context("status.json");
                let (instrument, source) = (text("instrument")?, text("source")?);
                ensure!(!instruments.contains(&instrument), "各パートの音色候補は1つずつ選択してください");
                let candidate = folder.join(&chosen.candidate);
                let mut profile: Profile = parse(store::read_json(&folder.join("request.json"))?["profile"].take())?;
                profile.chain.iter_mut().enumerate().for_each(|(i, plugin)| plugin.state = candidate.join(format!("processor-{i}.state")));
                ensure!(profile.is_available(), "処理PCに音源または候補のstateがありません");
                let settings = store::read_json(&candidate.join("settings.json"))?;
                ensure!(settings.as_array().is_some_and(|s| s.len() == profile.chain.len()), "候補のsettings.jsonを復元できません。音色探索を再実行してください");
                let (notes, preroll) = body.notes(&found.notes, &instrument)?;
                profile.midi(&notes)?;
                let layer = json!({"instrument": instrument, "source": source, "run_id": chosen.run_id, "candidate": chosen.candidate, "profile": profile, "settings": settings, "notes": notes, "preroll": preroll});
                instruments.push(instrument);
                if !sources.contains(&source) {
                    sources.push(source);
                }
                Ok(layer)
            };
            layers.push(prepare().map_err(|e| refuse(422, store::redact(&e.to_string())))?);
        }
        let prepare = || -> Result<_> {
            ensure!(layers.iter().map(|l| l["notes"].as_array().map_or(0, Vec::len)).sum::<usize>() <= 4096, "デモ全体のノートを4096音以内にしてください");
            let has = |name: &str| sources.iter().any(|s| s == name);
            ensure!(!has("other") || !has("guitar") && !has("accompaniment"), "otherと、その追加分離結果guitar/accompanimentは同時に使用できません");
            let mut paths: Vec<_> = sources.iter().map(|s| (format!("reference-{s}.wav"), root.join(format!("stem_{s}.wav")))).collect();
            if body.include_vocals {
                paths.push(("vocals.wav".into(), root.join("stem_vocals.wav")));
            }
            ensure!(paths.iter().all(|(_, path)| path.is_file()), rule("必要な分離音がありません。ボーカル付きには分離したvocalsが必要です"));
            let audio: Vec<_> = paths.into_iter().map(|(name, path)| Ok((name, excerpt(&path, body.start, body.end)?))).collect::<Result<_>>()?;
            Ok((audio, body.fingerprint(&found.notes, &instruments)?))
        };
        let (audio, fingerprint) = prepare().map_err(|e| refuse(422, store::redact(&e.to_string())))?;
        let _edit = store::EDIT.lock();
        claim("別の音色探索・デモが動作中です", "処理PCに音色エンジンがありません")?;
        let mut request = dump(&body);
        request["layers"] = layers.into();
        created(runs::start(&root.join("tone-demos"), &RUN, json!({"request": body, "instruments": instruments, "notes_sha256": fingerprint}), |folder| {
            for (name, audio) in &audio {
                wav::write(&folder.join(name), RATE, audio, Format::Float32)?;
            }
            Ok(store::write_json(&folder.join("request.json"), &request)?)
        })?)
    })
}

fn demo_folder(id: &str, run: &str) -> Result<PathBuf, Error> {
    tones::folder(id, "tone-demos", run, "デモが見つかりません")
}
async fn history(Path(id): Path<String>) -> Reply {
    blocking(|| answer(runs::history(&Job::load(&id)?.ok_or_else(missing)?.folder().join("tone-demos"), 20)?))
}
async fn status(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| {
        let mut data = runs::status(&demo_folder(&id, &run)?)?;
        let notes = finished(&id)?.notes;
        let instruments: Vec<String> = serde_json::from_value(data["instruments"].clone()).unwrap_or_default();
        let same = parse::<DemoRequest>(data["request"].clone()).ok().and_then(|r| r.fingerprint(&notes, &instruments).ok()).is_some_and(|f| data["notes_sha256"] == f);
        data["stale"] = (!same).into();
        answer(data)
    })
}
async fn cancel(Path((id, run)): Path<(String, String)>) -> Reply {
    blocking(|| answer(runs::cancel(&demo_folder(&id, &run)?)?))
}
fn sound(id: &str, run: &str, kind: &str) -> Result<PathBuf, Error> {
    if !["mix", "instrumental", "reference"].contains(&kind) {
        return Err(refuse(404, "デモ音声が見つかりません"));
    }
    let folder = demo_folder(id, run)?;
    if runs::status(&folder)?["status"] != "done" {
        return Err(refuse(409, "デモの完了を待ってください"));
    }
    Ok(folder.join(format!("{kind}.wav")))
}
async fn audio(Path((id, run)): Path<(String, String)>, Query(query): Query<HashMap<String, String>>, request: Request) -> Reply {
    let path = blocking(|| sound(&id, &run, query.get("kind").map_or("mix", |k| k)))?;
    file(&path, "audio/wav", None, request).await
}
async fn download(Path((id, run)): Path<(String, String)>, request: Request) -> Reply {
    let path = blocking(|| sound(&id, &run, "mix"))?;
    file(&path, "audio/wav", Some("stemline-vst-demo.wav"), request).await
}
