//! Analysis of one job in a process of its own.
//!
//! Progress leaves the process as lines of `@@` followed by JSON.
pub mod activity;
pub mod cache;
pub mod checkpoint;
mod experts;
pub mod resources;
mod runner;

use crate::{models, nn, paths, store};
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::{io::Write, path::Path};

/// Tell the server how far the job is.
pub fn emit(progress: f64, stage: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "@@{}", json!({"progress": progress, "stage": stage}));
    let _ = out.flush();
}

/// `stemline run-job <folder>`
pub fn run(folder: &Path) -> Result<()> {
    let options = store::read_json(&folder.join("options.json"))?;
    for name in ["recovery.json", "live-roll.json"] {
        let _ = std::fs::remove_file(folder.join(name));
    }
    let Err(error) = runner::run(folder, &options) else { return Ok(()) };
    let error = if resources::is_memory(&error) || error.is::<resources::Limit>() {
        shortage(folder, &options)?.to_owned()
    } else {
        format!("{error:#}")
    };
    println!("@@{}", json!({"error": error}));
    std::process::exit(1)
}

/// Offer to run the job again with less memory, and return the text for the user.
pub fn shortage(folder: &Path, options: &Value) -> Result<&'static str> {
    if !folder.join("recovery.json").exists() {
        resources::write_recovery(folder, &json!({"kind": "resource_limit", "automatic_retry": false, "cache_enabled": options["use_cache"] != false,
            "message": "メモリ・作業容量が不足しています。保存済み工程は保持しています。区間を短くするかモデルを小さくして再実行してください。"}))?;
    }
    Ok("メモリ・作業容量が不足しています。保存済み工程を保持しています。メモリ節約を有効にし、短い区間または小さいモデルで再実行してください。")
}

/// What this computer can run.
pub fn probe() -> Value {
    let gpu = nn::adapters().into_iter().find(|a| nn::is_wanted(&a.name));
    let ready = paths::runtime().is_file();
    let mut found = json!({"muscriptor": ready, "engine_ready": ready, "lyrics": ready, "specialists": true, "demucs": ready, "device": "cpu", "gpu": null,
        "band_models": models::band_installed(), "hf_login": models::hub::logged_in(),
        "message": if ready { "モデルの利用許諾と短い音源での動作確認が必要です" } else { "処理PCで scripts/Install-Engine.ps1 を実行してください" }});
    if let Some(gpu) = gpu {
        found["device"] = "cuda".into();
        found["gpu"] = gpu.name.into();
        found["vram_gb"] = ((gpu.memory as f64 / 2f64.powi(30) * 10.).round_ties_even() / 10.).into();
        found["runtime"] = "DirectML".into();
    }
    found
}

/// The notes of a job whose lyrics stage failed or was interrupted, if they were finished with
/// exactly these options.
pub fn saved(folder: &Path, options: &Value) -> Option<Value> {
    if options["task"] != "both" || options["backend"].as_str().is_some_and(|b| b != "local") {
        return None;
    }
    let mut saved = store::read_json(&folder.join("midi-result.json")).ok()?;
    (saved["options"] == *options && saved["result"]["candidates"].as_object().is_some_and(|c| !c.is_empty())).then(|| saved["result"].take())
}
fn save(folder: &Path, options: &Value, result: &Value) -> Result<()> {
    store::write_json(&folder.join("midi-result.json"), &json!({"options": options, "result": result}))
}

/// The device for a job, or why the wished one cannot be used.
fn device(wanted: &str) -> Result<nn::Device> {
    if wanted == "cuda" && nn::adapters().is_empty() {
        bail!("GPUを利用できません。診断を確認してください");
    }
    nn::Device::choose(if wanted == "cuda" { "gpu" } else { wanted })
}
