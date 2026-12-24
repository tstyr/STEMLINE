//! `stemline check`: runs the note model on one file and writes tokens, notes and timings, to
//! compare implementations, precisions and GPUs.
use crate::{engine::checkpoint::Engine, nn::{self, muscriptor::Transcriber}};
use anyhow::{Context, Result};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};

pub fn run(mut options: BTreeMap<String, String>) -> Result<()> {
    let mut take = |name: &str| options.remove(name);
    let report = json!({"adapters": nn::adapters()});
    println!("{report}");
    let Some(model) = take("model") else { return Ok(()) };
    let audio = PathBuf::from(take("audio").context("--audio が必要です")?);
    let out = PathBuf::from(take("out").context("--out が必要です")?);
    let device = nn::Device::choose(&take("device").unwrap_or("auto".into()))?;
    let half = device.is_gpu() && match take("precision").as_deref() {
        Some(precision) => precision == "half",
        None => Engine::half(model.as_ref()),
    };
    fs::create_dir_all(&out)?;
    let clock = Instant::now();
    let mut transcriber = Transcriber::load(model.as_ref(), &device, half, |_, _| Ok(()))?;
    println!("{}", json!({"device": format!("{device:?}"), "half": half, "load_seconds": clock.elapsed().as_secs_f64(), "gpu_bytes": nn::memory(&device).map(|m| m.used)}));
    if let Some(limit) = take("limit") {
        transcriber.limit = limit.parse()?;
    }
    // One case per item: `name:instrument,instrument;name:`.
    for case in take("cases").unwrap_or("all:".into()).split(';') {
        let (name, list) = case.split_once(':').context("--cases は 名前:楽器,楽器 の形です")?;
        let instruments: Vec<String> = list.split(',').filter(|v| !v.is_empty()).map(str::to_owned).collect();
        transcriber.history.clear();
        let clock = Instant::now();
        let notes = transcriber.transcribe(&audio, &instruments, |_, _, _, _| Ok(()))?;
        let seconds = clock.elapsed().as_secs_f64();
        let tokens: usize = transcriber.history.iter().map(Vec::len).sum();
        let list: Vec<_> = notes.iter().map(|n| json!([n.instrument, n.pitch, (n.start * 1e4).round() / 1e4, (n.end * 1e4).round() / 1e4])).collect();
        fs::write(out.join(format!("{name}.json")), json!({"tokens": transcriber.history, "notes": list, "seconds": seconds}).to_string())?;
        println!("{}", json!({"case": name, "chunks": transcriber.history.len(), "tokens": tokens, "notes": notes.len(), "seconds": seconds, "gpu_bytes": nn::memory(&device).map(|m| m.used)}));
    }
    Ok(())
}
