mod check;
mod dsp;
mod engine;
mod evaluation;
mod install;
mod json;
mod karaoke;
mod lyrics;
mod media;
mod mix;
mod model;
mod models;
mod nn;
mod npz;
mod paths;
mod performance;
mod process;
mod review;
mod scores;
mod selection;
mod separation;
mod specialists;
mod store;
mod tablature;
mod tone;
mod vst;
mod web;
mod whisper;

use anyhow::{Context, Result, bail};
use std::{collections::BTreeMap, path::Path, time::Instant};

/// `--name value` pairs.
fn options(args: &[String]) -> Result<BTreeMap<String, String>> {
    args.chunks(2).map(|pair| {
        let name = pair[0].strip_prefix("--").with_context(|| format!("不明な引数です: {}", pair[0]))?;
        Ok((name.to_owned(), pair.get(1).with_context(|| format!("{} の値がありません", pair[0]))?.clone()))
    }).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("install") => install::run(options(&args[1..])?),
        Some("check") => {
            nn::load(&paths::runtime())?;
            check::run(options(&args[1..])?)
        }
        Some("serve") => {
            let port = options(&args[1..])?.remove("port").map(|p| p.parse()).transpose().context("--port は番号で指定してください")?;
            web::serve(port.unwrap_or_else(web::port))
        }
        Some("evaluate") => evaluation::run(&args[1..]),
        Some("run-job") => engine::run(Path::new(args.get(1).context("フォルダーを指定してください")?)),
        Some("run-karaoke") => karaoke::worker::main(Path::new(args.get(1).context("フォルダーを指定してください")?)),
        Some("run-tones") => tone::search::run(Path::new(args.get(1).context("フォルダーを指定してください")?)),
        Some("run-demo") => tone::demo::run(Path::new(args.get(1).context("フォルダーを指定してください")?)),
        Some("run-export") => performance::run(Path::new(args.get(1).context("フォルダーを指定してください")?)),
        Some("lab") => lab(&args[1..]),
        _ => bail!("使い方: stemline serve | install | check | evaluate"),
    }
}

fn lab(args: &[String]) -> Result<()> {
    let a = |i: usize| Path::new(&args[i]);
    nn::load(a(0))?;
    let device = nn::Device::choose(&args[1])?;
    let clock = Instant::now();
    match &*args[2] {
        "lyrics" => {
            // lab <runtime> <device> lyrics <cases.json> <jobs> <out.json> <model> [case]...
            let all = store::read_json(a(3))?;
            let mut model = whisper::Recognizer::load(&models::lyrics(&args[6], |s| { println!("{s}"); Ok(()) })?, &device)?;
            println!("loaded {:?}", clock.elapsed());
            let mut out = serde_json::Map::new();
            for (name, case) in all.as_object().context("cases")?.iter().filter(|(n, _)| args.len() == 7 || args[7..].contains(n)) {
                let start = Instant::now();
                let value = lyrics::recognize(&mut model, &a(4).join(case["folder"].as_str().unwrap_or_default()), &case["options"], &mut |_, _| ()).unwrap_or_else(|e| serde_json::json!({"error": format!("{e:#}")}));
                eprintln!("{name} {:.2} {} {}", start.elapsed().as_secs_f64(), value["segments"].as_array().map_or(0, Vec::len), value["error"]);
                out.insert(name.clone(), serde_json::json!({"seconds": start.elapsed().as_secs_f64(), "value": value}));
            }
            std::fs::write(a(5), serde_json::to_string_pretty(&out)?)?;
        }
        "separate" => {
            let weights: Vec<_> = args[5..].iter().map(|v| v.into()).collect();
            let wanted = if args[5].contains("5c90dfd2") { separation::Wanted::Refined } else { separation::Wanted::All };
            separation::separate(a(3), a(4), &weights, &device, &separation::Settings::preset("standard", None), wanted, |w| { println!("{w:?} {:?}", clock.elapsed()); Ok(()) })?;
        }
        "drums" => {
            let audio = dsp::resample::load_mono(a(3), nn::drums::RATE)?;
            let mut model = nn::drums::Model::load(a(5))?;
            println!("loaded {:?}", clock.elapsed());
            std::fs::write(a(4), bytemuck::cast_slice(&model.activations(&audio)?))?;
        }
        _ => {
            let audio = dsp::resample::load_mono(a(3), nn::bass::RATE)?;
            let mut model = nn::bass::Model::load(a(5), &device)?;
            println!("loaded {:?}", clock.elapsed());
            let c = model.transposed(&audio, |_, _| { println!("{:?}", clock.elapsed()); Ok(()) })?;
            println!("{} notes", nn::bass::decode(&c, 0.12, 0.3, 0.05).len());
            std::fs::write(a(4), bytemuck::cast_slice(&[c.onset, c.offset, c.frame, c.velocity].concat()))?;
        }
    }
    println!("{:?}", clock.elapsed());
    Ok(())
}
