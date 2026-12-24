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
use std::{collections::BTreeMap, path::Path};

/// `--name value` pairs.
fn options(args: &[String]) -> Result<BTreeMap<String, String>> {
    args.chunks(2).map(|pair| {
        let name = pair[0].strip_prefix("--").with_context(|| format!("不明な引数です: {}", pair[0]))?;
        Ok((name.to_owned(), pair.get(1).with_context(|| format!("{} の値がありません", pair[0]))?.clone()))
    }).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // The server starts itself again for everything that takes long.
    let folder = || args.get(1).map(Path::new).context("フォルダーを指定してください");
    match args.first().map(String::as_str) {
        Some("install") => install::run(options(&args[1..])?),
        Some("check") => {
            nn::load(&paths::runtime())?;
            check::run(options(&args[1..])?)
        }
        Some("login") => models::hub::login(),
        Some("serve") => {
            let port = options(&args[1..])?.remove("port").map(|p| p.parse()).transpose().context("--port は番号で指定してください")?;
            web::serve(port.unwrap_or_else(web::port))
        }
        Some("evaluate") => evaluation::run(&args[1..]),
        Some("version") => {
            println!("{}", web::VERSION);
            Ok(())
        }
        Some("run-job") => engine::run(folder()?),
        Some("run-karaoke") => karaoke::worker::main(folder()?),
        Some("run-tones") => tone::search::run(folder()?),
        Some("run-demo") => tone::demo::run(folder()?),
        Some("run-export") => performance::run(folder()?),
        _ => bail!("使い方: stemline serve | install | login | check | evaluate | version"),
    }
}
