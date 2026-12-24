//! Audio and video files through FFmpeg.
use crate::{paths, process, web::{self, Form, Reply, Upload, answer, blocking, refuse}};
use anyhow::{Context, Result, ensure};
use axum::extract::Multipart;
use serde_json::json;
use std::{path::{Path, PathBuf}, time::Duration};

pub const SUFFIXES: [&str; 9] = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif", ".opus", ".webm"];
pub const LARGEST: u64 = 250 << 20;
pub const TOO_LARGE: &str = "音源は250 MB以内にしてください";

/// FFmpeg from `STEMLINE_FFMPEG`, the data folder, or the search path.
pub fn ffmpeg() -> Result<PathBuf> {
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let configured = ["STEMLINE_FFMPEG", "IMAGEIO_FFMPEG_EXE"].into_iter().filter_map(std::env::var_os).map(PathBuf::from);
    let search = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).map(|p| p.join(name)).collect::<Vec<_>>()).unwrap_or_default();
    configured.chain([paths::data().join("runtime").join(name)]).chain(search).find(|p| p.is_file())
        .context("FFmpegが見つかりません。scripts/Install-Engine.ps1 を実行してください")
}

/// File name without folders and its lower-case extension, if the format is supported.
pub fn name(upload: &Upload) -> Result<(String, String), web::Error> {
    let name = upload.name.rsplit(['/', '\\']).next().filter(|n| !n.is_empty()).unwrap_or("audio.wav");
    let suffix = name.rfind('.').filter(|at| *at > 0).map_or(String::new(), |at| name[at..].to_lowercase());
    if !SUFFIXES.contains(&&*suffix) {
        return Err(refuse(422, "対応する音声ファイルを選択してください"));
    }
    Ok((name.chars().take(180).collect(), suffix))
}

/// Length, tags and streams of a file as FFmpeg describes them.
pub fn describe(path: &Path) -> Result<String> {
    let (_, _, text) = process::output(process::command(ffmpeg()?).args(["-nostdin", "-hide_banner", "-i"]).arg(path), Duration::from_secs(15))?;
    Ok(String::from_utf8_lossy(&text).into_owned())
}
/// Seconds of a described file with sound.
pub fn length(described: &str) -> Option<f64> {
    if !described.lines().any(|l| l.trim_start().starts_with("Stream #") && l.contains(": Audio:")) {
        return None;
    }
    let seconds = |text: &str| -> Option<f64> {
        let mut parts = text.split(':').map(|p| p.trim().parse::<f64>().ok());
        Some(parts.next()?? * 3600. + parts.next()?? * 60. + parts.next()??)
    };
    described.split("Duration: ").nth(1).and_then(|t| seconds(t.split(',').next()?))
}
pub async fn metadata(parts: Multipart) -> Reply {
    let upload = Form::read(parts, LARGEST, TOO_LARGE).await?.take("file")?;
    name(&upload)?;
    let seconds = blocking(|| describe(upload.file.path())).ok().and_then(|text| length(&text));
    answer(json!({"duration": seconds.ok_or_else(|| refuse(422, "音源の長さを読み取れませんでした"))?}))
}

/// Convert part of any supported file to 16 bit stereo at 44.1 kHz.
pub fn normalize(source: &Path, target: &Path, start: f64, length: f64) -> Result<(), web::Error> {
    let mut command = process::command(ffmpeg()?);
    command.args(["-nostdin", "-v", "error", "-y", "-ss", &start.to_string(), "-i"]).arg(source)
        .args(["-t", &length.to_string(), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100", "-f", "wav"]).arg(target);
    match process::output(&mut command, Duration::from_secs(180)) {
        Ok((status, ..)) if status.success() => Ok(()),
        Ok(_) => Err(refuse(422, "音声を読み込めません。ファイルや開始位置を確認してください")),
        Err(_) => Err(refuse(422, "音声の読み込みがタイムアウトしました")),
    }
}

/// Lossless compressed copy of a WAV file.
pub fn flac(source: &Path) -> Result<Vec<u8>> {
    let (status, data, _) = process::output(process::command(ffmpeg()?).args(["-nostdin", "-v", "error", "-i"]).arg(source).args(["-c:a", "flac", "-f", "flac", "-"]), Duration::from_secs(180))?;
    ensure!(status.success(), "音声を圧縮できませんでした");
    Ok(data)
}
