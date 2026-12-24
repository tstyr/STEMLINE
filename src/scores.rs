//! Scores and tablature as MusicXML, and as PDF through MuseScore.
mod musicxml;
mod notation;
mod spelling;

use crate::{install::hex, model::{Checked, Model, at_most, lax}, process, store, tablature::TabSettings};
use anyhow::{Context, Result, bail};
pub use musicxml::musicxml;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::{Path, PathBuf}, time::Duration};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScoreSettings {
    /// Shortest note value, as parts of a quarter note.
    #[serde(deserialize_with = "lax")]
    pub grid: i64,
    pub title: String,
    pub tab: TabSettings,
}
impl Default for ScoreSettings {
    fn default() -> Self {
        Self { grid: 4, title: "STEMLINE Transcription".into(), tab: TabSettings::default() }
    }
}
impl Model for ScoreSettings {
    fn check(&mut self) -> Checked {
        at_most(&self.title, 120, "title")?;
        self.tab.check()
    }
}

/// MuseScore, which turns MusicXML into PDF.
pub fn musescore() -> Option<PathBuf> {
    if let Some(configured) = std::env::var_os("STEMLINE_MUSESCORE").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(configured)).filter(|p| p.is_file());
    }
    let folders: Vec<PathBuf> = std::env::var_os("PATH").map(|v| std::env::split_paths(&v).collect()).unwrap_or_default();
    let named = ["MuseScore4", "mscore", "musescore"].iter().flat_map(|name| folders.iter().map(move |f| f.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))));
    named.chain(["C:/Program Files/MuseScore 4/bin/MuseScore4.exe".into()]).find(|p| p.is_file())
}

/// Print a score.  Equal scores are printed once and kept in `folder`.
pub fn pdf(xml: &str, folder: &Path) -> Result<Vec<u8>> {
    let program = musescore().context("PDF出力にはMuseScore 4を導入し、STEMLINE_MUSESCOREに実行ファイルを指定してください")?;
    fs::create_dir_all(folder)?;
    let name = &hex(&Sha256::digest(xml))[..24];
    let (source, target) = (folder.join(format!("{name}.musicxml")), folder.join(format!("{name}.pdf")));
    let printed = || fs::read(&target).ok().filter(|content| content.starts_with(b"%PDF"));
    if let Some(content) = printed() {
        return Ok(content);
    }
    let temporary = folder.join(format!("{name}.{}.tmp", store::identifier()));
    fs::write(&temporary, xml)?;
    store::replace(&temporary, &source)?;
    // Installations on Windows commonly lack the plugin for work without a screen.
    let platform = if cfg!(windows) { "windows" } else { "offscreen" };
    let mut command = process::command(program);
    command.arg("-o").args([&target, &source]);
    command.envs([("QT_QPA_PLATFORM", platform), ("MU_QT_QPA_PLATFORM", platform), ("QT_QUICK_BACKEND", "software"), ("QT_OPENGL", "software")]);
    match process::output(&mut command, Duration::from_secs(180)) {
        Err(error) if !error.is::<std::io::Error>() => bail!("楽譜PDFの作成がタイムアウトしました"),
        _ => printed().context("MuseScoreで楽譜を出力できません。MusicXMLを取得して内容を確認してください"),
    }
}
