//! Pitch of a singing voice.
use crate::model::music::Note;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

/// The RMVPE model, if it was installed.
pub fn installed() -> Option<PathBuf> {
    None
}
/// Frequency and confidence every 10 ms; the frequency is zero where nobody sings.
pub fn yin(_path: &Path, _report: &mut dyn FnMut(f64, &str)) -> Result<Vec<[f32; 2]>> {
    bail!("未移植です")
}
pub fn rmvpe(_path: &Path, _report: &mut dyn FnMut(f64, &str)) -> Result<Vec<[f32; 2]>> {
    bail!("未移植です")
}
pub fn notes(_values: &[[f32; 2]], _duration: f64, _corrected: bool, _min_confidence: f64) -> Vec<Note> {
    Vec::new()
}
