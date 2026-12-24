//! Virtual instruments.
use crate::model::music::Note;
use anyhow::{Result, bail};
use serde_json::Value;
use std::path::Path;

/// Plugin chain for an instrument, if one is configured and can be played on this computer.
/// Its `state` or `amp_state` is the file that defines the sound.
pub fn chain(_instrument: &str) -> Option<Value> {
    None
}
/// Play notes on a chain into a WAV file at 44.1 kHz.
pub fn render(_chain: &Value, _notes: &[Note], _seconds: f64, _target: &Path) -> Result<()> {
    bail!("未移植です")
}
