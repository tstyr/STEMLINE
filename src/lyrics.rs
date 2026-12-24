//! Lyrics from singing: recognition and alignment.
use crate::nn::Device;
use anyhow::{Result, bail};
use serde_json::Value;
use std::path::Path;

/// Whether recognition can run on this computer.
pub fn ready() -> bool {
    false
}
/// Words of `stem_vocals.wav` or `audio.wav` with their times.  `report` gets the part that is done.
pub fn extract(_folder: &Path, _options: &Value, _device: &Device, _report: &mut dyn FnMut(f64, &str)) -> Result<Value> {
    bail!("未移植です")
}
