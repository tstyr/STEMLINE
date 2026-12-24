//! Lyrics from singing: recognition and alignment.
use crate::nn::Device;
use anyhow::{Result, bail};
use serde_json::Value;
use std::path::Path;

/// Whether recognition can run on this computer.
pub fn ready() -> bool {
    false
}
pub fn extract(_folder: &Path, _options: &Value, _device: &Device) -> Result<Value> {
    bail!("未移植です")
}
