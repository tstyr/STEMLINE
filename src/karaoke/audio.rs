use anyhow::{Result, bail};
use serde_json::Value;
use std::path::Path;

/// First stage of a karaoke job.
pub fn initial(_folder: &Path, _options: &Value) -> Result<()> {
    bail!("未移植です")
}
