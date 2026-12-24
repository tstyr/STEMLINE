//! Beat tracking.
use crate::model::timeline::Timeline;
use anyhow::{Result, bail};
use std::path::Path;

/// Tempo, meter and beats of a recording.
pub fn analyze(_path: &Path) -> Result<Timeline> {
    bail!("テンポを推定できる音声がありません。手動で指定してください")
}
