//! Archive of NumPy arrays with one array `values` of pitch and confidence.
use anyhow::{Result, bail};
use std::path::Path;

pub fn read(_path: &Path) -> Result<Vec<[f32; 2]>> {
    bail!("未移植です")
}
pub fn write(_path: &Path, _values: &[[f32; 2]]) -> Result<()> {
    bail!("未移植です")
}
