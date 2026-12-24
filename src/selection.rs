//! Chooses between transcription candidates by agreement and support in the audio.
use crate::engine::cache::Cache;
use anyhow::{Result, bail};
use serde_json::{Map, Value};
use std::{collections::BTreeMap, path::{Path, PathBuf}};

pub fn select(_candidates: &Map<String, Value>, _audio: &Path, _baseline: &str, _parts: &BTreeMap<String, PathBuf>, _cache: &Cache) -> Result<Value> {
    bail!("未移植です")
}
