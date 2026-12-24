//! Experimental signal-processing transcription of voice, bass and drums.
use crate::{engine::{activity::Activity, cache::Cache}, model::music::Note};
use anyhow::{Result, bail};
use std::{collections::BTreeMap, path::Path};

pub fn generate(_folder: &Path, _chosen: &[String], _cache: &Cache, _activity: &BTreeMap<String, Activity>) -> Result<Vec<Note>> {
    bail!("未移植です")
}
