//! Results of finished stages, addressed by their input, settings and algorithm version.
use crate::{install::{digest, hex}, json, paths, store};
use anyhow::Result;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{cell::Cell, collections::BTreeMap, fs, path::{Path, PathBuf}};

/// Raise a number when a change alters the results of that kind of stage.
const VERSIONS: [(&str, u32); 6] = [("stems", 1), ("transcription", 1), ("specialist", 1), ("expert", 1), ("selection", 1), ("lyrics", 1)];

fn family(stage: &str) -> &'static str {
    match stage {
        "stems" | "refined-stems" => "stems",
        "lyrics" => "lyrics",
        _ if stage.starts_with("specialist-") => "specialist",
        _ if stage.starts_with("expert-") => "expert",
        _ if stage.starts_with("selection") => "selection",
        _ => "transcription",
    }
}

pub struct Cache {
    pub folder: PathBuf,
    pub enabled: bool,
    root: PathBuf,
    pub audio: String,
    pub hits: Cell<usize>,
}

impl Cache {
    pub fn new(folder: &Path, enabled: bool) -> Result<Self> {
        let root = std::env::var_os("STEMLINE_CACHE_ROOT").map_or_else(|| paths::data().join("cache"), PathBuf::from);
        Ok(Self { folder: folder.to_owned(), enabled, root, audio: digest(&folder.join("audio.wav"))?, hits: Cell::new(0) })
    }
    pub fn revision() -> String {
        VERSIONS.map(|(name, version)| format!("{name}-{version}")).join(" ")
    }
    fn key(&self, stage: &str, settings: &Value) -> String {
        let family = family(stage);
        let version = VERSIONS.iter().find(|(name, _)| *name == family).unwrap().1;
        let content = json!({"audio": self.audio, "format": "rust", "version": version, "stage": stage, "settings": settings});
        hex(&Sha256::digest(json::python(&content, json::Style { sorted: true, ascii: false, compact: true })))
    }
    fn folders(&self) -> [PathBuf; 2] {
        [self.folder.join("checkpoints"), self.root.clone()]
    }

    pub fn get_bytes(&self, stage: &str, settings: &Value) -> Option<Vec<u8>> {
        let name = self.key(stage, settings);
        let found = self.enabled.then(|| self.folders().iter().find_map(|f| fs::read(f.join(format!("{name}.bin"))).ok())).flatten()?;
        // The first bytes tell whether the file is complete.
        let (length, content) = found.split_first_chunk()?;
        (u64::from_le_bytes(*length) == content.len() as u64).then(|| {
            self.hits.update(|h| h + 1);
            content.to_vec()
        })
    }
    pub fn put_bytes(&self, stage: &str, settings: &Value, content: &[u8]) -> Result<()> {
        let name = self.key(stage, settings);
        for folder in self.folders().iter().filter(|_| self.enabled) {
            fs::create_dir_all(folder)?;
            let temporary = folder.join(format!("{name}.{}.tmp", std::process::id()));
            fs::write(&temporary, [&(content.len() as u64).to_le_bytes(), content].concat())?;
            store::replace(&temporary, &folder.join(format!("{name}.bin")))?;
        }
        Ok(())
    }
    pub fn get<T: DeserializeOwned>(&self, stage: &str, settings: &Value) -> Option<T> {
        let name = format!("{}.json", self.key(stage, settings));
        let found = self.enabled.then(|| self.folders().iter().find_map(|f| serde_json::from_slice(&fs::read(f.join(&name)).ok()?).ok())).flatten()?;
        self.hits.update(|h| h + 1);
        Some(found)
    }
    pub fn put(&self, stage: &str, settings: &Value, value: &impl Serialize) -> Result<()> {
        let name = format!("{}.json", self.key(stage, settings));
        for folder in self.folders().iter().filter(|_| self.enabled) {
            fs::create_dir_all(folder)?;
            store::write_json(&folder.join(&name), value)?;
        }
        Ok(())
    }

    /// Copy separated parts back into the job if every file is intact.
    pub fn restore_stems(&self, stage: &str, settings: &Value, names: &[&str]) -> Option<Vec<String>> {
        let folder = self.root.join(self.key(stage, settings));
        let files: BTreeMap<String, String> = self.enabled.then(|| serde_json::from_slice(&fs::read(folder.join("complete.json")).ok()?).ok()).flatten()?;
        let file = |name: &str| format!("stem_{name}.wav");
        let intact = files.len() == names.len() && names.iter().all(|name| files.get(&file(name)).is_some_and(|sha| digest(&folder.join(file(name))).is_ok_and(|found| found == *sha)));
        if !intact || names.iter().any(|name| fs::copy(folder.join(file(name)), self.folder.join(file(name))).is_err()) {
            return None;
        }
        self.hits.update(|h| h + 1);
        Some(names.iter().map(|n| n.to_string()).collect())
    }
    pub fn save_stems(&self, stage: &str, settings: &Value, names: &[String]) -> Result<()> {
        if !self.enabled {
            return Ok(());
        }
        let folder = self.root.join(self.key(stage, settings));
        fs::create_dir_all(&folder)?;
        let mut files = BTreeMap::new();
        for name in names.iter().map(|n| format!("stem_{n}.wav")) {
            let temporary = folder.join(format!("{name}.tmp"));
            fs::copy(self.folder.join(&name), &temporary)?;
            store::replace(&temporary, &folder.join(&name))?;
            files.insert(name.clone(), digest(&self.folder.join(&name))?);
        }
        store::write_json(&folder.join("complete.json"), &files)
    }
}
