//! The plugins of a profile, whose sound can be varied.
use super::{host::{Host, RATE}, profile::{ParameterValue, Profile, Setting}};
use crate::{install::hex, model::{articulation::LEAD, music::Note, parse}, store};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, BTreeSet}, fs, path::{Path, PathBuf}};

const STATE: &str = "初期stateを読み込めませんでした";

/// Parameters of one plugin.
struct Parameters {
    /// A displayed name can depend on the current sound ("FX A1 -"), so the stable name for the
    /// host ("FX A1 Param 1") counts as well.
    names: BTreeMap<String, Vec<i64>>,
    known: BTreeSet<i64>,
}
impl Parameters {
    fn new(described: Value) -> Result<Self> {
        let described: Vec<(i64, String, String)> = serde_json::from_value(described)?;
        let mut names = BTreeMap::<_, Vec<_>>::new();
        for (index, shown, stable) in &described {
            for name in [shown, stable] {
                let found = names.entry(name.clone()).or_default();
                if !found.contains(index) {
                    found.push(*index);
                }
            }
        }
        Ok(Self { names, known: described.iter().map(|p| p.0).collect() })
    }
    fn only(&self, name: &str) -> Option<i64> {
        match self.names.get(name).map(Vec::as_slice) { Some([index]) => Some(*index), _ => None }
    }
}

pub struct Chain {
    host: Host,
    profile: Profile,
    parameters: Vec<Parameters>,
    digests: Vec<Option<String>>,
    /// Plugin, parameter and values of every dimension of the search.
    controls: Vec<(usize, i64, Setting)>,
    /// Values set for the last sound.  Plugins may report others.
    set: BTreeMap<(usize, i64), f64>,
}
impl Chain {
    pub fn new(profile: Profile) -> Result<Self> {
        let mut host = Host::start(256)?;
        for plugin in &profile.chain {
            host.call(json!(["add", plugin.plugin]))?;
        }
        let (mut parameters, mut controls) = (Vec::new(), Vec::new());
        for (i, plugin) in profile.chain.iter().enumerate() {
            host.load(i, &plugin.state, STATE)?;
            let found = Parameters::new(host.call(json!(["describe", i]))?)?;
            for setting in &plugin.parameters {
                found.only(&setting.name).with_context(|| format!("固定パラメータ名を一意に特定できません: {}", setting.name))?;
            }
            for setting in &plugin.search {
                let index = found.only(&setting.name).with_context(|| format!("探索パラメータ名を一意に特定できません: {}", setting.name))?;
                controls.push((i, index, setting.clone()));
            }
            parameters.push(found);
        }
        host.call(json!(["connect"]))?;
        let digests = profile.chain.iter().map(|p| digest(&p.plugin)).collect::<Result<_>>()?;
        Ok(Self { host, profile, parameters, digests, controls, set: BTreeMap::new() })
    }

    fn set(&mut self, plugin: usize, index: i64, value: f64) -> Result<()> {
        self.host.expect(json!(["set", plugin, index, value]), "音色パラメータを適用できませんでした")?;
        self.set.insert((plugin, index), value);
        Ok(())
    }
    /// Values of settings saved by [`Self::save`].
    fn restore(&mut self, saved: &Value) -> Result<()> {
        let saved = saved.as_array().filter(|s| s.len() == self.profile.chain.len()).context("保存した音色設定のチェーンが一致しません")?;
        for (i, saved) in saved.iter().enumerate() {
            ensure!(saved["plugin"] == self.profile.chain[i].plugin_name(), "保存した音源とプロファイルの音源が一致しません");
            let values = saved["parameters"].as_array().filter(|v| v.len() <= 8192).context("保存したパラメータ値が不正です")?;
            for item in values {
                let setting: ParameterValue = parse(json!({"name": item["name"], "normalized_value": item["normalized_value"]}))?;
                if is_midi(&setting.name) {
                    continue;
                }
                // Displayed names may change with the sound.  The stored index is only safe for
                // exactly the same plugin, so never guess across versions.
                let same = saved["plugin_sha256"].as_str().is_some_and(|d| self.digests[i].as_deref() == Some(d));
                let stored = item["index"].as_i64().filter(|index| same && self.parameters[i].known.contains(index));
                let index = self.parameters[i].only(&setting.name).or(stored)
                    .with_context(|| format!("保存パラメータ名を一意に特定できません。音色探索を再実行してください: {}", setting.name))?;
                self.set(i, index, setting.normalized_value)?;
            }
        }
        Ok(())
    }

    /// Play notes with a `choice` for every dimension of the search: the index of a value, or
    /// `None` to keep the configured one.
    pub fn render(&mut self, choice: &[Option<usize>], notes: &[Note], seconds: f64, settings: Option<&Value>) -> Result<Vec<Vec<f32>>> {
        self.set.clear();
        let mut fixed = Vec::new();
        for (i, plugin) in self.profile.chain.iter().enumerate() {
            self.host.load(i, &plugin.state, STATE)?;
            fixed.extend(plugin.parameters.iter().filter_map(|p| Some((i, self.parameters[i].only(&p.name)?, p.normalized_value))));
        }
        for (plugin, index, value) in fixed {
            self.set(plugin, index, value)?;
        }
        if let Some(settings) = settings {
            self.restore(settings)?;
        }
        for (control, value) in choice.iter().enumerate() {
            if let Some(value) = value {
                let (plugin, index, setting) = &self.controls[control];
                self.set(*plugin, *index, setting.values[*value])?;
            }
        }
        self.host.call(json!(["clear"]))?;
        let performed = self.profile.performs(notes);
        if performed || self.profile.is_drums() || self.profile.midi_channel.is_some() {
            // Single notes always use channel 1.
            let folder = tempfile::Builder::new().prefix("stemline-tone-midi-").tempdir()?;
            let path = folder.path().join("phrase.mid");
            fs::write(&path, self.profile.midi(notes)?)?;
            self.host.call(json!(["midi", path]))?;
        } else {
            for n in notes {
                self.host.call(json!(["note", n.pitch, n.velocity, n.start, n.end - n.start]))?;
            }
        }
        let lead = if performed { LEAD } else { 0. };
        let mut audio = self.host.render(seconds + lead)?;
        let samples = |seconds: f64| (seconds * RATE as f64).round_ties_even() as usize;
        let count = samples(seconds);
        for channel in &mut audio {
            channel.drain(..samples(lead).min(channel.len()));
            // DawDreamer may lose a sample of durations that are not whole blocks.
            if channel.len() + 2 >= count {
                channel.resize(count, 0.);
            }
        }
        Ok(audio)
    }

    /// Store the sound of the last rendering for [`Self::render`] and for the user.
    pub fn save(&mut self, folder: &Path) -> Result<()> {
        let mut settings = Vec::new();
        for (i, plugin) in self.profile.chain.iter().enumerate() {
            let state = format!("processor-{i}.state");
            self.host.expect(json!(["save", i, folder.join(&state)]), "音色stateを保存できませんでした")?;
            let values: Vec<(i64, String, f64)> = serde_json::from_value(self.host.call(json!(["values", i]))?)?;
            let values: Vec<Value> = values.into_iter().filter(|(_, name, _)| !is_midi(name))
                .map(|(index, name, value)| json!({"index": index, "name": name, "normalized_value": self.set.get(&(i, index)).unwrap_or(&value)})).collect();
            settings.push(json!({"plugin": plugin.plugin_name(), "state": state, "plugin_sha256": self.digests[i], "parameters": values}));
        }
        store::write_json(&folder.join("settings.json"), &settings)
    }
}
/// Parameters that hosts add for MIDI controllers are not part of a sound.
fn is_midi(name: &str) -> bool {
    name.starts_with("MIDI Ch.") || name.starts_with("MIDI CC ")
}

/// Hash of the code of a plugin, not of its samples.
fn digest(plugin: &Path) -> Result<Option<String>> {
    fn code(folder: &Path, relative: PathBuf, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(folder.join(&relative)).into_iter().flatten().flatten() {
            let path = relative.join(entry.file_name());
            let is_code = || path.extension().is_some_and(|e| ["so", "dll", "vst3"].iter().any(|known| e.eq_ignore_ascii_case(known))) || path.iter().any(|part| part == "MacOS");
            match folder.join(&path) {
                full if full.is_dir() => code(folder, path, out),
                full if full.is_file() && is_code() => out.push(path),
                _ => (),
            }
        }
    }
    let mut files = Vec::new();
    if plugin.is_dir() {
        code(plugin, PathBuf::new(), &mut files);
        files.sort_by_key(|p| p.iter().map(|part| part.to_string_lossy()).map(|part| if cfg!(windows) { part.to_lowercase() } else { part.into_owned() }).collect::<Vec<_>>());
    }
    let mut hash = Sha256::new();
    let mut add = |name: &str, path: &Path| -> Result<()> {
        hash.update(name);
        std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
        Ok(())
    };
    if plugin.is_file() {
        add(&plugin.file_name().unwrap_or_default().to_string_lossy(), plugin)?;
    } else if files.is_empty() {
        return Ok(None);
    }
    for file in files {
        add(&file.iter().map(|part| part.to_string_lossy()).collect::<Vec<_>>().join("/"), &plugin.join(&file))?;
    }
    Ok(Some(hex(&hash.finalize())))
}
