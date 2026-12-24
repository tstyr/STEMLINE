//! Sound profiles that the user has set up for local plugins.
use crate::{model::{Checked, Lax, Model, articulation::{ArticulationMap, KINDS, Performer, STRINGS}, lax, limit, music::{Note, phrase}, parse, require, rule}, paths};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::{BTreeMap, BTreeSet}, path::{Path, PathBuf}};

/// Instruments whose sound can be matched.
pub const PARTS: [&str; 9] = ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar", "acoustic_bass", "electric_bass", "synth_lead", "synth_pad", "synth_strings", "drums"];

/// Values of a parameter to try.  A list also covers switches.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setting {
    pub name: String,
    #[serde(deserialize_with = "lax")]
    pub values: Vec<f64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParameterValue {
    pub name: String,
    #[serde(deserialize_with = "lax")]
    pub normalized_value: f64,
}
impl Model for ParameterValue {
    fn check(&mut self) -> Checked {
        named(&self.name)?;
        limit((0. ..=1.).contains(&self.normalized_value), "normalized_value")
    }
}
fn named(name: &str) -> Checked {
    limit((1..=160).contains(&name.chars().count()), "name")
}
fn differ<T: Ord>(values: impl Iterator<Item = T> + Clone) -> bool {
    values.clone().collect::<BTreeSet<_>>().len() == values.count()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Processor {
    pub plugin: PathBuf,
    pub state: PathBuf,
    #[serde(default)]
    pub search: Vec<Setting>,
    /// Set again after every load of the state, as some plugins do not keep values from the host.
    #[serde(default)]
    pub parameters: Vec<ParameterValue>,
}
impl Processor {
    fn check(&mut self) -> Checked {
        limit(self.search.len() <= 16, "search")?;
        limit(self.parameters.len() <= 64, "parameters")?;
        for setting in &self.search {
            named(&setting.name)?;
            limit((1..=32).contains(&setting.values.len()), "values")?;
            require(setting.values.iter().all(|v| (0. ..=1.).contains(v)), "VSTパラメータは0〜1の有限値で指定してください")?;
            // Zero has two forms.
            require(differ(setting.values.iter().map(|v| (v + 0.).to_bits())), "パラメータ候補が重複しています")?;
        }
        self.parameters.iter_mut().try_for_each(Model::check)?;
        require(self.plugin.is_absolute() && self.state.is_absolute(), "プラグインと初期stateは絶対パスで指定してください")?;
        require(differ(self.search.iter().map(|s| &s.name)), "探索するパラメータ名が重複しています")?;
        require(differ(self.parameters.iter().map(|s| &s.name)), "固定パラメータ名が重複しています")
    }
    /// File name of the plugin, which identifies it in saved settings.
    pub fn plugin_name(&self) -> String {
        self.plugin.file_name().unwrap_or_default().to_string_lossy().into_owned()
    }
}

/// Plugins in a row, and how they are played.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub id: String,
    pub name: String,
    pub instruments: Vec<String>,
    pub chain: Vec<Processor>,
    /// Keys of a drum kit that differ from General MIDI.
    #[serde(default, deserialize_with = "lax")]
    pub note_map: BTreeMap<i64, i64>,
    #[serde(default, deserialize_with = "lax")]
    pub midi_channel: Option<i64>,
    #[serde(default)]
    pub articulations: BTreeMap<String, ArticulationMap>,
    #[serde(default = "two", deserialize_with = "lax")]
    pub pitch_bend_range: i64,
    #[serde(default, deserialize_with = "lax")]
    pub send_bend_range: bool,
}
fn two() -> i64 {
    2
}
pub fn is_profile_id(id: &str) -> bool {
    (1..=50).contains(&id.len()) && id.bytes().all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
}
impl Model for Profile {
    fn check(&mut self) -> Checked {
        limit(is_profile_id(&self.id), "id")?;
        limit((1..=100).contains(&self.name.chars().count()), "name")?;
        limit((1..=9).contains(&self.instruments.len()), "instruments")?;
        limit((1..=5).contains(&self.chain.len()), "chain")?;
        limit(self.note_map.len() <= 128, "note_map")?;
        limit(self.midi_channel.is_none_or(|c| (1..=16).contains(&c)), "midi_channel")?;
        limit(self.articulations.len() <= 12, "articulations")?;
        limit((1..=24).contains(&self.pitch_bend_range), "pitch_bend_range")?;
        self.chain.iter_mut().try_for_each(Processor::check)?;
        self.articulations.values_mut().try_for_each(Model::check)?;
        let only = |allowed: &[&str]| self.instruments.iter().all(|i| allowed.contains(&&**i));
        require(only(&PARTS), "対応するギター・ベース・シンセ・ドラムの楽器名を指定してください")?;
        require(!self.is_drums() || only(&["drums"]), "ドラムは専用のプロファイルに分けてください")?;
        require(self.note_map.is_empty() || self.is_drums(), "ノート番号の変換はドラム専用です")?;
        require(self.note_map.iter().all(|(from, to)| (0..=127).contains(from) && (0..=127).contains(to)), "ドラムのノート番号は0〜127で指定してください")?;
        require(self.chain.iter().any(|p| !p.search.is_empty()), "少なくとも1つの探索パラメータが必要です")?;
        if self.articulations.is_empty() {
            return Ok(());
        }
        require(only(&STRINGS) && self.articulations.keys().all(|k| k == "normal" || KINDS.contains(&&**k)), "奏法マップは対応するギター・ベースの奏法名で指定してください")?;
        let normal = self.articulations.get("normal");
        let switches = self.articulations.values().any(|m| m.keyswitch.is_some());
        let controllers: BTreeSet<i64> = self.articulations.values().flat_map(|m| m.cc.iter().map(|(cc, _)| *cc)).collect();
        let returns = |normal: &ArticulationMap| (!switches || normal.keyswitch.is_some()) && controllers.iter().all(|cc| normal.cc.iter().any(|(known, _)| known == cc));
        require(!switches && controllers.is_empty() || normal.is_some_and(returns), "normalにキースイッチと、使用する全CCの戻し値を指定してください")?;
        require(!self.send_bend_range || ![6, 38, 100, 101].iter().any(|cc| controllers.contains(cc)), "ベンド範囲のRPNと奏法CCが重複しています")
    }
}
impl Profile {
    pub fn is_drums(&self) -> bool {
        self.instruments.iter().any(|i| i == "drums")
    }
    pub fn plays(&self, instrument: &str) -> bool {
        self.instruments.iter().any(|i| i == instrument)
    }
    /// Whether all its files are on this computer.
    pub fn is_available(&self) -> bool {
        self.chain.iter().all(|p| p.plugin.exists() && p.state.is_file())
    }
    fn performer(&self) -> Performer<'_> {
        Performer { midi_channel: self.midi_channel, articulations: &self.articulations, pitch_bend_range: self.pitch_bend_range, send_bend_range: self.send_bend_range }
    }
    /// Whether notes need switches, controllers or bends, which start before the first note.
    pub fn performs(&self, notes: &[Note]) -> bool {
        self.performer().is_needed(notes)
    }
    /// MIDI for the plugin.  The notes of the project keep their own keys and channels.
    pub fn midi(&self, notes: &[Note]) -> Result<Vec<u8>> {
        if self.performs(notes) {
            return Ok(self.performer().midi(notes)?);
        }
        let notes: Vec<Note> = notes.iter().map(|n| Note { pitch: self.key(n), ..n.clone() }).collect();
        Ok(phrase(&notes, self.midi_channel))
    }
    fn key(&self, note: &Note) -> i64 {
        self.note_map.get(&note.pitch).copied().filter(|_| note.instrument == "drums").unwrap_or(note.pitch)
    }
}
impl Lax for BTreeMap<i64, i64> {
    fn lax(value: Value) -> Option<Self> {
        value.as_object()?.iter().map(|(from, to)| Some((from.trim().parse().ok()?, i64::lax(to.clone())?))).collect()
    }
}

/// All profiles of `STEMLINE_TONE_PROFILES` or `tone-profiles.json` in the data folder.
pub fn profiles() -> Result<Vec<Profile>> {
    let path = std::env::var_os("STEMLINE_TONE_PROFILES").map_or_else(|| paths::data().join("tone-profiles.json"), PathBuf::from);
    if path.exists() { read(&path) } else { Ok(Vec::new()) }
}
fn read(path: &Path) -> Result<Vec<Profile>> {
    let list: Vec<Value> = serde_json::from_slice(&std::fs::read(path)?).ok().filter(|l: &Vec<_>| l.len() <= 32).context(rule("音色プロファイルは32件以内の配列で指定してください"))?;
    let profiles: Vec<Profile> = list.into_iter().map(parse).collect::<Result<_, _>>()?;
    ensure!(differ(profiles.iter().map(|p| &p.id)), rule("音色プロファイルIDが重複しています"));
    Ok(profiles)
}
