//! Virtual instruments and effects on this computer.
pub mod chain;
pub mod host;
pub mod profile;

use crate::{dsp::wav, model::{music::{Note, program}, parse}, paths, store};
use anyhow::{Context, Result};
use host::Host;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// The chain that plays an instrument, if one is configured: the first profile for it, its own
/// plugin, or the General MIDI sound font.
pub fn route(instrument: &str) -> Result<Option<Value>> {
    let file = |value: &Value| value.as_str().filter(|v| !v.is_empty()).map(PathBuf::from);
    let stem = |path: &Path| path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    if let Some(profile) = profile::profiles()?.into_iter().find(|p| p.plays(instrument) && p.is_available()) {
        return Ok(Some(json!({"profile": profile, "name": profile.name})));
    }
    let config = store::read_optional(&paths::data().join("audio-vst/configuration.json"))?.unwrap_or_default();
    let chosen = &config["parts"][instrument];
    let own = file(&chosen["plugin"]).filter(|p| p.exists() && file(&chosen["state"]).is_none_or(|s| s.is_file()));
    let shared = file(&config["plugin"]).filter(|p| p.is_file() && file(&config["state"]).is_some_and(|s| s.is_file()));
    let general = own.is_none();
    let Some(plugin) = own.or(shared) else { return Ok(None) };
    let label = |value: &Value, path: &Path| value.as_str().map_or_else(|| stem(path), str::to_owned);
    let mut name = if general { "GeneralUser GS".to_owned() } else { label(&chosen["name"], &plugin) };
    let amp = file(&chosen["amp"]).filter(|p| p.exists());
    if let Some(amp) = &amp {
        name += &format!(" → {}", label(&chosen["amp_name"], amp));
    }
    let map = if instrument == "drums" && !general { chosen["note_map"].clone() } else { json!({}) };
    Ok(Some(json!({"plugin": plugin, "state": if general { &config["state"] } else { &chosen["state"] }, "general_midi": general,
        "amp": amp, "amp_state": chosen["amp_state"], "note_map": map, "name": name})))
}
/// Chain for an instrument that can be played right now.  Its `state` or `amp_state` is the file
/// that defines the sound.
pub fn chain(instrument: &str) -> Option<Value> {
    route(instrument).inspect_err(|e| eprintln!("VST設定を読み込めません: {e:?}")).ok()?.filter(|_| host::ready())
}

/// Play notes on a chain from [`route`] for `seconds`.
pub fn play(chain: &Value, instrument: &str, notes: &[Note], seconds: f64) -> Result<Vec<Vec<f32>>> {
    if chain["profile"].is_object() {
        return chain::Chain::new(parse(chain["profile"].clone())?)?.render(&[], notes, seconds, None);
    }
    let state = |key: &str| chain[key].as_str().filter(|s| !s.is_empty()).map(Path::new);
    let mut host = Host::start(512)?;
    host.call(json!(["add", chain["plugin"]]))?;
    if let Some(state) = state("state") {
        host.load(0, state, "音源プリセットを読み込めませんでした")?;
    }
    if chain["general_midi"] == true {
        // Bank and program of the sound font player.
        let program = program(instrument).context("未対応の楽器です")?;
        let drums = program == 128;
        host.call(json!(["set", 0, 0, if drums { 1. } else { 0. }]))?;
        host.call(json!(["set", 0, 1, if drums { 0. } else { program as f64 / 127. }]))?;
    }
    if chain["amp"].is_string() {
        host.call(json!(["add", chain["amp"]]))?;
        if let Some(state) = state("amp_state") {
            host.load(1, state, "アンププリセットを読み込めませんでした")?;
        }
    }
    host.expect(json!(["connect"]), "VSTの接続に失敗しました")?;
    for n in notes {
        let key = chain["note_map"][n.pitch.to_string()].as_i64().filter(|_| instrument == "drums").unwrap_or(n.pitch);
        host.call(json!(["note", key, n.velocity, n.start, n.end - n.start]))?;
    }
    host.render(seconds)
}
/// As [`play`], into a WAV file.
pub fn render(chain: &Value, notes: &[Note], seconds: f64, target: &Path) -> Result<()> {
    let audio = play(chain, chain["instrument"].as_str().unwrap_or_default(), notes, seconds)?;
    wav::write(target, host::RATE, &audio, wav::Format::Float32)
}
