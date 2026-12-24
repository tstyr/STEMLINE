//! Link to `vst/host.py`, the process that runs plugins through DawDreamer.
use crate::{paths, process::{self, Process}};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{env, io::{BufRead, BufReader, Read, Write}, path::{Path, PathBuf}, process::{ChildStdin, ChildStdout, Stdio}, sync::OnceLock, time::Duration};

pub const RATE: usize = 44100;

/// Python with DawDreamer: `STEMLINE_TONE_PYTHON`, `.tones`, or the engine of earlier versions.
fn python() -> Option<PathBuf> {
    let named = |name| env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let folder = |name| Some(paths::root().join(name).join(if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" })).filter(|p| p.exists());
    named("STEMLINE_TONE_PYTHON").or_else(|| folder(".tones")).or_else(|| named("STEMLINE_ENGINE_PYTHON")).or_else(|| folder(".engine"))
}
fn program() -> PathBuf {
    paths::root().join("vst/host.py")
}

/// Whether plugins can be run on this computer.
pub fn ready() -> bool {
    static FOUND: OnceLock<()> = OnceLock::new();
    let works = || -> Option<()> {
        let (status, out, _) = process::output(process::command(python()?).arg(program()).arg("--probe"), Duration::from_secs(15)).ok()?;
        (status.success() && String::from_utf8_lossy(&out).contains("\"dawdreamer\": true")).then_some(())
    };
    FOUND.get().is_some() || works().is_some_and(|()| { let _ = FOUND.set(()); true })
}

/// One engine with its plugins.  Dropping it ends the process without unloading them, because
/// some plugins crash then.
pub struct Host {
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    _process: Process,
}
impl Host {
    /// `block` is the number of samples that plugins process at once.
    pub fn start(block: usize) -> Result<Self> {
        let python = python().context("処理PCに音色エンジンがありません。docs/tone-matching.mdを確認してください")?;
        let process = Process::start(process::command(python).arg(program()).env("PYTHONUTF8", "1").stdin(Stdio::piped()).stdout(Stdio::piped()))
            .context("VSTエンジンを起動できませんでした")?;
        let (input, output) = { let mut child = process.child(); (child.stdin.take().unwrap(), child.stdout.take().unwrap()) };
        let mut host = Self { input, output: BufReader::new(output), _process: process };
        host.call(json!(["engine_new", block]))?;
        Ok(host)
    }
    /// Result of a function of `vst/host.py`.
    pub fn call(&mut self, call: Value) -> Result<Value> {
        let ended = || format!("VSTエンジンが終了しました（{}）", call[0].as_str().unwrap_or_default());
        self.input.write_all(format!("{call}\n").as_bytes()).with_context(ended)?;
        self.input.flush().with_context(ended)?;
        let mut line = String::new();
        self.output.read_line(&mut line).with_context(ended)?;
        ensure!(line.ends_with('\n'), ended());
        let mut answer: Value = serde_json::from_str(&line).with_context(ended)?;
        if let Some(error) = answer["error"].as_str() {
            bail!("{error}");
        }
        Ok(answer["value"].take())
    }
    /// A call that plugins may refuse, which the user then reads as `refused`.
    pub fn expect(&mut self, call: Value, refused: &str) -> Result<()> {
        ensure!(self.call(call)? != false, "{refused}");
        Ok(())
    }
    pub fn load(&mut self, plugin: usize, state: &Path, refused: &str) -> Result<()> {
        self.expect(json!(["load", plugin, state]), refused)
    }
    /// Play for `seconds` and return the sound of every channel.
    pub fn render(&mut self, seconds: f64) -> Result<Vec<Vec<f32>>> {
        self.expect(json!(["render", seconds]), "VSTの書き出しに失敗しました")?;
        let shape: Vec<usize> = serde_json::from_value(self.call(json!(["audio"]))?)?;
        let [channels, length] = shape[..] else { bail!("VST出力のチャンネル数が不正です") };
        (0..channels).map(|_| {
            let mut bytes = vec![0; length * 4];
            self.output.read_exact(&mut bytes)?;
            Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
        }).collect()
    }
}
