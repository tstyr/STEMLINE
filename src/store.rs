//! Jobs in SQLite and JSON files next to their audio.
use crate::{install, paths};
use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension, ToSql, params_from_iter};
use serde::Serialize;
use serde_json::{Map, Value, json};
use std::{fs, path::{Path, PathBuf}, sync::OnceLock, time::{Duration, SystemTime}};

/// Serializes edits of job files.  Reentrant, because edits call each other.
pub static EDIT: parking_lot::ReentrantMutex<()> = parking_lot::ReentrantMutex::new(());

pub fn now() -> f64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_secs_f64()
}
pub fn random<const N: usize>() -> [u8; N] {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).expect("system random numbers");
    bytes
}
/// Identifier of a job or run, like Python's `uuid4().hex`.
pub fn identifier() -> String {
    let mut bytes: [u8; 16] = random();
    bytes[6] = bytes[6] & 0x0f | 0x40;
    bytes[8] = bytes[8] & 0x3f | 0x80;
    install::hex(&bytes)
}
pub fn is_identifier(text: &str) -> bool {
    text.len() == 32 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn jobs() -> PathBuf {
    paths::data().join("jobs")
}
pub fn folder(id: &str) -> PathBuf {
    jobs().join(id)
}

pub fn db() -> Result<Connection> {
    let connection = Connection::open(paths::data().join("jobs.sqlite3"))?;
    connection.busy_timeout(Duration::from_secs(15))?;
    Ok(connection)
}

/// Create missing folders, tables and the access key.
pub fn prepare() -> Result<()> {
    fs::create_dir_all(jobs()).with_context(|| paths::data().display().to_string())?;
    db()?.execute_batch("CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, name TEXT, created REAL, status TEXT,
        progress REAL, stage TEXT, options TEXT, duration REAL, error TEXT, demo INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS gpu_budget (id INTEGER PRIMARY KEY CHECK(id=1), settings TEXT);
        CREATE TABLE IF NOT EXISTS gpu_reservations (job_id TEXT PRIMARY KEY, month TEXT, amount REAL, created REAL);
        CREATE TABLE IF NOT EXISTS gpu_reconciliations (job_id TEXT PRIMARY KEY, month TEXT, amount REAL, created REAL);")?;
    access_key().map(|_| ())
}

/// Key for connections from other devices, kept in `config.json`.
pub fn access_key() -> Result<&'static str> {
    static KEY: OnceLock<String> = OnceLock::new();
    if let Some(key) = KEY.get() {
        return Ok(key);
    }
    let path = paths::data().join("config.json");
    if !path.exists() {
        use base64::Engine;
        let key = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(random::<32>());
        write_json(&path, &json!({"access_key": key}))?;
    }
    let config = read_json(&path)?;
    let key = config["access_key"].as_str().filter(|k| !k.is_empty()).context("config.json にアクセスキーがありません")?;
    Ok(KEY.get_or_init(|| key.to_owned()))
}

#[derive(Clone, Debug)]
pub struct Job {
    pub id: String,
    pub name: String,
    pub created: f64,
    pub status: String,
    pub progress: f64,
    pub stage: String,
    pub options: Value,
    pub duration: f64,
    pub error: Option<String>,
    pub demo: bool,
}
impl Job {
    pub fn load(id: &str) -> Result<Option<Self>> {
        if !is_identifier(id) {
            return Ok(None);
        }
        let row = db()?.query_row("SELECT id,name,created,status,progress,stage,options,duration,error,demo FROM jobs WHERE id=?", [id], |r| {
            Ok((Self {
                id: r.get(0)?, name: r.get::<_, Option<_>>(1)?.unwrap_or_default(), created: r.get(2)?, status: r.get(3)?, progress: r.get::<_, Option<_>>(4)?.unwrap_or(0.),
                stage: r.get::<_, Option<_>>(5)?.unwrap_or_default(), options: Value::Null, duration: r.get::<_, Option<_>>(7)?.unwrap_or(0.), error: r.get(8)?, demo: r.get::<_, Option<i64>>(9)? == Some(1),
            }, r.get::<_, String>(6)?))
        }).optional()?;
        row.map(|(job, options)| Ok(Self { options: serde_json::from_str(&options)?, ..job })).transpose()
    }
    pub fn folder(&self) -> PathBuf {
        folder(&self.id)
    }
    pub fn is_local(&self) -> bool {
        self.options["backend"].as_str().is_none_or(|b| b == "local")
    }
    pub fn to_json(&self) -> Map<String, Value> {
        let Value::Object(map) = json!({
            "id": self.id, "name": self.name, "created": self.created, "status": self.status, "progress": self.progress, "stage": self.stage,
            "options": self.options, "duration": self.duration, "error": self.error, "demo": self.demo as u8,
        }) else { unreachable!() };
        map
    }
    /// Status as stored right now.
    pub fn status(id: &str) -> Result<String> {
        Ok(db()?.query_row("SELECT status FROM jobs WHERE id=?", [id], |r| r.get(0))?)
    }
    pub fn update(id: &str, fields: &[(&str, &dyn ToSql)]) -> Result<()> {
        let names = fields.iter().map(|(name, _)| format!("{name}=?")).collect::<Vec<_>>().join(",");
        db()?.execute(&format!("UPDATE jobs SET {names} WHERE id=?"), params_from_iter(fields.iter().map(|(_, v)| *v).chain([&id as &dyn ToSql])))?;
        Ok(())
    }
}

pub fn read_json(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    serde_json::from_slice(&bytes).with_context(|| path.display().to_string())
}
/// A file that may not exist yet; an unreadable one is an error.
pub fn read_optional(path: &Path) -> Result<Option<Value>> {
    if path.is_file() { read_json(path).map(Some) } else { Ok(None) }
}

/// Replace `path` in one step.  Windows refuses while another program reads the old file, so
/// this waits for it a little.
pub fn write_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let _edit = EDIT.lock();
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::write(&temporary, serde_json::to_vec(value)?)?;
    replace(&temporary, path)
}
pub fn replace(from: &Path, to: &Path) -> Result<()> {
    for attempt in 0.. {
        match fs::rename(from, to) {
            Err(error) if attempt < 100 && error.kind() == std::io::ErrorKind::PermissionDenied && from.exists() => std::thread::sleep(Duration::from_millis(20)),
            result => return result.with_context(|| to.display().to_string()),
        }
    }
    unreachable!()
}

/// Hide secrets in text that is shown or stored.
pub fn redact(text: &str) -> String {
    let mut text = regex_lite::Regex::new("hf_[A-Za-z0-9]+").unwrap().replace_all(text, "[REDACTED]").into_owned();
    let secrets = ["STEMLINE_RUNPOD_API_KEY", "STEMLINE_GPU_API_KEY"].into_iter().filter_map(|name| std::env::var(name).ok()).chain(access_key().ok().map(str::to_owned));
    for secret in secrets.filter(|s| !s.is_empty()) {
        text = text.replace(&secret, "[REDACTED]");
    }
    text.char_indices().rev().nth(2499).map_or(text.clone(), |(at, _)| text[at..].to_owned())
}
