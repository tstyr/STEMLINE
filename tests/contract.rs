//! The web API answers as recorded in `tests/contract/expected`.
//!
//! The recordings were made with the last Python version of STEMLINE on the same data, which
//! that version had written.  Every file in `tests/contract/steps` is a list of requests that
//! run one after another on a fresh copy of the data.  To record a new list with this version:
//! `STEMLINE_RECORD=self cargo test --test contract`.
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap, env, fs, io::{BufRead, BufReader, Read, Write}, net::TcpListener, path::{Path, PathBuf},
    process::{Child, Command, Stdio}, time::{Duration, Instant},
};

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn here() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/contract")
}

fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap().flatten() {
        let target = to.join(entry.file_name());
        if entry.path().is_dir() { copy(&entry.path(), &target) } else { fs::copy(entry.path(), target).map(|_| ()).unwrap() }
    }
}

/// Synthetic music at 120 beats per minute: 16 bit stereo at 44.1 kHz.
fn audio(kind: &str, seconds: f64) -> Vec<u8> {
    const RATE: f64 = 44100.;
    let count = (seconds * RATE) as usize;
    let mut out = vec![0f64; count];
    let tone = |out: &mut [f64], start: f64, length: f64, frequency: f64, level: f64, partials: i32| {
        for i in (start * RATE) as usize..(((start + length) * RATE) as usize).min(count) {
            let t = i as f64 / RATE - start;
            let fade = (t / 0.005).min((length - t) / 0.03).clamp(0., 1.);
            out[i] += (1..=partials).map(|k| (std::f64::consts::TAU * frequency * k as f64 * t).sin() / k as f64).sum::<f64>() * level * fade * (-1.5 * t).exp();
        }
    };
    let pitch = |midi: f64| 440. * 2f64.powf((midi - 69.) / 12.);
    for beat in 0..(seconds * 2.) as usize {
        let at = beat as f64 / 2.;
        if matches!(kind, "mix" | "vocals") {
            tone(&mut out, at, 0.45, pitch([60., 62., 64., 67., 65., 64., 62., 60.][beat % 8]), 0.2, 5);
        }
        if matches!(kind, "mix" | "bass") {
            tone(&mut out, at, 0.4, pitch([36., 36., 43., 41.][beat / 2 % 4]), 0.25, 4);
        }
        if matches!(kind, "mix" | "other") {
            [48., 52., 55.].map(|p| tone(&mut out, at, 0.48, pitch(p + 12.), 0.06, 3));
        }
        if matches!(kind, "mix" | "drums") {
            tone(&mut out, at, 0.09, if beat % 2 == 0 { 55. } else { 190. }, 0.4, 1);
            // A hash makes noise that is the same everywhere.
            let mut state = 1u32;
            for i in (at * RATE) as usize..(((at + 0.05) * RATE) as usize).min(count) {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                out[i] += (state >> 16) as f64 / 65536. * 0.2 * (-80. * (i as f64 / RATE - at)).exp();
            }
        }
    }
    let data = (count * 4) as u32;
    let mut file = [b"RIFF" as &[u8], &(data + 36).to_le_bytes(), b"WAVEfmt ", &16u32.to_le_bytes(), &1u16.to_le_bytes(), &2u16.to_le_bytes(), &44100u32.to_le_bytes(),
        &176400u32.to_le_bytes(), &4u16.to_le_bytes(), &16u16.to_le_bytes(), b"data", &data.to_le_bytes()].concat();
    out.iter().for_each(|v| (0..2).for_each(|_| file.extend(((v.clamp(-1., 1.) * 32767.) as i16).to_le_bytes())));
    file
}

/// A copy of the data with its audio files, which are listed in `audio.json`.  The folder of
/// job `a000…` is called `a` there, as long paths are a problem on Windows.
fn prepare(folder: &Path) {
    copy(&here().join("data"), folder);
    for job in fs::read_dir(folder.join("jobs")).unwrap().flatten() {
        let name = format!("{}{}", job.file_name().display(), "0".repeat(31));
        fs::rename(job.path(), folder.join("jobs").join(name)).unwrap();
    }
    let files: BTreeMap<String, (String, f64)> = serde_json::from_slice(&fs::read(here().join("audio.json")).unwrap()).unwrap();
    for (path, (kind, seconds)) in files {
        fs::write(folder.join("jobs").join(path), audio(&kind, seconds)).unwrap();
    }
    date(&folder.join("jobs"));
}

/// Runs are listed by the time of their `status.json`, which a copy does not keep.
fn date(folder: &Path) {
    for entry in fs::read_dir(folder).unwrap().flatten().map(|e| e.path()) {
        if entry.is_dir() {
            date(&entry);
        } else if entry.ends_with("status.json") {
            let status: Value = serde_json::from_slice(&fs::read(&entry).unwrap()).unwrap();
            let time = std::time::UNIX_EPOCH + Duration::from_secs_f64(status["created"].as_f64().unwrap());
            fs::File::options().write(true).open(entry).unwrap().set_modified(time).unwrap();
        }
    }
}

/// Profiles and settings for plugins in `data`, which `tests/contract/python/dawdreamer.py` plays.
fn plugins(data: &Path) {
    copy(&here().join("plugins"), data);
    for name in ["tone-profiles.json", "audio-vst/configuration.json"] {
        let text = fs::read_to_string(data.join(name)).unwrap();
        fs::write(data.join(name), text.replace("{data}", &data.display().to_string().replace('\\', "/"))).unwrap();
    }
}

fn start(data: &Path) -> (Server, String) {
    let root = env!("CARGO_MANIFEST_DIR");
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port().to_string();
    let python = env::var("STEMLINE_RECORD").ok().filter(|v| v != "self");
    let mut command = match &python {
        Some(python) => { let mut c = Command::new(python); c.args(["-m", "uvicorn", "server.app:app", "--port", &port, "--log-level", "warning"]); c }
        None => { let mut c = Command::new(env!("CARGO_BIN_EXE_stemline")); c.args(["serve", "--port", &port]); c }
    };
    for (name, _) in env::vars().filter(|(name, _)| name.starts_with("STEMLINE_") && name != "STEMLINE_FFMPEG") {
        command.env_remove(name);
    }
    // Nothing listens there: tests must not reach the internet.
    command.env("HTTPS_PROXY", "http://127.0.0.1:9");
    command.current_dir(root).env("STEMLINE_ROOT", root).env("STEMLINE_DATA", data).env("STEMLINE_CACHE_ROOT", data.join("cache")).env("HF_HOME", data.join("hf")).env("PYTHONUTF8", "1");
    // Python with NumPy for the plugins.
    command.env("STEMLINE_TONE_PYTHON", env::var("STEMLINE_TEST_PYTHON").unwrap_or("python".into())).env("PYTHONPATH", here().join("python"));
    let mut child = command.stdout(Stdio::piped()).spawn().expect("the server starts");
    let mut out = BufReader::new(child.stdout.take().unwrap());
    std::thread::spawn(move || { let mut line = String::new(); while out.read_line(&mut line).is_ok_and(|n| n > 0) {} });
    let base = format!("http://127.0.0.1:{port}");
    let server = Server(child);
    let clock = Instant::now();
    while ureq::get(format!("{base}/api/health")).call().is_err() {
        assert!(clock.elapsed() < Duration::from_secs(40), "the server does not answer");
        std::thread::sleep(Duration::from_millis(50));
    }
    (server, base)
}

/// Identifiers and times differ between runs; everything else must not.
#[derive(Default)]
struct Names {
    known: BTreeMap<String, String>,
    /// Leave everything as it is.
    off: bool,
    /// Describe how audio sounds.
    listen: bool,
}
impl Names {
    fn text(&mut self, text: &str) -> String {
        if self.off {
            return text.to_owned();
        }
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = (0..rest.len()).find(|&at| rest.as_bytes()[at..].len() >= 32 && rest.as_bytes()[at..at + 32].iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))) {
            let end = at + rest.as_bytes()[at..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            let id = &rest[at..end];
            out += &rest[..at];
            // Ids of the prepared data repeat one digit; hashes are longer and must match.
            if end - at != 32 || id.bytes().skip(1).all(|b| b == id.as_bytes()[1]) { out += id } else {
                let next = format!("<id {}>", self.known.len() + 1);
                out += self.known.entry(id.to_owned()).or_insert(next);
            }
            rest = &rest[end..];
        }
        out + rest
    }
    fn json(&mut self, value: &mut Value) {
        if self.off {
            return;
        }
        match value {
            Value::String(text) => *text = self.text(text),
            Value::Array(list) => list.iter_mut().for_each(|v| self.json(v)),
            Value::Object(map) => {
                let old = std::mem::take(map);
                *map = old.into_iter().map(|(k, mut v)| { self.json(&mut v); (self.text(&k), v) }).collect();
            }
            Value::Number(number) => {
                let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
                if number.as_f64().is_some_and(|n| (n - now).abs() < 3600.) {
                    *value = "<now>".into();
                }
            }
            _ => (),
        }
    }
    /// A readable description of any content.
    fn content(&mut self, bytes: &[u8]) -> Value {
        if bytes.starts_with(b"PK\x03\x04") {
            let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
            return json!({"zip": (0..zip.len()).map(|i| {
                let mut entry = zip.by_index(i).unwrap();
                let (name, mut content) = (entry.name().to_owned(), Vec::new());
                entry.read_to_end(&mut content).unwrap();
                (self.text(&name), self.content(&content))
            }).collect::<Map<_, _>>()});
        }
        if bytes.starts_with(b"RIFF") {
            if self.listen {
                return levels(bytes);
            }
            return json!({"wav": {"bytes": bytes.len()}});
        }
        if let Ok(mut value) = serde_json::from_slice::<Value>(bytes) {
            self.json(&mut value);
            return value;
        }
        match std::str::from_utf8(bytes) {
            Ok(text) => json!({"text": self.text(text)}),
            Err(_) => json!({"bytes": bytes.len(), "sha256": Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect::<String>()}),
        }
    }
}

/// Shape of a WAV file and the level of every twentieth of a second in each channel.
fn levels(bytes: &[u8]) -> Value {
    let number = |at: usize, size: usize| bytes[at..at + size].iter().rev().fold(0, |value, b| value << 8 | *b as usize);
    let (mut at, mut format) = (12, 0);
    while &bytes[at..at + 4] != b"data" {
        if &bytes[at..at + 4] == b"fmt " {
            format = at + 8;
        }
        at += 8 + number(at + 4, 4).next_multiple_of(2);
    }
    let (channels, rate, width) = (number(format + 2, 2), number(format + 4, 4), number(format + 14, 2) / 8);
    let sample = |b: &[u8]| if width == 4 { f32::from_le_bytes(b.try_into().unwrap()) as f64 } else {
        let mut whole = [0; 4];
        whole[4 - width..].copy_from_slice(b);
        i32::from_le_bytes(whole) as f64 / 2147483648.
    };
    let samples: Vec<f64> = bytes[at + 8..at + 8 + number(at + 4, 4)].chunks_exact(width).map(sample).collect();
    let level = |channel: usize| -> Vec<f64> {
        let own: Vec<f64> = samples.iter().skip(channel).step_by(channels).copied().collect();
        own.chunks(rate / 20).map(|part| (part.iter().map(|v| v * v).sum::<f64>() / part.len() as f64).sqrt()).map(|v| (v * 1e6).round() / 1e6).collect()
    };
    json!({"wav": {"rate": rate, "bits": width * 8, "frames": samples.len() / channels, "levels": (0..channels).map(level).collect::<Vec<_>>()}})
}

/// Answer to one step: `method`, `path`, and optionally `json`, `form`, `headers`.
fn ask(base: &str, step: &Value, saved: &BTreeMap<String, String>) -> Value {
    let mut names = Names { off: true, listen: step["listen"] == true, ..Names::default() };
    let fill = |text: &str| saved.iter().fold(text.to_owned(), |text, (name, value)| text.replace(&format!("{{{name}}}"), value));
    let mut request = ureq::http::Request::builder().method(step["method"].as_str().unwrap_or("GET")).uri(format!("{base}{}", fill(step["path"].as_str().unwrap())));
    for (name, value) in step["headers"].as_object().into_iter().flatten() {
        request = request.header(name, fill(value.as_str().unwrap()));
    }
    let body = if let Some(form) = step["form"].as_object() {
        const LINE: &str = "stemline-contract-boundary";
        request = request.header("Content-Type", format!("multipart/form-data; boundary={LINE}"));
        let mut body = Vec::new();
        for (key, value) in form {
            write!(body, "--{LINE}\r\nContent-Disposition: form-data; name=\"{key}\"").unwrap();
            if let Some(name) = value["file"].as_str() {
                write!(body, "; filename=\"{name}\"\r\nContent-Type: application/octet-stream").unwrap();
            }
            let content = match value {
                Value::String(text) => fill(text).into_bytes(),
                _ if value["audio"].is_string() => audio(value["audio"].as_str().unwrap(), value["seconds"].as_f64().unwrap()),
                _ if value["saved"].is_string() => fs::read(&saved[value["saved"].as_str().unwrap()]).unwrap(),
                _ if value["text"].is_string() => value["text"].as_str().unwrap().into(),
                _ => value["json"].to_string().into_bytes(),
            };
            body.extend([b"\r\n\r\n", &*content, b"\r\n"].concat());
        }
        write!(body, "--{LINE}--\r\n").unwrap();
        body
    } else if step["json"].is_null() { Vec::new() } else {
        request = request.header("Content-Type", "application/json");
        fill(&step["json"].to_string()).into_bytes()
    };
    let agent: ureq::Agent = ureq::Agent::config_builder().http_status_as_error(false).max_redirects(0).allow_non_standard_methods(true).timeout_global(Some(Duration::from_secs(60))).build().into();
    let mut response = agent.run(request.body(body).unwrap()).unwrap();
    let header = |name: &str| response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
    let (kind, disposition, status) = (header("content-type"), header("content-disposition"), response.status().as_u16());
    let content = response.body_mut().with_config().limit(1 << 30).read_to_vec().unwrap();
    if let Some(path) = step["keep"].as_str() {
        fs::write(&saved[path], &content).unwrap();
    }
    let mut answer = json!({"status": status, "type": kind.map(|k| k.split(';').next().unwrap().replace("audio/x-wav", "audio/wav")), "body": names.content(&content)});
    if let Some(text) = disposition {
        answer["disposition"] = names.text(&text).into();
    }
    // The text of malformed requests is never shown, so only its place is fixed.
    if status == 422 && answer["body"]["detail"].is_array() {
        answer["body"]["detail"] = "<malformed>".into();
    }
    answer
}

/// Differences between two answers; numbers may differ by rounding.
fn differences(found: &Value, expected: &Value, tolerance: f64, place: &str, out: &mut Vec<String>) {
    match (found, expected) {
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            if (a - b).abs() > tolerance.max(1e-12 * b.abs()) {
                out.push(format!("{place}: {a} instead of {b}"));
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a.iter().zip(b).enumerate().for_each(|(i, (a, b))| differences(a, b, tolerance, &format!("{place}/{i}"), out)),
        (Value::Object(a), Value::Object(b)) => {
            for (key, b) in b {
                match a.get(key) {
                    Some(a) => differences(a, b, tolerance, &format!("{place}/{key}"), out),
                    None => out.push(format!("{place}/{key}: missing")),
                }
            }
            out.extend(a.keys().filter(|k| !b.contains_key(*k)).map(|k| format!("{place}/{k}: unexpected")));
        }
        _ if found == expected => (),
        _ => {
            let short = |v: &Value| v.to_string().chars().take(400).collect::<String>();
            out.push(format!("{place}: {} instead of {}", short(found), short(expected)));
        }
    }
}
/// Remove what depends on the computer: `ignore` lists JSON pointers.
fn prune(value: &mut Value, pointers: &Value) {
    for pointer in pointers.as_array().into_iter().flatten().filter_map(Value::as_str) {
        if let Some((parent, key)) = pointer.rsplit_once('/') {
            if let Some(Value::Object(map)) = value.pointer_mut(parent) {
                map.remove(key);
            }
        }
    }
}

fn run(name: &str) {
    let steps: Vec<Value> = serde_json::from_slice(&fs::read(here().join(format!("steps/{name}.json"))).unwrap()).unwrap();
    let folder = tempfile::tempdir().unwrap();
    prepare(folder.path());
    if name == "tones" {
        plugins(folder.path());
    }
    let (_server, base) = start(folder.path());
    let mut names = Names::default();
    let mut saved = BTreeMap::from([("base".to_owned(), base.clone())]);
    for file in ["file1", "file2", "file3"] {
        saved.insert(file.into(), folder.path().join(file).display().to_string());
    }
    let mut answers = Vec::new();
    for step in &steps {
        let mut raw;
        let clock = Instant::now();
        // `until` repeats a request while a background task works.
        loop {
            raw = ask(&base, step, &saved);
            let done = step["until"].as_object().is_none_or(|u| u.iter().all(|(pointer, value)| value.as_array().map_or(raw.pointer(pointer) == Some(value), |any| any.iter().any(|v| raw.pointer(pointer) == Some(v)))));
            if done || clock.elapsed() > Duration::from_secs(60) {
                break;
            }
            std::thread::sleep(Duration::from_millis(if env::var_os("STEMLINE_RECORD").is_some() { 2500 } else { 100 }));
        }
        let mut answer = if step["until"].is_null() && step["method"] != "GET" && !step["method"].is_null() { raw } else { ask(&base, step, &saved) };
        // `save` keeps parts of the answer for later requests.
        if let Some(save) = step["save"].as_object() {
            for (name, pointer) in save {
                let value = answer.pointer(pointer.as_str().unwrap()).unwrap_or_else(|| panic!("{step}: {answer}")).clone();
                saved.insert(name.clone(), value.as_str().map_or(value.to_string(), str::to_owned));
            }
        }
        names.json(&mut answer);
        prune(&mut answer, &step["ignore"]);
        answers.push(json!({"request": format!("{} {}", step["method"].as_str().unwrap_or("GET"), step["path"].as_str().unwrap()), "answer": answer}));
    }
    let path = here().join(format!("expected/{name}.json"));
    if env::var_os("STEMLINE_RECORD").is_some() {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, serde_json::to_string_pretty(&answers).unwrap() + "\n").unwrap();
        return;
    }
    let expected: Vec<Value> = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    let mut out = Vec::new();
    assert_eq!(answers.len(), expected.len(), "the steps changed; record them again");
    for (step, (found, expected)) in steps.iter().zip(answers.iter().zip(&expected)) {
        differences(&found["answer"], &expected["answer"], step["tolerance"].as_f64().unwrap_or(1e-9), found["request"].as_str().unwrap(), &mut out);
    }
    assert!(out.is_empty(), "{} differences:\n{}", out.len(), out.iter().take(60).cloned().collect::<Vec<_>>().join("\n"));
}

macro_rules! contracts {
    ($($name:ident)*) => { $(#[test] fn $name() { run(stringify!($name)); })* };
}
contracts!(jobs karaoke melody studio patches projects tones);
