//! Runs queued analyses one after another in a separate process.
use super::{remote, runs};
use crate::{engine::{saved, shortage}, model::{Model, lyrics::Lyrics, music::Note, parse}, process::{self, Process}, store::{self, Job, now}};
use anyhow::{Context, Result, anyhow, bail, ensure};
use rusqlite::{OptionalExtension, params};
use serde_json::{Value, json};
use std::{collections::HashMap, fs, io::{BufRead, BufReader}, path::Path, process::Stdio, sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}}, time::Duration};

static STOP: AtomicBool = AtomicBool::new(false);
static RUNNING: Mutex<Option<HashMap<String, Arc<Process>>>> = Mutex::new(None);

pub fn shutdown() {
    STOP.store(true, Ordering::Relaxed);
    let running: Vec<_> = RUNNING.lock().unwrap().as_ref().map(|r| r.values().cloned().collect()).unwrap_or_default();
    running.iter().for_each(|p| p.stop());
}
/// Whether an analysis runs, or a stopped one still has to end.
pub fn busy() -> Result<bool> {
    let ending = RUNNING.lock().unwrap().as_ref().is_some_and(|r| !r.is_empty());
    Ok(ending || store::db()?.query_row("SELECT EXISTS(SELECT 1 FROM jobs WHERE status='running')", [], |r| r.get(0))?)
}
/// Whether the first analysis of a karaoke project runs.
pub fn karaoke() -> Result<bool> {
    Ok(store::db()?.query_row("SELECT EXISTS(SELECT 1 FROM jobs WHERE status='running' AND json_extract(options, '$.task')='karaoke')", [], |r| r.get(0))?)
}
/// End the process of a job, if it has one.
pub fn stop(id: &str) {
    let process = RUNNING.lock().unwrap().as_ref().and_then(|r| r.get(id).cloned());
    if let Some(process) = process {
        process.stop();
    }
}

pub fn run() {
    while !STOP.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(300));
        match next() {
            Ok(Some(id)) => {
                let result = std::panic::catch_unwind(|| work(&id)).unwrap_or_else(|_| Err(anyhow!("処理中に内部エラーが発生しました")));
                finish(&id, result);
            }
            Ok(None) => (),
            Err(error) => {
                eprintln!("解析キューを読み込めませんでした: {error:?}");
                std::thread::sleep(Duration::from_secs(5));
            }
        }
    }
}

/// Take the oldest waiting job, unless a run on a finished one needs the computer: a karaoke run
/// always does, other runs only exclude new karaoke projects.
fn next() -> Result<Option<String>> {
    let _edit = store::EDIT.lock();
    if runs::exclusive() {
        return Ok(None);
    }
    let db = store::db()?;
    let found: Option<(String, bool)> = db.query_row("SELECT id, json_valid(options) AND json_extract(options, '$.task') IS 'karaoke' FROM jobs WHERE status='queued' ORDER BY created LIMIT 1",
        [], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
    let Some((id, karaoke)) = found else { return Ok(None) };
    if karaoke && runs::busy() {
        return Ok(None);
    }
    let taken = db.execute("UPDATE jobs SET status='running', stage='エンジンを起動しています' WHERE id=? AND status='queued'", [&id])?;
    Ok((taken == 1).then_some(id))
}

/// `None` if the job was cancelled in the meantime, otherwise the final stage text.
fn work(id: &str) -> Result<Option<&'static str>> {
    let job = Job::load(id)?.context("解析が見つかりません")?;
    let folder = job.folder();
    let mut result = if job.is_local() {
        match local(id, &job.options, &folder)? {
            Some(result) => result,
            None => return Ok(None),
        }
    } else {
        let result = remote::run(id, &job.options, |progress, stage| {
            let _ = store::db().and_then(|db| Ok(db.execute("UPDATE jobs SET progress=?, stage=? WHERE id=? AND status='running'", params![progress, stage, id])?));
        }, || STOP.load(Ordering::Relaxed) || Job::status(id).is_ok_and(|s| s != "running"))?;
        // Paid for, so it is kept even if it fails the checks below.
        store::write_json(&folder.join("result.json"), &result)?;
        result
    };
    if Job::status(id)? != "running" {
        return Ok(None);
    }
    tidy(&mut result, job.duration)?;
    store::write_json(&folder.join("result.json"), &result)?;
    let lyrics_failed = result["lyrics_error"].as_str().is_some_and(|e| !e.is_empty());
    Ok(Some(match (job.options["task"] == "karaoke", lyrics_failed) {
        (_, false) => "完了",
        (true, true) => "一部に要確認",
        (false, true) => "MIDI完了 · 歌詞は失敗",
    }))
}

/// Check a result and cut notes that reach into the padding after the audio.
fn tidy(result: &mut Value, duration: f64) -> Result<()> {
    for candidate in result["candidates"].as_object_mut().context("採譜結果の形式が不正です")?.values_mut() {
        let notes = candidate.get_mut("notes").and_then(Value::as_array_mut).context("採譜結果の形式が不正です")?;
        ensure!(notes.len() <= 100_000, "ノート数が上限を超えました");
        let kept: Vec<Note> = std::mem::take(notes).into_iter().filter(|n| n.is_object() && n["start"].as_f64().is_some_and(|s| (0. ..duration).contains(&s))).map(|mut n| {
            n["end"] = n["end"].as_f64().unwrap_or(0.).min(duration).into();
            Ok(parse(n)?)
        }).collect::<Result<_>>()?;
        candidate["notes"] = serde_json::to_value(kept)?;
    }
    if !result["lyrics"].is_null() {
        let mut lyrics: Lyrics = parse(result["lyrics"].take())?;
        ensure!(lyrics.segments.iter().all(|l| l.end <= duration + 0.1), "歌詞の時刻が音声の範囲を超えています");
        lyrics.check()?;
        result["lyrics"] = serde_json::to_value(lyrics)?;
    }
    Ok(())
}

fn local(id: &str, options: &Value, folder: &Path) -> Result<Option<Value>> {
    let (reader, writer) = std::io::pipe()?;
    let mut command = process::own()?;
    command.arg("run-job").arg(folder).stdin(Stdio::null()).stdout(writer.try_clone()?).stderr(writer);
    let process = {
        let mut running = RUNNING.lock().unwrap();
        if STOP.load(Ordering::Relaxed) || Job::status(id)? != "running" {
            return Ok(None);
        }
        let process = Arc::new(Process::start(&mut command).context("処理エンジンを起動できません")?);
        running.get_or_insert_default().insert(id.to_owned(), process.clone());
        process
    };
    // Only the child may hold the writing end, or reading would never end.
    drop(command);
    let mut errors: Vec<String> = Vec::new();
    let mut lines = BufReader::new(reader).split(b'\n');
    while let Some(Ok(line)) = lines.next() {
        let line = String::from_utf8_lossy(&line);
        match line.trim_end().strip_prefix("@@").and_then(|text| serde_json::from_str::<Value>(text).ok()) {
            Some(message) => {
                if let Some(error) = message["error"].as_str() {
                    errors.push(store::redact(error));
                }
                if let Some(progress) = message["progress"].as_f64() {
                    let saved = store::db().and_then(|db| Ok(db.execute("UPDATE jobs SET progress=max(progress, ?), stage=? WHERE id=? AND status='running'",
                        params![progress.min(0.99), message["stage"].as_str().unwrap_or(""), id])?));
                    if let Err(error) = saved {
                        eprintln!("解析の進捗を保存できませんでした: {error:?}");
                    }
                }
            }
            None => {
                errors.push(store::redact(line.trim()));
                errors.drain(..errors.len().saturating_sub(25));
            }
        }
    }
    let status = process.wait(None);
    RUNNING.lock().unwrap().get_or_insert_default().remove(id);
    if options["task"] == "karaoke" {
        clean(&folder.join("karaoke"));
    }
    let path = folder.join("result.json");
    if status.is_some_and(|s| s.success()) {
        ensure!(path.is_file(), "{}", if errors.is_empty() { "エンジンが結果を返さず終了しました".into() } else { errors.join("\n") });
        return store::read_json(&path).map(Some);
    }
    // Rust ends a process at once when an allocation fails.
    if errors.iter().any(|e| e.starts_with("memory allocation of ")) {
        errors = vec![shortage(folder, options)?.into()];
    }
    let Some(mut result) = saved(folder, options) else {
        bail!("{}", if errors.is_empty() { "エンジンが終了しました".into() } else { errors.join("\n") });
    };
    result["lyrics_error"] = json!("歌詞の処理に失敗しました。MIDIは保存済みです。");
    Ok(Some(result))
}
/// Remove working folders that a stopped karaoke process left behind.
pub fn clean(folder: &Path) {
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if ["separation-", "production-", "pitch-"].iter().any(|p| name.starts_with(p)) && entry.path().is_dir() {
            let _ = fs::remove_dir_all(entry.path());
        }
    }
}

fn finish(id: &str, outcome: Result<Option<&'static str>>) {
    let saved = (|| -> Result<()> {
        let error = match outcome {
            Ok(None) => return Ok(()),
            Ok(Some(stage)) => return Job::update(id, &[("status", &"done"), ("progress", &1.), ("stage", &stage)]),
            Err(error) => error,
        };
        let job = Job::load(id)?.ok_or_else(|| anyhow!("解析が見つかりません"))?;
        if let Some(cancelled) = error.downcast_ref::<remote::Cancelled>() {
            Job::update(id, &[("status", &"cancelled"), ("stage", &cancelled.0)])
        } else if job.status == "running" {
            Job::update(id, &[("status", &"failed"), ("stage", &"処理に失敗しました"), ("error", &store::redact(&format!("{error:#}")))])
        } else if job.status == "cancelled" && !job.is_local() {
            Job::update(id, &[("stage", &"中止の到達を確認できません"), ("error", &"外部サービス側で停止状況を確認してください。")])
        } else {
            Ok(())
        }
    })();
    if let Err(error) = saved {
        eprintln!("解析の状態を保存できませんでした ({:.0}): {error:?}", now());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_of_other_programs_are_refused_not_trusted() {
        for bad in [json!([]), json!("x"), json!(null), json!({}), json!({"notes": 3}), json!({"notes": [{"start": 1, "end": 2}]})] {
            assert!(tidy(&mut json!({"candidates": {"direct": bad}}), 10.).is_err(), "{bad}");
        }
        assert!(tidy(&mut json!({}), 10.).is_err());
        let note = |start: f64, end: f64| json!({"instrument": "electric_bass", "pitch": 40, "start": start, "end": end, "velocity": 80});
        let mut result = json!({"candidates": {"direct": {"label": "x", "notes": [7, note(1., 12.), note(11., 12.)]}}});
        tidy(&mut result, 10.).unwrap();
        let notes = result["candidates"]["direct"]["notes"].as_array().unwrap();
        assert_eq!((notes.len(), &notes[0]["end"]), (1, &json!(10.)));
    }
}
