//! Longer tasks on a finished analysis, each in a process of its own: karaoke stages, tone
//! matching, demos and performance exports.
//!
//! The folder of a run holds its input, `status.json` (written here), `progress.json` and
//! `result.json` (written by the process).  Only one run is active at a time; the queue of
//! analyses takes them into account.
use super::{Error, refuse};
use crate::{process::{self, Process}, store};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, io::Read, path::{Path, PathBuf}, process::Stdio, sync::Arc, time::{Duration, Instant}};

static ACTIVE: parking_lot::Mutex<BTreeMap<PathBuf, (Arc<Process>, &'static Kind)>> = parking_lot::Mutex::new(BTreeMap::new());

/// One kind of task.
pub struct Kind {
    /// Subcommand of this program that gets the folder.
    pub command: &'static str,
    /// Longest run, and what the user reads when it is exceeded.
    pub limit: (Duration, &'static str),
    /// Message for a process that ends without a result or an explanation.
    pub silent: &'static str,
    /// Answer if the process cannot be started.
    pub refused: (u16, &'static str),
    /// Whether waiting analyses must not start in the meantime.
    pub exclusive: bool,
    /// Remove working files once the process is gone.
    pub clean: fn(&Path),
}

/// Whether a run below `folder` is active.
pub fn active(folder: &Path) -> bool {
    ACTIVE.lock().keys().any(|run| run.starts_with(folder))
}
pub fn busy() -> bool {
    !ACTIVE.lock().is_empty()
}
/// Whether waiting analyses have to keep waiting.
pub fn exclusive() -> bool {
    ACTIVE.lock().values().any(|(_, kind)| kind.exclusive)
}

/// Start a run in a new folder of `root`.  The caller holds [`store::EDIT`] and has checked that
/// nothing else runs; `fill` writes the input.
pub fn start(root: &Path, kind: &'static Kind, more: Value, fill: impl FnOnce(&Path) -> Result<(), Error>) -> Result<Value, Error> {
    let id = store::identifier();
    let folder = root.join(&id);
    fs::create_dir_all(&folder)?;
    fill(&folder).inspect_err(|_| { let _ = fs::remove_dir_all(&folder); })?;
    let mut status = json!({"id": id, "status": "running", "created": store::now()});
    status.as_object_mut().unwrap().extend(more.as_object().cloned().unwrap_or_default());
    let mut command = process::own()?;
    command.arg(kind.command).arg(&folder).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
    match Process::start(&mut command) {
        Ok(process) => {
            store::write_json(&folder.join("status.json"), &status)?;
            let process = Arc::new(process);
            ACTIVE.lock().insert(folder.clone(), (process.clone(), kind));
            std::thread::spawn(move || {
                if let Err(error) = watch(&folder, &process, kind) {
                    eprintln!("処理の状態を保存できませんでした: {error:?}");
                }
            });
            Ok(status)
        }
        Err(error) => {
            eprintln!("{}を起動できませんでした: {error}", kind.command);
            (status["status"], status["error"]) = ("failed".into(), kind.refused.1.into());
            store::write_json(&folder.join("status.json"), &status)?;
            Err(refuse(kind.refused.0, kind.refused.1))
        }
    }
}

fn watch(folder: &Path, process: &Process, kind: &Kind) -> Result<()> {
    let errors = process.child().stderr.take();
    let reader = std::thread::spawn(move || {
        let mut text = Vec::new();
        errors.map(|mut e| e.read_to_end(&mut text));
        String::from_utf8_lossy(&text).trim().to_owned()
    });
    let ended = process.wait(Some(kind.limit.0));
    process.stop();
    let errors = reader.join().unwrap_or_default();
    // Before another run can start.
    (kind.clean)(folder);
    finish(folder, match ended {

        Some(status) if status.success() && folder.join("result.json").is_file() => Ok(()),
        Some(_) if errors.is_empty() => Err(kind.silent.into()),
        Some(_) => Err(store::redact(&errors)),
        None => Err(kind.limit.1.into()),
    })
}
/// Note the outcome unless the run was cancelled in the meantime.
fn finish(folder: &Path, outcome: Result<(), String>) -> Result<()> {
    let _edit = store::EDIT.lock();
    ACTIVE.lock().remove(folder);
    let path = folder.join("status.json");
    let mut status = store::read_json(&path)?;
    if status["status"] == "running" {
        match outcome {
            Ok(()) => status["status"] = "done".into(),
            Err(error) => (status["status"], status["error"]) = ("failed".into(), error.into()),
        }
        store::write_json(&path, &status)?;
    }
    Ok(())
}

/// State of a run with its progress, and its result once it is done.
pub fn status(folder: &Path) -> Result<Value> {
    let _edit = store::EDIT.lock();
    let path = folder.join("status.json");
    let mut status = store::read_json(&path)?;
    if status["status"] == "running" && !ACTIVE.lock().contains_key(folder) {
        (status["status"], status["error"]) = ("interrupted".into(), "サーバー再起動で中断しました。再実行してください".into());
        store::write_json(&path, &status)?;
    }
    // It is replaced while the process runs; a missed one only delays the display.
    let progress = store::read_optional(&folder.join("progress.json")).ok().flatten().unwrap_or_default();
    status.as_object_mut().context("status.json")?.extend(progress.as_object().cloned().unwrap_or_default());
    if status["status"] == "done" {
        status["result"] = store::read_json(&folder.join("result.json"))?;
    }
    Ok(status)
}
/// The latest runs below `root`, newest first.
pub fn history(root: &Path, count: usize) -> Result<Vec<Value>> {
    let mut found: Vec<_> = fs::read_dir(root).into_iter().flatten().flatten()
        .filter_map(|e| Some((fs::metadata(e.path().join("status.json")).ok()?.modified().ok()?, e.path()))).collect();
    found.sort_by(|a, b| b.cmp(a));
    found.iter().take(count).map(|(_, folder)| status(folder)).collect()
}

/// Stop a run.  Returns once its process is gone and cleaned up, so that the next one can start.
pub fn cancel(folder: &Path) -> Result<Value> {
    let edit = store::EDIT.lock();
    let mut status = status(folder)?;
    if status["status"] == "running" {
        status["status"] = "cancelled".into();
        store::write_json(&folder.join("status.json"), &status)?;
        let process = ACTIVE.lock().get(folder).cloned();
        if let Some((process, _)) = process {
            process.stop();
        }
    }
    // `finish` needs the lock.
    drop(edit);
    let begin = Instant::now();
    while active(folder) && begin.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(10));
    }
    Ok(status)
}

/// End all runs together with the server.
pub fn shutdown() {
    let running = ACTIVE.lock().clone();
    for (folder, (process, _)) in running {
        let _edit = store::EDIT.lock();
        let path = folder.join("status.json");
        if let Some(mut status) = store::read_json(&path).ok().filter(|s| s["status"] == "running") {
            (status["status"], status["error"]) = ("interrupted".into(), "サーバー停止で中断しました".into());
            let _ = store::write_json(&path, &status);
        }
        process.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stands for a process that never ends when the test below starts it, which is with a folder.
    #[test]
    fn endless() {
        if std::env::args().nth(2).is_some_and(|folder| Path::new(&folder).join("endless").is_file()) {
            std::thread::sleep(Duration::from_secs(60));
        }
    }

    #[test]
    fn runs_end_at_their_limit_or_with_the_server() {
        fn clean(folder: &Path) {
            let _ = fs::remove_file(folder.join("endless"));
        }
        static SHORT: Kind = Kind { command: "web::runs::tests::endless", limit: (Duration::from_secs(2), "上限"), silent: "無言", refused: (503, ""), exclusive: true, clean };
        static LONG: Kind = Kind { limit: (Duration::from_secs(50), "上限"), exclusive: false, ..SHORT };
        let root = tempfile::tempdir().unwrap();
        let run = |kind: &'static Kind, endless: bool| {
            let status = start(root.path(), kind, json!({"kind": "test"}), |folder| Ok(if endless { fs::write(folder.join("endless"), "")? })).unwrap_or_else(|_| panic!("not started"));
            (root.path().join(status["id"].as_str().unwrap()), Instant::now())
        };
        let end = |(folder, begin): &(PathBuf, Instant)| {
            while active(folder) || folder.join("endless").exists() {
                assert!(begin.elapsed() < Duration::from_secs(30));
                std::thread::sleep(Duration::from_millis(20));
            }
            let status = status(folder).unwrap();
            (status["status"].as_str().unwrap().to_owned(), status["error"].as_str().unwrap().to_owned())
        };
        let limited = run(&SHORT, true);
        assert!(busy() && exclusive() && active(root.path()));
        assert_eq!(end(&limited), ("failed".into(), "上限".into()));
        assert_eq!(end(&run(&LONG, false)), ("failed".into(), "無言".into()));
        // Another run can start as soon as a cancelled one is reported, however long its cleaning takes.
        static SLOW: Kind = Kind { clean: |folder| { std::thread::sleep(Duration::from_millis(300)); clean(folder) }, ..LONG };
        let cancelled = run(&SLOW, true);
        assert_eq!(cancel(&cancelled.0).unwrap()["status"], "cancelled");
        assert!(!busy() && !cancelled.0.join("endless").exists());
        assert_eq!(status(&cancelled.0).unwrap()["status"], "cancelled");
        let stopped = run(&LONG, true);
        assert!(!exclusive());
        shutdown();
        assert_eq!(end(&stopped), ("interrupted".into(), "サーバー停止で中断しました".into()));
        assert_eq!(history(root.path(), 3).unwrap().len(), 3);
    }
}
