//! Child processes that never outlive the server and can be stopped with all their children.
use crate::paths;
use anyhow::{Context, Result};
use std::{ffi::OsStr, path::PathBuf, process::{Child, Command, ExitStatus}, sync::Mutex, time::{Duration, Instant}};

/// A command that starts in the program folder without opening a window.
pub fn command(program: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(program);
    command.current_dir(paths::root());
    #[cfg(windows)]
    std::os::windows::process::CommandExt::creation_flags(&mut command, 0x0800_0000);
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut command, 0);
    command
}
/// This program with other arguments.
pub fn own() -> Result<Command> {
    let mut command = command(std::env::current_exe().context("実行ファイルの場所を取得できません")?);
    // Relative paths would mean something else in the program folder.
    command.env("STEMLINE_ROOT", paths::root()).env("STEMLINE_DATA", paths::data());
    Ok(command)
}

/// A program on the search path.
pub fn find(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    std::env::split_paths(&std::env::var_os("PATH")?).map(|folder| folder.join(&file)).find(|p| p.is_file())
}

pub struct Process {
    child: Mutex<Child>,
    #[cfg(windows)]
    group: Option<windows::core::Owned<windows::Win32::Foundation::HANDLE>>,
}
// SAFETY: the job handle is only passed to thread-safe system calls.
#[cfg(windows)]
unsafe impl Send for Process {}
#[cfg(windows)]
unsafe impl Sync for Process {}

impl Process {
    pub fn start(command: &mut Command) -> std::io::Result<Self> {
        let child = command.spawn()?;
        #[cfg(windows)]
        let group = group(&child);
        Ok(Self { child: Mutex::new(child), #[cfg(windows)] group })
    }
    /// Access to the pipes of the child.
    pub fn child(&self) -> std::sync::MutexGuard<'_, Child> {
        self.child.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn finished(&self) -> Option<ExitStatus> {
        self.child().try_wait().ok().flatten()
    }
    pub fn stop(&self) {
        if self.finished().is_some() {
            return;
        }
        #[cfg(windows)]
        if let Some(group) = &self.group {
            // SAFETY: the handle is valid for as long as `self` exists.
            let _ = unsafe { windows::Win32::System::JobObjects::TerminateJobObject(**group, 1) };
        }
        #[cfg(unix)]
        let _ = Command::new("kill").args(["-KILL", "--", &format!("-{}", self.child().id())]).status();
        let mut child = self.child();
        let _ = child.kill();
        let _ = child.wait();
    }
    pub fn wait(&self, limit: Option<Duration>) -> Option<ExitStatus> {
        let start = Instant::now();
        loop {
            if let Some(status) = self.finished() {
                return Some(status);
            }
            if limit.is_some_and(|limit| start.elapsed() >= limit) {
                return None;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.stop();
    }
}

/// A job object that ends its processes when this program ends, however that happens.
#[cfg(windows)]
fn group(child: &Child) -> Option<windows::core::Owned<windows::Win32::Foundation::HANDLE>> {
    use std::os::windows::io::AsRawHandle;
    use windows::{Win32::{Foundation::HANDLE, System::JobObjects::*}, core::Owned};
    // SAFETY: handles are valid and `limits` has the size that is passed.
    unsafe {
        let job = Owned::new(CreateJobObjectW(None, None).ok()?);
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(*job, JobObjectExtendedLimitInformation, (&raw const limits).cast(), size_of_val(&limits) as u32).ok()?;
        AssignProcessToJobObject(*job, HANDLE(child.as_raw_handle())).ok()?;
        Some(job)
    }
}

/// A line typed by the user that the console does not show.
pub fn secret() -> Result<String> {
    #[cfg(windows)]
    let _shown = {
        use windows::Win32::System::Console::*;
        struct Shown(windows::Win32::Foundation::HANDLE, CONSOLE_MODE);
        impl Drop for Shown {
            fn drop(&mut self) {
                // SAFETY: a console handle with the mode it had before.
                let _ = unsafe { SetConsoleMode(self.0, self.1) };
            }
        }
        // SAFETY: plain system calls; without a console they fail and nothing changes.
        unsafe {
            let mut mode = CONSOLE_MODE::default();
            GetStdHandle(STD_INPUT_HANDLE).ok().filter(|input| GetConsoleMode(*input, &mut mode).is_ok()).map(|input| {
                let _ = SetConsoleMode(input, mode & !ENABLE_ECHO_INPUT);
                Shown(input, mode)
            })
        }
    };
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    Ok(line.trim().to_owned())
}

/// Run to the end with a time limit and return standard output and error.
pub fn output(command: &mut Command, limit: Duration) -> Result<(ExitStatus, Vec<u8>, Vec<u8>)> {
    use std::{io::Read, process::Stdio};
    let process = Process::start(command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()))?;
    let (mut out, mut err) = { let mut child = process.child(); (child.stdout.take().unwrap(), child.stderr.take().unwrap()) };
    std::thread::scope(|scope| {
        let out = scope.spawn(move || { let mut data = Vec::new(); let _ = out.read_to_end(&mut data); data });
        let err = scope.spawn(move || { let mut data = Vec::new(); let _ = err.read_to_end(&mut data); data });
        let status = process.wait(Some(limit));
        if status.is_none() {
            process.stop();
        }
        let (out, err) = (out.join().unwrap_or_default(), err.join().unwrap_or_default());
        Ok((status.context("処理がタイムアウトしました")?, out, err))
    })
}
