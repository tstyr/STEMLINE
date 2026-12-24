//! Memory and disk observations, and the limits that follow from them.
use crate::{model::options::Options, nn::{self, Device}, store};
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::path::Path;

/// The job cannot run with the memory or disk space of this computer.
#[derive(Debug)]
pub struct Limit(pub String);
impl std::fmt::Display for Limit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Limit {}

/// Whether an error means that GPU or main memory ran out.
pub fn is_memory(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}");
    // E_OUTOFMEMORY and ERROR_COMMITMENT_LIMIT, as DirectML and Windows report them.
    ["8007000E", "8007000e", "os error 1455", "Not enough memory", "bad allocation", "out of memory", "Failed to allocate memory"].iter().any(|m| text.contains(m))
}
/// Whether the GPU gave up in a way that the CPU would not.
pub fn is_gpu_failure(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}").to_uppercase();
    is_memory(error) || ["887A0005", "887A0006", "887A0007", "887A0020"].iter().any(|code| text.contains(code))
}

#[cfg(windows)]
pub fn available_ram() -> Option<u64> {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `status` is valid and states its own size.
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok().map(|()| status.ullAvailPhys)
}
#[cfg(not(windows))]
pub fn available_ram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kilobytes: u64 = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse().ok()?;
    let number = |path: &str| std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok();
    // Container limits can be much smaller than the host's free memory.
    let container = number("/sys/fs/cgroup/memory.max").zip(number("/sys/fs/cgroup/memory.current")).map(|(limit, used)| limit.saturating_sub(used));
    Some((kilobytes * 1024).min(container.unwrap_or(u64::MAX)))
}

#[cfg(windows)]
fn peak_ram() -> Option<u64> {
    use windows::Win32::System::{ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS}, Threading::GetCurrentProcess};
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    // SAFETY: the pseudo handle is always valid and the size matches.
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size_of_val(&counters) as u32) }.ok().map(|()| counters.PeakWorkingSetSize as u64)
}
#[cfg(not(windows))]
fn peak_ram() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let kilobytes: u64 = text.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kilobytes * 1024)
}

#[cfg(windows)]
pub fn free_disk(folder: &Path) -> Option<u64> {
    use windows::{Win32::Storage::FileSystem::GetDiskFreeSpaceExW, core::HSTRING};
    let mut free = 0;
    // SAFETY: the path is null-terminated by HSTRING and `free` outlives the call.
    unsafe { GetDiskFreeSpaceExW(&HSTRING::from(folder.as_os_str()), Some(&mut free), None, None) }.ok().map(|()| free)
}
#[cfg(not(windows))]
pub fn free_disk(folder: &Path) -> Option<u64> {
    let output = std::process::Command::new("df").args(["-B1", "--output=avail"]).arg(folder).output().ok()?;
    String::from_utf8_lossy(&output.stdout).lines().nth(1)?.trim().parse().ok()
}

pub fn snapshot(device: Option<&Device>) -> Value {
    let gpu = device.and_then(|device| {
        let Device::Gpu(adapter) = device else { return None };
        let memory = nn::memory(device)?;
        Some(json!({"free_bytes": memory.budget.saturating_sub(memory.used), "total_bytes": adapter.memory, "peak_allocated_bytes": memory.peak}))
    });
    json!({"available_ram_bytes": available_ram(), "peak_process_ram_bytes": peak_ram(), "gpu": gpu})
}

pub fn plan(duration: f64, options: &Options, observations: &Value, disk: Option<u64>) -> Value {
    let safe = options.memory_safe;
    let chunk = if safe && options.chunk_seconds == 0 && duration > 120. { 60 } else { options.chunk_seconds };
    let needs = options.needs_stems();
    let count = if !needs { 0. } else if options.refine_other { 7. } else { 4. };
    let bytes = |seconds: f64, copies: f64| (seconds * 44100. * 2. * 4. * copies).round_ties_even() as u64;
    // Lower bound for audio buffers only; excludes model weights and activations.
    let buffers = if needs { bytes(if safe { duration.min(74.) } else { duration }, if options.refine_other { 8. } else { 6. }) } else { 0 };
    let working = bytes(if chunk != 0 { duration.min(chunk as f64 + 10.) } else { duration }, 1.);
    let output = bytes(duration, count);
    let available = observations["available_ram_bytes"].as_u64();
    let mut warnings = vec!["必要RAMは音声バッファの概算下限です。モデル・推論中の使用量は別に必要です。"];
    if available.is_some_and(|a| buffers as f64 > a as f64 * 0.8) {
        warnings.push("音声バッファに対して空きRAMが少ないため、区間を短くしてください。");
    }
    if disk.is_some_and(|d| output + working > d) {
        warnings.push("分離音声と作業ファイルの推定容量が空き容量を超えています。");
    }
    json!({"memory_safe": safe, "duration": duration, "requested_chunk_seconds": options.chunk_seconds, "effective_chunk_seconds": chunk, "separation_window_seconds": if safe { 60 } else { 0 },
        "audio_buffer_lower_bound_bytes": buffers, "output_audio_bytes": output, "working_audio_bytes": working, "cache_copy_estimate_bytes": if options.use_cache { output } else { 0 },
        "available_ram_bytes": available, "disk_free_bytes": disk, "warnings": warnings})
}
pub fn ensure(plan: &Value) -> Result<()> {
    if plan["available_ram_bytes"].as_f64().is_some_and(|a| plan["audio_buffer_lower_bound_bytes"].as_f64().unwrap_or(0.) > a * 0.8) {
        bail!(Limit("音声バッファを確保する空きRAMが足りません。メモリ節約を有効にするか解析区間を短くしてください。".into()));
    }
    if plan["disk_free_bytes"].as_u64().is_some_and(|free| plan["working_audio_bytes"].as_u64().unwrap_or(0) > free) {
        bail!(Limit("作業用の空き容量が足りません。保存先の容量を確保してください。".into()));
    }
    Ok(())
}
pub fn write_recovery(folder: &Path, data: &Value) -> Result<()> {
    store::write_json(&folder.join("recovery.json"), data)
}
