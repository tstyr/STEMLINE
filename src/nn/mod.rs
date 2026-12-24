//! Neural network execution on ONNX Runtime: DirectML on any DirectX 12 GPU, otherwise the CPU.
pub mod bass;
pub mod cpu;
pub mod drums;
pub mod graphs;
pub mod htdemucs;
pub mod muscriptor;
pub mod onnx;
pub mod pool;
pub mod safetensors;
pub mod tokens;
pub mod torchfile;

use anyhow::{Context, Result, anyhow, bail};
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
};
use std::{path::Path, sync::{Arc, OnceLock}};

/// A DirectX 12 adapter.  The index is only stable while the process runs.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Adapter {
    pub index: i32,
    pub name: String,
    pub memory: u64,
    pub vendor: &'static str,
}

/// Hardware adapters, largest dedicated memory first, each physical GPU once.
#[cfg(windows)]
pub fn adapters() -> Vec<Adapter> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    let mut found: Vec<(Adapter, (u32, i32))> = Vec::new();
    // SAFETY: plain COM enumeration; every returned interface is owned by a smart pointer.
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else { return Vec::new() };
        for index in 0.. {
            let Ok(adapter) = factory.EnumAdapters1(index) else { break };
            let Ok(d) = adapter.GetDesc1() else { continue };
            let vendor = match d.VendorId { 0x1002 => "AMD", 0x10de => "NVIDIA", 0x8086 => "Intel", _ => "GPU" };
            // The basic render driver is a CPU rasterizer.
            if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || d.VendorId == 0x1414 {
                continue;
            }
            let id = (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart);
            let name = String::from_utf16_lossy(&d.Description).trim_end_matches('\0').trim().to_owned();
            if found.iter().all(|(a, luid)| *luid != id && (a.name != name || a.memory != d.DedicatedVideoMemory as u64)) {
                found.push((Adapter { index: index as i32, name, memory: d.DedicatedVideoMemory as u64, vendor }, id));
            }
        }
    }
    let mut found: Vec<Adapter> = found.into_iter().map(|(a, _)| a).collect();
    found.sort_by_key(|a| std::cmp::Reverse(a.memory));
    found
}
#[cfg(not(windows))]
pub fn adapters() -> Vec<Adapter> {
    Vec::new()
}

#[derive(Clone, Copy, Debug)]
pub struct Memory {
    /// Dedicated GPU memory this process uses at the moment, and the most it was seen using.
    pub used: u64,
    pub peak: u64,
    /// What Windows lets this process use, given all other programs.
    pub budget: u64,
}
#[cfg(windows)]
pub fn memory(device: &Device) -> Option<Memory> {
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows::{Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter3, IDXGIFactory1}, core::Interface};
    static PEAK: AtomicU64 = AtomicU64::new(0);
    let Device::Gpu(adapter) = device else { return None };
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: plain COM calls; `info` outlives the query.
    unsafe {
        CreateDXGIFactory1::<IDXGIFactory1>().and_then(|f| f.EnumAdapters1(adapter.index as u32)).and_then(|a| a.cast::<IDXGIAdapter3>())
            .and_then(|a| a.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info))
    }.ok()?;
    let used = info.CurrentUsage;
    Some(Memory { used, peak: PEAK.fetch_max(used, Ordering::Relaxed).max(used), budget: info.Budget })
}
#[cfg(not(windows))]
pub fn memory(_: &Device) -> Option<Memory> {
    None
}

/// Whether `STEMLINE_GPU` allows a GPU with this name.
pub fn is_wanted(name: &str) -> bool {
    name.to_lowercase().contains(&std::env::var("STEMLINE_GPU").unwrap_or_default().to_lowercase())
}

static ENVIRONMENT: OnceLock<Arc<Environment>> = OnceLock::new();

/// Load ONNX Runtime from `library`.  The first successful call decides for the whole process.
pub fn load(library: &Path) -> Result<()> {
    if ENVIRONMENT.get().is_none() {
        let environment = ort::init_from(library).map_err(|e| anyhow!("ONNX Runtimeを読み込めません: {e}"))?
            .with_telemetry(false).build().map_err(|e| anyhow!("ONNX Runtimeを開始できません: {e}"))?;
        let _ = ENVIRONMENT.set(environment.into());
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub enum Device {
    Cpu,
    Gpu(Adapter),
}
impl Device {
    /// `auto` prefers the GPU with the most memory, `cpu` never uses one.  Part of a GPU's name
    /// in `STEMLINE_GPU` picks that one.
    pub fn choose(wanted: &str) -> Result<Self> {
        if wanted == "cpu" {
            return Ok(Self::Cpu);
        }
        match adapters().into_iter().find(|a| is_wanted(&a.name)) {
            Some(adapter) => Ok(Self::Gpu(adapter)),
            None if wanted == "auto" => Ok(Self::Cpu),
            None => bail!("DirectX 12対応のGPUが見つかりません"),
        }
    }
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu(_))
    }
}

pub struct Options {
    /// DirectML merges the whole graph into one operator.  This is faster for transformers,
    /// but gives wrong results for the separation network on at least one driver.
    pub fusion: bool,
    pub threads: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self { fusion: false, threads: cores() }
    }
}
/// Physical cores, assuming two threads per core.
pub fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2))
}

pub fn session(model: &[u8], device: &Device, options: &Options) -> Result<Session> {
    let environment = ENVIRONMENT.get().context("ONNX Runtimeが読み込まれていません")?;
    let fail = |e: ort::Error<_>| anyhow!("推論の設定に失敗しました: {e}");
    let mut builder = Session::builder(environment)?
        .with_optimization_level(GraphOptimizationLevel::All).map_err(fail)?
        // Merges zero padding into max pooling, which then pads with minus infinity instead.
        .with_disabled_optimizers("Pad_Fusion").map_err(fail)?
        .with_intra_threads(if device.is_gpu() { 1 } else { options.threads }).map_err(fail)?
        .with_intra_op_spinning(false).map_err(fail)?;
    if let Device::Gpu(adapter) = device {
        builder = builder
            .with_memory_pattern(false).map_err(fail)?
            .with_config_entry("ep.dml.disable_graph_fusion", if options.fusion { "0" } else { "1" }).map_err(fail)?
            .with_execution_providers([ort::ep::DirectML::default().with_device_id(adapter.index).build().error_on_failure()]).map_err(fail)?;
    }
    builder.commit_from_memory(model).map_err(|e| anyhow!("モデルを開始できません: {e}"))
}
