//! Note transcription with the published MuScriptor weights (code of the reference
//! implementation: MIT).  Audio is cut into five-second chunks; for each one a causal
//! transformer reads the log-mel spectrogram and writes note tokens one by one.
//!
//! Shapes never change while a song is processed.  DirectML compiles each graph once, the
//! prefix is computed in one call, and the attention cache of the generated part is a fixed
//! window that is replaced by a larger one when a dense chunk needs it.  Weights are graph
//! inputs, so every graph shares a single copy in GPU memory.
use super::{Device, cpu, Options, onnx::{Attr, Dim, Graph, Type}, safetensors::SafeTensors, session, tokens::{self, Heard, Tracker}};
use crate::dsp::{resample, wav};
use anyhow::{Context, Result, bail, ensure};
use half::f16;
use ort::{memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType}, session::{IoBinding, Session}, value::{DynTensor, Tensor}};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::path::Path;

const RATE: usize = 16000;
const CHUNK: usize = 5 * RATE;
const HOP: usize = 160;
const WINDOW: usize = 2048;
const FRAMES: usize = CHUNK / HOP + 1;
const MELS: usize = 512;
/// Spectrogram, data set, up to 36 instruments, start token, and usually all tied notes.
const PREFIX: usize = 544;
const LONGEST: usize = 2000;
/// Sizes of the window that holds generated tokens, and how many of them stay in GPU memory.
const TIERS: [usize; 5] = [128, 256, 512, 1024, LONGEST];
const KEPT: usize = 3;

#[derive(Clone, Copy, Debug)]
struct Config {
    dim: usize,
    heads: usize,
    layers: usize,
    card: usize,
    half: bool,
}
impl Config {
    fn kind(&self) -> Type {
        if self.half { Type::F16 } else { Type::F32 }
    }
    fn head(&self) -> usize {
        self.dim / self.heads
    }
    /// Checkpoint names of the weights that live on the device, with their shapes.
    fn weights(&self) -> Vec<(String, Vec<usize>)> {
        let d = self.dim;
        let mut all = Vec::new();
        for i in 0..self.layers {
            let at = format!("transformer.layers.{i}");
            for (name, shape) in [("norm1.weight", vec![d]), ("norm1.bias", vec![d]), ("self_attn.in_proj_weight", vec![3 * d, d]), ("self_attn.out_proj.weight", vec![d, d]),
                                  ("norm2.weight", vec![d]), ("norm2.bias", vec![d]), ("linear1.weight", vec![4 * d, d]), ("linear2.weight", vec![d, 4 * d])] {
                all.push((format!("{at}.{name}"), shape));
            }
        }
        all.extend([("out_norm.weight".into(), vec![d]), ("out_norm.bias".into(), vec![d]), ("linear.weight".into(), vec![self.card, d])]);
        all
    }

    fn scalar(&self, g: &mut Graph, shape: &[usize], data: &[f32]) -> String {
        if !self.half {
            return g.floats(shape, data);
        }
        let data: Vec<f16> = data.iter().map(|v| f16::from_f32(*v)).collect();
        g.constant(Type::F16, shape, bytemuck::cast_slice(&data))
    }
    fn hidden(&self) -> f32 {
        if self.half { -6e4 } else { -1e9 }
    }

    /// The whole prefix at once (`window` is None), or one token against prefix and window.
    fn graph(&self, window: Option<usize>) -> Vec<u8> {
        let mut g = Graph::default();
        let (kind, h, d) = (self.kind(), self.heads, self.head());
        let rows = if window.is_some() { 1 } else { PREFIX };
        // The sum that runs through all layers and its normalisation stay in single precision,
        // which keeps half precision as accurate as the reference implementation.
        g.input("x", Type::F32, &[Dim::Is(rows), Dim::Is(self.dim)]);
        for (name, shape) in self.weights() {
            g.input(&name, if shape.len() == 1 { Type::F32 } else { kind }, &shape.into_iter().map(Dim::Is).collect::<Vec<_>>());
        }
        let scale = self.scalar(&mut g, &[1], &[(d as f32).sqrt().recip()]);
        let split_heads = g.ints(&[1, rows as i64, h as i64, d as i64]);
        let join = g.ints(&[rows as i64, self.dim as i64]);
        let mut parts = String::new();
        let mut causal = String::new();
        match window {
            Some(window) => {
                g.input("prefix_mask", kind, &[Dim::Is(1), Dim::Is(1), Dim::Is(1), Dim::Is(PREFIX)]);
                g.input("mask", kind, &[Dim::Is(1), Dim::Is(1), Dim::Is(1), Dim::Is(window)]);
                g.input("at", Type::Bool, &[Dim::Is(1), Dim::Is(1), Dim::Is(1), Dim::Is(window)]);
                g.input("at_t", Type::Bool, &[Dim::Is(1), Dim::Is(1), Dim::Is(window), Dim::Is(1)]);
                parts = g.ints(&[PREFIX as i64, window as i64]);
            }
            None => {
                g.input("last", Type::I64, &[Dim::Is(1)]);
                let mask: Vec<f32> = (0..PREFIX * PREFIX).map(|i| if i % PREFIX > i / PREFIX { self.hidden() } else { 0. }).collect();
                causal = self.scalar(&mut g, &[1, 1, PREFIX, PREFIX], &mask);
            }
        }
        let cast = |g: &mut Graph, x: String, to: Type| if self.half { g.op("Cast", &[&x], &[("to", Attr::Int(to as i64))]) } else { x };
        let norm = |g: &mut Graph, x: &str, name: &str| {
            let y = g.op("LayerNormalization", &[x, &format!("{name}.weight"), &format!("{name}.bias")], &[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))]);
            cast(g, y, kind)
        };
        let linear = |g: &mut Graph, x: &str, name: &str| g.op("Gemm", &[x, name], &[("transB", Attr::Int(1))]);
        let mut x = "x".to_owned();
        let mut caches = Vec::new();
        for i in 0..self.layers {
            let at = format!("transformer.layers.{i}");
            let y = norm(&mut g, &x, &format!("{at}.norm1"));
            let y = linear(&mut g, &y, &format!("{at}.self_attn.in_proj_weight"));
            let packed = g.split(&y, 1, 3);
            let [q, k, v] = [0, 1, 2].map(|part| {
                let y = g.op("Reshape", &[&packed[part], &split_heads], &[]);
                // Keys are kept transposed: (1, heads, width, tokens).
                g.op("Transpose", &[&y], &[("perm", Attr::Ints(if part == 1 { &[0, 2, 3, 1] } else { &[0, 2, 1, 3] }))])
            });
            let q = g.op("Mul", &[&q, &scale], &[]);
            let y = if let Some(window) = window {
                let shape_k = [1, h, d, window].map(Dim::Is);
                let shape_v = [1, h, window, d].map(Dim::Is);
                g.input(&format!("prefix_k{i}"), kind, &[1, h, d, PREFIX].map(Dim::Is));
                g.input(&format!("prefix_v{i}"), kind, &[1, h, PREFIX, d].map(Dim::Is));
                g.input(&format!("k{i}"), kind, &shape_k);
                g.input(&format!("v{i}"), kind, &shape_v);
                let k = g.op("Where", &["at", &k, &format!("k{i}")], &[]);
                let v = g.op("Where", &["at_t", &v, &format!("v{i}")], &[]);
                caches.push((k.clone(), format!("new_k{i}"), shape_k));
                caches.push((v.clone(), format!("new_v{i}"), shape_v));
                let a = g.op("MatMul", &[&q, &format!("prefix_k{i}")], &[]);
                let a = g.op("Add", &[&a, "prefix_mask"], &[]);
                let b = g.op("MatMul", &[&q, &k], &[]);
                let b = g.op("Add", &[&b, "mask"], &[]);
                let y = g.op("Concat", &[&a, &b], &[("axis", Attr::Int(3))]);
                let y = g.op("Softmax", &[&y], &[("axis", Attr::Int(3))]);
                let (a, b) = (format!("prefix_part{i}"), format!("window_part{i}"));
                g.node("", "Split", &[&y, &parts], &[&a, &b], &[("axis", Attr::Int(3))]);
                let a = g.op("MatMul", &[&a, &format!("prefix_v{i}")], &[]);
                let b = g.op("MatMul", &[&b, &v], &[]);
                g.op("Add", &[&a, &b], &[])
            } else {
                caches.push((k.clone(), format!("prefix_k{i}"), [1, h, d, PREFIX].map(Dim::Is)));
                caches.push((v.clone(), format!("prefix_v{i}"), [1, h, PREFIX, d].map(Dim::Is)));
                let y = g.op("MatMul", &[&q, &k], &[]);
                let y = g.op("Add", &[&y, &causal], &[]);
                let y = g.op("Softmax", &[&y], &[("axis", Attr::Int(3))]);
                g.op("MatMul", &[&y, &v], &[])
            };
            let y = g.op("Transpose", &[&y], &[("perm", Attr::Ints(&[0, 2, 1, 3]))]);
            let y = g.op("Reshape", &[&y, &join], &[]);
            let y = linear(&mut g, &y, &format!("{at}.self_attn.out_proj.weight"));
            let y = cast(&mut g, y, Type::F32);
            x = g.op("Add", &[&x, &y], &[]);
            let y = norm(&mut g, &x, &format!("{at}.norm2"));
            let y = linear(&mut g, &y, &format!("{at}.linear1.weight"));
            let y = g.op("com.microsoft::Gelu", &[&y], &[]);
            let y = linear(&mut g, &y, &format!("{at}.linear2.weight"));
            let y = cast(&mut g, y, Type::F32);
            x = g.op("Add", &[&x, &y], &[]);
        }
        if window.is_none() {
            x = g.op("Gather", &[&x, "last"], &[("axis", Attr::Int(0))]);
        }
        let y = norm(&mut g, &x, "out_norm");
        let y = linear(&mut g, &y, "linear.weight");
        let y = cast(&mut g, y, Type::F32);
        g.output(&y, "logits", Type::F32, &[Dim::Is(1), Dim::Is(self.card)]);
        for (value, name, shape) in caches {
            g.output(&value, &name, kind, &shape);
        }
        g.finish()
    }

    /// Copies generated entries into a larger window, or clears one if `from` is zero.
    fn grow(&self, from: usize, to: usize) -> Vec<u8> {
        let mut g = Graph::default();
        let (h, d) = (self.heads, self.head());
        for i in 0..self.layers {
            for (name, old, new, rest, axis) in [("k", [1, h, d, from], [1, h, d, to], [1, h, d, to - from], 3), ("v", [1, h, from, d], [1, h, to, d], [1, h, to - from, d], 2)] {
                let shape = g.ints(&rest.map(|v| v as i64));
                let zero = self.scalar(&mut g, &[1], &[0.]);
                let mut y = g.op("Expand", &[&zero, &shape], &[]);
                if from > 0 {
                    g.input(&format!("{name}{i}"), self.kind(), &old.map(Dim::Is));
                    y = g.op("Concat", &[&format!("{name}{i}"), &y], &[("axis", Attr::Int(axis))]);
                }
                g.output(&y, &format!("new_{name}{i}"), self.kind(), &new.map(Dim::Is));
            }
        }
        g.finish()
    }
}

/// Values for a graph in the precision of the model.
fn tensor(half: bool, shape: &[usize], data: &[f32]) -> Result<DynTensor> {
    Ok(if half {
        Tensor::from_array((shape.to_vec(), data.iter().map(|v| f16::from_f32(*v)).collect::<Vec<_>>()))?.upcast()
    } else {
        Tensor::from_array((shape.to_vec(), data.to_vec()))?.upcast()
    })
}

/// Parts of the model that run on the CPU: spectrogram, projections and embeddings.
struct Front {
    dim: usize,
    window: Vec<f32>,
    /// Per mel band: first bin and weights.
    bands: Vec<(usize, Vec<f32>)>,
    /// (mel, width)
    project: Vec<f32>,
    offset: Vec<f32>,
    groups: Vec<f32>,
    dataset: Vec<f32>,
    tokens: Vec<f32>,
    positions: Vec<f32>,
}

impl Front {
    fn load(file: &SafeTensors, dim: usize) -> Result<Self> {
        let at = "condition_provider.conditioners";
        let bank = file.f32(&format!("{at}.self_wav.mel_spec_transform.mel_scale.fb"))?;
        ensure!(bank.len() == (WINDOW / 2 + 1) * MELS, "採譜モデルのメルフィルターの形が不正です");
        let bands = (0..MELS).map(|m| {
            let column: Vec<f32> = bank.iter().skip(m).step_by(MELS).copied().collect();
            let first = column.iter().position(|v| *v != 0.).unwrap_or(0);
            let last = column.iter().rposition(|v| *v != 0.).map_or(first, |v| v + 1);
            (first, column[first..last].to_vec())
        }).collect();
        let half = dim / 2;
        let positions = (0..PREFIX + LONGEST).flat_map(|p| {
            let phase = move |i: usize| p as f32 / 10000f32.powf(i as f32 / (half - 1) as f32);
            (0..half).map(move |i| phase(i).cos()).chain((0..half).map(move |i| phase(i).sin()))
        }).collect();
        let embedding = if file.has("emb.weight") { "emb.weight" } else { "emb.0.weight" };
        let groups = file.f32(&format!("{at}.instrument_group.embed.weight"))?;
        Ok(Self {
            dim, bands, groups, positions,
            window: file.f32(&format!("{at}.self_wav.mel_spec_transform.spectrogram.window"))?,
            project: super::graphs::transposed(&file.f32(&format!("{at}.self_wav.output_proj.weight"))?, dim, MELS),
            offset: file.f32(&format!("{at}.self_wav.output_proj.bias"))?,
            // Without a data set name the model expects class "none", stored at index one.
            dataset: file.f32(&format!("{at}.dataset_name.embed.weight"))?[dim..2 * dim].to_vec(),
            tokens: file.f32(embedding)?,
        })
    }

    /// Prefix of one chunk without positions: spectrogram, data set, instruments, tokens.
    fn prefix(&self, audio: &[f32], groups: &[usize], tokens: &[usize]) -> Vec<f32> {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(WINDOW);
        let mut out = vec![0f32; FRAMES * self.dim];
        // The reference masks the last frame, which lies beyond the chunk.
        out.par_chunks_exact_mut(self.dim).take(FRAMES - 1).enumerate().for_each(|(frame, out)| {
            let start = (frame * HOP) as isize - WINDOW as isize / 2;
            let last = CHUNK as isize - 1;
            let mut input: Vec<f32> = self.window.iter().enumerate().map(|(i, w)| {
                let at = (start + i as isize).abs();
                audio.get(if at > last { 2 * last - at } else { at } as usize).map_or(0., |v| v * w)
            }).collect();
            let mut spectrum = fft.make_output_vec();
            fft.process(&mut input, &mut spectrum).expect("fixed sizes");
            out.copy_from_slice(&self.offset);
            for ((first, band), row) in self.bands.iter().zip(self.project.chunks_exact(self.dim)) {
                let level = (band.iter().zip(&spectrum[*first..]).map(|(w, s)| w * s.norm()).sum::<f32>() + 1e-6).ln();
                out.iter_mut().zip(row).for_each(|(o, w)| *o += level * w);
            }
        });
        out.extend_from_slice(&self.dataset);
        // Index zero is unused, one means "any", and class c is stored at c + 2.
        let classes: Vec<usize> = if groups.is_empty() { vec![1] } else { groups.iter().map(|g| g + 2).collect() };
        classes.into_iter().for_each(|class| out.extend_from_slice(&self.groups[class * self.dim..][..self.dim]));
        tokens.iter().for_each(|token| out.extend_from_slice(self.token(*token)));
        out
    }
    fn token(&self, token: usize) -> &[f32] {
        &self.tokens[token * self.dim..][..self.dim]
    }
    fn place(&self, x: &mut [f32], position: usize) {
        x.iter_mut().zip(&self.positions[position * self.dim..]).for_each(|(x, p)| *x += p);
    }
}

type Named = Vec<(String, DynTensor)>;

/// One window size: its graph and two bindings that alternate between two caches.
struct Stepper {
    session: Session,
    bindings: [IoBinding; 2],
    /// Entries written so far are in the outputs of the binding used last.
    caches: [Named; 2],
    turn: usize,
    /// Copies the entries of the previous size into this one.
    grow: Option<(Session, IoBinding)>,
}

/// The transformer on DirectML.
struct Gpu {
    config: Config,
    device: Device,
    weights: Named,
    prefix: Named,
    prefill: (Session, IoBinding),
    steppers: Vec<Stepper>,
    allocator: Allocator,
    // Owns the allocator's device; dropped last.
    _upload: Session,
}

enum Engine {
    Gpu(Box<Gpu>),
    Cpu(cpu::Transformer),
}

pub struct Transcriber {
    config: Config,
    front: Front,
    engine: Engine,
    /// Most tokens one chunk may have.
    pub limit: usize,
    /// Tokens of every chunk transcribed so far, for comparing implementations.
    pub history: Vec<Vec<usize>>,
}

fn options() -> Options {
    Options { fusion: true, ..Default::default() }
}

impl Gpu {
    fn load(file: &SafeTensors, config: Config, device: &Device, mut report: impl FnMut(usize, usize) -> Result<()>) -> Result<Self> {
        // Copying through an identity graph is the supported way into DirectML memory.
        let copy = |rank: usize| -> Result<Session> {
            let mut g = Graph::default();
            let shape: Vec<Dim> = ["a", "b"][..rank].iter().map(|n| Dim::Any(n)).collect();
            let kind = if rank == 1 { Type::F32 } else { config.kind() };
            g.input("x", kind, &shape);
            g.output("x", "y", kind, &shape);
            session(&g.finish(), device, &Options::default())
        };
        let mut upload = [copy(1)?, copy(2)?];
        let allocator = Allocator::new(&upload[0], MemoryInfo::new(AllocationDevice::DIRECTML, 0, AllocatorType::Device, MemoryType::Default)?)?;
        let names = config.weights();
        let count = names.len();
        let mut weights = Vec::with_capacity(count);
        for (index, (name, shape)) in names.into_iter().enumerate() {
            let source = original(file, &name);
            let value: DynTensor = if config.half && shape.len() == 2 { Tensor::from_array((shape.clone(), file.f16(source)?))?.upcast() } else { Tensor::from_array((shape.clone(), file.f32(source)?))?.upcast() };
            let session = &mut upload[shape.len() - 1];
            let mut target = DynTensor::new(&allocator, *value.data_type(), shape)?;
            let mut binding = session.create_binding()?;
            binding.bind_input("x", &value)?;
            binding.bind_output("y", &mut target)?;
            session.run_binding(&binding)?;
            weights.push((name, target));
            report(index + 1, count)?;
        }
        let (h, d) = (config.heads, config.head());
        let mut prefix = Self::caches(&config, &allocator, "prefix_", [1, h, d, PREFIX], [1, h, PREFIX, d])?;
        let prefill = session(&config.graph(None), device, &options())?;
        let mut binding = prefill.create_binding()?;
        for (name, value) in &weights {
            binding.bind_input(name, value)?;
        }
        for (name, value) in &mut prefix {
            binding.bind_output(&**name, value)?;
        }
        binding.bind_output_to_device("logits", &MemoryInfo::default())?;
        let [_, upload] = upload;
        Ok(Self { config, device: device.clone(), weights, prefix, prefill: (prefill, binding), steppers: Vec::new(), allocator, _upload: upload })
    }

    fn caches(config: &Config, allocator: &Allocator, lead: &str, k: [usize; 4], v: [usize; 4]) -> Result<Named> {
        let kind = if config.half { ort::value::TensorElementType::Float16 } else { ort::value::TensorElementType::Float32 };
        (0..config.layers).flat_map(|i| [(format!("{lead}k{i}"), k), (format!("{lead}v{i}"), v)]).map(|(name, shape)| Ok((name, DynTensor::new(allocator, kind, shape)?))).collect()
    }

    /// Prepare the graph for the next larger window.
    fn widen(&mut self) -> Result<()> {
        let (config, window) = (self.config, TIERS[self.steppers.len()]);
        let (h, d) = (config.heads, config.head());
        let new = || Self::caches(&config, &self.allocator, "", [1, h, d, window], [1, h, window, d]);
        let mut caches = [new()?, new()?];
        // Hidden entries still enter the products, so they must be finite numbers.
        let mut fill = session(&config.grow(0, window), &self.device, &Options::default())?;
        for cache in &mut caches {
            let mut binding = fill.create_binding()?;
            for (name, value) in cache.iter_mut() {
                binding.bind_output(format!("new_{name}"), value)?;
            }
            fill.run_binding(&binding)?;
        }
        let session_ = session(&config.graph(Some(window)), &self.device, &options())?;
        let mut bindings = [session_.create_binding()?, session_.create_binding()?];
        for (turn, binding) in bindings.iter_mut().enumerate() {
            for (name, value) in self.weights.iter().chain(&self.prefix).chain(&caches[turn]) {
                binding.bind_input(name, value)?;
            }
            for (name, value) in &mut caches[1 - turn] {
                binding.bind_output(format!("new_{name}"), value)?;
            }
            binding.bind_output_to_device("logits", &MemoryInfo::default())?;
        }
        let grow = match self.steppers.last() {
            Some(last) => {
                let from = TIERS[self.steppers.len() - 1];
                let grow = session(&config.grow(from, window), &self.device, &Options::default())?;
                let mut binding = grow.create_binding()?;
                // Windows are even, so a full one always ends with the same cache.
                for (name, value) in &last.caches[0] {
                    binding.bind_input(name, value)?;
                }
                for (name, value) in &mut caches[0] {
                    binding.bind_output(format!("new_{name}"), value)?;
                }
                Some((grow, binding))
            }
            None => None,
        };
        self.steppers.push(Stepper { session: session_, bindings, caches, turn: 0, grow });
        Ok(())
    }

    /// Logits after the prefix, whose first `used` rows are real.
    fn prefill(&mut self, x: &[f32], used: usize) -> Result<Vec<f32>> {
        let (session, binding) = &mut self.prefill;
        binding.bind_input("x", &tensor(false, &[PREFIX, self.config.dim], x)?)?;
        binding.bind_input("last", &Tensor::from_array(([1], vec![used as i64 - 1]))?)?;
        let logits = session.run_binding(binding)?["logits"].try_extract_tensor::<f32>()?.1.to_vec();
        self.steppers.truncate(KEPT);
        Ok(logits)
    }

    /// Logits after generated token number `at`, embedded in `x`.
    fn step(&mut self, x: &[f32], at: usize, used: usize) -> Result<Vec<f32>> {
        let (half, hidden) = (self.config.half, self.config.hidden());
        let tier = TIERS.iter().position(|t| *t > at).context("採譜の長さが上限を超えました")?;
        if at == 0 || TIERS.contains(&at) {
            if self.steppers.len() == tier {
                self.widen()?;
            }
            let mask: Vec<f32> = (0..PREFIX).map(|i| if i < used { 0. } else { hidden }).collect();
            let mask = tensor(half, &[1, 1, 1, PREFIX], &mask)?;
            let stepper = &mut self.steppers[tier];
            if let Some((session, binding)) = stepper.grow.as_mut().filter(|_| at > 0) {
                session.run_binding(binding)?;
            }
            stepper.turn = 0;
            for binding in &mut stepper.bindings {
                binding.bind_input("prefix_mask", &mask)?;
            }
        }
        let (stepper, window) = (&mut self.steppers[tier], TIERS[tier]);
        let here: Vec<bool> = (0..window).map(|i| i == at).collect();
        let mask: Vec<f32> = (0..window).map(|i| if i <= at { 0. } else { hidden }).collect();
        let binding = &mut stepper.bindings[stepper.turn];
        binding.bind_input("x", &tensor(false, &[1, self.config.dim], x)?)?;
        binding.bind_input("mask", &tensor(half, &[1, 1, 1, window], &mask)?)?;
        binding.bind_input("at", &Tensor::from_array(([1, 1, 1, window], here.clone()))?)?;
        binding.bind_input("at_t", &Tensor::from_array(([1, 1, window, 1], here))?)?;
        stepper.turn = 1 - stepper.turn;
        Ok(stepper.session.run_binding(binding)?["logits"].try_extract_tensor::<f32>()?.1.to_vec())
    }
}

/// Name of a weight inside the file; older checkpoints number their only output head.
fn original<'a>(file: &SafeTensors, name: &'a str) -> &'a str {
    if name == "linear.weight" && !file.has(name) { "linears.0.weight" } else { name }
}

fn cpu_model(file: &SafeTensors, config: &Config) -> Result<cpu::Transformer> {
    let matrix = |name: &str| -> Result<cpu::Matrix> { Ok(cpu::Matrix { inputs: file.shape(original(file, name))?[1], data: file.f16(original(file, name))? }) };
    let norm = |name: &str| -> Result<[Vec<f32>; 2]> { Ok([file.f32(&format!("{name}.weight"))?, file.f32(&format!("{name}.bias"))?]) };
    let layers = (0..config.layers).map(|i| {
        let at = format!("transformer.layers.{i}");
        Ok(cpu::Layer {
            norm1: norm(&format!("{at}.norm1"))?,
            qkv: matrix(&format!("{at}.self_attn.in_proj_weight"))?,
            join: matrix(&format!("{at}.self_attn.out_proj.weight"))?,
            norm2: norm(&format!("{at}.norm2"))?,
            widen: matrix(&format!("{at}.linear1.weight"))?,
            narrow: matrix(&format!("{at}.linear2.weight"))?,
        })
    }).collect::<Result<_>>()?;
    Ok(cpu::Transformer { dim: config.dim, heads: config.heads, layers, norm: norm("out_norm")?, head: matrix("linear.weight")? })
}

impl Transcriber {
    /// `half` selects half precision on a GPU, as the reference implementation does.
    pub fn load(path: &Path, device: &Device, half: bool, mut report: impl FnMut(usize, usize) -> Result<()>) -> Result<Self> {
        let file = SafeTensors::open(path)?;
        let embedding = if file.has("emb.weight") { "emb.weight" } else { "emb.0.weight" };
        let &[rows, dim] = file.shape(embedding)? else { bail!("採譜モデルの形が不正です") };
        let layers = (0..).take_while(|i| file.has(&format!("transformer.layers.{i}.norm1.weight"))).count();
        let config = Config { dim, heads: dim / 64, layers, card: rows - 1, half };
        ensure!(layers > 0 && dim % 64 == 0 && config.card >= tokens::COUNT, "採譜モデルの形が不正です");
        for (name, shape) in config.weights() {
            ensure!(file.shape(original(&file, &name))? == shape, "採譜モデルのテンソルの形が不正です: {name}");
        }
        let front = Front::load(&file, dim)?;
        let engine = if device.is_gpu() {
            Engine::Gpu(Box::new(Gpu::load(&file, config, device, report)?))
        } else {
            let model = cpu_model(&file, &config)?;
            report(layers, layers)?;
            Engine::Cpu(model)
        };
        Ok(Self { config, front, engine, limit: LONGEST, history: Vec::new() })
    }

    fn best(logits: &[f32], allowed: &[bool]) -> usize {
        let mut best = (0, f32::NEG_INFINITY);
        for (token, (value, _)) in logits.iter().zip(allowed).enumerate().filter(|(_, (_, allowed))| **allowed) {
            if *value > best.1 {
                best = (token, *value);
            }
        }
        best.0
    }

    /// Generate the tokens of one chunk after the forced ones; `each` sees every new token.
    /// Returns whether the model ended the chunk itself.
    fn chunk(&mut self, audio: &[f32], groups: &[usize], forced: &[usize], allowed: &[bool], mut each: impl FnMut(usize) -> Result<()>) -> Result<bool> {
        let dim = self.config.dim;
        let start = [&[self.config.card], forced].concat();
        // Tokens that do not fit into the prefix are fed one at a time below.
        let fit = start.len().min(PREFIX - FRAMES - 1 - groups.len().max(1));
        let mut x = self.front.prefix(audio, groups, &start[..fit]);
        let used = x.len() / dim;
        self.front.place(&mut x, 0);
        let mut memory = cpu::Memory::default();
        let mut logits = match &mut self.engine {
            Engine::Gpu(gpu) => {
                x.resize(PREFIX * dim, 0.);
                gpu.prefill(&x, used)?
            }
            Engine::Cpu(model) => model.run(x, &mut memory),
        };
        let mut waiting = start[fit..].iter().copied();
        let mut written = forced.len();
        for at in 0.. {
            let token = if let Some(next) = waiting.next() { next } else {
                let token = Self::best(&logits, allowed);
                each(token)?;
                written += 1;
                if token == tokens::EOS {
                    return Ok(true);
                }
                if written >= self.limit {
                    return Ok(false);
                }
                token
            };
            let mut x = self.front.token(token).to_vec();
            self.front.place(&mut x, used + at);
            logits = match &mut self.engine {
                Engine::Gpu(gpu) => gpu.step(&x, at, used)?,
                Engine::Cpu(model) => model.run(x, &mut memory),
            };
        }
        unreachable!()
    }

    /// Transcribe a WAV file.  `report` receives finished chunks, their count, and all notes so
    /// far after every chunk and every new token.
    pub fn transcribe(&mut self, path: &Path, instruments: &[String], mut report: impl FnMut(usize, usize, bool, &[Heard]) -> Result<()>) -> Result<Vec<Heard>> {
        let mut reader = wav::Reader::open(path)?;
        let samples = reader.read(0, reader.frames)?;
        let mono: Vec<f32> = samples.chunks_exact(reader.channels).map(|f| f.iter().sum::<f32>() / reader.channels as f32).collect();
        drop(samples);
        let audio = resample::sinc(&mono, reader.rate, RATE);
        let groups: Vec<usize> = instruments.iter().map(|name| tokens::group(name).map(|g| g.0).with_context(|| format!("未対応の楽器名です: {name}"))).collect::<Result<_>>()?;
        let allowed = tokens::allowed(instruments);
        let count = audio.len().div_ceil(CHUNK);
        let mut tracker = Tracker::default();
        report(0, count, true, &[])?;
        for (index, chunk) in audio.chunks(CHUNK).enumerate() {
            tracker.chunk(index as f64 * 5., (index + 1 < count).then_some((index + 1) as f64 * 5.));
            let forced = if index == 0 { Vec::new() } else { tracker.ties() };
            forced.iter().for_each(|token| tracker.token(*token));
            self.history.push(forced.clone());
            let mut written = Vec::new();
            let finished = self.chunk(chunk, &groups, &forced, &allowed, |token| {
                written.push(token);
                if token != tokens::EOS {
                    let before = tracker.notes.len();
                    tracker.token(token);
                    if tracker.notes.len() != before {
                        report(index, count, false, &tracker.notes)?;
                    }
                }
                Ok(())
            })?;
            self.history.last_mut().unwrap().extend(written);
            if !finished {
                eprintln!("区間 {}: {LONGEST}トークン以内に終わりませんでした", index + 1);
            }
            report(index + 1, count, true, &tracker.notes)?;
        }
        tracker.finish();
        Ok(tracker.notes)
    }
}
