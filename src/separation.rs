//! Bounded, repeatable Demucs separation and optional accompaniment refinement.
use crate::{dsp::{mt19937::PythonRandom, wav}, nn::{Device, Options, htdemucs::{Model, RATE, SAMPLES}}};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{path::{Path, PathBuf}, sync::mpsc::sync_channel};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Settings {
    pub model: String,
    pub segment: usize,
    pub shifts: usize,
    pub overlap: f64,
    pub seed: u32,
    pub window_seconds: usize,
}

impl Settings {
    pub fn preset(quality: &str, model: Option<&str>) -> Self {
        let (shifts, overlap) = match quality { "fast" => (0, 0.25), "quality" => (4, 0.75), _ => (1, 0.5) };
        Self { model: model.unwrap_or("htdemucs").to_owned(), segment: 7, shifts, overlap, seed: 0, window_seconds: 60 }
    }
}

/// What to write out of one separation run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Wanted {
    /// Every source of the model.
    All,
    /// Guitar, piano, and the sum of the remaining sources.
    Refined,
    Vocals,
}

/// Largest random time shift, half a second.
const SHIFT: usize = RATE / 2;

/// Overlapping, randomly shifted evaluation of one bounded piece of audio.
struct Plan {
    /// First sample of every chunk relative to the audio (possibly negative) and its length.
    chunks: Vec<(isize, usize, usize)>,
    /// Summed chunk weights per shift, indexed from the first sample of the shifted audio.
    sums: Vec<(isize, Vec<f32>)>,
    weight: Vec<f32>,
}

impl Plan {
    fn new(samples: usize, settings: &Settings, random: &mut PythonRandom) -> Self {
        let segment = RATE * settings.segment;
        let stride = ((1. - settings.overlap) * segment as f64) as usize;
        let weight: Vec<f32> = (1..=segment / 2).chain((1..=segment - segment / 2).rev()).map(|v| v as f32 / (segment - segment / 2) as f32).collect();
        let (mut chunks, mut sums) = (Vec::new(), Vec::new());
        for pass in 0..settings.shifts.max(1) {
            let (origin, length) = if settings.shifts == 0 { (0, samples) } else {
                let offset = random.below(SHIFT as u32 + 1) as usize;
                (offset as isize - SHIFT as isize, samples + SHIFT - offset)
            };
            let mut sum = vec![0f32; length];
            for at in (0..length).step_by(stride) {
                let size = segment.min(length - at);
                sum[at..at + size].iter_mut().zip(&weight).for_each(|(s, w)| *s += w);
                chunks.push((origin + at as isize, size, pass));
                // The network draws a (constant) positional shift from the same generator on every call.
                random.below(1);
            }
            sums.push((origin, sum));
        }
        Self { chunks, sums, weight }
    }

    /// Input of one network call: the chunk centred in a full segment with real context around it,
    /// followed by silence up to the training length.
    fn input(&self, chunk: usize, audio: &[Vec<f32>; 2]) -> Vec<f32> {
        let (start, size, _) = self.chunks[chunk];
        let begin = start - ((self.weight.len() - size) / 2) as isize;
        let mut out = vec![0f32; SAMPLES * 2];
        for (out, channel) in out.chunks_exact_mut(SAMPLES).zip(audio) {
            let from = begin.max(0) as usize;
            let to = (begin + self.weight.len() as isize).clamp(from as isize, channel.len() as isize) as usize;
            if from < to {
                out[(from as isize - begin) as usize..][..to - from].copy_from_slice(&channel[from..to]);
            }
        }
        out
    }

    /// Add the weighted chunk of one source and channel to `out`.
    fn add(&self, chunk: usize, wave: &[f32], out: &mut [f32]) {
        let (start, size, pass) = self.chunks[chunk];
        let (origin, sum) = &self.sums[pass];
        let (wave, passes) = (&wave[(self.weight.len() - size) / 2..], self.sums.len() as f32);
        let skip = (-start).max(0) as usize;
        for k in skip..size {
            let at = (start + k as isize) as usize;
            let Some(out) = out.get_mut(at) else { break };
            *out += wave[k] * self.weight[k] / (sum[(at as isize - origin) as usize] * passes);
        }
    }
}

/// Run every chunk, preparing inputs and mixing outputs while the GPU works on the next one.
/// Returns `keep.len() * 2` channels of the input's length.
fn apply(model: &mut Model, audio: &[Vec<f32>; 2], plan: &Plan, keep: &[usize]) -> Result<Vec<Vec<f32>>> {
    let samples = audio[0].len();
    let mut out = vec![vec![0f32; samples]; keep.len() * 2];
    std::thread::scope(|scope| {
        let (give, take) = sync_channel(1);
        let (done, mix) = sync_channel::<(usize, crate::nn::htdemucs::Output)>(1);
        scope.spawn(move || {
            for chunk in 0..plan.chunks.len() {
                if give.send(crate::nn::htdemucs::Input::new(plan.input(chunk, audio))).is_err() {
                    break;
                }
            }
        });
        let out = &mut out;
        let mixer = scope.spawn(move || {
            use rayon::prelude::*;
            while let Ok((chunk, output)) = mix.recv() {
                out.par_chunks_mut(2).zip(keep).for_each(|(out, source)| {
                    let wave = output.source(*source);
                    out.iter_mut().zip(wave.chunks_exact(SAMPLES)).for_each(|(out, wave)| plan.add(chunk, wave, out));
                });
            }
        });
        let result = take.into_iter().enumerate().try_for_each(|(chunk, input)| -> Result<()> {
            done.send((chunk, model.run(input)?)).context("分離結果を処理できません")
        });
        drop(done);
        mixer.join().expect("mixing does not panic");
        result
    })?;
    Ok(out)
}

/// Mean and scale of the whole file, gathered in blocks.
fn level(audio: &mut wav::Reader) -> Result<(f32, f32)> {
    let (mut mono, mut mono_square, mut stereo, mut stereo_square) = (0f64, 0f64, 0f64, 0f64);
    for start in (0..audio.frames).step_by(RATE * 2) {
        for frame in audio.read(start, RATE * 2)?.chunks_exact(2) {
            let (left, right) = (frame[0] as f64, frame[1] as f64);
            ensure!(left.is_finite() && right.is_finite(), "分離音声に不正な値があります");
            let mean = (left + right) / 2.;
            mono += mean;
            mono_square += mean * mean;
            stereo += left + right;
            stereo_square += left * left + right * right;
        }
    }
    ensure!(audio.frames > 0, "分離音声が空です");
    let count = audio.frames as f64;
    let mean = mono / count;
    let mono_scale = (mono_square / count - mean * mean).max(0.).sqrt();
    let stereo_scale = (stereo_square / (count * 2.) - (stereo / (count * 2.)).powi(2)).max(0.).sqrt();
    Ok((mean as f32, (if mono_scale >= stereo_scale * 0.1 { mono_scale } else { stereo_scale }).max(1e-8) as f32))
}

/// Progress of one window: start, stop and total seconds, index from one, and count.
pub type Window = (f64, f64, f64, usize, usize);

/// Separate `source` into `stem_<name>.wav` files in `folder` and return the names.
///
/// `weights` holds one checkpoint, or four fine-tuned ones that each supply their own source.
pub fn separate(source: &Path, folder: &Path, weights: &[PathBuf], device: &Device, settings: &Settings, wanted: Wanted,
                mut on_window: impl FnMut(Window) -> Result<()>) -> Result<Vec<String>> {
    let mut audio = wav::Reader::open(source)?;
    ensure!(audio.rate == RATE && audio.channels == 2, "分離には44.1kHzステレオの音声が必要です");
    let (mean, scale) = level(&mut audio)?;
    let mut models = Vec::new();
    let mut sources = Vec::new();
    for (index, path) in weights.iter().enumerate() {
        // Only the fine-tuned model responsible for a wanted part needs to run.
        let skip = weights.len() > 1 && wanted == Wanted::Vocals && index != 3;
        models.push(if skip { None } else {
            let model = Model::load(path, device, &Options::default())?;
            sources = model.sources.clone();
            Some(model)
        });
    }
    let position = |name: &str| sources.iter().position(|s| s == name);
    let required: &[&str] = if wanted == Wanted::Refined { &["guitar", "piano", "other"] } else { &["vocals", "bass", "drums", "other"] };
    if required.iter().any(|name| position(name).is_none()) {
        bail!("分離モデルが必要なパートを返しませんでした");
    }
    let names: Vec<String> = match wanted {
        Wanted::All => sources.clone(),
        Wanted::Refined => ["guitar", "piano", "accompaniment"].map(String::from).to_vec(),
        Wanted::Vocals => vec!["vocals".to_owned()],
    };
    let keep: Vec<usize> = if wanted == Wanted::Vocals { vec![position("vocals").unwrap()] } else { (0..sources.len()).collect() };
    let mut files: Vec<wav::Writer> = names.iter().map(|name| wav::Writer::create(&folder.join(format!("stem_{name}.wav")), RATE, 2, wav::Format::Float32)).collect::<Result<_>>()?;
    let count = audio.frames;
    let window = if settings.window_seconds == 0 { count } else { settings.window_seconds * RATE };
    let context = if window < count { RATE * 7 } else { 0 };
    let mut random = PythonRandom::new(settings.seed);
    for (index, start) in (0..count).step_by(window).enumerate() {
        let stop = count.min(start + window);
        on_window((start as f64 / RATE as f64, stop as f64 / RATE as f64, count as f64 / RATE as f64, index + 1, count.div_ceil(window)))?;
        // Context is discarded when writing the core, preserving timeline and length.
        let (left, right) = (start.saturating_sub(context), count.min(stop + context));
        let samples = audio.read(left, right - left)?;
        let scaled = [0, 1].map(|c| samples.iter().skip(c).step_by(2).map(|v| (v - mean) / scale).collect::<Vec<f32>>());
        drop(samples);
        let mut mixed: Vec<Vec<f32>> = Vec::new();
        let single = models.len() == 1;
        for (index, model) in models.iter_mut().enumerate() {
            let plan = Plan::new(right - left, settings, &mut random);
            let own = if single { keep.clone() } else { vec![index] };
            if let Some(model) = model {
                mixed.extend(apply(model, &scaled, &plan, &own)?);
            }
        }
        for channel in &mut mixed {
            for value in channel.iter_mut() {
                *value = *value * scale + mean;
                ensure!(value.is_finite(), "分離音声の値が不正です");
            }
        }
        for (name, file) in names.iter().zip(&mut files) {
            let parts: Vec<usize> = if name == "accompaniment" {
                (0..sources.len()).filter(|i| !matches!(&*sources[*i], "guitar" | "piano")).collect()
            } else {
                vec![keep.iter().position(|i| sources[*i] == *name).unwrap()]
            };
            let mut frames = Vec::with_capacity((stop - start) * 2);
            for at in start - left..stop - left {
                for c in 0..2 {
                    frames.push(parts.iter().map(|p| mixed[p * 2 + c][at]).sum::<f32>());
                }
            }
            file.write(&frames)?;
        }
    }
    files.into_iter().try_for_each(wav::Writer::finish)?;
    Ok(names)
}
