//! Frame-wise drum transcription with the published ADTOF Frame-RNN weights.
//!
//! Network of Zehren et al., "High-Quality and Reproducible Automatic Drum Transcription
//! from Crowdsourced Data" (Signals 2023).  Architecture, thresholds and peak picking follow
//! the paper and github.com/MZehren/ADTOF (CC BY-NC-SA 4.0); github.com/xavriley/ADTOF-pytorch
//! was consulted and used to check the output.  The code here was written for STEMLINE.  The
//! weights are not part of STEMLINE: they are downloaded from the authors' repository.
use super::{Device, Options, graphs::*, onnx::{Attr, Dim, Graph, Type}, session};
use anyhow::{Context, Result};
use ort::{session::Session, value::Tensor};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::path::Path;

pub const RATE: usize = 44100;
pub const FPS: usize = 100;
const HOP: usize = RATE / FPS;
const WINDOW: usize = 2048;
const UNITS: usize = 60;
/// General MIDI key and activation threshold published with the model.
pub const CLASSES: [(u8, f32); 5] = [(36, 0.22), (38, 0.24), (47, 0.32), (42, 0.22), (49, 0.30)];

// Byte offsets of the float32 tensors inside the authors' TensorFlow checkpoint.  The file is
// only accepted with its exact SHA-256, so a fixed table replaces a TensorFlow reader.
const CONV: [(usize, usize, usize, usize); 4] = [(2444, 3596, 1, 32), (4236, 41100, 32, 32), (41740, 115468, 32, 64), (116748, 264204, 64, 64)];
const NORM: [usize; 4] = [3724, 41228, 115724, 264460];
const GRU: [([usize; 6], usize); 3] = [
    ([265484, 726284, 769484, 770924, 1231724, 1274924], 640),
    ([1276364, 1362764, 1405964, 1407404, 1493804, 1537004], 120),
    ([1538444, 1624844, 1668044, 1669484, 1755884, 1799084], 120),
];

/// Logarithmic triangular filters, 12 per octave from 20 Hz to 20 kHz, tuned to A4 = 440 Hz:
/// first bin and weights of every row.
fn filterbank() -> Vec<(usize, Vec<f32>)> {
    let bin = |i: usize| i as f64 * RATE as f64 / WINDOW as f64;
    let (first, last) = ((12. * (20f64 / 440.).log2()).floor() as i32, (12. * (20000f64 / 440.).log2()).ceil() as i32);
    let mut nearest: Vec<usize> = (first..last).map(|s| 440. * 2f64.powf(s as f64 / 12.)).filter(|c| (20. ..=20000.).contains(c))
        .map(|c| (0..WINDOW / 2).min_by(|a, b| (bin(*a) - c).abs().total_cmp(&(bin(*b) - c).abs())).unwrap()).collect();
    nearest.dedup();
    nearest.windows(3).map(|w| {
        let (start, centre, stop) = (w[0], w[1], w[2]);
        if stop - start < 2 {
            return (start, vec![1.]);
        }
        let rise = (start..centre).map(|i| (i - start) as f64 / (centre - start) as f64);
        let fall = (centre..stop).map(|i| 1. - (i - centre) as f64 / (stop - centre) as f64);
        let row: Vec<f32> = rise.chain(fall).map(|v| v as f32).collect();
        let sum: f32 = row.iter().sum();
        (start, row.iter().map(|v| v / sum).collect())
    }).collect()
}

fn graph(raw: &[u8], width: usize) -> Result<Vec<u8>> {
    let read = |offset: usize, count: usize| -> Result<Vec<f32>> {
        Ok(raw.get(offset..offset + 4 * count).context("ドラムモデルが途中で切れています")?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let mut g = Graph::default();
    g.input("spec", Type::F32, &[Dim::Is(1), Dim::Is(1), Dim::Any("time"), Dim::Is(width)]);
    let (mut x, mut width) = ("spec".to_owned(), width);
    for (i, ((kernel, bias, inputs, outputs), norm)) in CONV.into_iter().zip(NORM).enumerate() {
        // (time, frequency, in, out) -> (out, in, time, frequency)
        let k = read(kernel, 9 * inputs * outputs)?;
        let flipped: Vec<f32> = (0..k.len()).map(|at| {
            let (o, rest) = (at / (inputs * 9), at % (inputs * 9));
            k[rest % 9 * inputs * outputs + rest / 9 * outputs + o]
        }).collect();
        x = conv2d(&mut g, &x, &flipped, [outputs, inputs, 3, 3], Some(&read(bias, outputs)?));
        x = g.op("Relu", &[&x], &[]);
        let stats = read(norm, 4 * outputs)?;
        let s: Vec<&[f32]> = stats.chunks_exact(outputs).collect();
        x = batch_norm(&mut g, &x, [s[0], s[1], s[2], s[3]], 1e-3);
        if i % 2 == 1 {
            let missing = (3 - width % 3) % 3;
            let pads = g.ints(&[0, 0, 0, (missing / 2) as i64, 0, 0, 0, (missing - missing / 2) as i64]);
            x = g.op("Pad", &[&x, &pads], &[]);
            x = g.op("MaxPool", &[&x], &[("kernel_shape", Attr::Ints(&[1, 3])), ("strides", Attr::Ints(&[1, 3]))]);
            width = (width + missing) / 3;
        }
    }
    // (1, channels, time, frequency) -> (time, 1, frequency * channels)
    x = g.op("Transpose", &[&x], &[("perm", Attr::Ints(&[2, 0, 3, 1]))]);
    let shape = g.ints(&[0, 1, (width * 64) as i64]);
    x = g.op("Reshape", &[&x, &shape], &[]);
    for (at, inputs) in GRU {
        let (mut w, mut r, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for at in at.chunks_exact(3) {
            // Keras stores the gates in the order ONNX expects, as (inputs, 3 * units).
            w.extend(transposed(&read(at[0], inputs * 3 * UNITS)?, inputs, 3 * UNITS));
            r.extend(transposed(&read(at[1], UNITS * 3 * UNITS)?, UNITS, 3 * UNITS));
            b.extend(read(at[2], 6 * UNITS)?);
        }
        x = gru(&mut g, &x, inputs, UNITS, [&w, &r, &b]);
    }
    x = dense(&mut g, &x, &read(0, 2 * UNITS * 5)?, 5, Some(&read(2400, 5)?));
    x = g.op("Sigmoid", &[&x], &[]);
    g.output(&x, "probability", Type::F32, &[Dim::Any("time"), Dim::Is(1), Dim::Is(5)]);
    Ok(g.finish())
}

pub struct Model {
    session: Session,
    filters: Vec<(usize, Vec<f32>)>,
}

impl Model {
    /// The network is small: it runs on the CPU, where it needs no shader compilation.
    pub fn load(path: &Path) -> Result<Self> {
        let filters = filterbank();
        let model = graph(&std::fs::read(path)?, filters.len())?;
        Ok(Self { session: session(&model, &Device::Cpu, &Options::default())?, filters })
    }

    fn features(&self, audio: &[f32]) -> Vec<f32> {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(WINDOW);
        let window: Vec<f32> = (0..WINDOW).map(|i| (0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / (WINDOW - 1) as f64).cos()) as f32).collect();
        let width = self.filters.len();
        let mut out = vec![0f32; (1 + audio.len() / HOP) * width];
        out.par_chunks_exact_mut(width).enumerate().for_each(|(frame, out)| {
            let start = (frame * HOP) as isize - WINDOW as isize / 2;
            let mut input: Vec<f32> = window.iter().enumerate().map(|(i, w)| usize::try_from(start + i as isize).ok().and_then(|at| audio.get(at)).map_or(0., |v| v * w)).collect();
            let mut spectrum = fft.make_output_vec();
            fft.process(&mut input, &mut spectrum).expect("fixed sizes");
            for (value, (first, row)) in out.iter_mut().zip(&self.filters) {
                *value = (1. + row.iter().zip(&spectrum[*first..]).map(|(w, s)| w * s.norm()).sum::<f32>()).log10();
            }
        });
        out
    }

    /// (frames, 5) probabilities; long songs run in overlapping windows.
    pub fn activations(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        let total = 1 + audio.len() / HOP;
        let (step, extra) = (60 * FPS, 4 * FPS);
        let mut out = Vec::with_capacity(total * 5);
        for start in (0..total).step_by(step) {
            let first = start.saturating_sub(extra);
            // One extra analysis window on the right keeps the spectrum of kept frames identical.
            let last = audio.len().min((start + step + extra) * HOP);
            let spec = self.features(&audio[first * HOP..last]);
            let frames = spec.len() / self.filters.len();
            let result = self.session.run(ort::inputs!["spec" => Tensor::from_array(([1, 1, frames, self.filters.len()], spec))?])?;
            let (_, values) = result["probability"].try_extract_tensor::<f32>()?;
            out.extend_from_slice(&values[(start - first) * 5..((start - first + step) * 5).min(values.len())]);
        }
        out.truncate(total * 5);
        Ok(out)
    }
}

/// Peaks above a short moving average, merged within 20 ms (the published post-processing).
pub fn pick(curve: &[f32], threshold: f32) -> Vec<usize> {
    if curve.is_empty() {
        return Vec::new();
    }
    let at = |i: isize| curve[i.clamp(0, curve.len() as isize - 1) as usize];
    let mut sums = vec![0f64];
    for i in -10..=curve.len() as isize {
        sums.push(sums[sums.len() - 1] + at(i) as f64);
    }
    let strength: Vec<f32> = curve.iter().enumerate().map(|(i, x)| (*x as f64 - (sums[i + 12] - sums[i]) / 12.).max(0.) as f32).collect();
    let edge = |i: isize| strength[i.clamp(0, strength.len() as isize - 1) as usize];
    let mut kept: Vec<Vec<usize>> = Vec::new();
    for (i, value) in strength.iter().enumerate() {
        let highest = (-2..=1).map(|d| edge(i as isize + d)).fold(f32::MIN, f32::max);
        if *value >= highest && *value >= threshold {
            match kept.last_mut() {
                Some(group) if i - group[group.len() - 1] <= 2 => group.push(i),
                _ => kept.push(vec![i]),
            }
        }
    }
    kept.into_iter().map(|group| group.iter().copied().rev().max_by(|a, b| strength[*a].total_cmp(&strength[*b])).unwrap()).collect()
}

// Frequency range that carries each drum's attack, and the velocity of its louder hits.
// Level and slope were fitted on RWC-P development songs (see docs/band-experts.md).
const ATTACK: [(f64, f64, f64); 5] = [(30., 150., 110.), (150., 6000., 110.), (70., 500., 95.), (6000., 16000., 95.), (3000., 16000., 95.)];

/// Band energy per class and model frame, used only for relative hit strength.
pub fn loudness(audio: &[f32]) -> Vec<Vec<f64>> {
    const SIZE: usize = 1024;
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let window: Vec<f32> = (0..SIZE).map(|i| (0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / (SIZE - 1) as f64).cos()) as f32).collect();
    let rows: Vec<[f64; 5]> = (0..1 + audio.len() / HOP).into_par_iter().map(|frame| {
        let start = (frame * HOP) as isize - SIZE as isize / 2;
        let mut input: Vec<f32> = window.iter().enumerate().map(|(i, w)| usize::try_from(start + i as isize).ok().and_then(|at| audio.get(at)).map_or(0., |v| v * w)).collect();
        let mut spectrum = fft.make_output_vec();
        fft.process(&mut input, &mut spectrum).expect("fixed sizes");
        ATTACK.map(|(low, high, _)| spectrum.iter().enumerate().filter(|(i, _)| {
            let f = *i as f64 * RATE as f64 / SIZE as f64;
            f >= low && f < high
        }).map(|(_, v)| v.norm_sqr() as f64).sum())
    }).collect();
    (0..5).map(|class| rows.iter().map(|row| row[class]).collect()).collect()
}

/// Linear-interpolation quantile, as in NumPy.
pub fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = q * (sorted.len() - 1) as f64;
    let low = at.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    sorted[low] + (sorted[high] - sorted[low]) * (at - low as f64)
}

/// MIDI velocity from the attack level relative to this song's own louder hits.
pub fn velocities(envelope: &[f64], frames: &[usize], class: usize) -> Vec<i32> {
    if frames.is_empty() {
        return Vec::new();
    }
    let part = |from: usize, to: usize| envelope.get(from.min(envelope.len())..to.min(envelope.len())).unwrap_or_default();
    let level: Vec<f64> = frames.iter().map(|i| {
        let attack = part(i.saturating_sub(1), i + 4).iter().copied().fold(0., f64::max);
        let before = part(i.saturating_sub(5), i.saturating_sub(1).max(1)).iter().copied().fold(f64::INFINITY, f64::min);
        10. * (attack - if before.is_finite() { before } else { 0. }).max(1e-9).log10()
    }).collect();
    let reference = quantile(&level, 0.8);
    level.iter().map(|l| (ATTACK[class].2 + 1.5 * (l - reference).clamp(-25., 6.)).round_ties_even().clamp(1., 127.) as i32).collect()
}
