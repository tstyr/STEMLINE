//! High-resolution CRNN note transcription for a separated bass stem.
//!
//! Network after Kong et al., "High-resolution Piano Transcription with Pedals by Regressing
//! Onset and Offset Times" (2021), reference code MIT.  Bass weights by X. Riley and S. Dixon
//! (hf_midi_transcription, MIT).
use super::{Device, Options, graphs::*, onnx::{Attr, Dim, Graph, Type}, session, torchfile::{Tensors, TorchFile}};
use crate::dsp::{resample, stft::hann};
use anyhow::{Context, Result, ensure};
use ort::{session::Session, value::Tensor};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::{path::Path, sync::mpsc::sync_channel};

pub const RATE: usize = 16000;
pub const FPS: usize = 100;
const HOP: usize = RATE / FPS;
const WINDOW: usize = 2048;
const MELS: usize = 229;
const LOWEST: i32 = 21;
pub const KEYS: usize = 88;
/// Frames per window; only the middle half of every window is kept.
const SEGMENT: usize = 1000;
const FRAMES: usize = SEGMENT + 1;
const BATCH: usize = 4;
const PARTS: [&str; 4] = ["frame_model", "reg_onset_model", "reg_offset_model", "velocity_model"];

fn get<'a>(w: &'a Tensors, name: &str) -> Result<&'a [f32]> {
    Ok(&w.get(name).with_context(|| format!("ベースモデルに重みがありません: {name}"))?.data)
}
fn norm(g: &mut Graph, w: &Tensors, x: &str, name: &str) -> Result<String> {
    let [a, b, c, d] = ["weight", "bias", "running_mean", "running_var"].map(|part| get(w, &format!("{name}.{part}")));
    Ok(batch_norm(g, x, [a?, b?, c?, d?], 0.01))
}

/// Convolutional front ends: (batch, 1001, 229) to four times (batch, 1001, 768).
fn acoustic(w: &Tensors) -> Result<Vec<u8>> {
    let mut g = Graph::default();
    g.input("mel", Type::F32, &[Dim::Is(BATCH), Dim::Is(MELS), Dim::Is(FRAMES), Dim::Is(1)]);
    let x = norm(&mut g, w, "mel", "bn0")?;
    let input = g.op("Transpose", &[&x], &[("perm", Attr::Ints(&[0, 3, 2, 1]))]);
    for part in PARTS {
        let (mut x, mut inputs) = (input.clone(), 1);
        for (block, outputs) in [48, 64, 96, 128].into_iter().enumerate() {
            let at = format!("{part}.conv_block{}", block + 1);
            for (layer, inputs) in [(1, inputs), (2, outputs)] {
                x = conv2d(&mut g, &x, get(w, &format!("{at}.conv{layer}.weight"))?, [outputs, inputs, 3, 3], None);
                x = norm(&mut g, w, &x, &format!("{at}.bn{layer}"))?;
                x = g.op("Relu", &[&x], &[]);
            }
            x = g.op("AveragePool", &[&x], &[("kernel_shape", Attr::Ints(&[1, 2])), ("strides", Attr::Ints(&[1, 2]))]);
            inputs = outputs;
        }
        // (batch, 128, time, 14) -> (batch * time, 1792)
        x = g.op("Transpose", &[&x], &[("perm", Attr::Ints(&[0, 2, 1, 3]))]);
        let shape = g.ints(&[(BATCH * FRAMES) as i64, 1792]);
        x = g.op("Reshape", &[&x, &shape], &[]);
        x = dense(&mut g, &x, &transposed(get(w, &format!("{part}.fc5.weight"))?, 768, 1792), 768, None);
        // Fixed batch statistics are a plain scale and offset per feature.
        let (gain, bias) = (get(w, &format!("{part}.bn5.weight"))?, get(w, &format!("{part}.bn5.bias"))?);
        let (mean, variance) = (get(w, &format!("{part}.bn5.running_mean"))?, get(w, &format!("{part}.bn5.running_var"))?);
        let gain: Vec<f32> = gain.iter().zip(variance).map(|(g, v)| g / (v + 1e-5).sqrt()).collect();
        let bias: Vec<f32> = bias.iter().zip(&gain).zip(mean).map(|((b, g), m)| b - g * m).collect();
        let (gain, bias) = (g.floats(&[768], &gain), g.floats(&[768], &bias));
        x = g.op("Mul", &[&x, &gain], &[]);
        x = g.op("Add", &[&x, &bias], &[]);
        x = g.op("Relu", &[&x], &[]);
        g.output(&x, part, Type::F32, &[Dim::Is(BATCH * FRAMES), Dim::Is(768)]);
    }
    Ok(g.finish())
}

fn recurrent(g: &mut Graph, w: &Tensors, x: &str, name: &str, layer: usize, inputs: usize) -> Result<String> {
    const UNITS: usize = 256;
    // PyTorch stores reset, update, candidate.
    let reorder = |data: &[f32]| -> Vec<f32> {
        let gate = data.len() / 3;
        [&data[gate..2 * gate], &data[..gate], &data[2 * gate..]].concat()
    };
    let (mut kernel, mut state, mut bias) = (Vec::new(), Vec::new(), Vec::new());
    for direction in ["", "_reverse"] {
        kernel.extend(reorder(get(w, &format!("{name}.weight_ih_l{layer}{direction}"))?));
        state.extend(reorder(get(w, &format!("{name}.weight_hh_l{layer}{direction}"))?));
        bias.extend(reorder(get(w, &format!("{name}.bias_ih_l{layer}{direction}"))?));
        bias.extend(reorder(get(w, &format!("{name}.bias_hh_l{layer}{direction}"))?));
    }
    Ok(gru(g, x, inputs, UNITS, [&kernel, &state, &bias]))
}
fn head(g: &mut Graph, w: &Tensors, x: &str, name: &str) -> Result<String> {
    let x = dense(g, x, &transposed(get(w, &format!("{name}.weight"))?, KEYS, 512), KEYS, Some(get(w, &format!("{name}.bias"))?));
    Ok(g.op("Sigmoid", &[&x], &[]))
}

/// Recurrent back end.  It stays on the CPU: compiling it for DirectML alone takes over ten seconds.
fn temporal(w: &Tensors) -> Result<Vec<u8>> {
    let mut g = Graph::default();
    let mut heads = Vec::new();
    for part in PARTS {
        g.input(part, Type::F32, &[Dim::Any("batch"), Dim::Is(FRAMES), Dim::Is(768)]);
        let mut x = g.op("Transpose", &[part], &[("perm", Attr::Ints(&[1, 0, 2]))]);
        for layer in 0..2 {
            x = recurrent(&mut g, w, &x, &format!("{part}.gru"), layer, if layer == 0 { 768 } else { 512 })?;
        }
        heads.push(head(&mut g, w, &x, &format!("{part}.fc"))?);
    }
    let [frame, onset, offset, velocity] = &heads[..] else { unreachable!() };
    let root = g.op("Sqrt", &[onset], &[]);
    let weighted = g.op("Mul", &[&root, velocity], &[]);
    let x = g.op("Concat", &[onset, &weighted], &[("axis", Attr::Int(2))]);
    let x = recurrent(&mut g, w, &x, "reg_onset_gru", 0, 2 * KEYS)?;
    let onset = head(&mut g, w, &x, "reg_onset_fc")?;
    let x = g.op("Concat", &[frame, &onset, offset], &[("axis", Attr::Int(2))]);
    let x = recurrent(&mut g, w, &x, "frame_gru", 0, 3 * KEYS)?;
    let frame = head(&mut g, w, &x, "frame_fc")?;
    for (value, name) in [(&onset, "onset"), (offset, "offset"), (&frame, "frame"), (velocity, "velocity")] {
        g.output(value, name, Type::F32, &[Dim::Is(FRAMES), Dim::Any("batch"), Dim::Is(KEYS)]);
    }
    Ok(g.finish())
}

/// (frames, 88) activations.
#[derive(Clone, Default)]
pub struct Curves {
    pub onset: Vec<f32>,
    pub offset: Vec<f32>,
    pub frame: Vec<f32>,
    pub velocity: Vec<f32>,
}
impl Curves {
    fn all(&mut self) -> [&mut Vec<f32>; 4] {
        [&mut self.onset, &mut self.offset, &mut self.frame, &mut self.velocity]
    }
}

pub struct Model {
    acoustic: Session,
    temporal: Session,
    mel: Vec<Vec<(usize, f32)>>,
}

/// Log-mel spectrogram of one window, laid out as (mel, frame).
fn features(mel: &[Vec<(usize, f32)>], audio: &[f32], out: &mut [f32]) {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(WINDOW);
    let window = hann(WINDOW);
    let last = audio.len() as isize - 1;
    let frames: Vec<Vec<f32>> = (0..FRAMES).into_par_iter().map(|frame| {
        let start = (frame * HOP) as isize - WINDOW as isize / 2;
        let mut input: Vec<f32> = window.iter().enumerate().map(|(i, w)| {
            let at = (start + i as isize).abs();
            audio[if at > last { 2 * last - at } else { at } as usize] * w
        }).collect();
        let mut spectrum = fft.make_output_vec();
        fft.process(&mut input, &mut spectrum).expect("fixed sizes");
        mel.iter().map(|row| 10. * row.iter().map(|(bin, w)| spectrum[*bin].norm_sqr() * w).sum::<f32>().max(1e-10).log10()).collect()
    }).collect();
    for (frame, values) in frames.iter().enumerate() {
        values.iter().enumerate().for_each(|(m, v)| out[m * FRAMES + frame] = *v);
    }
}

impl Model {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut file = TorchFile::open(path)?;
        let state = file.root.get("model").context("ベースモデルの形式が不正です")?;
        let weights: Tensors = file.tensors(&state)?.into_iter().map(|(name, value)| (name.strip_prefix("note_model.").unwrap_or(&name).to_owned(), value)).collect();
        let mel = weights.get("logmel_extractor.melW").context("ベースモデルにメルフィルターがありません")?;
        ensure!(mel.shape == [WINDOW / 2 + 1, MELS], "ベースモデルのメルフィルターの形が不正です");
        let mel = (0..MELS).map(|m| (0..=WINDOW / 2).map(|bin| (bin, mel.data[bin * MELS + m])).filter(|(_, v)| *v != 0.).collect()).collect();
        let (acoustic, temporal) = (acoustic(&weights)?, temporal(&weights)?);
        drop(weights);
        Ok(Self { acoustic: session(&acoustic, device, &Options::default())?, temporal: session(&temporal, &Device::Cpu, &Options::default())?, mel })
    }

    /// 16 kHz mono samples to activations; memory does not grow with song length.
    pub fn activations(&mut self, audio: &[f32], mut report: impl FnMut(usize, usize) -> Result<()>) -> Result<Curves> {
        let total = (audio.len() / HOP).max(1);
        let (length, step) = (SEGMENT * HOP, SEGMENT / 2);
        let lead = step / 2 * HOP;
        let starts: Vec<usize> = (0..total).step_by(step).collect();
        let mut curves = Curves::default();
        let Self { acoustic, temporal, mel } = self;
        // The GPU works on the next windows while the CPU runs the recurrent layers.
        std::thread::scope(|scope| {
            let (give, take) = sync_channel::<Result<Vec<Vec<f32>>>>(1);
            let groups = starts.chunks(BATCH);
            let front = groups.clone();
            scope.spawn(move || {
                for group in front {
                    let mut input = vec![0f32; BATCH * MELS * FRAMES];
                    for (start, out) in group.iter().zip(input.chunks_exact_mut(MELS * FRAMES)) {
                        let window: Vec<f32> = (start * HOP..start * HOP + length).map(|i| i.checked_sub(lead).and_then(|i| audio.get(i)).copied().unwrap_or(0.)).collect();
                        features(mel, &window, out);
                    }
                    let hidden = Tensor::from_array(([BATCH, MELS, FRAMES, 1], input)).and_then(|input| {
                        let hidden = acoustic.run(ort::inputs!["mel" => input])?;
                        PARTS.iter().map(|part| Ok(hidden[*part].try_extract_tensor::<f32>()?.1[..group.len() * FRAMES * 768].to_vec())).collect()
                    });
                    if give.send(hidden.map_err(Into::into)).is_err() {
                        return;
                    }
                }
            });
            for (index, group) in groups.enumerate() {
                let mut inputs = Vec::new();
                for (part, values) in PARTS.into_iter().zip(take.recv().context("ベースの採譜が中断されました")??) {
                    inputs.push((part, Tensor::from_array(([group.len(), FRAMES, 768], values))?));
                }
                let output = temporal.run(inputs)?;
                for (name, curve) in ["onset", "offset", "frame", "velocity"].into_iter().zip(curves.all()) {
                    let (_, values) = output[name].try_extract_tensor::<f32>()?;
                    for item in 0..group.len() {
                        for frame in step / 2..step / 2 + step {
                            curve.extend_from_slice(&values[(frame * group.len() + item) * KEYS..][..KEYS]);
                        }
                    }
                }
                report((index * BATCH + group.len()).min(starts.len()), starts.len())?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
        curves.all().into_iter().for_each(|curve| curve.truncate(total * KEYS));
        Ok(curves)
    }

    /// Mean activations over sped-up copies of the audio, mapped back to true pitch and time.
    ///
    /// Low bass notes are too close together for the 16 kHz mel filters, which causes semitone and
    /// octave errors.  Playing the stem faster moves them to where the model separates them well.
    pub fn transposed(&mut self, audio: &[f32], mut report: impl FnMut(f64, usize) -> Result<()>) -> Result<Curves> {
        let total = (audio.len() / HOP).max(1);
        // Semitones and the nearest speed (numerator, denominator) with a denominator up to 200.
        const COPIES: [(usize, usize, usize); 2] = [(4, 223, 177), (7, 298, 199)];
        let mut mean = Curves::default();
        mean.all().into_iter().for_each(|curve| curve.resize(total * KEYS, 0.));
        for (index, (semitones, faster, slower)) in COPIES.into_iter().enumerate() {
            let mut output = self.activations(&resample::poly(audio, slower, faster), |done, count| report(index as f64 + done as f64 / count as f64, COPIES.len()))?;
            let speed = faster as f64 / slower as f64;
            for (mean, values) in mean.all().into_iter().zip(output.all()) {
                let last = values.len() / KEYS - 1;
                mean.par_chunks_exact_mut(KEYS).enumerate().for_each(|(frame, mean)| {
                    let position = frame as f64 / speed;
                    let before = (position as usize).min(last);
                    let after = (before + 1).min(last);
                    let weight = (position - before as f64).clamp(0., 1.) as f32;
                    for key in semitones..KEYS {
                        mean[key - semitones] += (values[before * KEYS + key] * (1. - weight) + values[after * KEYS + key] * weight) / COPIES.len() as f32;
                    }
                });
            }
        }
        Ok(mean)
    }
}

/// Frames where a regression curve rises to and falls from a peak, with sub-frame shift.
fn peaks(values: &[f32], key: usize, threshold: f32, neighbour: usize) -> Vec<(usize, f32)> {
    let frames = values.len() / KEYS;
    let at = |frame: usize| values[frame * KEYS + key];
    (neighbour..frames.saturating_sub(neighbour)).filter(|&f| {
        at(f) > threshold && (0..neighbour).all(|i| at(f - i) >= at(f - i - 1) && at(f + i) >= at(f + i + 1))
    }).map(|f| {
        let (left, centre, right) = (at(f - 1), at(f), at(f + 1));
        (f, (right - left) / (centre - left.min(right)).max(1e-9) / 2.)
    }).collect()
}

#[derive(Clone, Debug)]
pub struct Found {
    pub start: f64,
    pub end: f64,
    pub pitch: i32,
    pub velocity: i32,
    pub confidence: f64,
}

/// Turn activations into notes with start, end, pitch, velocity and onset probability.
pub fn decode(c: &Curves, onset: f32, offset: f32, frame: f32) -> Vec<Found> {
    const LONGEST: usize = 600;
    let total = c.onset.len() / KEYS;
    if total < 10 {
        return Vec::new();
    }
    let mut notes = Vec::new();
    for key in 0..KEYS {
        let starts = peaks(&c.onset, key, onset, 2);
        if starts.is_empty() {
            continue;
        }
        let releases: Vec<usize> = peaks(&c.offset, key, offset, 4).into_iter().map(|p| p.0).collect();
        let quiet: Vec<usize> = (0..total).filter(|f| c.frame[f * KEYS + key] <= frame).collect();
        for (i, &(begin, shift)) in starts.iter().enumerate() {
            let limit = (begin + LONGEST).min(total - 1);
            let mut end = limit;
            if let Some(&q) = quiet.get(quiet.partition_point(|q| *q < begin + 1)).filter(|q| **q <= limit) {
                end = q;
                // Prefer the regressed release when it is closer to the end than to the start.
                if let Some(&r) = releases.get(releases.partition_point(|r| *r < begin + 1)).filter(|r| **r <= end && **r - begin > end - **r) {
                    end = r;
                }
            }
            if let Some(next) = starts.get(i + 1).filter(|next| next.0 <= end) {
                end = (next.0 - 1).max(begin);
            }
            let start = ((begin as f64 + shift as f64) / FPS as f64).max(0.);
            notes.push(Found {
                start,
                end: (end as f64 / FPS as f64).max(start + 0.01),
                pitch: key as i32 + LOWEST,
                velocity: (c.velocity[begin * KEYS + key] as f64 * 128.).round_ties_even().clamp(1., 127.) as i32,
                confidence: c.onset[begin * KEYS + key] as f64,
            });
        }
    }
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.pitch.cmp(&b.pitch)));
    notes
}
