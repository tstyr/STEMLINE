//! Pitch of the singing voice every 10 ms, and the melody notes made from it.
use crate::{dsp::{resample::poly, stats::{interpolate, median, median_filter}, wav::Reader}, model::music::Note, models, nn::{self, Device}, paths};
use anyhow::{Context, Result, ensure};
use ort::{session::Session, value::Tensor};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::path::{Path, PathBuf};

const RATE: usize = 16000;
const HOP: f64 = 0.01;
/// Samples per value at [`RATE`].
const STEP: usize = 160;

/// A recording read piece by piece: mono at [`RATE`], with silence beyond both ends.
struct Source {
    reader: Reader,
    /// Source samples per value.
    hop: usize,
    /// Number of values.
    count: usize,
}
impl Source {
    fn open(path: &Path) -> Result<Self> {
        let reader = Reader::open(path)?;
        let hop = (reader.rate as f64 * HOP).round_ties_even() as usize;
        Ok(Self { count: reader.frames.div_ceil(hop), hop, reader })
    }
    /// Audio between two sample positions of the file.
    fn read(&mut self, from: isize, to: isize) -> Result<Vec<f32>> {
        let first = from.max(0) as usize;
        let sound = self.reader.read(first, (to as usize).min(self.reader.frames) - first)?;
        let mut mono = vec![0.; (to - from) as usize];
        let channels = self.reader.channels;
        mono[(first as isize - from) as usize..].iter_mut().zip(sound.chunks_exact(channels)).for_each(|(o, frame)| *o = frame.iter().sum::<f32>() / channels as f32);
        Ok(poly(&mono, RATE, self.reader.rate))
    }
}

/// Pitch by the YIN method ("YIN, a fundamental frequency estimator", 2002): the first reliable
/// minimum of the normalised difference between a frame and its delayed copy.
pub fn yin(path: &Path, report: &mut dyn FnMut(f64, &str)) -> Result<Vec<[f32; 2]>> {
    /// Frame length, and shortest and longest period.
    const WIDTH: usize = 1024;
    const LOW: usize = RATE / 1050;
    const HIGH: usize = RATE / 65;
    const BASE: usize = WIDTH - HIGH - 1;
    let mut source = Source::open(path)?;
    let reduced = source.reader.rate / crate::dsp::resample::gcd(RATE, source.reader.rate);
    // A whole number of steps of the resampler keeps the parts aligned.
    let margin = reduced * (0.05 * source.reader.rate as f64 / reduced as f64).ceil() as usize;
    let offset = (margin as f64 * RATE as f64 / source.reader.rate as f64).round_ties_even() as usize - WIDTH / 2;
    let mut planner = RealFftPlanner::<f64>::new();
    let (forward, inverse) = (planner.plan_fft_forward(2 * WIDTH), planner.plan_fft_inverse(2 * WIDTH));
    let estimate = |frame: &[f32]| {
        let spectrum = |length: usize| {
            let (mut wave, mut out) = (forward.make_input_vec(), forward.make_output_vec());
            wave.iter_mut().zip(&frame[..length.min(frame.len())]).for_each(|(o, v)| *o = *v as f64);
            forward.process(&mut wave, &mut out).expect("fixed sizes");
            out
        };
        let mut product = spectrum(WIDTH);
        product.iter_mut().zip(spectrum(BASE)).for_each(|(a, b)| *a *= b.conj());
        (product[0].im, product[WIDTH].im) = (0., 0.);
        let mut correlation = inverse.make_output_vec();
        inverse.process(&mut product, &mut correlation).expect("fixed sizes");
        let mut power = vec![0.; WIDTH + 1];
        (0..WIDTH).for_each(|i| power[i + 1] = power[i] + frame.get(i).map_or(0., |v| (*v as f64).powi(2)));
        let mut sum = 0.;
        let curve: Vec<f64> = (0..=HIGH + 1).map(|delay| {
            let difference = (power[BASE] + power[BASE + delay] - power[delay] - correlation[delay] / WIDTH as f64).max(0.);
            if delay > 0 {
                sum += difference;
            }
            difference * delay as f64 / sum.max(1e-12)
        }).collect();
        let lowest = || (LOW..HIGH).fold(LOW, |best, i| if curve[i] < curve[best] { i } else { best });
        let period = (LOW..HIGH).find(|&i| curve[i] <= curve[i - 1] && curve[i] < curve[i + 1] && curve[i] < 0.18).unwrap_or_else(lowest);
        let [left, centre, right] = [curve[period - 1], curve[period], curve[period + 1]];
        let shift = (0.5 * (left - right) / (left - 2. * centre + right).max(1e-9)).clamp(-0.5, 0.5);
        let confidence = (1. - centre).clamp(0., 1.);
        let voiced = confidence >= 0.76 && (power[WIDTH] / WIDTH as f64).sqrt() >= 0.001;
        if voiced { [(RATE as f64 / (period as f64 + shift)) as f32, confidence as f32] } else { [0., 0.] }
    };
    let mut values = Vec::with_capacity(source.count);
    while values.len() < source.count {
        let (start, end) = (values.len(), source.count.min(values.len() + 300));
        let sound = source.read((start * source.hop) as isize - margin as isize, ((end - 1) * source.hop + margin) as isize)?;
        values.par_extend((0..end - start).into_par_iter().map(|i| {
            let frame = sound.get(offset + i * STEP..).unwrap_or_default();
            estimate(&frame[..frame.len().min(WIDTH)])
        }));
        report(end as f64 / source.count as f64, "歌唱メロディ · CPU");
    }
    Ok(values)
}

/// The RMVPE model, if it was installed.
pub fn installed() -> Option<PathBuf> {
    Some(models::pitch_path()).filter(|path| path.is_file())
}

/// Pitch from the RMVPE network ("RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic
/// Music", 2023), which tolerates remains of the accompaniment.
pub fn rmvpe(path: &Path, report: &mut dyn FnMut(f64, &str)) -> Result<Vec<[f32; 2]>> {
    let model = installed().context("RMVPE DirectMLが未導入です")?;
    nn::load(&paths::runtime())?;
    let device = Device::choose("auto")?;
    let mut session = nn::session(&std::fs::read(model)?, &device, &nn::Options::default())?;
    let label = if device.is_gpu() { "メロディ解析 · RMVPE DirectML" } else { "メロディ解析 · RMVPE CPU" };
    let mut source = Source::open(path)?;
    let mut values = Vec::with_capacity(source.count);
    while values.len() < source.count {
        /// Values computed at once, and context on both sides.
        const BLOCK: usize = 800;
        const MARGIN: usize = 160;
        let (start, end) = (values.len(), source.count.min(values.len() + BLOCK));
        let sound = source.read((start as isize - MARGIN as isize) * source.hop as isize, ((end + MARGIN) * source.hop) as isize)?;
        let found = salience(&mut session, sound).context("RMVPE DirectMLで音程を抽出できませんでした")?;
        values.extend(found.get(MARGIN..MARGIN + end - start).context("RMVPE DirectMLで音程を抽出できませんでした")?);
        report(end as f64 / source.count as f64, label);
    }
    Ok(values)
}
/// Pitch around the most likely of 360 steps of 20 cents.
fn salience(session: &mut Session, sound: Vec<f32>) -> Result<Vec<[f32; 2]>> {
    const STEPS: usize = 360;
    let outputs = session.run(ort::inputs![Tensor::from_array(([1, sound.len()], sound))?])?;
    let (shape, scores) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(shape.len() == 3 && shape[2] == STEPS as i64, "RMVPEの出力の形が不正です");
    Ok(scores.chunks_exact(STEPS).map(|scores| {
        let best = (1..STEPS).fold(0, |best, i| if scores[i] > scores[best] { i } else { best });
        let near = best.saturating_sub(4)..STEPS.min(best + 5);
        let total = near.clone().map(|i| scores[i]).sum::<f32>().max(1e-10) as f64;
        let cents = near.map(|i| (1997.3794 + 20. * i as f64) * scores[i] as f64).sum::<f64>() / total;
        [if scores[best] >= 0.35 { (10. * 2f64.powf(cents / 1200.)) as f32 } else { 0. }, scores[best]]
    }).collect())
}

/// Boundaries of the runs of equal values, including both ends.
fn runs(values: &[i64]) -> Vec<usize> {
    [0].into_iter().chain((1..values.len()).filter(|&i| values[i] != values[i - 1])).chain([values.len()]).collect()
}

/// Melody notes from pairs of frequency (zero without a voice) and confidence.
///
/// `corrected` removes octave errors, ornaments and glides between neighbouring notes, and
/// notes that are short or less confident than `min_confidence` on average.
pub fn notes(values: &[[f32; 2]], duration: f64, corrected: bool, min_confidence: f64) -> Vec<Note> {
    let known: Vec<usize> = (0..values.len()).filter(|&i| values[i][0] > 0.).collect();
    if known.is_empty() {
        return Vec::new();
    }
    let mut pitch: Vec<f32> = values.iter().map(|[hz, _]| 69. + 12. * (hz.max(1.) / 440.).log2()).collect();
    if corrected {
        let times: Vec<f64> = known.iter().map(|i| *i as f64).collect();
        let smooth = |pitch: &[f32], size| {
            let heard: Vec<f64> = known.iter().map(|i| pitch[*i] as f64).collect();
            median_filter(&(0..pitch.len()).map(|i| interpolate(i as f64, &times, &heard)).collect::<Vec<_>>(), size)
        };
        // Correct short octave excursions only when nearby voiced frames agree.
        let baseline = smooth(&pitch, 17);
        for &i in &known {
            let delta = pitch[i] as f64 - baseline[i];
            if (delta.abs() - 12.).abs() < 0.7 {
                pitch[i] = (pitch[i] as f64 - 12. * delta.signum()) as f32;
            }
        }
        let smoothed = smooth(&pitch, 7);
        known.iter().for_each(|&i| pitch[i] = smoothed[i] as f32);
    }
    let mut rounded = vec![-1; pitch.len()];
    known.iter().for_each(|&i| rounded[i] = pitch[i].round_ties_even() as i64);
    if corrected {
        let original = rounded.clone();
        let centre = |range: std::ops::Range<usize>| median(&pitch[range].iter().map(|p| *p as f64).collect::<Vec<_>>());
        for edge in runs(&original).windows(4) {
            let [left, start, end, right] = edge.try_into().expect("windows of four");
            let (before, current, after) = (original[left], original[start], original[end]);
            let length = end - start;
            if before.min(current).min(after) < 0 || length > 16 || (start - left).min(right - end) < 6 {
                continue;
            }
            // A settled pitch stays a distinct note, even when the syllable is short.
            let settled = pitch[start..end].iter().filter(|p| (**p as f64 - current as f64).abs() <= 0.28).count() as f64 / length as f64;
            let leap = (current - before).abs();
            if before == after && (leap <= 2 || leap == 12) && (centre(left..start) - centre(end..right)).abs() < 0.8 && (leap == 12 || settled < 0.7) {
                rounded[start..end].fill(before);
            }
            // Split a brief glissando between its two neighbouring notes.
            if length <= 13 && settled < 0.58 && (after - before).abs() <= 5 && before.min(after) < current && current < before.max(after) {
                let middle = (start + end) / 2;
                rounded[start..middle].fill(before);
                rounded[middle..end].fill(after);
            }
        }
    }
    let mut notes: Vec<Note> = Vec::new();
    for edge in runs(&rounded).windows(2) {
        let (from, to, pitch) = (edge[0], edge[1], rounded[edge[0]]);
        let confidence = values[from..to].iter().map(|v| v[1] as f64).sum::<f64>() / (to - from) as f64;
        if pitch < 0 || corrected && (to - from < 8 || (confidence as f32) < min_confidence as f32) {
            continue;
        }
        let (start, end) = (from as f64 * HOP, duration.min(to as f64 * HOP));
        match notes.last_mut() {
            Some(last) if corrected && last.pitch == pitch && start - last.end <= 0.065 => last.end = end,
            _ if start < end => notes.push(Note { instrument: "voice".into(), pitch, start, end, velocity: 80, articulation: None }),
            _ => (),
        }
    }
    notes
}

#[cfg(test)]
mod tests {
    use crate::dsp::wav::temporary;

    #[test]
    fn a_tone_keeps_its_time() {
        let tone = |t: f64| if (0.25..0.75).contains(&t) { 0.2 * (std::f64::consts::TAU * 440. * t).sin() } else { 0. };
        let (_folder, path) = temporary(44100, (0..44100).map(|i| tone(i as f64 / 44100.)));
        let mut steps = Vec::new();
        let values = super::yin(&path, &mut |done, text| steps.push((done, text.to_owned()))).unwrap();
        assert_eq!((values.len(), steps), (100, vec![(1., "歌唱メロディ · CPU".to_owned())]));
        // Expected values from the Python version; the first one is at the edge of the tone.
        for (at, hz, confidence) in [(24, 441.8384, 0.842), (30, 440.1054, 0.998), (75, 440.5176, 0.9623), (78, 0., 0.)] {
            assert!((values[at][0] - hz).abs() < 1e-3 && (values[at][1] - confidence).abs() < 1e-4, "{at}: {:?}", values[at]);
        }
        let notes = super::notes(&values, 1., true, 0.78);
        assert_eq!(notes.iter().map(|n| (n.pitch, n.start, n.end)).collect::<Vec<_>>(), [(69, 0.24, 0.78)]);
    }

    #[test]
    fn ornaments_octave_errors_and_glides() {
        let glide: Vec<(usize, f64)> = (0..11).map(|i| (1, 72.52 + 0.096 * i as f64)).collect();
        let parts = [&[(30, 69.), (10, 69.58), (24, 69.), (13, 0.), (30, 71.), (6, 83.), (30, 71.)], &glide[..], &[(30, 74.), (20, 0.), (5, 60.), (5, 0.)]].concat();
        let values: Vec<[f32; 2]> = parts.into_iter().flat_map(|(count, pitch)| std::iter::repeat_n(if pitch > 0. { [crate::dsp::pyin::hertz(pitch) as f32, 0.9] } else { [0.; 2] }, count)).collect();
        let found = |corrected, confidence| super::notes(&values, 2.14, corrected, confidence).iter().map(|n| (n.pitch, (n.start * 100.).round() as i64, (n.end * 100.).round() as i64)).collect::<Vec<_>>();
        assert_eq!(found(true, 0.78), [(69, 0, 64), (71, 77, 148), (74, 148, 184)]);
        assert_eq!(found(false, 0.78), [(69, 0, 30), (70, 30, 40), (69, 40, 64), (71, 77, 107), (83, 107, 113), (71, 113, 143), (73, 143, 154), (74, 154, 184), (60, 204, 209)]);
        assert_eq!(found(true, 0.95), []);
    }
}
