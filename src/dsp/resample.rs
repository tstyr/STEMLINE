//! Polyphase resampling: [`poly`] is `scipy.signal.resample_poly`, [`sharp`] stands in for libsoxr.
use super::wav::Reader;
use crate::nn::cpu;
use anyhow::Result;
use rayon::prelude::*;
use std::path::Path;

pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1., 1.);
    for k in 1..60 {
        term *= (x / (2 * k) as f64).powi(2);
        sum += term;
    }
    sum
}

/// Low-pass filter for a signal with `widest` times the lower rate: a sinc cut off at `cut` of the
/// lower Nyquist frequency, under a Kaiser window over `zeros` samples of the lower rate per side.
fn kaiser(widest: usize, zeros: f64, cut: f64, beta: f64) -> Vec<f64> {
    let (width, cutoff) = (zeros * widest as f64, cut / widest as f64);
    let half = width as isize;
    (-half..=half).map(|i| {
        let t = i as f64;
        let phase = std::f64::consts::PI * cutoff * t;
        let sinc = if t == 0. { 1. } else { phase.sin() / phase };
        cutoff * sinc * bessel_i0(beta * (1. - (t / width).powi(2)).max(0.).sqrt())
    }).collect()
}

/// Resample by `up / down` with a symmetric filter for the `up` times faster signal.
fn filtered(x: &[f32], up: usize, down: usize, mut filter: Vec<f64>, dot: fn(&[f32], &[f32]) -> f32) -> Vec<f32> {
    let half = filter.len() / 2;
    let gain = up as f64 / filter.iter().sum::<f64>();
    filter.iter_mut().for_each(|v| *v *= gain);
    // One row per phase, ordered so that it runs along increasing input positions.
    let count = (2 * half) / up + 1;
    let phases: Vec<Vec<f32>> = (0..up).map(|phase| (0..count).map(|k| filter.get(phase + (count - 1 - k) * up).copied().unwrap_or(0.) as f32).collect()).collect();
    (0..(x.len() * up).div_ceil(down)).into_par_iter().with_min_len(4096).map(|m| {
        let at = half + m * down;
        let first = (at / up) as isize - (count as isize - 1);
        let skip = (-first).max(0) as usize;
        let begin = (first + skip as isize) as usize;
        let (x, taps) = (x.get(begin..).unwrap_or_default(), &phases[at % up][skip.min(count)..]);
        let size = x.len().min(taps.len());
        dot(&x[..size], &taps[..size])
    }).collect()
}

/// Resample by `up / down`: Kaiser window (beta 5), ten zero crossings on each side.
pub fn poly(x: &[f32], up: usize, down: usize) -> Vec<f32> {
    let common = gcd(up, down);
    let (up, down) = (up / common, down / common);
    if up == down {
        return x.to_vec();
    }
    // Summed in order: the instrument models were checked with exactly these samples.
    filtered(x, up, down, kaiser(up.max(down), 10., 1., 5.), |a, b| a.iter().zip(b).map(|(a, b)| a * b).sum())
}

/// Resample by `up / down` with a flat response up to 92 % of the lower Nyquist frequency and
/// 126 dB attenuation above it.
///
/// Beats, instrument heuristics and candidate selection were tuned on audio from the default
/// resampler of librosa.  This filter has the frequency response measured there: for whole
/// ratios the impulse responses agree within 1e-7, otherwise the gain within 0.1 % up to 90 %.
pub fn sharp(x: &[f32], up: usize, down: usize) -> Vec<f32> {
    let common = gcd(up, down);
    let (up, down) = (up / common, down / common);
    if up == down {
        return x.to_vec();
    }
    let mut out = filtered(x, up, down, kaiser(up.max(down), 97.25, 0.95687183, 13.04), cpu::dot);
    // A last sample that lies in the second half of its period is not computed there.
    let last = (2 * x.len() * up + down) / (2 * down);
    out.iter_mut().skip(last).for_each(|v| *v = 0.);
    out
}

/// Mean of all channels, and the sample rate.
pub fn mono(path: &Path) -> Result<(Vec<f32>, usize)> {
    let mut reader = Reader::open(path)?;
    let channels = reader.channels;
    let mut out = Vec::with_capacity(reader.frames);
    while out.len() < reader.frames {
        out.extend(reader.read(out.len(), 1 << 16)?.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32));
    }
    Ok((out, reader.rate))
}
/// Mono file contents at `rate`, resampled with [`poly`].
pub fn load_mono(path: &Path, rate: usize) -> Result<Vec<f32>> {
    let (audio, from) = mono(path)?;
    Ok(poly(&audio, rate, from))
}
/// Mono file contents at `rate`, resampled with [`sharp`].
pub fn load_sharp(path: &Path, rate: usize) -> Result<Vec<f32>> {
    let (audio, from) = mono(path)?;
    Ok(sharp(&audio, rate, from))
}

/// Shape of a Hann-windowed sinc filter.
pub struct Sinc {
    zeros: f64,
    /// Relative to the lower rate.
    cutoff: f64,
    /// Repeat the first and last sample beyond the edges and keep the level exact, instead of
    /// assuming silence there.
    repeat: bool,
}
/// Used by the note transcription model (julius `resample_frac`).
pub const JULIUS: Sinc = Sinc { zeros: 24., cutoff: 0.945, repeat: true };
/// Defaults of `torchaudio.functional.resample`, used for lyrics.
pub const TORCHAUDIO: Sinc = Sinc { zeros: 6., cutoff: 0.99, repeat: false };

pub fn sinc(x: &[f32], from: usize, to: usize, shape: &Sinc) -> Vec<f32> {
    let common = gcd(from, to);
    let (from, to) = (from / common, to / common);
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let zeros = shape.zeros;
    let rate = from.min(to) as f64 * shape.cutoff;
    let width = (zeros * from as f64 / rate).ceil() as isize;
    let kernels: Vec<(isize, Vec<f32>)> = (0..to).map(|phase| {
        let time = |k: isize| (k as f64 / from as f64 - phase as f64 / to as f64) * rate;
        let taps: Vec<isize> = (-width..width + from as isize).filter(|k| time(*k).abs() < zeros).collect();
        let kernel: Vec<f64> = taps.iter().map(|k| {
            let t = time(*k) * std::f64::consts::PI;
            (if t == 0. { 1. } else { t.sin() / t }) * (t / zeros / 2.).cos().powi(2)
        }).collect();
        let sum = if shape.repeat { kernel.iter().sum() } else { from as f64 / rate };
        (taps[0], kernel.iter().map(|v| (v / sum) as f32).collect())
    }).collect();
    let last = x.len() as isize - 1;
    let count = if shape.repeat { x.len() * to / from } else { (x.len() * to).div_ceil(from) };
    (0..count).into_par_iter().with_min_len(4096).map(|m| {
        let (first, kernel) = &kernels[m % to];
        let start = (m / to * from) as isize + first;
        if start >= 0 && start + kernel.len() as isize <= last + 1 {
            x[start as usize..].iter().zip(kernel).map(|(a, b)| a * b).sum()
        } else if !shape.repeat {
            kernel.iter().zip(start..).map(|(b, i)| if (0..=last).contains(&i) { x[i as usize] * b } else { 0. }).sum()
        } else {
            kernel.iter().enumerate().map(|(i, b)| x[(start + i as isize).clamp(0, last) as usize] * b).sum()
        }
    }).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn sharp_filter_matches_libsoxr() {
        // A step at sample 300; expected values from soxr 1.1 at its default quality.
        let step: Vec<f32> = (0..600).map(|i| if i < 300 { 0. } else { 1. }).collect();
        let half = super::sharp(&step, 1, 2);
        let other = super::sharp(&step, 160, 441);
        assert_eq!((half.len(), other.len()), (300, 218));
        let close = |found: &[f32], expected: &[f32], limit: f32| assert!(found.iter().zip(expected).all(|(a, b)| (a - b).abs() < limit), "{found:?}");
        close(&half[147..154], &[-0.01302, 0.02554, -0.05675, 0.73922, 1.07823, 0.95322, 1.03387], 1e-5);
        close(&other[105..112], &[-0.00202, -0.00167, 0.0079, -0.01653, 0.81019, 1.06005, 0.9625], 2e-3);
    }
}
