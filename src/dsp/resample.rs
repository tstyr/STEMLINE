//! Polyphase resampling with the same filter as `scipy.signal.resample_poly`.
use rayon::prelude::*;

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

/// Resample by `up / down`: Kaiser window (beta 5), ten zero crossings on each side.
pub fn poly(x: &[f32], up: usize, down: usize) -> Vec<f32> {
    let common = gcd(up, down);
    let (up, down) = (up / common, down / common);
    if up == down {
        return x.to_vec();
    }
    let widest = up.max(down);
    let half = 10 * widest;
    let cutoff = 1. / widest as f64;
    let mut filter: Vec<f64> = (0..=2 * half).map(|i| {
        let t = i as f64 - half as f64;
        let phase = std::f64::consts::PI * cutoff * t;
        let sinc = if t == 0. { 1. } else { phase.sin() / phase };
        cutoff * sinc * bessel_i0(5. * (1. - (t / half as f64).powi(2)).max(0.).sqrt())
    }).collect();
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
        let taps = &phases[at % up][skip.min(count)..];
        x.get(begin..).unwrap_or_default().iter().zip(taps).map(|(a, b)| a * b).sum()
    }).collect()
}

/// Mono file contents at `rate`.
pub fn load_mono(path: &std::path::Path, rate: usize) -> anyhow::Result<Vec<f32>> {
    let mut reader = super::wav::Reader::open(path)?;
    let channels = reader.channels;
    let all = reader.read(0, reader.frames)?;
    let mono: Vec<f32> = all.chunks_exact(channels).map(|frame| frame.iter().sum::<f32>() / channels as f32).collect();
    Ok(poly(&mono, rate, reader.rate))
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
