//! The 4096-point, 75 % overlap transform pair used by the separation network.
//! Matches `HTDemucs._spec` / `_ispec`: reflected edges, periodic Hann window, unitary scaling.
use rayon::prelude::*;
use realfft::{RealFftPlanner, num_complex::Complex32};
use std::sync::LazyLock;

const SIZE: usize = 4096;
const HOP: usize = 1024;
const BINS: usize = SIZE / 2;
const EDGE: usize = HOP / 2 * 3;

static WINDOW: LazyLock<Vec<f32>> = LazyLock::new(|| hann(SIZE));

/// Periodic Hann window.
pub fn hann(size: usize) -> Vec<f32> {
    (0..size).map(|i| (0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / size as f64).cos()) as f32).collect()
}

/// Two channels of `samples` values to (left re, left im, right re, right im) x bins x frames.
pub fn forward(mix: &[f32], samples: usize, frames: usize) -> Vec<f32> {
    let fft = RealFftPlanner::<f32>::new().plan_fft_forward(SIZE);
    let mut out = vec![0f32; 4 * BINS * frames];
    out.par_chunks_exact_mut(2 * BINS * frames).zip(mix.par_chunks_exact(samples)).for_each(|(out, x)| {
        let at = |i: isize| {
            let last = samples as isize - 1;
            let i = if i < 0 { -i } else if i > last { 2 * last - i } else { i };
            x[i as usize]
        };
        let columns: Vec<Vec<Complex32>> = (0..frames).into_par_iter().map(|frame| {
            let start = (frame * HOP) as isize - EDGE as isize;
            let mut input: Vec<f32> = (0..SIZE).map(|i| at(start + i as isize) * WINDOW[i]).collect();
            let mut spectrum = fft.make_output_vec();
            fft.process(&mut input, &mut spectrum).expect("fixed sizes");
            spectrum
        }).collect();
        let (re, im) = out.split_at_mut(BINS * frames);
        let scale = 1. / (SIZE as f32).sqrt();
        re.par_chunks_exact_mut(frames).zip(im.par_chunks_exact_mut(frames)).enumerate().for_each(|(bin, (re, im))| {
            for (frame, column) in columns.iter().enumerate() {
                (re[frame], im[frame]) = (column[bin].re * scale, column[bin].im * scale);
            }
        });
    });
    out
}

/// Inverse of [`forward`] for every (re, im) pair of planes, after `value * gain + offset`.
pub fn inverse(spec: &[f32], samples: usize, frames: usize, gain: f32, offset: f32) -> Vec<f32> {
    let fft = RealFftPlanner::<f32>::new().plan_fft_inverse(SIZE);
    let pairs = spec.len() / (2 * BINS * frames);
    let mut out = vec![0f32; pairs * samples];
    // Unnormalized inverse (1/N), unitary scaling (sqrt N), and four overlapping squared windows (1.5).
    let scale = 1. / ((SIZE as f32).sqrt() * 1.5);
    out.par_chunks_exact_mut(samples).zip(spec.par_chunks_exact(2 * BINS * frames)).for_each(|(out, planes)| {
        let (re, im) = planes.split_at(BINS * frames);
        let mut padded = vec![0f32; frames * HOP + SIZE];
        let mut wave = fft.make_output_vec();
        let mut columns = vec![Complex32::default(); (BINS + 1) * frames];
        for (bin, (re, im)) in re.chunks_exact(frames).zip(im.chunks_exact(frames)).enumerate() {
            for (frame, (re, im)) in re.iter().zip(im).enumerate() {
                columns[frame * (BINS + 1) + bin] = Complex32::new(re * gain + offset, im * gain + offset);
            }
        }
        for (frame, column) in columns.chunks_exact_mut(BINS + 1).enumerate() {
            column[0].im = 0.;
            fft.process(column, &mut wave).expect("fixed sizes");
            for ((sum, value), window) in padded[frame * HOP..].iter_mut().zip(&wave).zip(WINDOW.iter()) {
                *sum += value * window * scale;
            }
        }
        out.copy_from_slice(&padded[EDGE..][..samples]);
    });
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn inverse_restores_audio_except_the_dropped_top_bin() {
        let samples = 343980;
        let mix: Vec<f32> = (0..samples * 2).map(|i| (i as f32 * 0.05).sin() * 0.5 + (i as f32 * 0.31).cos() * 0.2).collect();
        let back = super::inverse(&super::forward(&mix, samples, 336), samples, 336, 1., 0.);
        // The network's transform has no frames beyond the edges, so compare where all four overlap.
        for channel in 0..2 {
            let range = channel * samples + 2048..(channel + 1) * samples - 4096;
            let worst = mix[range.clone()].iter().zip(&back[range]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-4, "{worst}");
        }
    }
}
