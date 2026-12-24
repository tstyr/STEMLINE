//! Short-time spectra for audio analysis, in double precision.
use rayon::prelude::*;
use realfft::{RealFftPlanner, num_complex::Complex64};

/// Applies `map` to the spectra of `count` windowed frames in parallel.  Frames are `hop` samples
/// apart, the first one is centred on the first sample, and silence surrounds the audio.
pub fn centred<S: Copy + Into<f64> + Sync, T: Send>(audio: &[S], window: &[f64], hop: usize, count: usize, map: impl Fn(&[Complex64]) -> T + Sync) -> Vec<T> {
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(window.len());
    let half = window.len() / 2;
    (0..count).into_par_iter().map_init(|| (fft.make_input_vec(), fft.make_output_vec(), fft.make_scratch_vec()), |(input, output, scratch), frame| {
        let skip = half.saturating_sub(frame * hop);
        let sound = audio.get((frame * hop).saturating_sub(half)..).unwrap_or_default();
        input.fill(0.);
        input[skip..].iter_mut().zip(&window[skip..]).zip(sound).for_each(|((i, w), v)| *i = (*v).into() * w);
        fft.process_with_scratch(input, output, scratch).expect("fixed sizes");
        map(output)
    }).collect()
}

/// Periodic Hann window.
pub fn hann(size: usize) -> Vec<f64> {
    (0..size).map(|i| 0.5 - 0.5 * (2. * std::f64::consts::PI * i as f64 / size as f64).cos()).collect()
}

/// Power of the frequency bands divided at `edges` (Hz), one curve per band.
pub fn bands<const N: usize>(audio: &[f32], rate: usize, size: usize, hop: usize, edges: [f64; N]) -> Vec<Vec<f32>> {
    let limits: Vec<usize> = edges.iter().map(|edge| (0..=size / 2).find(|bin| (bin * rate) as f64 / size as f64 >= *edge).unwrap_or(size / 2 + 1)).collect();
    let rows = centred(audio, &hann(size), hop, 1 + audio.len() / hop, |spectrum| {
        let power: Vec<f32> = spectrum.iter().map(|v| (v.re as f32).hypot(v.im as f32).powi(2)).collect();
        let mut from = 0;
        limits.iter().chain([&power.len()]).map(|to| power[std::mem::replace(&mut from, *to)..*to].iter().sum()).collect::<Vec<f32>>()
    });
    (0..=N).map(|band| rows.iter().map(|row| row[band]).collect()).collect()
}
