//! Note attacks as sudden increases of a mel spectrogram, with the parameters of librosa.
use super::spectrum::{centred, hann};
use rayon::prelude::*;

const SIZE: usize = 2048;
const MELS: usize = 128;

/// Triangular filters of equal area, evenly spaced on the Slaney mel scale from zero to the
/// Nyquist frequency: first bin and weights of every band.
fn mel_filters(rate: usize) -> Vec<(usize, Vec<f32>)> {
    // Linear below 1000 Hz (mel 15), logarithmic above.
    let step = 6.4f64.ln() / 27.;
    let highest = 15. + (rate as f64 / 2. / 1000.).ln() / step;
    let edges: Vec<f64> = (0..MELS + 2).map(|i| highest * i as f64 / (MELS + 1) as f64).map(|mel| if mel < 15. { mel * 200. / 3. } else { 1000. * (step * (mel - 15.)).exp() }).collect();
    edges.windows(3).map(|e| {
        let weight = |bin: usize| {
            let f = (bin * rate) as f64 / SIZE as f64;
            (((f - e[0]) / (e[1] - e[0])).min((e[2] - f) / (e[2] - e[1])).max(0.) as f32 as f64 * 2. / (e[2] - e[0])) as f32
        };
        let first = (0..=SIZE / 2).find(|bin| weight(*bin) > 0.).unwrap_or(0);
        (first, (first..=SIZE / 2).map(weight).take_while(|w| *w > 0.).collect())
    }).collect()
}

/// Mean increase of the mel bands in decibels per frame of `hop` samples.
pub fn strength(audio: &[f32], rate: usize, hop: usize) -> Vec<f32> {
    let filters = mel_filters(rate);
    let count = 1 + audio.len() / hop;
    let mut levels = centred(audio, &hann(SIZE), hop, count, |spectrum| {
        let power: Vec<f32> = spectrum.iter().map(|v| (v.re as f32).hypot(v.im as f32).powi(2)).collect();
        filters.iter().map(|(first, band)| 10. * band.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum::<f32>().max(1e-10).log10()).collect::<Vec<f32>>()
    });
    let floor = levels.par_iter().flat_map_iter(|l| l.iter().copied()).reduce(|| f32::MIN, f32::max) - 80.;
    levels.par_iter_mut().flatten().for_each(|v| *v = v.max(floor));
    // An attack is heard as soon as it enters the analysis window, half of which lies ahead.
    let delay = 1 + SIZE / (2 * hop);
    let rises = levels.par_windows(2).map(|w| w[1].iter().zip(&w[0]).map(|(now, before)| (now - before).max(0.)).sum::<f32>() / MELS as f32);
    let mut out = vec![0.; delay];
    out.par_extend(rises);
    out.truncate(count);
    out
}

/// Frames of the peaks of [`strength`]: highest within 30 ms, clearly above the mean of the
/// surrounding 200 ms, and at least 30 ms apart.
pub fn detect(audio: &[f32], rate: usize, hop: usize) -> Vec<usize> {
    let mut x = strength(audio, rate, hop);
    let (low, high) = x.iter().fold((f32::MAX, f32::MIN), |(low, high), v| (low.min(*v), high.max(*v)));
    if low >= high {
        return Vec::new();
    }
    x.iter_mut().for_each(|v| *v = (*v - low) / (high - low));
    let frames = |seconds: f64| (seconds * rate as f64 / hop as f64).floor() as usize;
    let (wait, around) = (frames(0.03), frames(0.1));
    let mut found = Vec::new();
    let mut n = 0;
    while n < x.len() {
        // The first frame is only compared with what follows.
        let highest = x[n.saturating_sub(wait)..=n].iter().all(|v| *v <= x[n]);
        let near = &x[n.saturating_sub(around)..x.len().min(n + around + 1)];
        if highest && x[n] as f64 >= near.iter().sum::<f32>() as f64 / near.len() as f64 + 0.07 {
            found.push(n);
            n += wait;
        }
        n += 1;
    }
    found
}
