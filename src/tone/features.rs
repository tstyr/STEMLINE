//! Numbers that describe a sound independently of its level, and the distance between two sounds.
use crate::{dsp::spectrum::{centred, hann}, model::rule};
use anyhow::{Result, ensure};

pub struct Features {
    /// Logarithmic spectra with short and long windows, one frame after the other.
    spectra: [Vec<f64>; 2],
    /// Logarithmic level of every 512 samples.
    envelope: Vec<f64>,
    /// Kick, body and cymbal bands with their attacks; empty for other instruments.
    drums: Vec<f64>,
}

/// Features of `audio` (one list of samples per channel).  `drums` adds the balance and the
/// attacks of three frequency bands.
pub fn features(audio: &[Vec<f32>], rate: usize, drums: bool) -> Result<Features> {
    let length = audio.first().map_or(0, Vec::len);
    ensure!(length >= 2048 && audio.iter().all(|c| c.len() == length && c.iter().all(|v| v.is_finite())), rule("比較できる有限の音声がありません"));
    let mut mono: Vec<f64> = (0..length).map(|i| audio.iter().map(|c| c[i] as f64).sum::<f64>() / audio.len() as f64).collect();
    let level = rms(&mono);
    ensure!(level >= 1e-7, rule("音声が無音です。区間・音域・音源設定を確認してください"));
    mono.iter_mut().for_each(|v| *v /= level);
    let mut bands: Vec<[f64; 3]> = Vec::new();
    let spectra = [512, 2048].map(|size| {
        let window = hann(size);
        let gain = 1. / window.iter().sum::<f64>();
        let hop = size / 4;
        let limits = [180, 4000].map(|hz: usize| (hz * size).div_ceil(rate));
        let frames = centred(&mono, &window, hop, length.div_ceil(hop) + 1, |spectrum| {
            let levels: Vec<f64> = spectrum.iter().map(|v| v.norm() * gain).collect();
            let power = |range: &[f64]| range.iter().map(|v| v * v).sum::<f64>();
            let [low, high] = limits.map(|l| l.min(levels.len()));
            let bands = [power(&levels[..low]), power(&levels[low..high]), power(&levels[high..])];
            (levels.into_iter().map(|v| (20. * v).ln_1p()).collect::<Vec<f64>>(), bands)
        });
        if drums && size == 512 {
            bands = frames.iter().map(|(_, bands)| bands.map(|power| (20. * power.sqrt()).ln_1p())).collect();
        }
        frames.into_iter().flat_map(|(levels, _)| levels).collect()
    });
    let mut before = [0.; 3];
    let drums = bands.into_iter().flat_map(|now| {
        let last = std::mem::replace(&mut before, now);
        now.into_iter().chain(std::array::from_fn::<f64, 3, _>(|i| (now[i] - last[i]).max(0.)))
    }).collect();
    Ok(Features { spectra, envelope: mono.chunks_exact(512).map(|frame| rms(frame).ln_1p()).collect(), drums })
}
fn rms(values: &[f64]) -> f64 {
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
}

/// Zero for equal sounds.  Both must have the same length.
pub fn distance(a: &Features, b: &Features) -> Result<f64> {
    let mean = |a: &[f64], b: &[f64]| if a.is_empty() { 0. } else { a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f64>() / a.len() as f64 };
    ensure!([(&a.spectra[0], &b.spectra[0]), (&a.spectra[1], &b.spectra[1]), (&a.envelope, &b.envelope), (&a.drums, &b.drums)].iter().all(|(a, b)| a.len() == b.len()), "比較音声の長さが一致しません");
    let spectra = mean(&a.spectra[0], &b.spectra[0]) + mean(&a.spectra[1], &b.spectra[1]);
    Ok(spectra / 2. + 0.25 * mean(&a.envelope, &b.envelope) + 0.25 * mean(&a.drums, &b.drums))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonics_count_and_level_does_not() {
        // Expected values from the Python version.
        let tone = |levels: &[f64]| vec![(0..8192).map(|i| levels.iter().zip(1..).map(|(l, k)| l * (std::f64::consts::TAU * 220. * k as f64 * i as f64 / 44100.).sin()).sum::<f64>() as f32).collect(); 2];
        let compare = |a: &[f64], b: &[f64], drums| distance(&features(&tone(a), 44100, drums).unwrap(), &features(&tone(b), 44100, drums).unwrap()).unwrap();
        assert!(compare(&[0.3], &[0.03], false) < 1e-7);
        assert!((compare(&[0.3], &[0.2, 0.1, 0.05], false) - 0.02432018).abs() < 1e-7);
        assert!((compare(&[0.3], &[0.2, 0.1, 0.05], true) - 0.03423499).abs() < 1e-7);
        assert_eq!(features(&tone(&[0.]), 44100, false).err().unwrap().to_string(), "音声が無音です。区間・音域・音源設定を確認してください");
    }
}
