//! Fits the audio of plugins to a recording.  Only levels are taken from the recording, never
//! its phase, so nothing of the original sound can be heard in the result.
use crate::dsp::{resample::poly, spectrum::{centred, hann}};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use realfft::{RealFftPlanner, num_complex::{Complex32, Complex64}};
use std::sync::LazyLock;

pub const RATE: usize = 44100;
const SIZE: usize = 2048;
const HOP: usize = 256;
const BANDS: usize = 32;

pub type Stereo = [Vec<f32>; 2];

/// Both channels of checked audio; a single one is doubled.
pub fn stereo(audio: &[Vec<f32>]) -> Result<Stereo> {
    let pair = audio.first().zip(audio.last()).filter(|(first, last)| audio.len() <= 2 && first.len() >= 2048 && first.len() == last.len());
    let (first, second) = pair.filter(|_| audio.iter().flatten().all(|v| v.is_finite())).context("有限のモノラル／ステレオ音声を指定してください")?;
    Ok([first.clone(), second.clone()])
}

pub fn rms(channels: &[Vec<f32>]) -> f64 {
    let count: usize = channels.iter().map(Vec::len).sum();
    (channels.par_iter().map(|c| c.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()).collect::<Vec<_>>().iter().sum::<f64>() / count as f64).sqrt()
}
fn scale(channels: &mut [Vec<f32>], gain: f64) {
    channels.iter_mut().flatten().for_each(|v| *v *= gain as f32);
}

/// Overlapping triangular bands on a logarithmic scale from 35 Hz to 20 kHz: first bin and
/// weights of every band.  The weights of each bin add up to one.
static BANK: LazyLock<Vec<(usize, Vec<f32>)>> = LazyLock::new(|| {
    let (low, high) = (35f64.ln(), 20000f64.ln());
    let spacing = (high - low) / (BANDS - 1) as f64;
    let weight = |band: usize, bin: usize| {
        let place = (((bin * RATE) as f64 / SIZE as f64).max(35.).ln() - low) / spacing;
        if place > (BANDS - 1) as f64 { (band == BANDS - 1) as u8 as f64 } else { (1. - (place - band as f64).abs()).max(0.) }
    };
    (0..BANDS).map(|band| {
        let weights: Vec<f32> = (0..=SIZE / 2).map(|bin| weight(band, bin) as f32).collect();
        let first = weights.iter().position(|w| *w > 0.).unwrap_or(0);
        (first, weights[first..].iter().copied().take_while(|w| *w > 0.).collect())
    }).collect()
});

/// Windowed spectra every [`HOP`] samples, scaled like a sum of sinusoids.
fn spectrum(audio: &[f32]) -> Vec<Vec<Complex32>> {
    let window = hann(SIZE);
    let gain = 1. / window.iter().sum::<f64>();
    centred(audio, &window, HOP, audio.len().div_ceil(HOP) + 1, |s| s.iter().map(|v| { let v = v * gain; Complex32::new(v.re as f32, v.im as f32) }).collect())
}
/// Audio of modified spectra by weighted overlap and add.
fn inverse(spectra: &[Vec<Complex32>], length: usize) -> Vec<f32> {
    let fft = RealFftPlanner::<f64>::new().plan_fft_inverse(SIZE);
    let window = hann(SIZE);
    let gain = window.iter().sum::<f64>() / SIZE as f64;
    let waves: Vec<Vec<f64>> = spectra.par_iter().map(|frame| {
        let mut bins: Vec<Complex64> = frame.iter().map(|v| Complex64::new(v.re as f64, v.im as f64)).collect();
        (bins[0].im, bins[SIZE / 2].im) = (0., 0.);
        let mut wave = fft.make_output_vec();
        fft.process(&mut bins, &mut wave).expect("fixed sizes");
        wave
    }).collect();
    let mut out = vec![(0., 0.); SIZE + (spectra.len() - 1) * HOP];
    for (frame, wave) in waves.iter().enumerate() {
        for ((sum, weight), (v, w)) in out[frame * HOP..].iter_mut().zip(wave.iter().zip(&window)) {
            *sum += v * w * gain;
            *weight += w * w;
        }
    }
    let sound = &out[SIZE / 2..out.len() - SIZE / 2];
    (0..length).map(|i| sound.get(i).map_or(0., |(sum, weight)| (sum / if *weight > 1e-10 { *weight } else { 1. }) as f32)).collect()
}

/// Power in every band, one row per frame.
fn power(spectra: &[Vec<Complex32>]) -> Vec<[f32; BANDS]> {
    spectra.par_iter().map(|frame| {
        let power: Vec<f32> = frame.iter().map(|v| v.norm().powi(2)).collect();
        std::array::from_fn(|band| BANK[band].1.iter().zip(&power[BANK[band].0..]).map(|(w, p)| w * p).sum())
    }).collect()
}

/// Weights of a normal distribution from its centre to four deviations.
fn gaussian(sigma: f64) -> Vec<f64> {
    let half: Vec<f64> = (0..=(4. * sigma + 0.5) as i32).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let total = 2. * half.iter().sum::<f64>() - half[0];
    half.iter().map(|v| v / total).collect()
}
/// Weighted mean around `at` of a sequence that is mirrored at both ends.
fn smooth(weights: &[f64], at: usize, length: usize, value: impl Fn(usize) -> f32) -> f32 {
    let mirrored = |i: isize| {
        let i = i.rem_euclid(2 * length as isize) as usize;
        value(i.min(2 * length - 1 - i)) as f64
    };
    let at = at as isize;
    (weights[0] * mirrored(at) + weights.iter().zip(0..).skip(1).map(|(w, d)| w * (mirrored(at - d) + mirrored(at + d))).sum::<f64>()) as f32
}
/// [`power`] smoothed over neighbouring frames.
fn smooth_power(spectra: &[Vec<Complex32>]) -> Vec<[f32; BANDS]> {
    let (rows, weights) = (power(spectra), gaussian(1.4));
    (0..rows.len()).into_par_iter().map(|at| std::array::from_fn(|band| smooth(&weights, at, rows.len(), |i| rows[i][band]))).collect()
}

/// Level of every band in every fourth frame.  Levels of layers in one recording add up.
pub fn band_features(audio: &Stereo) -> Vec<f32> {
    let [left, right] = [0, 1].map(|c| power(&spectrum(&audio[c])));
    (0..BANDS).flat_map(|band| left.iter().zip(&right).step_by(4).map(move |(l, r)| ((l[band] + r[band]) / 2.).max(0.).sqrt())).collect()
}

/// Makes rendered audio follow the levels of a recording in 32 bands.
pub struct ReferenceMatcher {
    reference: Stereo,
    target: [Vec<[f32; BANDS]>; 2],
}
impl ReferenceMatcher {
    pub fn new(reference: Stereo) -> Self {
        Self { target: [0, 1].map(|c| smooth_power(&spectrum(&reference[c]))), reference }
    }

    /// `strength` is between 0 (level only) and 0.85.  `widen` takes the balance between middle
    /// and sides from the recording if the rendered audio is narrower.
    pub fn apply(&self, carrier: &Stereo, strength: f64, widen: bool) -> Result<Stereo> {
        let length = self.reference[0].len();
        ensure!(carrier[0].len() == length && (0. ..=0.85).contains(&strength), "比較音声の長さまたは調整強度が不正です");
        let (target, level) = (rms(&self.reference), rms(carrier));
        if target < 1e-8 {
            return Ok([vec![0.; length], vec![0.; length]]);
        }
        ensure!(level >= 1e-8, "VST出力が無音です");
        let mut audio = carrier.clone();
        scale(&mut audio, target / level);
        if strength > 0. {
            for (channel, target) in audio.iter_mut().zip(&self.target) {
                let mut spectra = spectrum(channel);
                adjust(&mut spectra, target, strength as f32);
                *channel = inverse(&spectra, length);
            }
        }
        if widen {
            widen_like(&mut audio, &self.reference);
        }
        let level = rms(&audio);
        scale(&mut audio, target / level.max(1e-8));
        ensure!(audio.iter().flatten().all(|v| v.is_finite()), "音色調整の出力が不正です");
        Ok(audio)
    }
}
fn adjust(spectra: &mut [Vec<Complex32>], target: &[[f32; BANDS]], strength: f32) {
    let present = smooth_power(spectra);
    let floor = (target.iter().flatten().copied().fold(0f32, f32::max) as f64 * 1e-7).max(1e-12) as f32;
    let (weights, limits) = (gaussian(0.65), (0.05f32.ln(), 6f32.ln()));
    spectra.par_iter_mut().zip(target).zip(&present).for_each(|((frame, target), present)| {
        let ratio: [f32; BANDS] = std::array::from_fn(|band| 0.5 * ((target[band] + floor) / (present[band] + floor)).ln());
        let mut gains = [0f32; SIZE / 2 + 1];
        for (band, (first, bins)) in BANK.iter().enumerate() {
            let change = smooth(&weights, band, BANDS, |i| ratio[i]).clamp(limits.0, limits.1) * strength;
            gains[*first..].iter_mut().zip(bins).for_each(|(gain, w)| *gain += w * change);
        }
        frame.iter_mut().zip(gains).for_each(|(v, gain)| *v *= gain.exp());
    });
}
/// Adds sides made from the middle, delayed and shifted by a quarter period.
fn widen_like(audio: &mut Stereo, reference: &Stereo) {
    let halves = |[left, right]: &Stereo| -> (Vec<f32>, Vec<f32>) { left.iter().zip(right).map(|(l, r)| ((l + r) / 2., (l - r) * 0.5)).unzip() };
    let level = |half: Vec<f32>| rms(&[half]);
    let (middle, side) = halves(reference);
    let width = (level(side) / level(middle).max(1e-8)).min(0.75);
    let (middle, side) = halves(audio);
    let loudness = level(middle.clone());
    if width <= 0.02 || level(side) >= loudness * width * 0.7 {
        return;
    }
    let delay = (0.009 * RATE as f64).round_ties_even() as usize;
    let mut derived = vec![0.; delay];
    derived.extend(quadrature(&middle).into_iter().take(middle.len() - delay));
    let gain = (loudness * width / rms(std::slice::from_ref(&derived)).max(1e-8)) as f32;
    let sides = |sign: f32| middle.iter().zip(&derived).map(|(m, d)| m + sign * gain * d).collect();
    *audio = [sides(1.), sides(-1.)];
}
/// Hilbert transform: every frequency delayed by a quarter period.
fn quadrature(audio: &[f32]) -> Vec<f32> {
    let mut planner = RealFftPlanner::<f64>::new();
    let (forward, inverse) = (planner.plan_fft_forward(audio.len()), planner.plan_fft_inverse(audio.len()));
    let (mut wave, mut spectrum) = (audio.iter().map(|v| *v as f64).collect::<Vec<_>>(), forward.make_output_vec());
    forward.process(&mut wave, &mut spectrum).expect("fixed sizes");
    spectrum.iter_mut().for_each(|v| *v = Complex64::new(v.im, -v.re));
    spectrum[0] = Complex64::ZERO;
    if audio.len() % 2 == 0 {
        spectrum[audio.len() / 2] = Complex64::ZERO;
    }
    inverse.process(&mut spectrum, &mut wave).expect("fixed sizes");
    wave.iter().map(|v| (v / audio.len() as f64) as f32).collect()
}

/// The finished mix, its instruments alone, and the gain that both share.  Peaks between the
/// samples count as well.
pub fn master(instrumental: &Stereo, vocals: Option<&Stereo>) -> Result<(Stereo, Stereo, f64)> {
    let length = instrumental[0].len();
    ensure!(vocals.is_none_or(|v| v[0].len() == length), "ボーカルと伴奏の長さが一致しません");
    let mut mix = instrumental.clone();
    if let Some(vocals) = vocals {
        mix.iter_mut().flatten().zip(vocals.iter().flatten()).for_each(|(m, v)| *m += v);
    }
    let level = rms(&mix);
    ensure!(level >= 1e-8, "デモ音声が無音です");
    let peak = |audio: &[f32]| audio.iter().fold(0f32, |peak, v| peak.max(v.abs())) as f64;
    let mut gain = (0.93 / mix.iter().map(|c| peak(c)).fold(1e-8, f64::max)).min(0.2 / level);
    let between = mix.iter().map(|c| peak(&poly(&c.iter().map(|v| v * gain as f32).collect::<Vec<_>>(), 4, 1))).fold(0., f64::max);
    if between > 0.97 {
        gain *= 0.97 / between;
    }
    let [fade_in, fade_out] = [0.025, 0.15].map(|seconds| ((seconds * RATE as f64).round_ties_even() as usize).min(length));
    let fade = |i: usize, size: usize| if i < size { (i as f64 / (size - 1) as f64) as f32 } else { 1. };
    let finish = |audio: &Stereo| audio.clone().map(|c| c.iter().enumerate().map(|(i, v)| v * gain as f32 * (fade(i, fade_in) * fade(length - 1 - i, fade_out))).collect());
    Ok((finish(&mix), finish(instrumental), gain))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(partials: &[(f64, f64)]) -> Vec<f32> {
        (0..8192).map(|i| partials.iter().map(|(hz, level)| level * (std::f64::consts::TAU * hz * i as f64 / RATE as f64).sin()).sum::<f64>() as f32).collect()
    }
    fn close(audio: &[f32], expected: &[(usize, f32)]) {
        expected.iter().for_each(|(at, value)| assert!((audio[*at] - value).abs() < 2e-5, "{at}: {} {value}", audio[*at]));
    }

    // Expected values from the Python version.
    #[test]
    fn follows_bands_and_width_of_the_recording() {
        let left = tone(&[(220., 0.2), (440., 0.1), (660., 0.05)]);
        let right = tone(&[(220., 0.1), (440., 0.05), (660., 0.025), (3000., 0.02)]);
        let matcher = ReferenceMatcher::new([left, right]);
        let carrier = stereo(&[tone(&[(220., 0.3)])]).unwrap();
        let found = matcher.apply(&carrier, 0.65, true).unwrap();
        close(&found[0], &[(1000, -0.07148), (4000, -0.10718), (8000, -0.14082)]);
        close(&found[1], &[(1000, 0.04542), (4000, 0.01049), (8000, -0.0342)]);
        assert!(matcher.apply(&carrier, 0.9, true).is_err() && matcher.apply(&[vec![0.; 8192], vec![0.; 8192]], 0.5, true).is_err());
    }

    #[test]
    fn master_has_one_gain_and_fades() {
        let [instrument, voice] = [tone(&[(220., 0.9)]), tone(&[(220., 0.2), (440., 0.1), (660., 0.05)])].map(|c| stereo(&[c]).unwrap());
        let (mix, alone, gain) = master(&instrument, Some(&voice)).unwrap();
        assert!((gain - 0.2556554).abs() < 1e-6, "{gain}");
        close(&mix[0], &[(0, 0.), (100, 0.00017), (1000, -0.02394), (4000, -0.06494), (8000, -0.00542), (8191, 0.)]);
        close(&alone[0], &[(1000, -0.01487)]);
    }
}
