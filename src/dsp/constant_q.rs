//! Magnitudes of a constant-Q transform with one bin per semitone.
//!
//! Recursive method of Schörkhuber and Klapuri, "Constant-Q Transform Toolbox for Music
//! Processing" (2010), as in librosa: every octave uses the same short filters on audio of
//! half the sample rate.
use super::{pyin::hertz, resample::sharp, spectrum::{centred, hann}};
use realfft::{RealFftPlanner, num_complex::Complex64};

const OCTAVE: usize = 12;

/// Spectrum of one windowed complex tone, without the bins that hold the smallest hundredth of
/// its magnitude.
fn filter(hz: f64, rate: f64, size: usize, level: f64) -> Vec<(usize, Complex64)> {
    let length = quality() * rate / hz;
    let (from, to) = ((-length / 2.).floor() as isize, (length / 2.).floor() as isize);
    let window = hann((to - from) as usize);
    let gain = level / window.iter().sum::<f64>();
    // The real and the imaginary part are transformed separately.
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(size);
    let before = (size - window.len()) / 2;
    let [cosine, sine] = [f64::cos, f64::sin].map(|part| {
        let (mut wave, mut spectrum) = (fft.make_input_vec(), fft.make_output_vec());
        wave[before..].iter_mut().zip(from..to).zip(&window).for_each(|((o, i), w)| *o = part(i as f64 * 2. * std::f64::consts::PI * hz / rate) * w * gain);
        fft.process(&mut wave, &mut spectrum).expect("fixed sizes");
        spectrum
    });
    let mut bins: Vec<(usize, Complex64)> = cosine.iter().zip(&sine).map(|(re, im)| re + Complex64::i() * im).enumerate().collect();
    bins.sort_by(|a, b| a.1.norm().total_cmp(&b.1.norm()));
    let total: f64 = bins.iter().map(|b| b.1.norm()).sum();
    let mut sum = 0.;
    bins.retain(|b| { sum += b.1.norm(); sum >= 0.01 * total });
    bins
}
/// Centre frequency divided by bandwidth.
fn quality() -> f64 {
    let ratio = 2f64.powf(2. / OCTAVE as f64);
    (ratio + 1.) / (ratio - 1.)
}

/// `count` rows from MIDI key `lowest` upwards, one value per `hop` samples.  `hop` must be
/// divisible by two for every octave but the first.
pub fn magnitudes(audio: &[f32], rate: usize, hop: usize, lowest: usize, count: usize) -> Vec<Vec<f32>> {
    let mut rows = vec![Vec::new(); count];
    let (mut audio, mut rate, mut hop) = (audio.to_vec(), rate as f64, hop);
    let full = rate;
    let mut end = count;
    while end > 0 {
        let keys = end.saturating_sub(OCTAVE)..end;
        let longest = quality() * rate / hertz((lowest + keys.start) as f64);
        let size = (longest.ceil() as usize).next_power_of_two();
        let filters: Vec<_> = keys.clone().map(|key| {
            let hz = hertz((lowest + key) as f64);
            filter(hz, rate, size, (quality() * full / hz).sqrt() / size as f64)
        }).collect();
        let frames = centred(&audio, &vec![1.; size], hop, 1 + audio.len() / hop, |spectrum| {
            filters.iter().map(|bins| bins.iter().map(|(bin, weight)| weight * spectrum[*bin]).sum::<Complex64>().norm() as f32).collect::<Vec<f32>>()
        });
        keys.clone().enumerate().for_each(|(i, key)| rows[key] = frames.iter().map(|f| f[i]).collect());
        end = keys.start;
        if end > 0 {
            audio = sharp(&audio, 1, 2);
            (rate, hop) = (rate / 2., hop / 2);
        }
    }
    let columns = rows.iter().map(Vec::len).min().unwrap_or(0);
    rows.iter_mut().for_each(|row| row.truncate(columns));
    rows
}

#[cfg(test)]
mod tests {
    #[test]
    fn three_tones() {
        // Expected values from librosa 0.11.
        let audio: Vec<f32> = (0..16000).map(|i| std::f64::consts::TAU * i as f64 / 16000.).map(|t| (0.5 * (261.6256 * t).sin() + 0.1 * (1174.66 * t).sin() + 0.2 * (49. * t).sin()) as f32).collect();
        let rows = super::magnitudes(&audio, 16000, 256, 24, 92);
        assert_eq!((rows.len(), rows[0].len()), (92, 63));
        for (key, expected) in [(31, 7.5174), (55, 0.0003), (59, 3.9219), (60, 8.1362), (61, 4.0761), (86, 0.7684), (100, 0.)] {
            assert!((rows[key - 24][31] - expected).abs() < 1e-3, "{key}: {}", rows[key - 24][31]);
        }
    }
}
