//! Tempo and beats: periodicity of the attacks, then the best chain of beats at that tempo.
//!
//! Dynamic programming after Ellis, "Beat Tracking by Dynamic Programming" (2007), in the
//! time-varying form and with the parameters of librosa.
use super::{onsets, resample, spectrum::hann, stats::median};
use crate::model::{Model, rule, timeline::{TempoPoint, Timeline}};
use anyhow::{Result, bail};
use rayon::prelude::*;
use realfft::RealFftPlanner;
use std::path::Path;

const RATE: usize = 22050;
const HOP: usize = 512;

/// Beats per minute around every frame, from the autocorrelation of eight seconds of attacks.
fn tempo(onsets: &[f32]) -> Vec<f64> {
    const WINDOW: usize = 8 * RATE / HOP;
    let bpm = |lag: usize| 60. * RATE as f64 / (HOP * lag) as f64;
    // Tempi around 120 are more likely; one octave away costs half a unit.
    let prior: Vec<f64> = (0..WINDOW).map(|lag| if lag > 0 && bpm(lag) < 320. { -0.5 * (bpm(lag).log2() - 120f64.log2()).powi(2) } else { f64::NEG_INFINITY }).collect();
    // Attacks fade in and out beyond the ends of the recording.
    let half = WINDOW / 2;
    let ramp = |edge: f32, i: usize| (edge as f64 * i as f64 / half as f64) as f32 as f64;
    let (first, last) = (onsets[0], onsets[onsets.len() - 1]);
    let padded: Vec<f64> = (0..half).map(|i| ramp(first, i)).chain(onsets.iter().map(|v| *v as f64)).chain((0..half).rev().map(|i| ramp(last, i))).collect();
    let window = hann(WINDOW);
    let size = (2 * WINDOW).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let (forward, inverse) = (planner.plan_fft_forward(size), planner.plan_fft_inverse(size));
    padded.par_windows(WINDOW).take(onsets.len()).map(|frame| {
        let mut wave = vec![0.; size];
        wave.iter_mut().zip(frame).zip(&window).for_each(|((o, v), w)| *o = v * w);
        let mut spectrum = forward.make_output_vec();
        forward.process(&mut wave, &mut spectrum).expect("fixed sizes");
        spectrum.iter_mut().for_each(|v| *v = v.norm_sqr().into());
        inverse.process(&mut spectrum, &mut wave).expect("fixed sizes");
        let highest = wave[..WINDOW].iter().fold(0f64, |m, v| m.max(v.abs()));
        let highest = if highest < f64::MIN_POSITIVE { 1. } else { highest };
        let mut best = (f64::NEG_INFINITY, 1);
        for (lag, prior) in prior.iter().enumerate() {
            let score = (1e6 * wave[lag] / highest).ln_1p() + prior;
            if score > best.0 {
                best = (score, lag);
            }
        }
        bpm(best.1)
    }).collect()
}

/// Frames of the beats, given the frames per beat around every frame.
fn track(onsets: &[f32], periods: &[f64]) -> Vec<usize> {
    const TIGHTNESS: f64 = 100.;
    let count = onsets.len();
    let mean = onsets.iter().map(|v| *v as f64).sum::<f64>() / count as f64;
    let deviation = (onsets.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / (count - 1) as f64).sqrt() as f32;
    let onsets: Vec<f32> = onsets.iter().map(|v| v / (deviation + f32::MIN_POSITIVE)).collect();
    let local: Vec<f64> = periods.par_iter().enumerate().map(|(i, period)| {
        let reach = *period as usize;
        (((i + reach + 1).saturating_sub(count))..(i + reach).min(2 * reach + 1)).map(|k| {
            let distance = (k as f64 - period) * 32. / period;
            (-0.5 * distance * distance).exp() * onsets[i + reach - k] as f64
        }).sum()
    }).collect();
    // Best score of a chain of beats that ends in each frame, and the beat before.
    let threshold = 0.01 * local.iter().copied().fold(f64::MIN, f64::max);
    let longest = periods.iter().copied().fold(0., f64::max) as usize;
    let logarithm: Vec<f64> = (0..=2 * longest).map(|i| (i as f64).ln()).collect();
    let (mut total, mut before, mut started) = (vec![0.; count], vec![None; count], false);
    for i in 0..count {
        let period = periods[i];
        let nearest = (period / 2.).round_ties_even() as usize;
        let mut best = (f64::NEG_INFINITY, None);
        for distance in nearest..=(2 * period as usize).min(i) {
            let score = total[i - distance] - TIGHTNESS * (logarithm[distance] - logarithm[period as usize]).powi(2);
            if score > best.0 {
                best = (score, Some(i - distance));
            }
        }
        total[i] = local[i] + if best.1.is_some() { best.0 } else { 0. };
        started |= local[i] >= threshold;
        before[i] = best.1.filter(|_| started);
    }
    // The last beat is the last peak that reaches half of the usual peak.
    let peaks: Vec<usize> = (1..count).filter(|&i| total[i] > total[i - 1] && total.get(i + 1).is_none_or(|next| total[i] >= *next)).collect();
    let usual = median(&peaks.iter().map(|i| total[*i]).collect::<Vec<_>>());
    let last = peaks.iter().rev().find(|i| total[**i] >= 0.5 * usual).copied().unwrap_or(count - 1);
    let mut beats: Vec<usize> = std::iter::successors(Some(last), |i| before[*i]).collect();
    beats.reverse();
    let heard = |i: &usize| local[*i] > 0.;
    let (first, end) = ((0..count).find(heard).unwrap_or(0), (0..count).rfind(heard).map_or(0, |i| i + 1));
    beats.retain(|i| (first..end).contains(i));
    beats
}

/// Tempo, beats, tempo changes, and a guess of the metre from the accents.
pub fn analyze(path: &Path) -> Result<Timeline> {
    let audio = resample::load_sharp(path, RATE)?;
    if audio.len() < RATE || audio.iter().all(|v| v.abs() < 1e-5) {
        bail!(rule("テンポを推定できる音声がありません。手動で指定してください"));
    }
    let onsets = onsets::strength(&audio, RATE, HOP);
    let periods: Vec<f64> = tempo(&onsets).into_iter().map(|bpm| (RATE as f64 / HOP as f64 * 60. / bpm.clamp(40., 240.)).round_ties_even()).collect();
    let frames = if onsets.iter().any(|v| *v != 0.) { track(&onsets, &periods) } else { Vec::new() };
    if frames.len() < 4 {
        bail!(rule("拍位置を十分に推定できません。手動で指定してください"));
    }
    let beats: Vec<f64> = frames.iter().map(|f| (f * HOP) as f64 / RATE as f64).collect();
    let tempi: Vec<f64> = beats.windows(2).map(|b| 60. / (b[1] - b[0])).collect();
    let bpm = median(&tempi);
    let accents: Vec<f64> = frames.iter().map(|f| onsets[*f] as f64).collect();
    let (mut numerator, mut phase, mut strongest) = (4, 0, f64::NEG_INFINITY);
    for (metre, start) in [3, 4].into_iter().flat_map(|metre| (0..metre).map(move |start| (metre, start))) {
        let group: Vec<f64> = accents.iter().skip(start).step_by(metre).copied().collect();
        let mean = group.iter().sum::<f64>() / group.len() as f64;
        if group.len() >= 2 && mean >= strongest {
            (numerator, phase, strongest) = (metre as i64, start, mean);
        }
    }
    // A change must persist through four beats; everything shorter is frame jitter.
    let (mut changes, mut previous) = (Vec::new(), bpm);
    for (tempi, time) in tempi.chunks(4).zip(beats.iter().step_by(4)) {
        let local = median(tempi);
        if (20. ..=400.).contains(&local) && (local - previous).abs() / previous >= 0.08 {
            changes.push(TempoPoint { time: *time, bpm: local });
            previous = local;
        }
    }
    let mut timeline = Timeline {
        bpm, numerator, first_downbeat: beats[phase], changes, beats, method: "librosa-beat".into(),
        warnings: ["拍子と小節頭はアクセントからの仮推定です。3拍子/4拍子の候補を手動で確認してください。", "BPMの倍・半分や、歌唱/ルバートでの拍のずれが生じる場合があります。"].map(Into::into).into(),
        ..Timeline::default()
    };
    timeline.check()?;
    Ok(timeline)
}

#[cfg(test)]
mod tests {
    use crate::dsp::wav::temporary;
    use std::f64::consts::TAU;

    #[test]
    fn waltz_that_gets_faster() {
        // The second of every three beats is louder.  Expected values from librosa 0.11.
        let beats = (0..40).map(|beat| (0.3 + beat.min(16) as f64 * 60. / 110. + (beat - beat.min(16)) as f64 * 60. / 150., if beat % 3 == 1 { 0.6 } else { 0.25 }));
        let beats: Vec<(f64, f64)> = beats.collect();
        let (_folder, path) = temporary(44100, (0..16 * 44100).map(|i| i as f64 / 44100.).map(|t| beats.iter().filter(|(at, _)| (0. ..0.2).contains(&(t - at))).map(|(at, level)| level * (TAU * 330. * (t - at)).sin() * (-25. * (t - at)).exp()).sum()));
        let found = super::analyze(&path).unwrap();
        let frames: Vec<i64> = found.beats.iter().map(|b| (b * 22050. / 512.).round() as i64).collect();
        assert_eq!(frames, [11, 37, 61, 84, 108, 131, 155, 178, 202, 225, 249, 272, 296, 319, 343, 371, 390, 407, 424, 441, 459, 476, 493, 510, 528, 545, 562, 579, 596, 614, 631, 648, 665, 683]);
        assert_eq!((found.numerator, found.first_downbeat, found.changes.len()), (3, found.beats[1], 2));
        assert!((found.bpm - 143.5546875).abs() < 1e-9 && (found.changes[1].bpm - 151.99908).abs() < 1e-4);
    }

    #[test]
    fn silence_has_no_tempo() {
        let (_folder, path) = temporary(22050, (0..44100).map(|_| 0.));
        assert_eq!(super::analyze(&path).unwrap_err().to_string(), "テンポを推定できる音声がありません。手動で指定してください");
    }
}
