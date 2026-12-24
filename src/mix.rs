//! Loudness and dynamics of rendered parts, taken from the separated recording they belong to.
use crate::{dsp::{stats::{interpolate, quantile}, wav::Reader}, model::music::Note};
use anyhow::{Result, ensure};
use realfft::num_complex::Complex64;
use std::{collections::BTreeMap, path::Path};

/// Notes of one instrument, and the separated recording that contains it.
pub struct Part<'a> {
    pub instrument: &'a str,
    pub notes: &'a [Note],
    pub reference: Option<&'a Path>,
}

/// Seconds in which at least one note sounds.
fn active_seconds(notes: &[Note]) -> f64 {
    let mut order: Vec<&Note> = notes.iter().collect();
    order.sort_by(|a, b| a.start.total_cmp(&b.start));
    order.iter().fold((0., 0f64), |(duration, end), n| (duration + (n.end - end.max(n.start)).max(0.), end.max(n.end))).0
}

/// RMS level that every part should have.  Parts in the same recording share its power by the
/// time in which they play.
pub fn reference_levels(parts: &[Part], rate: usize) -> Result<BTreeMap<String, f64>> {
    let mut sources = BTreeMap::<&Path, Vec<&Part>>::new();
    parts.iter().for_each(|part| if let Some(path) = part.reference { sources.entry(path).or_default().push(part) });
    let mut levels = BTreeMap::new();
    for (path, group) in sources {
        let mut audio = Reader::open(path)?;
        ensure!(audio.rate == rate, "比較する分離音声のサンプルレートが一致しません");
        let mut power = 0.;
        for start in (0..audio.frames).step_by(rate) {
            power += audio.read(start, rate)?.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        }
        let power = power / (audio.frames * audio.channels).max(1) as f64;
        let seconds: Vec<f64> = group.iter().map(|part| active_seconds(part.notes)).collect();
        let total: f64 = seconds.iter().sum();
        for (part, seconds) in group.iter().zip(seconds) {
            let share = if total > 0. { seconds / total } else { 1. / group.len() as f64 };
            levels.insert(part.instrument.to_owned(), (power * share).sqrt());
        }
    }
    Ok(levels)
}

/// Butterworth band-pass of fourth order as two second-order sections in series.
struct BandPass {
    gain: f64,
    /// Feedback coefficients and state.
    sections: [([f64; 2], [f64; 2]); 2],
}
impl BandPass {
    fn new((low, high): (f64, f64), rate: f64) -> Self {
        let warp = |hz: f64| 4. * (std::f64::consts::PI * hz / rate).tan();
        let (low, high) = (warp(low), warp(high));
        // The poles of a low-pass, moved to both edges of the band and to the z-plane.
        let pole = Complex64::from_polar((high - low) / 2., 0.75 * std::f64::consts::PI);
        let spread = (pole * pole - low * high).sqrt();
        let poles = [pole + spread, pole - spread];
        Self {
            gain: poles.iter().map(|p| 4. / (4. - p).norm_sqr()).product::<f64>() * (high - low).powi(2),
            sections: poles.map(|p| (4. + p) / (4. - p)).map(|z| ([-2. * z.re, z.norm_sqr()], [0.; 2])),
        }
    }
    fn next(&mut self, sample: f64) -> f64 {
        self.sections.iter_mut().fold(sample * self.gain, |x, (a, state)| {
            let y = x + state[0];
            *state = [state[1] - a[0] * y, -x - a[1] * y];
            y
        })
    }
}

/// Frequency range in which the attacks of a drum stand out.
fn drum_band(pitch: i64) -> (f64, f64) {
    match pitch {
        35 | 36 => (38., 135.),
        37..=40 => (150., 3500.),
        41 | 43 | 45 | 47 | 48 | 50 => (75., 700.),
        _ => (4500., 13500.),
    }
}

/// The notes with velocities that follow the recording.  Only notes with the common default
/// velocity of 80 change: any other was set by a model or by the user.
pub fn expressive_notes(part: &Part, rate: usize) -> Result<Vec<Note>> {
    /// Fewer notes say little about the range of the dynamics.
    const FEWEST: usize = 8;
    const BLOCK: usize = 100;
    struct Group {
        band: Option<(f64, f64)>,
        notes: Vec<usize>,
        /// RMS level every 10 ms.
        envelope: Vec<f64>,
    }
    let mut notes = part.notes.to_vec();
    let Some(path) = part.reference.filter(|p| p.is_file()) else { return Ok(notes) };
    let mut groups: Vec<Group> = Vec::new();
    for (i, note) in notes.iter().enumerate().filter(|(_, n)| n.velocity == 80) {
        let band = (part.instrument == "drums").then(|| drum_band(note.pitch));
        match groups.iter_mut().find(|g| g.band == band) {
            Some(group) => group.notes.push(i),
            None => groups.push(Group { band, notes: vec![i], envelope: Vec::new() }),
        }
    }
    groups.retain(|g| g.notes.len() >= FEWEST);
    if groups.is_empty() {
        return Ok(notes);
    }
    let mut audio = Reader::open(path)?;
    if audio.rate != rate {
        return Ok(notes);
    }
    let hop = (rate as f64 * 0.01).round_ties_even() as usize;
    let mut filters: Vec<_> = groups.iter().map(|g| g.band.map(|band| BandPass::new(band, rate as f64))).collect();
    for start in (0..audio.frames).step_by(BLOCK * hop) {
        let (block, channels) = (audio.read(start, BLOCK * hop)?, audio.channels);
        for (group, filter) in groups.iter_mut().zip(&mut filters) {
            group.envelope.extend(block.chunks(hop * channels).map(|frames| {
                let power: f64 = match filter {
                    Some(filter) => frames.chunks_exact(channels).map(|f| filter.next((f.iter().sum::<f32>() / channels as f32) as f64).powi(2)).sum(),
                    None => frames.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / channels as f64,
                };
                (power / hop as f64).sqrt()
            }));
        }
    }
    for group in groups.iter().filter(|g| !g.envelope.is_empty()) {
        let loudness: Vec<f64> = group.notes.iter().map(|i| {
            let frame = (notes[*i].start * rate as f64 / hop as f64).round_ties_even() as usize;
            let window = group.envelope.get(frame.saturating_sub(2)..group.envelope.len().min(frame + 5)).unwrap_or_default();
            20. * window.iter().copied().fold(1e-5, f64::max).log10()
        }).collect();
        let range = [quantile(&loudness, 0.1), quantile(&loudness, 0.9)];
        if range[1] - range[0] < 3. || range[1] < -65. {
            continue;
        }
        let velocities = if group.band.is_some() { [51., 109.] } else { [66., 95.] };
        for (i, loudness) in group.notes.iter().zip(loudness) {
            notes[*i].velocity = interpolate(loudness, &range, &velocities).round_ties_even() as i64;
        }
    }
    Ok(notes)
}

/// Gain that brings a rendered part to its `target` level without clipping at the given `peak`.
pub fn blend_gain(audio: &[Vec<f32>], target: Option<f64>, peak: f64) -> f64 {
    let highest = 0.93 / peak;
    let Some(target) = target.filter(|t| *t >= 1e-5) else { return highest.min(1.) };
    let power: f64 = audio.iter().flatten().map(|v| (*v as f64).powi(2)).sum();
    let level = (power / audio.iter().map(Vec::len).sum::<usize>() as f64).sqrt();
    highest.min(4.).min(target / level.max(1e-7))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::wav::temporary;

    #[test]
    fn dynamics_follow_the_recording() {
        // Ten kicks that get louder; the third velocity was edited.  Expected values from Python.
        let samples = (0..4 * 44100).map(|i| {
            let hit = (0..10).rfind(|hit| i as f64 >= ((0.1 + 0.3 * *hit as f64) * 44100.).round());
            let t = hit.map_or(1., |hit| (i as f64 - ((0.1 + 0.3 * hit as f64) * 44100.).round()) / 44100.);
            if t < 0.05 { 0.006 * (hit.unwrap_or(0) + 1) as f64 * (std::f64::consts::TAU * 80. * t).sin() } else { 0. }
        });
        let (_folder, path) = temporary(44100, samples);
        let notes: Vec<Note> = (0..10).map(|i| 0.1 + 0.3 * i as f64).enumerate().map(|(i, start)| Note { instrument: "drums".into(), pitch: 36, start, end: start + 0.1, velocity: if i == 2 { 92 } else { 80 }, articulation: None }).collect();
        let part = |instrument, notes| Part { instrument, notes, reference: Some(&path) };
        let velocities = |part: &Part| expressive_notes(part, 44100).unwrap().iter().map(|n| n.velocity).collect::<Vec<_>>();
        assert_eq!(velocities(&part("drums", &notes)), [51, 56, 92, 80, 88, 94, 100, 104, 108, 109]);
        assert_eq!(velocities(&part("voice", &notes)), [66, 68, 92, 80, 84, 88, 90, 93, 95, 95]);
        // Seven notes are too few.
        assert_eq!(velocities(&part("drums", &notes[..8])), [80, 80, 92, 80, 80, 80, 80, 80]);
        let levels = reference_levels(&[part("drums", &notes), part("acoustic_guitar", &notes[..1])], 44100).unwrap();
        assert!((levels["drums"] - 0.00887412).abs() < 1e-8 && (levels["acoustic_guitar"] - 0.00280624).abs() < 1e-8);
        assert!(reference_levels(&[part("drums", &notes)], 48000).is_err());
    }

    #[test]
    fn gain_reaches_the_level_without_clipping() {
        let audio = vec![vec![0.2; 100]; 2];
        for (target, peak, gain) in [(Some(0.06), 0.2, 0.3), (Some(0.9), 0.31, 3.), (Some(1.), 0.2, 4.), (None, 0.2, 1.), (None, 1.86, 0.5)] {
            assert!((blend_gain(&audio, target, peak) - gain).abs() < 1e-6, "{target:?} {peak}");
        }
    }
}
