//! Quiet passages, found from the loudness envelope, and their use to correct word times.
//! Follows stable-ts (MIT).
use super::words::{Word, ms};
use rayon::prelude::*;

/// Steps of the envelope per second, and samples per step.
const PER_SECOND: f64 = 50.;
const STEP: usize = 320;
/// Shortest time a word keeps.
pub const SHORTEST: f64 = 0.1;

pub type Pause = (f64, f64);

/// Quiet steps of a passage of 16 kHz audio, or None if nothing is quiet.
pub fn mask(audio: &[f32]) -> Option<Vec<bool>> {
    let mut levels: Vec<f32> = audio.iter().map(|v| v.abs()).collect();
    let steps = (audio.len() as f64 / STEP as f64).round_ties_even() as usize + 1;
    if steps <= 2 {
        return None;
    }
    // The loudest thousandth of the samples sets the scale.
    let rank = audio.len() / 1000;
    let loud = if rank > 0 { *levels.clone().select_nth_unstable_by(rank - 1, |a, b| b.total_cmp(a)).1 } else { levels.iter().fold(0f32, |a, b| a.max(*b)) };
    if loud < 1e-5 {
        return Some(vec![true; steps]);
    }
    let gain = (loud * 1.75).min(1.);
    levels.par_iter_mut().for_each(|v| *v /= gain);
    let ratio = audio.len() as f32 / steps as f32;
    let envelope: Vec<f32> = (0..steps).map(|i| {
        let x = ratio * (i as f32 + 0.5) - 0.5;
        let at = (x.floor().max(0.) as usize).min(audio.len() - 1);
        let part = (x - at as f32).clamp(0., 1.);
        levels[at] * (1. - part) + levels[(at + 1).min(audio.len() - 1)] * part
    }).collect();
    let last = steps as isize - 1;
    let mirrored = |i: isize| envelope[if i < 0 { -i } else if i > last { 2 * last - i } else { i } as usize];
    let heard: Vec<bool> = (0..steps as isize).map(|i| {
        let mean = if steps > 2 { (i - 2..=i + 2).map(mirrored).sum::<f32>() / 5. } else { envelope[i as usize] };
        (mean * 20.).round_ties_even() != 0.
    }).collect();
    // Isolated clicks do not end a pause.
    let mut quiet = vec![true; steps];
    for (start, end) in runs(&heard, 0.).into_iter().filter(|(start, end)| end - start > 0.1) {
        let [from, to] = [start, end].map(|t| (t * PER_SECOND).round_ties_even() as usize);
        quiet[from..(to + 1).min(steps)].fill(false);
    }
    quiet.contains(&true).then_some(quiet)
}

/// Times of the marked steps, moved by `offset`.
pub fn runs(mask: &[bool], offset: f64) -> Vec<Pause> {
    let mut found = Vec::new();
    let mut start = None;
    for (at, marked) in mask.iter().copied().chain([false]).enumerate() {
        match (marked, start) {
            (true, None) => start = Some(at),
            (false, Some(from)) => {
                found.push((from as f64 / PER_SECOND + offset, at as f64 / PER_SECOND + offset));
                start = None;
            }
            _ => (),
        }
    }
    found
}

/// Pauses collected from overlapping passages as one ordered list.
pub fn merged(pauses: Vec<Pause>) -> Vec<Pause> {
    let (mut starts, mut ends): (Vec<f64>, Vec<f64>) = pauses.into_iter().unzip();
    starts.sort_by(f64::total_cmp);
    ends.sort_by(f64::total_cmp);
    loop {
        let valid: Vec<bool> = starts.iter().skip(1).zip(&ends).map(|(start, end)| start >= end).collect();
        if valid.iter().all(|v| *v) {
            return starts.into_iter().zip(ends).collect();
        }
        starts = std::iter::once(&true).chain(&valid).zip(&starts).filter(|(keep, _)| **keep).map(|(_, v)| *v).collect();
        ends = valid.iter().chain(&[true]).zip(&ends).filter(|(keep, _)| **keep).map(|(_, v)| *v).collect();
    }
}

/// Move the start (or else the end) of a word out of a pause.  `error` is how far, relative to
/// the pause, a word may reach beyond a pause that lies within it.
fn adjust(word: &mut Word, pauses: &[Pause], error: f64, keep_end: bool) {
    let latest = |word: &Word| ms(word.end - SHORTEST);
    let earliest = |word: &Word| ms(word.start + SHORTEST);
    if pauses.is_empty() || word.end - word.start <= SHORTEST {
        return;
    }
    if keep_end {
        if let Some((_, end)) = pauses.iter().find(|(start, end)| *start <= word.start && word.start < *end && *end <= word.end) {
            word.start = ms(end.min(latest(word)));
        }
    } else if let Some((start, _)) = pauses.iter().find(|(start, end)| word.start <= *start && *start < word.end && word.end <= *end) {
        word.end = ms(start.max(earliest(word)));
    }
    if word.end - word.start <= SHORTEST {
        return;
    }
    let mut inside = pauses.iter().filter(|(start, end)| word.start <= *start && word.end >= *end);
    let (Some((start, end)), None) = (inside.next(), inside.next()) else { return };
    if (start - word.start).min(word.end - end) / (end - start) <= error {
        if keep_end {
            word.start = ms(end.min(latest(word)));
        } else {
            word.end = ms(start.max(earliest(word)));
        }
    }
}

/// Correct the words of one line.  Words before punctuation and the last one keep their start.
pub fn suppress(words: &mut [Word], pauses: &[Pause], error: f64) {
    let count = words.len();
    for (at, word) in words.iter_mut().enumerate() {
        let closes = word.text.chars().next_back().is_some_and(|c| super::words::CLOSING.contains(c));
        adjust(word, pauses, error, !closes && at + 1 < count);
    }
}
