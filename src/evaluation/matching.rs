//! One-to-one matching of notes with the rules of `mir_eval.transcription`.
use crate::model::music::Note;
use serde_json::{Map, Value, json};
use std::collections::HashMap;

/// Matched, expected and found notes.
pub type Counts = [usize; 3];

pub fn add(total: &mut Counts, counts: Counts) {
    total.iter_mut().zip(counts).for_each(|(total, count)| *total += count);
}
fn ratio(part: usize, whole: usize) -> f64 {
    if whole == 0 { 0. } else { part as f64 / whole as f64 }
}
pub fn f1([matched, expected, found]: Counts) -> f64 {
    ratio(2 * matched, expected + found)
}
pub fn metrics(counts: Counts) -> Value {
    let [matched, expected, found] = counts;
    json!({"tp": matched, "reference": expected, "predicted": found, "precision": ratio(matched, found), "recall": ratio(matched, expected), "f1": f1(counts)})
}

/// What every comparison reports: name, whether instruments must agree, whether note ends must.
pub const MEASURES: [(&str, bool, bool); 3] = [("onset_instrument", true, false), ("onset_agnostic", false, false), ("onset_offset_pitched", true, true)];

/// Counts of all `MEASURES`.
pub fn score(reference: &[&Note], predicted: &[&Note]) -> [Counts; 3] {
    MEASURES.map(|(_, instruments, ends)| count(reference, predicted, instruments, ends))
}
pub fn describe(counts: [Counts; 3]) -> Map<String, Value> {
    MEASURES.iter().zip(counts).map(|((name, ..), counts)| (name.to_string(), metrics(counts))).collect()
}

pub fn pick<'a>(notes: &[&'a Note], instrument: &str) -> Vec<&'a Note> {
    notes.iter().filter(|n| n.instrument == instrument).copied().collect()
}

/// Match notes of the same pitch that start within 50 ms.  With `ends`, they also have to end
/// within 50 ms or a fifth of the expected length, and drums, which have no end, do not count.
pub fn count(reference: &[&Note], predicted: &[&Note], instruments: bool, ends: bool) -> Counts {
    let mut groups: HashMap<(&str, i64), [Vec<&Note>; 2]> = HashMap::new();
    let mut counts = [0; 3];
    for (side, notes) in [reference, predicted].into_iter().enumerate() {
        for note in notes.iter().filter(|n| !ends || n.instrument != "drums") {
            counts[side + 1] += 1;
            groups.entry((if instruments { &note.instrument } else { "" }, note.pitch)).or_default()[side].push(note);
        }
    }
    // Rounded, so that a distance of exactly 50 ms is accepted.
    let near = |a: f64, b: f64, tolerance: f64| ((a - b).abs() * 1e4).round_ties_even() / 1e4 <= tolerance;
    counts[0] = groups.values().map(|[expected, found]| {
        let partners: Vec<Vec<usize>> = expected.iter().map(|e| {
            let end = (0.2 * (e.end - e.start).abs()).max(0.05);
            found.iter().enumerate().filter(|(_, f)| near(e.start, f.start, 0.05) && (!ends || near(e.end, f.end, end))).map(|(i, _)| i).collect()
        }).collect();
        largest(&partners, found.len())
    }).sum();
    counts
}

/// Size of the largest matching between notes and their possible `partners`, below `count`.
fn largest(partners: &[Vec<usize>], count: usize) -> usize {
    fn place(note: usize, partners: &[Vec<usize>], tried: &mut [bool], owner: &mut [Option<usize>]) -> bool {
        partners[note].iter().any(|&partner| {
            // A partner that is taken is free if its owner finds another one.
            let free = !std::mem::replace(&mut tried[partner], true) && owner[partner].is_none_or(|other| place(other, partners, tried, owner));
            if free {
                owner[partner] = Some(note);
            }
            free
        })
    }
    let mut owner = vec![None; count];
    (0..partners.len()).filter(|note| place(*note, partners, &mut vec![false; count], &mut owner)).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(instrument: &str, start: f64, end: f64) -> Note {
        Note { instrument: instrument.into(), pitch: 60, start, end, velocity: 80, articulation: None }
    }

    #[test]
    fn mistakes_and_duplicates_are_penalized() {
        let (piano, bass, drum) = (note("acoustic_piano", 0.5, 1.5), note("electric_bass", 0.5, 1.5), note("drums", 0.5, 1.5));
        assert_eq!(count(&[&piano], &[&bass], true, false), [0, 1, 1]);
        assert_eq!(count(&[&piano], &[&bass], false, false), [1, 1, 1]);
        assert_eq!(count(&[&piano], &[&piano, &piano], true, false), [1, 1, 2]);
        assert_eq!(count(&[&piano], &[], true, false), [0, 1, 0]);
        assert_eq!(count(&[&piano], &[&note("acoustic_piano", 0.55, 1.5)], true, false), [1, 1, 1]);
        assert_eq!(count(&[&piano], &[&note("acoustic_piano", 0.56, 1.5)], true, false), [0, 1, 1]);
        let longer = note("acoustic_piano", 0.5, 2.);
        assert_eq!(count(&[&piano], &[&longer], true, false), [1, 1, 1]);
        assert_eq!(count(&[&piano], &[&longer], true, true), [0, 1, 1]);
        assert_eq!(count(&[&drum], &[&drum], true, true), [0, 0, 0]);
    }

    #[test]
    fn a_note_gives_way_if_it_has_another_partner() {
        let at = |start| note("voice", start, 1.);
        let (a, b, c, d) = (at(0.05), at(0.1), at(0.08), at(0.));
        assert_eq!(count(&[&a, &b], &[&c, &d], true, false), [2, 2, 2]);
    }
}
