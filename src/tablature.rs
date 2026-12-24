//! Bounded search for playable positions on guitar and bass.  Strings count from the highest (1).
use crate::model::{Checked, Model, articulation::Articulation, lax, limit, music::{self, Note}, require};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TabSettings {
    /// MIDI pitch of the open strings, lowest first.
    #[serde(deserialize_with = "lax")]
    pub tuning: Vec<i64>,
    #[serde(deserialize_with = "lax")]
    pub capo: i64,
    #[serde(deserialize_with = "lax")]
    pub frets: i64,
}
pub const GUITAR: [i64; 6] = [40, 45, 50, 55, 59, 64];
pub const BASS: [i64; 4] = [28, 33, 38, 43];
impl Default for TabSettings {
    fn default() -> Self {
        Self { tuning: GUITAR.into(), capo: 0, frets: 24 }
    }
}
impl Model for TabSettings {
    fn check(&mut self) -> Checked {
        limit((4..=8).contains(&self.tuning.len()), "tuning")?;
        limit((0..=12).contains(&self.capo), "capo")?;
        limit((12..=36).contains(&self.frets), "frets")?;
        require(self.tuning.is_sorted() && self.tuning.iter().all(|p| (0..=100).contains(p)), "チューニングは低い弦からMIDI番号を指定してください")
    }
}

/// A note with its place on the neck, or without one if the hand cannot reach it.
#[derive(Clone, Debug, Serialize)]
pub struct Position {
    pub string: Option<i64>,
    pub fret: Option<i64>,
    pub pitch: i64,
    pub start: f64,
    pub end: f64,
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "music::compact")]
    pub articulation: Option<Articulation>,
}
#[derive(Debug, Serialize)]
pub struct Fingering {
    pub notes: Vec<Position>,
    pub settings: TabSettings,
    pub warnings: Vec<String>,
    method: &'static str,
    note: &'static str,
}

/// A partial assignment of one chord: cost, (string, fret) per note and the strings in use.
type Hand = (f64, Vec<(i64, i64)>, u32);
/// Stands for a note that is left out.
const SKIPPED: (i64, i64) = (0, -1);

pub fn fingerings(notes: &[Note], settings: &TabSettings) -> Fingering {
    let mut chords: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for (i, note) in notes.iter().enumerate() {
        chords.entry((note.start / 0.03).round_ties_even() as i64).or_default().push(i);
    }
    let mut out: Vec<Position> = notes.iter().map(|n| Position { string: None, fret: None, pitch: n.pitch, start: n.start, end: n.end, articulation: n.articulation.clone() }).collect();
    let mut warnings = Vec::new();
    let mut place = 0.;
    for chord in chords.values() {
        // A limited number of candidates keeps dense, noisy transcriptions affordable.
        let mut hands: Vec<Hand> = vec![(0., Vec::new(), 0)];
        for i in chord {
            let open = settings.tuning.iter().enumerate().map(|(k, open)| ((settings.tuning.len() - k) as i64, notes[*i].pitch - open - settings.capo));
            let mut choices: Vec<_> = open.filter(|(_, fret)| (0..=settings.frets).contains(fret)).collect();
            choices.sort_by(|a, b| (a.1 as f64 - place).abs().total_cmp(&(b.1 as f64 - place).abs()));
            choices.push(SKIPPED);
            let mut next = Vec::new();
            for (cost, path, used) in &hands {
                for (string, fret) in &choices {
                    let mark = if *string > 0 { 1 << string } else { 0 };
                    if used & mark != 0 {
                        continue;
                    }
                    let pressed = || path.iter().map(|p| p.1).chain([*fret]).filter(|f| *f > 0);
                    let span = pressed().max().unwrap_or(0) - pressed().min().unwrap_or(0);
                    let penalty = if *string == 0 { 1000. } else { (*fret as f64 - place).abs() * 0.15 + *fret as f64 * 0.03 + (span * 2) as f64 };
                    next.push((cost + penalty, [&path[..], &[(*string, *fret)]].concat(), used | mark));
                }
            }
            next.sort_by(|a, b| a.0.total_cmp(&b.0));
            next.truncate(64);
            hands = next;
        }
        let best = &hands[0].1;
        for (i, (string, fret)) in chord.iter().zip(best) {
            if *string > 0 {
                (out[*i].string, out[*i].fret) = (Some(*string), Some(*fret));
            } else {
                warnings.push(format!("{:.2}秒の音高{}を同時に運指できません", notes[*i].start, notes[*i].pitch));
            }
        }
        let pressed: Vec<i64> = best.iter().map(|p| p.1).filter(|f| *f > 0).collect();
        if !pressed.is_empty() {
            place = pressed.iter().sum::<i64>() as f64 / pressed.len() as f64;
        }
    }
    Fingering { notes: out, settings: settings.clone(), warnings, method: "bounded-fingering-heuristic", note: "実際の奏者の運指を復元したものではありません。弦の持続や特殊奏法は要確認です。" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::parse;
    use serde_json::json;

    fn chord(pitches: &[i64]) -> Vec<Note> {
        pitches.iter().map(|p| parse(json!({"instrument": "acoustic_guitar", "pitch": p, "start": 0, "end": 1})).unwrap()).collect()
    }

    #[test]
    fn chords_use_each_string_once() {
        let found = fingerings(&chord(&[40, 47, 52, 56, 59, 64]), &TabSettings::default());
        assert_eq!(found.notes.iter().map(|n| (n.string.unwrap(), n.fret.unwrap())).collect::<Vec<_>>(), [(6, 0), (5, 2), (4, 2), (3, 1), (2, 0), (1, 0)]);
        assert!(found.warnings.is_empty());
    }

    #[test]
    fn unreachable_notes_are_reported() {
        let found = fingerings(&chord(&[20, 40, 41]), &TabSettings::default());
        assert_eq!(found.notes.iter().filter(|n| n.string.is_none()).count(), 2);
        assert_eq!(found.warnings[0], "0.00秒の音高20を同時に運指できません");
        let unordered = parse::<TabSettings>(json!({"tuning": [64, 40, 45, 50]}));
        assert_eq!(unordered.unwrap_err().to_string(), "チューニングは低い弦からMIDI番号を指定してください");
    }
}
