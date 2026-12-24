//! Names of pitches: a chord is spelled with thirds and fifths where possible (C# E# G#, not C# F G#).

/// A named pitch; `step` counts from C, `alter` in semitones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pitch {
    pub midi: i64,
    pub step: usize,
    pub alter: i64,
    pub octave: i64,
}
impl Pitch {
    /// The usual name of a single note.
    pub fn new(midi: i64) -> Self {
        let (step, alter) = [(0, 0), (0, 1), (1, 0), (2, -1), (2, 0), (3, 0), (3, 1), (4, 0), (4, 1), (5, 0), (6, -1), (6, 0)][midi.rem_euclid(12) as usize];
        Self { midi, step, alter, octave: midi.div_euclid(12) - 1 }
    }
    /// The usual name first, then those with at most two accidentals.
    fn names(midi: i64) -> Vec<Self> {
        let usual = Self::new(midi);
        let neighbour = |distance: i64| {
            let line = usual.octave * 7 + usual.step as i64 + distance;
            let (octave, step) = (line.div_euclid(7), line.rem_euclid(7) as usize);
            Self { midi, step, alter: midi - (octave + 1) * 12 - [0, 2, 4, 5, 7, 9, 11][step], octave }
        };
        [1, 2, -1, -2].map(neighbour).into_iter().filter(|p| p.alter.abs() <= 2 && p.octave >= 0).fold(vec![usual], |mut names, p| { names.push(p); names })
    }
    /// Position in the circle of fifths.
    fn fifths(self) -> i64 {
        [0, 2, 4, -1, 1, 3, 5][self.step] + 7 * self.alter
    }
}

pub fn chord(pitches: &[i64]) -> Vec<Pitch> {
    let Some((first, others)) = pitches.split_first() else { return Vec::new() };
    let best = |chords: Vec<Vec<Pitch>>| chords.into_iter().map(|c| (dissonance(&c), c)).reduce(|a, b| if b.0 < a.0 { b } else { a }).map_or(Vec::new(), |c| c.1);
    let extended = |chord: &Vec<Pitch>, midi: i64| Pitch::names(midi).into_iter().map(|p| [&chord[..], &[p]].concat()).collect::<Vec<_>>();
    let start = vec![Pitch::new(*first)];
    if pitches.len() < 5 {
        best(others.iter().fold(vec![start], |chords, midi| chords.iter().flat_map(|c| extended(c, *midi)).collect()))
    } else {
        others.iter().fold(start, |chord, midi| best(extended(&chord, *midi)))
    }
}
/// Low for simple Pythagorean ratios and for thirds and sixths, high for double accidentals.
/// The upper note of each interval counts in the octave from middle C.
fn dissonance(chord: &[Pitch]) -> f64 {
    let count = chord.len() as f64;
    let accidentals = chord.iter().map(|p| p.alter.abs()).filter(|a| *a > 1).sum::<i64>() as f64 / count;
    let (mut ratios, mut thirds) = (0., 0.);
    for (i, a) in chord.iter().enumerate() {
        for b in &chord[i + 1..] {
            let semitones = b.midi - 12 * (b.octave - 4) - a.midi;
            let lines = (28 + b.step as i64) - (a.octave * 7 + a.step as i64);
            // The ratio is 3^fifths · 2^octaves.
            let fifths = b.fifths() - a.fifths();
            let octaves = (semitones - 19 * fifths) / 12;
            let denominator = 3f64.powi(-fifths.min(0) as i32) * 2f64.powi(-octaves.min(0) as i32);
            ratios += denominator.ln() * 0.07585326888;
            if lines > 0 && matches!((lines % 7, semitones.rem_euclid(12)), (2, 3 | 4) | (5, 8 | 9)) {
                thirds -= 1.;
            }
        }
    }
    (accidentals + ratios / count + thirds / count) / 3.
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_are_spelled_in_thirds() {
        let names = |pitches: &[i64]| chord(pitches).iter().map(|p| format!("{}{}{}", ["C", "D", "E", "F", "G", "A", "B"][p.step], ["bb", "b", "", "#", "##"][(p.alter + 2) as usize], p.octave)).collect::<Vec<_>>().join(" ");
        for (pitches, expected) in EXPECTED {
            assert_eq!(names(pitches), *expected);
        }
    }
    const EXPECTED: &[(&[i64], &str)] = &[
        (&[61, 65, 68], "C#4 E#4 G#4"), (&[60, 63, 68], "C4 Eb4 Ab4"), (&[44, 48], "G#2 B#2"), (&[43, 47, 50, 53], "G2 B2 D3 F3"), (&[56, 60, 63, 66], "G#3 B#3 D#4 F#4"), (&[61, 65, 68, 72, 75], "C#4 E#4 G#4 B#4 D#5"), (&[54, 58, 61, 64, 68], "F#3 A#3 C#4 E4 G#4"), (&[60, 61], "C4 Db4"), (&[36, 46, 64], "C2 Bb2 E4"),
    ];
}
