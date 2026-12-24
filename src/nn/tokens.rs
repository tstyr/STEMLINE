//! Vocabulary of the note transcription model and the state machine that turns its tokens
//! into notes.  Behaviour follows `muscriptor` 0.4.0 (MIT), itself adapted from YourMT3+.

pub const EOS: usize = 1;
const SHIFT: usize = 3;
const PITCH: usize = SHIFT + 1001;
const VELOCITY: usize = PITCH + 128;
const TIE: usize = VELOCITY + 2;
const PROGRAM: usize = TIE + 1;
const DRUM: usize = PROGRAM + 130;
/// Tokens above this one are reserved and never emitted.
pub const COUNT: usize = DRUM + 128;
const FRAME_RATE: f64 = 100.;
const SHORTEST: f64 = 0.01;

/// Instrument groups: name, conditioning class, and the program that stands for the group.
pub const GROUPS: [(&str, usize, i32); 35] = [
    ("acoustic_piano", 0, 0), ("electric_piano", 1, 2), ("chromatic_percussion", 2, 8), ("organ", 3, 16),
    ("acoustic_guitar", 4, 24), ("clean_electric_guitar", 5, 26), ("distorted_electric_guitar", 6, 29),
    ("acoustic_bass", 7, 32), ("electric_bass", 8, 33), ("violin", 9, 40), ("viola", 10, 41), ("cello", 11, 42),
    ("contrabass", 12, 43), ("orchestral_harp", 13, 46), ("timpani", 14, 47), ("string_ensemble", 15, 48),
    ("synth_strings", 16, 50), ("voice", 17, 52), ("orchestra_hit", 18, 55), ("trumpet", 19, 56), ("trombone", 20, 57),
    ("tuba", 21, 58), ("french_horn", 22, 60), ("brass_section", 23, 61), ("soprano_and_alto_sax", 24, 64),
    ("tenor_sax", 25, 66), ("baritone_sax", 26, 67), ("oboe", 27, 68), ("english_horn", 28, 69), ("bassoon", 29, 70),
    ("clarinet", 30, 71), ("flutes", 31, 72), ("synth_lead", 32, 80), ("synth_pad", 33, 88), ("drums", 36, DRUMS),
];
const DRUMS: i32 = 128;

pub fn group(name: &str) -> Option<(usize, i32)> {
    GROUPS.iter().find(|g| g.0 == name).map(|g| (g.1, g.2))
}
fn instrument(program: i32) -> String {
    GROUPS.iter().find(|g| g.2 == program).map_or_else(|| format!("program_{program}"), |g| g.0.to_owned())
}

/// Which tokens may be produced when only `instruments` are wanted.
pub fn allowed(instruments: &[String]) -> Vec<bool> {
    let programs: Vec<i32> = instruments.iter().filter_map(|name| group(name)).map(|g| g.1).collect();
    (0..COUNT).map(|token| match token {
        _ if instruments.is_empty() => true,
        PROGRAM..DRUM => programs.iter().any(|p| *p != DRUMS && *p == (token - PROGRAM) as i32),
        DRUM.. => programs.contains(&DRUMS),
        _ => true,
    }).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Heard {
    pub instrument: String,
    pub pitch: i32,
    pub start: f64,
    pub end: f64,
}

/// Decodes the token stream of consecutive chunks.  Every chunk starts by naming the notes
/// that are still sounding (the tie section); those not named end at the boundary.
#[derive(Default)]
pub struct Tracker {
    /// ((program, pitch), onset) in order of onset.
    open: Vec<((i32, i32), f64)>,
    seek: f64,
    next: Option<f64>,
    tick: i64,
    program: Option<i32>,
    velocity: Option<i32>,
    prologue: bool,
    skip: bool,
    ties: Vec<(i32, i32)>,
    pub notes: Vec<Heard>,
}

impl Tracker {
    fn close(&mut self, (program, pitch): (i32, i32), onset: f64, time: f64) {
        self.notes.push(Heard { instrument: instrument(program), pitch, start: onset.max(0.), end: time.max(onset + SHORTEST) });
    }
    fn close_all(&mut self, time: f64) {
        for (key, onset) in std::mem::take(&mut self.open) {
            self.close(key, onset, time);
        }
    }

    pub fn chunk(&mut self, seek: f64, next: Option<f64>) {
        if self.prologue {
            // The previous chunk ended inside its tie section: nothing was sustained.
            self.close_all(self.seek);
        }
        (self.seek, self.next) = (seek, next);
        self.tick = (seek * FRAME_RATE).round_ties_even() as i64;
        (self.program, self.velocity) = (None, None);
        (self.prologue, self.skip) = (true, false);
        self.ties.clear();
    }

    pub fn token(&mut self, token: usize) {
        if self.prologue {
            match token {
                TIE => {
                    self.prologue = false;
                    self.velocity = None;
                    let ties = std::mem::take(&mut self.ties);
                    let (kept, ended) = std::mem::take(&mut self.open).into_iter().partition(|(key, _)| ties.contains(key));
                    self.open = kept;
                    let ended: Vec<_> = ended;
                    ended.into_iter().for_each(|(key, onset)| self.close(key, onset, self.seek));
                }
                SHIFT..PITCH => {
                    // No tie token: malformed, drop the rest of the chunk.
                    (self.prologue, self.skip) = (false, true);
                    self.close_all(self.seek);
                }
                PROGRAM..DRUM => self.program = Some((token - PROGRAM) as i32),
                PITCH..VELOCITY => if let Some(program) = self.program {
                    self.ties.push((program, (token - PITCH) as i32));
                },
                _ => (),
            }
            return;
        }
        if self.skip {
            return;
        }
        let time = self.tick as f64 / FRAME_RATE;
        let inside = self.next.is_none_or(|next| time < next);
        match token {
            SHIFT => (),
            SHIFT..PITCH => self.tick = (self.seek * FRAME_RATE).round_ties_even() as i64 + (token - SHIFT) as i64,
            PROGRAM..DRUM => self.program = Some((token - PROGRAM) as i32),
            TIE => (),
            VELOCITY..TIE => self.velocity = Some((token - VELOCITY) as i32),
            DRUM..COUNT if inside => self.close((DRUMS, (token - DRUM) as i32), time, time + SHORTEST),
            PITCH..VELOCITY if inside => if let (Some(program), Some(velocity)) = (self.program, self.velocity) {
                let key = (program, (token - PITCH) as i32);
                if let Some(at) = self.open.iter().position(|(open, _)| *open == key) {
                    let (_, onset) = self.open.remove(at);
                    self.close(key, onset, time);
                }
                if velocity > 0 {
                    self.open.push((key, time));
                }
            },
            _ => (),
        }
    }

    pub fn finish(&mut self) {
        if self.prologue {
            self.close_all(self.seek);
        }
        for (key, onset) in std::mem::take(&mut self.open) {
            self.close(key, onset, onset + SHORTEST);
        }
        self.prologue = false;
    }

    /// Tokens naming the notes still open, which start the next chunk.
    pub fn ties(&self) -> Vec<usize> {
        let mut keys: Vec<(i32, i32)> = self.open.iter().map(|(key, _)| *key).collect();
        keys.sort_unstable();
        let mut tokens = Vec::new();
        let mut program = None;
        for (p, pitch) in keys {
            if program != Some(p) {
                tokens.push(PROGRAM + p as usize);
                program = Some(p);
            }
            tokens.push(PITCH + pitch as usize);
        }
        tokens.push(TIE);
        tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_cross_chunk_boundaries_only_when_tied() {
        let mut t = Tracker::default();
        t.chunk(0., Some(5.));
        let play = |t: &mut Tracker, tokens: &[usize]| tokens.iter().for_each(|token| t.token(*token));
        play(&mut t, &[TIE, SHIFT + 10, PROGRAM + 33, VELOCITY + 1, PITCH + 40, PITCH + 45, DRUM + 36]);
        assert_eq!(t.ties(), [PROGRAM + 33, PITCH + 40, PITCH + 45, TIE]);
        t.chunk(5., None);
        play(&mut t, &[PROGRAM + 33, PITCH + 40, TIE, SHIFT + 50, PROGRAM + 33, VELOCITY, PITCH + 40]);
        t.finish();
        let found: Vec<_> = t.notes.iter().map(|n| (&*n.instrument, n.pitch, n.start, n.end)).collect();
        assert_eq!(found, [("drums", 36, 0.1, 0.11), ("electric_bass", 45, 0.1, 5.), ("electric_bass", 40, 0.1, 5.5)]);
    }

    #[test]
    fn a_chunk_without_tie_section_is_dropped() {
        let mut t = Tracker::default();
        t.chunk(0., Some(5.));
        for token in [TIE, SHIFT + 10, PROGRAM, VELOCITY + 1, PITCH + 60] {
            t.token(token);
        }
        t.chunk(5., None);
        for token in [SHIFT + 20, PROGRAM, VELOCITY + 1, PITCH + 62] {
            t.token(token);
        }
        t.finish();
        assert_eq!(t.notes, [Heard { instrument: "acoustic_piano".into(), pitch: 60, start: 0.1, end: 5. }]);
    }

    #[test]
    fn only_wanted_instruments_can_be_produced() {
        let only = allowed(&["electric_bass".to_owned()]);
        assert!(only[PROGRAM + 33] && !only[PROGRAM + 32] && !only[DRUM + 36] && only[PITCH + 40] && only[EOS]);
        let drums = allowed(&["drums".to_owned()]);
        assert!(drums[DRUM + 36] && !drums[PROGRAM + 128] && !drums[PROGRAM]);
        assert!(allowed(&[]).into_iter().all(|v| v));
    }
}
