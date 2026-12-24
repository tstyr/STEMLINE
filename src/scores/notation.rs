//! From notes in seconds to bars of written notes: grid, voices, rests, ties, tuplets and beams.
use super::spelling::{self, Pitch};
use crate::model::{articulation, lyrics::LyricLine, music::Note, timeline::BeatMap};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Ticks per quarter note.  Every grid, bar and tuplet unit is a whole number of them.
pub const BEAT: i64 = 96;
/// The shortest note value, a 128th note.
pub const SHORTEST: i64 = BEAT / 32;

/// A note value: its length without dots, and the number of dots.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Figure {
    pub length: i64,
    pub dots: u32,
}
impl Figure {
    fn total(self) -> i64 {
        self.length * 2 - (self.length >> self.dots)
    }
    /// The one figure for a length, if there is one.
    fn exact(length: i64) -> Option<Self> {
        (0..=4).find_map(|dots| {
            let (whole, rest) = ((length << dots) / ((2 << dots) - 1), (length << dots) % ((2 << dots) - 1));
            (rest == 0 && whole % SHORTEST == 0 && (whole / SHORTEST).count_ones() == 1).then_some(Self { length: whole, dots })
        })
    }
    /// The longest figure without dots below a length.
    fn below(length: i64) -> Self {
        Self { length: SHORTEST << ((length - 1) / SHORTEST).ilog2(), dots: 0 }
    }
}
/// `actual` notes in the time of `normal` notes of the length `unit`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuplet {
    pub actual: i64,
    pub normal: i64,
    pub unit: i64,
}
/// Notation of a length: figures tied together, or a single one within a tuplet.
#[derive(Debug, PartialEq)]
pub struct Written {
    pub figures: Vec<Figure>,
    pub tuplet: Option<Tuplet>,
}
pub fn written(length: i64) -> Written {
    if let Some(figure) = Figure::exact(length) {
        return Written { figures: vec![figure], tuplet: None };
    }
    if length % SHORTEST == 0 {
        let mut figures = vec![Figure::below(length)];
        let mut rest = length - figures[0].length;
        loop {
            if let Some(last) = Figure::exact(rest) {
                figures.push(last);
                return Written { figures, tuplet: None };
            }
            figures.push(Figure::below(rest));
            rest -= Figure::below(rest).length;
        }
    }
    // The ratio of the tuplet lies between 1 and 2.
    let common = crate::dsp::resample::gcd(BEAT as usize, length as usize) as i64;
    let (mut actual, mut normal) = (BEAT / common, length / common);
    while actual < normal {
        if normal % 2 == 0 { normal /= 2 } else { actual *= 2 }
    }
    while actual > 2 * normal {
        if actual % 2 == 0 { actual /= 2 } else { normal *= 2 }
    }
    let figure = Figure { length: length * actual / normal, dots: 0 };
    let unit = if actual == 3 { figure } else { Figure::below(length / normal) };
    Written { figures: vec![figure], tuplet: Some(Tuplet { actual, normal, unit: unit.length }) }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Sound {
    /// Rests that only complete a bar are not printed.
    Rest { hidden: bool },
    Pitches(Vec<Pitch>),
    /// A number of drums struck together.
    Drums(usize),
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Beam {
    Begin,
    Continue,
    End,
    ForwardHook,
    BackwardHook,
}
/// A note, chord or rest; times are ticks from the start of the bar.
#[derive(Clone, Debug)]
pub struct Item {
    pub at: i64,
    pub length: i64,
    pub sound: Sound,
    /// Tied to the notes before and after.
    pub tie: (bool, bool),
    pub lyric: Option<String>,
    /// Whether a tuplet bracket starts or stops here.
    pub bracket: (bool, bool),
    pub beams: Vec<Beam>,
    /// Pitches with a written accidental.
    pub accidentals: Vec<Pitch>,
}
impl Item {
    fn new(at: i64, end: i64, sound: Sound) -> Self {
        Self { at, length: end - at, sound, tie: (false, false), lyric: None, bracket: (false, false), beams: Vec::new(), accidentals: Vec::new() }
    }
    fn end(&self) -> i64 {
        self.at + self.length
    }
    pub fn is_rest(&self) -> bool {
        matches!(self.sound, Sound::Rest { .. })
    }
    fn tuplet(&self) -> Option<Tuplet> {
        written(self.length).tuplet
    }
    /// Shorten to `length` and return the remainder, tied to this note.
    fn split(&mut self, length: i64) -> Self {
        let sounds = !self.is_rest();
        let rest = Self { at: self.at + length, length: self.length - length, tie: (sounds, self.tie.1), lyric: None, ..self.clone() };
        (self.length, self.tie.1) = (length, sounds);
        rest
    }
}

pub enum Sign {
    Words(&'static str),
    Tempo(f64),
}
pub struct Mark {
    pub at: f64,
    pub sign: Sign,
}
pub struct Voice {
    /// Counts from 1; missing if the bar has a single voice.
    pub number: Option<usize>,
    pub items: Vec<Item>,
}
#[derive(Default)]
pub struct Bar {
    pub marks: Vec<Mark>,
    pub voices: Vec<Voice>,
}

pub struct Layout<'a> {
    pub map: &'a BeatMap,
    pub numerator: i64,
    pub denominator: i64,
    /// Steps per quarter note.
    pub grid: i64,
}
impl Layout<'_> {
    pub fn bar(&self) -> i64 {
        self.numerator * 4 * BEAT / self.denominator
    }
    /// Lengths of the beats, over which beams do not reach.
    fn beats(&self) -> Vec<i64> {
        let unit = 4 * BEAT / self.denominator;
        if self.denominator <= 4 {
            return vec![unit; self.numerator as usize];
        }
        let (size, count) = if self.numerator % 3 == 0 { (3, self.numerator / 3) } else { (2, (self.numerator / 2).max(1)) };
        let mut beats = vec![size * unit; count as usize];
        beats[count as usize - 1] += self.bar() - size * unit * count;
        beats
    }

    /// The bars of one part; `lyrics` are attached to the notes at which their lines start.
    pub fn bars(&self, notes: &[&Note], lyrics: &[LyricLine]) -> Vec<Bar> {
        let (step, bar) = (BEAT / self.grid, self.bar());
        let snap = |seconds: f64| (self.map.to_beats(seconds) * self.grid as f64).round_ties_even() as i64 * step;
        let mut chords: BTreeMap<(i64, i64), Vec<&Note>> = BTreeMap::new();
        for note in notes {
            let start = snap(note.start).max(0);
            chords.entry((start, snap(note.end).max(start + step))).or_default().push(note);
        }
        let (mut items, mut marks) = (Vec::new(), Vec::new());
        for ((start, end), chord) in chords {
            let labels: BTreeSet<&str> = chord.iter().filter_map(|n| n.articulation.as_ref()).map(|a| articulation::label(&a.kind)).collect();
            marks.extend(labels.into_iter().map(|label| Mark { at: start as f64, sign: Sign::Words(label) }));
            let drums = chord[0].instrument == "drums";
            let sound = if drums { Sound::Drums(chord.len()) } else { Sound::Pitches(spelling::chord(&chord.iter().map(|n| n.pitch).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>())) };
            let first = chord.iter().map(|n| n.start).fold(f64::MAX, f64::min);
            let lyric = lyrics.iter().find(|l| (l.start - first).abs() < 0.3).map(|l| l.text.clone());
            items.push(Item { lyric, ..Item::new(start, end, sound) });
        }
        let last_note = items.iter().map(Item::end).max().unwrap_or(0);
        for (time, bpm) in self.map.times.iter().zip(&self.map.bpms) {
            let at = self.map.to_beats(*time) * BEAT as f64;
            marks.push(Mark { at: if (at - at.round()).abs() < 1e-5 { at.round() } else { at }, sign: Sign::Tempo(*bpm) });
        }
        // Tempo changes divide rests like notes do if they lie on the grid.
        let stops: Vec<i64> = marks.iter().filter(|m| matches!(m.sign, Sign::Tempo(_)) && m.at % step as f64 == 0.).map(|m| m.at as i64).collect();
        let last_mark = marks.last().map_or(0., |m| m.at);
        let count = ((last_mark.max(last_note as f64) / bar as f64).ceil() as usize).max(1);

        let mut voices = voices(items);
        let several = voices.len() > 1;
        if several {
            let end = stops.iter().copied().fold(last_note, i64::max);
            voices.iter_mut().for_each(|voice| fill(voice, end, false, &[]));
        }
        let mut bars: Vec<Bar> = (0..count).map(|_| Bar::default()).collect();
        for (i, voice) in voices.into_iter().enumerate() {
            for (bar, items) in bars.iter_mut().zip(divide(voice, bar, count)) {
                if !several || !items.is_empty() {
                    bar.voices.push(Voice { number: several.then_some(i + 1), items });
                }
            }
        }
        marks.sort_by(|a, b| a.at.total_cmp(&b.at).then(matches!(a.sign, Sign::Tempo(_)).cmp(&matches!(b.sign, Sign::Tempo(_)))));
        for mark in marks {
            let index = (mark.at / bar as f64) as usize;
            if let Some(found) = bars.get_mut(index) {
                found.marks.push(Mark { at: mark.at - (index as i64 * bar) as f64, ..mark });
            }
        }
        for (i, content) in bars.iter_mut().enumerate() {
            if content.voices.is_empty() {
                content.voices.push(Voice { number: None, items: Vec::new() });
            }
            if let [only] = &mut content.voices[..] {
                only.number = None;
            }
            for voice in &mut content.voices {
                let stops: Vec<i64> = stops.iter().filter(|_| voice.number.is_none()).map(|s| s - i as i64 * bar).collect();
                complete_tuplets(&mut voice.items, |_| true);
                join_tuplets(&mut voice.items);
                fill(&mut voice.items, bar, true, &stops);
                // The new rests may complete tuplets; notes that need a single plain figure now keep it.
                complete_tuplets(&mut voice.items, |item| item.sound == Sound::Rest { hidden: true } || item.tuplet().is_some() || written(item.length).figures.len() > 1);
                join_tuplets(&mut voice.items);
                voice.items = std::mem::take(&mut voice.items).into_iter().flat_map(|item| figures(item, bar)).collect();
                add_brackets(&mut voice.items);
                add_beams(&mut voice.items, &self.beats());
            }
            add_accidentals(content);
        }
        bars
    }
}

/// Distribute notes in playing order so that no voice has overlapping notes.
fn voices(items: Vec<Item>) -> Vec<Vec<Item>> {
    let mut voices: Vec<Vec<Item>> = Vec::new();
    for item in items {
        match voices.iter_mut().find(|v| v.last().is_none_or(|last| last.end() <= item.at)) {
            Some(voice) => voice.push(item),
            None => voices.push(vec![item]),
        }
    }
    voices
}
/// Close all gaps up to `end` with rests, which are divided at `stops`.
fn fill(items: &mut Vec<Item>, end: i64, hidden: bool, stops: &[i64]) {
    let mut out = Vec::new();
    let mut time = 0;
    let rest = |out: &mut Vec<Item>, mut from: i64, to: i64| {
        for next in stops.iter().copied().filter(|s| from < *s && *s < to).chain([to]).collect::<Vec<_>>() {
            if next > from {
                out.push(Item::new(from, next, Sound::Rest { hidden }));
            }
            from = next;
        }
    };
    for item in items.drain(..) {
        rest(&mut out, time, item.at);
        time = item.end();
        out.push(item);
    }
    rest(&mut out, time, end);
    *items = out;
}
/// Cut a voice at the bar lines.
fn divide(items: Vec<Item>, bar: i64, count: usize) -> Vec<Vec<Item>> {
    let mut bars = vec![Vec::new(); count];
    for mut item in items {
        let mut index = item.at / bar;
        item.at -= index * bar;
        while item.end() > bar {
            let mut rest = item.split(bar - item.at);
            rest.at = 0;
            bars[index as usize].push(std::mem::replace(&mut item, rest));
            index += 1;
        }
        bars[index as usize].push(item);
    }
    bars
}
/// Split the note after an unfinished tuplet where the tuplet is complete, if it is `divisible`.
fn complete_tuplets(items: &mut Vec<Item>, divisible: impl Fn(&Item) -> bool) {
    let mut open: Option<(Tuplet, i64)> = None;
    let mut remainders = vec![false; items.len()];
    let mut i = 0;
    while i < items.len() {
        if !remainders[i] {
            open = match (items[i].tuplet(), open) {
                (Some(tuplet), None) => Some((tuplet, items[i].length)),
                (Some(tuplet), Some((known, sum))) if tuplet == known => Some((tuplet, sum + items[i].length)),
                _ => None,
            };
        }
        if let Some((tuplet, sum)) = open.filter(|_| !remainders[i]) {
            let missing = tuplet.normal * tuplet.unit - sum;
            let end = items[i].end();
            if missing == 0 {
                open = None;
            } else if let Some(next) = items.get_mut(i + 1).filter(|next| next.at == end && 0 < missing && missing < next.length && divisible(next)) {
                let rest = next.split(missing);
                items.insert(i + 2, rest);
                remainders.insert(i + 2, true);
            }
        }
        i += 1;
    }
}
/// Write tied notes or rests that fill a whole tuplet as one.
fn join_tuplets(items: &mut Vec<Item>) {
    let mut out: Vec<Item> = Vec::new();
    // Tuplet, length so far and first member.
    let mut open: Option<(Tuplet, i64, usize)> = None;
    for item in items.drain(..) {
        let tuplet = item.tuplet().filter(|_| item.is_rest() || item.tie != (false, false));
        let follows = out.last().is_some_and(|last| last.end() == item.at && if item.is_rest() { last.is_rest() } else { item.tie.0 && last.tie.1 && last.sound == item.sound });
        open = match (tuplet, open) {
            (Some(tuplet), Some((known, sum, first))) if tuplet == known && follows => Some((tuplet, sum + item.length, first)),
            (Some(tuplet), _) => Some((tuplet, item.length, out.len())),
            _ => None,
        };
        out.push(item);
        if let Some((_, sum, first)) = open.filter(|(tuplet, sum, _)| *sum == tuplet.normal * tuplet.unit) {
            let tie = out.pop().map_or((false, false), |last| last.tie);
            out.truncate(first + 1);
            (out[first].length, out[first].tie.1) = (sum, tie.1);
            open = None;
        }
    }
    *items = out;
}
/// One item per figure, tied together.  A rest for a whole bar needs no figure.
fn figures(mut item: Item, bar: i64) -> Vec<Item> {
    let mut out = Vec::new();
    if !(item.is_rest() && item.length == bar) {
        for figure in written(item.length).figures.iter().rev().skip(1).rev() {
            let rest = item.split(figure.total());
            out.push(std::mem::replace(&mut item, rest));
        }
    }
    out.push(item);
    out
}
fn add_brackets(items: &mut [Item]) {
    let mut open: Option<(i64, i64)> = None;
    for i in 0..items.len() {
        let Some(tuplet) = items[i].tuplet() else { continue };
        let ends = items.get(i + 1).is_none_or(|next| next.tuplet().is_none());
        let starts = open.is_none();
        let (target, sum) = open.unwrap_or((tuplet.normal * tuplet.unit, 0));
        let sum = sum + items[i].length;
        let stops = ends || !starts && sum >= target;
        items[i].bracket = (starts, stops);
        open = (!stops).then_some((target, sum));
    }
}
/// Join eighth and shorter notes within a beat.
fn add_beams(items: &mut [Item], beats: &[i64]) {
    let beat = |time: i64| beats.iter().scan(0, |end, length| { *end += length; Some(*end) }).take_while(|end| *end <= time).count();
    // An eighth note has one beam, a sixteenth two.
    let count = |item: &Item| match &written(item.length).figures[..] {
        [figure] if !item.is_rest() => (BEAT / figure.length).checked_ilog2().unwrap_or(0) as usize,
        _ => 0,
    };
    let counts: Vec<usize> = items.iter().map(count).collect();
    let mut first = 0;
    while first < items.len() {
        let mut last = first;
        while last + 1 < items.len() && counts[last] > 0 && counts[last + 1] > 0 && beat(items[last + 1].at) == beat(items[first].at) {
            last += 1;
        }
        for i in (first..=last).filter(|_| last > first) {
            items[i].beams = (1..=counts[i]).map(|level| match (i > first && counts[i - 1] >= level, i < last && counts[i + 1] >= level) {
                (false, true) => Beam::Begin,
                (true, true) => Beam::Continue,
                (true, false) => Beam::End,
                (false, false) if i == first => Beam::ForwardHook,
                (false, false) => Beam::BackwardHook,
            }).collect();
        }
        first = last + 1;
    }
}

/// An accidental holds for its line until the end of the bar, in all voices.
fn add_accidentals(bar: &mut Bar) {
    let mut items: Vec<&mut Item> = bar.voices.iter_mut().flat_map(|v| &mut v.items).collect();
    items.sort_by_key(|item| item.at);
    let mut state: HashMap<(usize, i64), i64> = HashMap::new();
    for item in items {
        let Sound::Pitches(pitches) = &item.sound else { continue };
        if item.tie.0 {
            continue;
        }
        for pitch in pitches {
            let before = state.insert((pitch.step, pitch.octave), pitch.alter).unwrap_or(0);
            let ambiguous = pitches.iter().any(|p| (p.step, p.octave) == (pitch.step, pitch.octave) && p.alter != pitch.alter);
            if before != pitch.alter || ambiguous {
                item.accidentals.push(*pitch);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(length: i64) -> String {
        let Written { figures, tuplet } = written(length);
        let names = figures.iter().map(|f| format!("{}{}", 4 * BEAT / f.length, ".".repeat(f.dots as usize))).collect::<Vec<_>>().join("+");
        names + &tuplet.map_or(String::new(), |t| format!(" {}:{} of {}", t.actual, t.normal, 4 * BEAT / t.unit))
    }

    #[test]
    fn lengths_are_written_as_usual() {
        let quarters = |n: i64, d: i64| text(n * BEAT / d);
        for (value, expected) in [((1, 1), "4"), ((3, 2), "4."), ((7, 4), "4.."), ((5, 4), "4+16"), ((13, 8), "4+8+32"), ((1, 3), "8 3:2 of 8"), ((2, 3), "4 3:2 of 4"), ((1, 6), "16 3:2 of 16"),
            ((5, 6), "4 6:5 of 32"), ((5, 3), "2 6:5 of 16"), ((7, 3), "1 12:7 of 16"), ((17, 6), "1 24:17 of 32")] {
            assert_eq!(quarters(value.0, value.1), expected);
        }
    }

    #[test]
    fn notes_after_a_triplet_are_split_at_its_end() {
        let note = |at: i64, end: i64| Item::new(at, end, Sound::Pitches(vec![Pitch::new(60)]));
        let mut items = vec![note(0, 32), note(32, 160)];
        complete_tuplets(&mut items, |_| true);
        assert_eq!(items.iter().map(|i| (i.at, i.length, i.tie)).collect::<Vec<_>>(), [(0, 32, (false, false)), (32, 64, (false, true)), (96, 64, (true, false))]);
        add_brackets(&mut items[..2]);
        assert_eq!((items[0].bracket, items[1].bracket), ((true, false), (false, true)));
    }

    #[test]
    fn beams_stay_within_beats_and_hooks_point_inwards() {
        let mut items: Vec<Item> = [(0, 72), (72, 96), (96, 144), (144, 168), (168, 192)].iter().map(|(a, b)| Item::new(*a, *b, Sound::Drums(1))).collect();
        add_beams(&mut items, &[BEAT; 4]);
        use Beam::*;
        assert_eq!(items.iter().map(|i| i.beams.clone()).collect::<Vec<_>>(), [vec![Begin], vec![End, BackwardHook], vec![Begin], vec![Continue, Begin], vec![End, End]]);
    }

    #[test]
    fn accidentals_hold_for_the_bar() {
        let note = |at: i64, pitch: i64| Item::new(at, at + 48, Sound::Pitches(vec![Pitch::new(pitch)]));
        let mut bar = Bar { marks: Vec::new(), voices: vec![Voice { number: None, items: vec![note(0, 60), note(48, 61), note(96, 61), note(144, 60), note(192, 73)] }] };
        add_accidentals(&mut bar);
        assert_eq!(bar.voices[0].items.iter().map(|i| i.accidentals.len()).collect::<Vec<_>>(), [0, 1, 0, 1, 1]);
    }
}
