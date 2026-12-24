//! Timing of a known text.  Follows the aligner of stable-ts (MIT).
use super::{Passage, RATE, Recognizer, SAMPLES, Tokenizer, silence::{self, Pause}, tokenizer::{decode, encode}, words::{self, CLOSING, Line, Piece, Word, ms}};
use anyhow::{Context, Result};

/// Tokens that are timed at once.
const TOKENS: usize = 100;
/// Longer words are usually wrong.
const LONGEST: f64 = 3.;
/// Pauses from this length on are skipped.
const SKIP: f64 = 5.;

struct Text {
    words: Vec<Piece>,
    /// Whether a line ends with the word.
    ends: Vec<bool>,
    lines: usize,
}
impl Text {
    fn new(text: &str, language: &str) -> Self {
        let clean = |line: &str| line.chars().map(|c| if c.is_whitespace() { ' ' } else { c }).collect::<String>();
        let lines: Vec<String> = text.lines().map(|l| format!(" {}", clean(l).trim())).filter(|l| l.len() > 1).collect();
        let words = words::written(&encode(&lines.concat()), language);
        let mut limits = lines.iter().scan(0, |sum, line| {
            *sum += line.len();
            Some(*sum)
        }).peekable();
        let mut at = 0;
        let ends = words.iter().map(|word| {
            at += word.text.len();
            if lines.len() == 1 {
                return word.text.ends_with(|c| CLOSING.contains(c));
            }
            limits.next_if(|limit| at >= *limit).is_some()
        }).collect();
        Self { words, ends, lines: lines.len() }
    }
}

/// A word that is timed again together with the words after it, and what was found before.
struct Again<'a> {
    words: Vec<Word>,
    passage: Passage<'a>,
}

/// Part of a word during which something is heard, in tenths.
fn heard(word: &Word, passage: &Passage) -> f64 {
    let Some(quiet) = &passage.quiet else { return 1. };
    let [from, to] = [word.start, word.end].map(|t| (((t - passage.start) * 50.) as usize).min(quiet.len()));
    let part = quiet.get(from..to).filter(|p| !p.is_empty()).map_or(0., |p| p.iter().filter(|q| **q).count() as f64 / p.len() as f64);
    ((1. - part) * 10.).round_ties_even() / 10.
}
fn is_better(new: (&Word, &Passage), old: (&Word, &Passage)) -> bool {
    let (p, q) = (new.0.probability, old.0.probability);
    q.powf(0.75) - p.powf(0.75) < 0.35 && heard(new.0, new.1) >= heard(old.0, old.1) || p >= q
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 { sorted[middle] } else { (sorted[middle - 1] + sorted[middle]) / 2. }
}

impl Recognizer {
    /// Times of words within `audio`, which starts at `offset` seconds.
    fn time(&mut self, audio: &[f32], offset: f64, words: &[Piece], ends: &[bool], after_gap: bool, language: usize) -> Result<Vec<Word>> {
        self.listen(audio)?;
        // An ellipsis before each line keeps its first word from starting too early.
        let padding = encode(" ...");
        let padded = ends.contains(&true);
        let mut groups: Vec<&[usize]> = Vec::new();
        let mut places = Vec::new();
        for (at, word) in words.iter().enumerate() {
            let starts = if at == 0 { after_gap } else { ends[at - 1] && !words[at - 1].tokens.ends_with(&padding) };
            if padded && starts && !word.tokens.starts_with(&padding) {
                groups.push(&padding);
            }
            places.push(groups.len());
            groups.push(&word.tokens);
        }
        let last = (audio.len() as f64 / RATE as f64 * 1e4).round_ties_even() / 1e4;
        let times = words::times(&mut self.network, language, &groups, audio.len())?;
        Ok(places.into_iter().zip(words).map(|(at, word)| {
            let (start, end, probability) = times[at];
            Word { text: word.text.clone(), start: ms(ms(start).min(last) + offset), end: ms(ms(end).min(last) + offset), probability }
        }).collect())
    }

    /// Time all lines of `text`.  Lines that could not be found have no length.
    /// `shortest` is the length from which a pause counts.
    pub fn align(&mut self, audio: &[f32], text: &str, language: &str, shortest: f64, error: f64, report: &mut dyn FnMut(f64, f64)) -> Result<Vec<Line>> {
        let token = self.language_token(language)?;
        let text = Text::new(text, language);
        let total = ms(audio.len() as f64 / RATE as f64);
        let mut pauses: Vec<Pause> = Vec::new();
        let mut found: Vec<Word> = Vec::new();
        let mut again: Option<Again> = None;
        // The next word and sample.
        let (mut at, mut seek) = (0, 0);
        while at < text.words.len() && seek < audio.len() {
            let mut passage = Passage::new(audio, seek, SAMPLES, &mut pauses, shortest);
            if let Some((start, end)) = passage.pauses.first() {
                if *start < passage.start + silence::SHORTEST && *end > passage.start - silence::SHORTEST + passage.audio.len() as f64 / RATE as f64 {
                    seek += passage.audio.len();
                    continue;
                }
            }
            let long: Vec<Pause> = passage.pauses.iter().copied().filter(|(start, end)| end - start >= SKIP).collect();
            if let Some((_, end)) = long.first().filter(|(start, _)| passage.start + silence::SHORTEST >= *start) {
                seek = (end * RATE as f64).round_ties_even() as usize;
                if seek as f64 + silence::SHORTEST * RATE as f64 > audio.len() as f64 {
                    break;
                }
                passage = Passage::new(audio, seek, SAMPLES, &mut pauses, shortest);
                if let Some((next, _)) = long.get(1) {
                    let count = ((next - end) * RATE as f64).round_ties_even() as usize;
                    passage.audio = &passage.audio[..count.min(passage.audio.len())];
                }
            }
            let mut count = 0;
            let mut tokens = 0;
            while let Some(word) = text.words.get(at + count) {
                tokens += word.tokens.len() + text.ends[at + count] as usize;
                if tokens > TOKENS && count > 0 {
                    break;
                }
                count += 1;
            }
            let range = at..at + count;
            let mut words = self.time(passage.audio, passage.start, &text.words[range.clone()], &text.ends[range.clone()], at == 0 || text.ends[at - 1], token)?;
            let (redo, position) = accepted(&words, &passage, range.end < text.words.len());
            let Some(redo) = redo else {
                // Nothing fits here: try the same words with later audio.
                again = None;
                seek = position.map_or(seek + passage.audio.len(), |t| (t * RATE as f64).round_ties_even() as usize);
                report(seek as f64 / RATE as f64, total);
                continue;
            };
            seek = (position.context("歌詞の時刻が不正です")? * RATE as f64).round_ties_even() as usize;
            report(seek as f64 / RATE as f64, total);
            if let Some(old) = again.take() {
                // The first words were timed before: keep the better times.
                let kept = if is_better((&words[0], &passage), (&old.words[0], &old.passage)) { 0 } else {
                    1 + words[1..].iter().zip(&old.words[1..]).take_while(|(new, old_word)| !is_better((new, &passage), (old_word, &old.passage)) && new.end >= old_word.end).count()
                };
                let kept = kept.min(redo);
                words[..kept].clone_from_slice(&old.words[..kept]);
            }
            at += redo;
            if redo < count {
                // The last good word is timed once more with the ones after it.
                at -= 1;
                again = Some(Again { words: words.split_off(redo - 1), passage: passage.clone() });
            }
            found.extend(words);
        }
        if let Some(old) = again {
            found.extend(old.words.into_iter().take(1));
            at += 1;
        }
        found.extend(text.words[at.min(text.words.len())..].iter().map(|w| Word { text: w.text.clone(), start: total, end: total, probability: 0. }));
        let mut lines = vec![Line::new()];
        for (word, ends) in found.into_iter().zip(&text.ends) {
            lines.last_mut().expect("never empty").push(word);
            if *ends && text.lines > 1 {
                lines.push(Line::new());
            }
        }
        lines.retain(|line| !line.is_empty());
        words::order(&mut lines);
        let pauses = silence::merged(pauses);
        lines.iter_mut().for_each(|line| silence::suppress(line, &pauses, error));
        Ok(lines)
    }

    /// Time words of lines whose approximate times (start, end) are known.
    pub fn align_within(&mut self, audio: &[f32], lines: &[(f64, f64, &str)], language: &str, error: f64, report: &mut dyn FnMut(f64, f64)) -> Result<Vec<Line>> {
        let token = self.language_token(language)?;
        let mut pauses = Vec::new();
        let mut found = Vec::new();
        for (start, end, text) in lines {
            let (start, end) = (ms(*start), ms(*end));
            let seek = (start * RATE as f64).round_ties_even() as usize;
            let count = ((end - start) * RATE as f64).round_ties_even() as usize;
            if count == 0 || seek >= audio.len() {
                found.push(Line::new());
                continue;
            }
            let passage = Passage::new(audio, seek, count, &mut pauses, 0.);
            let words = words::written(&encode(text), language);
            found.push(self.time(passage.audio, start, &words, &vec![false; words.len()], false, token)?);
            report(end, ms(audio.len() as f64 / RATE as f64));
        }
        let pauses = silence::merged(pauses);
        found.iter_mut().for_each(|line| silence::suppress(line, &pauses, error));
        Ok(found)
    }
}

/// How many of the timed words are plausible (None: none of them, time all again), and the
/// time at which to go on.
fn accepted(words: &[Word], passage: &Passage, more: bool) -> (Option<usize>, Option<f64>) {
    let lengths: Vec<f64> = words.iter().map(|w| ms(w.end - w.start)).collect();
    let mut with_length: Vec<usize> = (0..words.len()).filter(|i| lengths[*i] > 0.).collect();
    let (Some(first), Some(last)) = (with_length.first().copied(), with_length.last().copied()) else { return (None, None) };
    // A word at the end of the passage may be cut off.
    if more && with_length.len() > 1 && words[last].end >= (passage.start + passage.audio.len() as f64 / RATE as f64).floor() {
        with_length.pop();
    }
    let mut count = with_length[with_length.len() - 1] + 1;
    let typical = median(&lengths[..count]);
    let most = match ms(typical * 2.) {
        0. => LONGEST,
        most => most.min(LONGEST),
    };
    if lengths[first] > LONGEST {
        let start = ms((words[first].end - (typical.min(LONGEST) * first as f64 + most)).max(words[first].start));
        if start > passage.start {
            return (None, Some(start));
        }
    }
    if let Some(at) = (first + 1..count).find(|i| lengths[*i] > LONGEST) {
        count = at;
    }
    (Some(count), Some(words[count - 1].end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_kept_apart() {
        let text = Text::new("夜空に星が\n\n 光る ", "ja");
        assert_eq!(text.words.iter().map(|w| &*w.text).collect::<String>(), " 夜空に星が 光る");
        assert_eq!((text.lines, text.ends.iter().filter(|e| **e).count(), text.ends.last()), (2, 2, Some(&true)));
        let text = Text::new("Hello, my friend. Good night", "en");
        assert_eq!(text.ends, [true, false, true, false, false]);
        assert_eq!(decode(&text.words[0].tokens), " Hello,");
        let _ = Tokenizer::END;
    }
}
