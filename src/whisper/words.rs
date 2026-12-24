//! Words with times: how tokens form words, when each word is sung, and how words form lines.
//! Follows Whisper's word timing and the default regrouping of stable-ts (both MIT).
use super::{Tokenizer, network::{Network, STEPS}, tokenizer::decode};
use anyhow::Result;
use rayon::prelude::*;

pub const OPENING: &str = "\"'“¿([{-「";
pub const CLOSING: &str = "\"'.。,，!！?？:：”)]}、」";

#[derive(Clone, Debug, Default)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub probability: f64,
}
impl Word {
    fn length(&self) -> f64 {
        ms(self.end - self.start)
    }
}
pub type Line = Vec<Word>;

/// Round to milliseconds.
pub fn ms(seconds: f64) -> f64 {
    (seconds * 1000.).round_ties_even() / 1000.
}

pub fn has_spaces(language: &str) -> bool {
    !["zh", "ja", "th", "lo", "my"].contains(&language)
}

/// Text and tokens of a word.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    pub text: String,
    pub tokens: Vec<usize>,
}

/// Split tokens where complete characters end, and join parts that `joins` to the word before.
fn split(tokens: &[usize], joins: impl Fn(&str) -> bool) -> Vec<Piece> {
    let text = decode(tokens);
    let mut rest = &*text;
    let mut words: Vec<Piece> = Vec::new();
    let mut open = Vec::new();
    for token in tokens {
        open.push(*token);
        let part = decode(&open);
        if let Some(after) = rest.strip_prefix(&*part) {
            rest = after;
            let tokens = std::mem::take(&mut open);
            match words.last_mut().filter(|_| joins(&part)) {
                Some(word) => {
                    word.text += &part;
                    word.tokens.extend(tokens);
                }
                None => words.push(Piece { text: part, tokens }),
            }
        }
    }
    if !open.is_empty() {
        words.push(Piece { text: rest.to_owned(), tokens: open });
    }
    words
}

/// Words of recognized tokens.
pub fn recognized(tokens: &[usize], language: &str) -> Vec<Piece> {
    let spaces = has_spaces(language);
    split(tokens, |part| spaces && !part.starts_with(' ') && !"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".contains(part.trim()))
}

/// Words of a given text, with punctuation attached to them.
pub fn written(tokens: &[usize], language: &str) -> Vec<Piece> {
    let spaces = has_spaces(language);
    let mut words = split(tokens, |part| spaces && !part.starts_with(' '));
    for at in (0..words.len()).rev() {
        if words.len() < 2 || at >= words.len() {
            continue;
        }
        if at + 1 < words.len() && words[at].text.starts_with(' ') && OPENING.contains(words[at].text.trim()) {
            let mut word = words.remove(at);
            word.text += &words[at].text;
            word.tokens.append(&mut words[at].tokens);
            words[at] = word;
        }
        if at > 0 && !words[at].text.ends_with(' ') && CLOSING.contains(&*words[at].text) {
            let word = words.remove(at);
            words[at - 1].text += &word.text;
            words[at - 1].tokens.extend(word.tokens);
        }
    }
    words
}

/// Median over seven neighbours with mirrored edges.
fn smooth(row: &mut [f32]) {
    let last = row.len() as isize - 1;
    if last < 3 {
        return;
    }
    let old = row.to_vec();
    for (at, out) in row.iter_mut().enumerate() {
        let mut near: [f32; 7] = std::array::from_fn(|k| {
            let i = at as isize + k as isize - 3;
            old[if i < 0 { -i } else if i > last { 2 * last - i } else { i } as usize]
        });
        near.sort_unstable_by(f32::total_cmp);
        *out = near[3];
    }
}

/// The step at which each row begins on the cheapest monotonic path through `cost`.
fn path(cost: &[f32], rows: usize, steps: usize) -> Vec<usize> {
    let width = steps + 1;
    let mut total = vec![f32::INFINITY; (rows + 1) * width];
    let mut trace = vec![0u8; (rows + 1) * width];
    total[0] = 0.;
    for i in 1..=rows {
        for j in 1..=steps {
            let (both, down, right) = (total[(i - 1) * width + j - 1], total[(i - 1) * width + j], total[i * width + j - 1]);
            let (best, from) = if both < down && both < right { (both, 0) } else if down < both && down < right { (down, 1) } else { (right, 2) };
            total[i * width + j] = (cost[(i - 1) * steps + j - 1] as f64 + best as f64) as f32;
            trace[i * width + j] = from;
        }
    }
    let mut starts = vec![0; rows];
    let (mut i, mut j) = (rows, steps);
    while i > 0 || j > 0 {
        if i > 0 {
            starts[i - 1] = j.saturating_sub(1);
        }
        match if i == 0 { 2 } else if j == 0 { 1 } else { trace[i * width + j] } {
            0 => (i, j) = (i - 1, j - 1),
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    starts
}

/// Start, end and probability of each group of tokens within the audio the network listens to,
/// of which the first `samples` are real.
pub fn times(network: &mut Network, language: usize, groups: &[&[usize]], samples: usize) -> Result<Vec<(f64, f64, f64)>> {
    let t = Tokenizer::new(network.config.vocabulary);
    let mut tokens = vec![Tokenizer::START, language, t.transcribe(), t.no_timestamps()];
    groups.iter().for_each(|group| tokens.extend(*group));
    tokens.push(Tokenizer::END);
    let (chances, scores) = network.timing(&tokens)?;
    let rows = tokens.len() - 4;
    let steps = ((samples as f64 / 320.).round_ties_even() as usize).clamp(1, STEPS);
    let maps: Vec<Vec<f32>> = scores.par_chunks_exact(tokens.len() * STEPS).map(|head| {
        // Rows from the last start token on: each one looks for the token after it.
        let mut map: Vec<f32> = head[3 * STEPS..(3 + rows) * STEPS].chunks_exact(STEPS).flat_map(|row| {
            let row = &row[..steps];
            let top = row.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
            let sum: f32 = row.iter().map(|v| (v - top).exp()).sum();
            row.iter().map(move |v| (v - top).exp() / sum)
        }).collect();
        for step in 0..steps {
            let column = || map.iter().skip(step).step_by(steps).map(|v| *v as f64);
            let mean = column().sum::<f64>() / rows as f64;
            let deviation = (column().map(|v| (v - mean).powi(2)).sum::<f64>() / rows as f64).sqrt();
            map.iter_mut().skip(step).step_by(steps).for_each(|v| *v = ((*v as f64 - mean) / deviation) as f32);
        }
        map.chunks_exact_mut(steps).for_each(smooth);
        map
    }).collect();
    let cost: Vec<f32> = (0..rows * steps).map(|i| -(maps.iter().map(|m| m[i]).sum::<f32>() / maps.len() as f32)).collect();
    let starts = path(&cost, rows, steps);
    let mut at = 0;
    Ok(groups.iter().map(|group| {
        let from = at;
        at += group.len();
        let sum: f64 = chances[4 + from..4 + at].iter().map(|v| *v as f64).sum();
        (starts[from] as f64 / 50., starts[at] as f64 / 50., sum / group.len().max(1) as f64)
    }).collect())
}

fn letters(line: &[Word]) -> usize {
    line.iter().map(|w| w.text.chars().count()).sum()
}

/// Shorten first and last words that are far longer than the others of their line.
fn clamp(lines: &mut [Line]) {
    for line in lines.iter_mut().filter(|line| line.len() > 1) {
        let mut lengths: Vec<f64> = line.iter().map(Word::length).collect();
        lengths.sort_by(f64::total_cmp);
        let most = 2.5 * lengths[lengths.len() / 2];
        if most <= 0. {
            continue;
        }
        let last = line.len() - 1;
        if line[0].length() > most {
            line[0].start = ms(line[0].end - most);
        }
        if line[last].length() > most {
            line[last].end = ms(line[last].start + most);
        }
    }
}

/// Cut each line after the words at the positions that `cuts` returns.  A period after an
/// initial or a number does not end a sentence.
fn cut(lines: Vec<Line>, cuts: impl Fn(&[Word]) -> Vec<usize>) -> Vec<Line> {
    lines.into_iter().flat_map(|mut line| {
        let mut at: Vec<usize> = cuts(&line).into_iter().filter(|i| {
            let word = line[*i].text.trim();
            let is_mark = |c: char| c.is_ascii_uppercase() || c.is_ascii_digit();
            !(line[*i].text.ends_with('.') && word.starts_with(is_mark) && word.chars().filter(|c| *c != '.' && !is_mark(*c)).count() < 3)
        }).collect();
        at.sort_unstable();
        at.dedup();
        let mut parts: Vec<Line> = at.into_iter().rev().map(|i| line.split_off(i + 1)).collect();
        parts.push(line);
        parts.reverse();
        parts.into_iter().filter(|p| !p.is_empty())
    }).collect()
}

/// Positions of words that end with one of `ends`, or stand before one that starts with it, and
/// of words that end with `mark` before a space.
fn breaks(line: &[Word], ends: &[&str], mark: &str) -> Vec<usize> {
    let mut found = Vec::new();
    for at in 0..line.len().saturating_sub(1) {
        for end in ends {
            if line[at].text.ends_with(end) {
                found.push(at);
            } else if at > 0 && line[at].text.starts_with(end) {
                found.push(at - 1);
            }
        }
        if line[at].text.ends_with(mark) && line[at + 1].text.starts_with(' ') {
            found.push(at);
        }
    }
    found
}

/// Form lines at the ends of sentences, at pauses, and where lines are too long.
pub fn regroup(mut lines: Vec<Line>) -> Vec<Line> {
    clamp(&mut lines);
    lines = cut(lines, |line| breaks(line, &["。", "?", "？"], "."));
    lines = cut(lines, |line| (1..line.len()).filter(|i| line[*i].start - line[i - 1].end > 0.5).map(|i| i - 1).collect());
    lines = cut(lines, |line| if letters(line) >= 50 { breaks(line, &["，"], ",") } else { Vec::new() });
    lines = cut(lines, |line| {
        let count = letters(line);
        if count <= 70 || line.len() < 2 {
            return Vec::new();
        }
        let parts = count.div_ceil(70);
        let sums: Vec<f64> = line[..line.len() - 1].iter().scan(0, |sum, w| {
            *sum += w.text.chars().count();
            Some(*sum as f64)
        }).collect();
        (1..parts).map(|part| {
            let wanted = part as f64 * (count as f64 / parts as f64);
            (0..sums.len()).min_by(|a, b| (sums[*a] - wanted).abs().total_cmp(&(sums[*b] - wanted).abs())).unwrap_or(0)
        }).collect()
    });
    clamp(&mut lines);
    lines
}

/// No word starts before the one before it ends.
pub fn order(lines: &mut [Line]) {
    let mut last = 0.;
    for word in lines.iter_mut().flatten() {
        word.start = word.start.max(last);
        word.end = word.end.max(word.start);
        last = word.end;
    }
}
