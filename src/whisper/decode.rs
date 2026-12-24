//! Writing text for the 30 seconds the network listens to.
//! Follows the decoding rules of Whisper (MIT).
use super::{Tokenizer, network::Network, tokenizer::decode};
use crate::dsp::mt19937::PythonRandom;
use anyhow::Result;
use rayon::prelude::*;
use std::io::Write;

const END: usize = Tokenizer::END;
/// Longest text of one passage, in tokens.
const LONGEST: usize = 224;
/// Texts that are followed side by side in the thorough mode.
const BEAMS: usize = 5;
const SAMPLES: usize = 3;

pub struct Decoded {
    pub tokens: Vec<usize>,
    /// Average logarithm of the token probabilities.
    pub likelihood: f64,
    /// Probability that nobody speaks.
    pub silence: f64,
}

/// How many times smaller the text gets by compression; loops compress well.
fn repetition(text: &str) -> f64 {
    let mut packed = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    let size = packed.write_all(text.as_bytes()).and_then(|_| packed.finish()).map_or(1, |v| v.len());
    text.len() as f64 / size as f64
}

fn total(logits: &[f32]) -> f64 {
    let top = logits.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
    if top == f32::NEG_INFINITY { f64::NEG_INFINITY } else { top as f64 + (logits.iter().map(|v| (v - top).exp() as f64).sum::<f64>()).ln() }
}

struct Rules {
    suppressed: Vec<usize>,
    times: usize,
    no_times: usize,
}
impl Rules {
    fn new(t: &Tokenizer) -> Self {
        Self { suppressed: t.suppressed(), times: t.times(), no_times: t.no_timestamps() }
    }
    /// Exclude tokens that must not follow `text`, and return logarithmic probabilities.
    fn apply(&self, logits: &mut [f32], text: &[usize]) {
        const NEVER: f32 = f32::NEG_INFINITY;
        let times = self.times;
        self.suppressed.iter().for_each(|t| logits[*t] = NEVER);
        logits[self.no_times] = NEVER;
        let is_time = |back: usize| text.len().checked_sub(back).map(|i| text[i] >= times);
        let after_time = is_time(1) == Some(true);
        // Times come in pairs: the end of a line and the start of the next one.
        let after_pair = after_time && is_time(2) != Some(false);
        if after_pair {
            logits[times..].fill(NEVER);
        } else if after_time {
            logits[..END].fill(NEVER);
        }
        if let Some(last) = text.iter().rev().find(|t| **t >= times) {
            let first = if after_time && !after_pair { *last } else { last + 1 };
            logits[times..first.max(times)].fill(NEVER);
        }
        if text.is_empty() {
            logits[..times].fill(NEVER);
        }
        // A time is due when it is more likely than any single other token.
        if total(&logits[times..]) > logits[..times].iter().fold(NEVER, |a, b| a.max(*b)) as f64 {
            logits[..times].fill(NEVER);
        }
        let all = total(logits);
        logits.iter_mut().for_each(|v| *v = (*v as f64 - all) as f32);
    }
}

/// Feed the start tokens to `batch` texts.  Returns the scores and the probability of silence.
fn start(network: &mut Network, t: &Tokenizer, language: usize, batch: usize) -> Result<(Vec<f32>, f64)> {
    let source: Vec<usize> = (0..batch).collect();
    let first = network.step(&vec![Tokenizer::START; batch], 0, &source)?;
    let first = &first[..network.config.vocabulary];
    let silence = (first[t.no_speech()] as f64 - total(first)).exp();
    network.step(&vec![language; batch], 1, &source)?;
    Ok((network.step(&vec![t.transcribe(); batch], 2, &source)?, silence))
}

fn argmax(values: impl Iterator<Item = f32>) -> usize {
    values.enumerate().fold((0, f32::NEG_INFINITY), |best, (i, v)| if v > best.1 { (i, v) } else { best }).0
}

/// Follow the most likely text, or `count` random ones that favour likely tokens.
fn sample(network: &mut Network, t: &Tokenizer, rules: &Rules, language: usize, count: usize, temperature: f64, random: &mut PythonRandom) -> Result<(Vec<(Vec<usize>, f64)>, f64)> {
    // Graphs exist for one text and for the beams.
    let batch = if count == 1 { 1 } else { BEAMS };
    let source: Vec<usize> = (0..batch).collect();
    let (mut logits, silence) = start(network, t, language, batch)?;
    let mut texts = vec![(Vec::new(), 0f64, false); count];
    for position in 3..3 + LONGEST {
        let mut next = vec![END; batch];
        logits.par_chunks_exact_mut(network.config.vocabulary).zip(&texts).for_each(|(logits, (text, ..))| rules.apply(logits, text));
        for (row, (text, score, done)) in texts.iter_mut().enumerate().filter(|(_, (.., done))| !done) {
            let logits = &logits[row * network.config.vocabulary..][..network.config.vocabulary];
            let token = if temperature == 0. {
                argmax(logits.iter().copied())
            } else {
                let scaled: Vec<f32> = logits.iter().map(|v| (*v as f64 / temperature) as f32).collect();
                let all = total(&scaled);
                let mut left = random.uniform();
                scaled.iter().position(|v| {
                    left -= (*v as f64 - all).exp();
                    left < 0.
                }).unwrap_or_else(|| argmax(scaled.iter().copied()))
            };
            *score += logits[token] as f64;
            if token == END {
                *done = true;
            } else {
                text.push(token);
                next[row] = token;
            }
        }
        if texts.iter().all(|(.., done)| *done) || position + 1 == 3 + LONGEST {
            break;
        }
        logits = network.step(&next, position, &source)?;
    }
    Ok((texts.into_iter().map(|(text, score, _)| (text, score)).collect(), silence))
}

/// Keep the most likely beginnings until enough texts are complete.
fn search(network: &mut Network, t: &Tokenizer, rules: &Rules, language: usize) -> Result<(Vec<(Vec<usize>, f64)>, f64)> {
    let size = network.config.vocabulary;
    let (mut logits, silence) = start(network, t, language, BEAMS)?;
    let mut beams = vec![(Vec::new(), 0f32); BEAMS];
    let mut finished: Vec<(Vec<usize>, f64)> = Vec::new();
    for position in 3..3 + LONGEST {
        let best: Vec<Vec<usize>> = logits.par_chunks_exact_mut(size).zip(&beams).map(|(logits, (text, _))| {
            rules.apply(logits, text);
            let mut order: Vec<usize> = (0..size).collect();
            let by_score = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b));
            order.select_nth_unstable_by(BEAMS, by_score);
            order.truncate(BEAMS + 1);
            order.sort_unstable_by(by_score);
            order
        }).collect();
        // (beam, token, score); equal texts, as at the beginning, count once.
        let mut candidates: Vec<(usize, usize, f32)> = Vec::new();
        for (beam, tokens) in best.iter().enumerate() {
            for token in tokens {
                let score = beams[beam].1 + logits[beam * size + token];
                match candidates.iter_mut().find(|(b, t, _)| t == token && beams[*b].0 == beams[beam].0) {
                    Some(known) => *known = (beam, *token, score),
                    None => candidates.push((beam, *token, score)),
                }
            }
        }
        candidates.sort_by(|a, b| b.2.total_cmp(&a.2));
        let (mut next, mut source) = (Vec::new(), Vec::new());
        for (beam, token, score) in candidates {
            let mut text = beams[beam].0.clone();
            if token == END {
                if finished.len() < BEAMS {
                    finished.push((text, score as f64));
                }
            } else {
                text.push(token);
                next.push((text, score));
                source.push(beam);
                if next.len() == BEAMS {
                    break;
                }
            }
        }
        beams = next;
        if finished.len() >= BEAMS || position + 1 == 3 + LONGEST {
            break;
        }
        let tokens: Vec<usize> = beams.iter().map(|(text, _)| text[text.len() - 1]).collect();
        logits = network.step(&tokens, position, &source)?;
    }
    beams.sort_by(|a, b| b.1.total_cmp(&a.1));
    let missing = BEAMS - finished.len();
    finished.extend(beams.into_iter().take(missing).map(|(text, score)| (text, score as f64)));
    Ok((finished, silence))
}

/// The language that is most likely sung.
pub fn language(network: &mut Network) -> Result<usize> {
    let known = Tokenizer::new(network.config.vocabulary).languages();
    let logits = network.step(&[Tokenizer::START], 0, &[0])?;
    Ok(known.start + argmax(logits[known].iter().copied()))
}

/// Write the text.  Unlikely or repetitive results are tried again with more randomness.
pub fn text(network: &mut Network, language: usize, thorough: bool, random: &mut PythonRandom) -> Result<Decoded> {
    let t = Tokenizer::new(network.config.vocabulary);
    let rules = Rules::new(&t);
    let temperatures: &[f64] = if thorough { &[0., 0.2, 0.4] } else { &[0., 0.2, 0.4, 0.6, 0.8, 1.] };
    let mut found = None;
    for temperature in temperatures {
        let (texts, silence) = match (thorough, *temperature > 0.) {
            (true, false) => search(network, &t, &rules, language)?,
            (true, true) => sample(network, &t, &rules, language, SAMPLES, *temperature, random)?,
            (false, _) => sample(network, &t, &rules, language, 1, *temperature, random)?,
        };
        let ranks: Vec<f32> = texts.iter().map(|(text, score)| (score / text.len().max(1) as f64) as f32).collect();
        let (tokens, score) = texts.into_iter().nth(argmax(ranks.into_iter())).unwrap_or_default();
        let result = Decoded { likelihood: score / (tokens.len() + 1) as f64, silence, tokens };
        let good = result.silence > 0.6 || result.likelihood >= -1. && repetition(decode(&result.tokens).trim()) <= 2.4;
        found = Some(result);
        if good {
            break;
        }
    }
    found.ok_or_else(|| anyhow::anyhow!("歌詞を認識できませんでした"))
}
