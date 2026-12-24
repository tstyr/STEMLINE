//! Recognition of sung text and its timing with Whisper models.
//!
//! The network, its decoding rules and the word timing come from Whisper by OpenAI; the
//! treatment of pauses, the regrouping of lines and the alignment of a known text follow
//! stable-ts by jianfch.  Both are published under the MIT licence.
mod align;
mod decode;
mod network;
mod silence;
mod tokenizer;
mod words;

use crate::{dsp::{mel, mt19937::PythonRandom, stft}, nn::Device};
use anyhow::{Context, Result};
use network::Network;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use silence::Pause;
use std::{ops::Range, path::Path};
use tokenizer::Tokenizer;
pub use words::{Line, Word};
use words::{CLOSING, OPENING, Piece, ms};

/// Samples per second of the audio that recognition works on.
pub const RATE: usize = 16000;
const SAMPLES: usize = 30 * RATE;
const WINDOW: usize = 400;
const HOP: usize = 160;
const FRAMES: usize = SAMPLES / HOP;

pub struct Recognizer {
    network: Network,
    mel: Vec<(usize, Vec<f32>)>,
    random: PythonRandom,
}

/// Up to 30 seconds of a recording.
#[derive(Clone)]
struct Passage<'a> {
    audio: &'a [f32],
    /// Seconds before it.
    start: f64,
    /// Which steps of 20 ms are quiet; None if there is no pause.
    quiet: Option<Vec<bool>>,
    /// Times of its pauses within the recording.
    pauses: Vec<Pause>,
}
impl<'a> Passage<'a> {
    /// Adds the pauses to `all` and keeps those that last at least `shortest` seconds.
    fn new(audio: &'a [f32], from: usize, count: usize, all: &mut Vec<Pause>, shortest: f64) -> Self {
        let (audio, start) = (&audio[from..(from + count).min(audio.len())], from as f64 / RATE as f64);
        let quiet = silence::mask(audio);
        let mut pauses = quiet.as_ref().map_or(Vec::new(), |quiet| silence::runs(quiet, start));
        all.extend(&pauses);
        pauses.retain(|(start, end)| end - start >= shortest);
        Self { audio, start, quiet, pauses }
    }
}

impl Recognizer {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let network = Network::load(path, device)?;
        Ok(Self { mel: mel::slaney(RATE, WINDOW, network.config.mels), network, random: PythonRandom::new(0) })
    }

    fn language_token(&self, name: &str) -> Result<usize> {
        Tokenizer::new(self.network.config.vocabulary).language_token(name).with_context(|| format!("この歌詞モデルは言語 {name} に対応していません"))
    }

    /// Let the network listen to at most 30 seconds.
    fn listen(&mut self, audio: &[f32]) -> Result<()> {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(WINDOW);
        let window = stft::hann(WINDOW);
        let at = |i: isize| audio.get(if i < 0 { -i } else if i >= SAMPLES as isize { 2 * (SAMPLES as isize - 1) - i } else { i } as usize).copied().unwrap_or(0.);
        let columns: Vec<Vec<f32>> = (0..FRAMES).into_par_iter().map_init(|| fft.make_output_vec(), |spectrum, frame| {
            let start = (frame * HOP) as isize - WINDOW as isize / 2;
            let mut input: Vec<f32> = window.iter().zip(start..).map(|(w, i)| at(i) * w).collect();
            fft.process(&mut input, spectrum).expect("fixed sizes");
            self.mel.iter().map(|(first, band)| band.iter().zip(&spectrum[*first..]).map(|(w, v)| w * v.norm_sqr()).sum::<f32>().max(1e-10).log10()).collect()
        }).collect();
        let floor = columns.iter().flatten().fold(f32::NEG_INFINITY, |a, b| a.max(*b)) - 8.;
        let mel: Vec<f32> = (0..self.mel.len()).flat_map(|band| columns.iter().map(move |c| (c[band].max(floor) + 4.) / 4.)).collect();
        self.network.listen(&mel)
    }

    /// Write down what is sung.  Without a `language` the first audible passage decides it.
    /// The thorough mode compares several texts and leaves out long pauses.
    pub fn transcribe(&mut self, audio: &[f32], language: Option<&str>, thorough: bool, report: &mut dyn FnMut(f64, f64)) -> Result<(Option<&'static str>, Vec<Line>)> {
        let t = Tokenizer::new(self.network.config.vocabulary);
        let mut language = language.map(|name| self.language_token(name)).transpose()?;
        let seconds = |samples: usize| samples as f64 / RATE as f64;
        let mut lines = Vec::new();
        let mut seek = 0;
        while seek < audio.len() {
            let mut passage = Passage::new(audio, seek, SAMPLES, &mut Vec::new(), if thorough { 0.25 } else { 0. });
            let mut count = passage.audio.len();
            // At least a tenth of a second must be audible.
            if passage.quiet.as_ref().is_some_and(|quiet| quiet.iter().filter(|q| !**q).count() < 10) {
                seek += count;
                report(seconds(seek), seconds(audio.len()));
                continue;
            }
            if let Some((start, end)) = passage.pauses.iter().map(|(start, end)| (start - passage.start, end - passage.start)).find(|(start, end)| thorough && end - start >= 2.5) {
                if start < silence::SHORTEST {
                    seek += (end * RATE as f64).round_ties_even() as usize;
                    report(seconds(seek), seconds(audio.len()));
                    continue;
                }
                count = (start * RATE as f64) as usize;
                passage.audio = &passage.audio[..count];
            }
            self.listen(passage.audio)?;
            let language = match language {
                Some(token) => token,
                None => *language.insert(decode::language(&mut self.network)?),
            };
            let found = decode::text(&mut self.network, language, thorough, &mut self.random)?;
            if found.silence <= 0.6 || found.likelihood > -1. {
                let (parts, end) = parts(&found.tokens, t.times(), seconds(count));
                let heard = if end > 0 { (end * 320).min(count) } else { count };
                let timed = self.words(&passage, &parts, heard, language)?;
                let complete = matches!(found.tokens[..], [.., a, b] if a < t.times() && b >= t.times());
                if !timed.is_empty() && !complete {
                    count = heard;
                }
                lines.extend(timed);
            }
            seek += count;
            report(seconds(seek.min(audio.len())), seconds(audio.len()));
        }
        words::order(&mut lines);
        Ok((language.map(|token| t.language(token)), words::regroup(lines)))
    }

    /// Times of the words of each part, without parts that were probably not sung.
    fn words(&mut self, passage: &Passage, parts: &[Vec<usize>], samples: usize, language: usize) -> Result<Vec<Line>> {
        if parts.is_empty() {
            return Ok(Vec::new());
        }
        let name = Tokenizer::new(self.network.config.vocabulary).language(language);
        // An ellipsis before each part keeps its first word from starting too early.
        let padding = tokenizer::encode(" ...");
        let pieces: Vec<Vec<Piece>> = parts.iter().map(|tokens| words::recognized(tokens, name)).collect();
        let groups: Vec<&[usize]> = pieces.iter().flat_map(|part| std::iter::once(&*padding).chain(part.iter().map(|p| &*p.tokens))).collect();
        let mut times = words::times(&mut self.network, language, &groups, samples)?.into_iter();
        let offset = ms(passage.start);
        let mut starts = Vec::new();
        let mut all: Vec<(usize, Word)> = Vec::new();
        for (part, pieces) in pieces.into_iter().enumerate() {
            starts.push(times.next().map_or(0., |(start, ..)| start));
            all.extend(pieces.into_iter().zip(&mut times).map(|(piece, (start, end, probability))| (part, Word { text: piece.text, start, end, probability })));
        }
        join_punctuation(&mut all);
        let mut lines = vec![Line::new(); parts.len()];
        for (part, mut word) in all.into_iter().filter(|(_, word)| !word.text.is_empty()) {
            if lines[part].is_empty() && word.end - word.start < silence::SHORTEST {
                word.start = starts[part];
            }
            (word.start, word.end) = (ms(offset + word.start), ms(offset + word.end));
            lines[part].push(word);
        }
        lines.retain(|line| !line.is_empty() && 2 * line.iter().filter(|w| w.start == w.end).count() <= line.len());
        lines.iter_mut().for_each(|line| silence::suppress(line, &passage.pauses, 0.1));
        Ok(lines)
    }
}

/// Text between pairs of times, and the last time in steps of 20 ms, or 0 if there is none.
fn parts(tokens: &[usize], times: usize, length: f64) -> (Vec<Vec<usize>>, usize) {
    let is_time = |i: usize| tokens[i] >= times;
    let mut cuts: Vec<usize> = (1..tokens.len()).filter(|i| is_time(i - 1) && is_time(*i)).collect();
    let mut found: Vec<(f64, f64, Range<usize>)> = Vec::new();
    let mut last = 0;
    if cuts.is_empty() {
        last = tokens.iter().rfind(|t| **t >= times).map_or(0, |t| t - times);
        let end = if last > 0 { (last as f64 * 0.02).min(length) } else { length };
        found.push((0., end, 0..tokens.len()));
    } else {
        let count = tokens.len();
        if count >= 2 && !is_time(count - 2) && is_time(count - 1) {
            cuts.push(count);
        }
        let mut from = 0;
        for to in cuts {
            let start = tokens[from].saturating_sub(times);
            last = tokens[to - 1] - times;
            found.push((start as f64 * 0.02, (last as f64 * 0.02).min(length), from..to));
            from = to;
        }
    }
    let marks = format!("{OPENING}{CLOSING}");
    let parts = found.into_iter().filter(|(start, end, _)| ms(*start) != ms(*end))
        .map(|(.., range)| tokens[range].iter().copied().filter(|t| *t < Tokenizer::END).collect::<Vec<_>>())
        .filter(|tokens| !marks.contains(tokenizer::decode(tokens).trim())).collect();
    (parts, last)
}

/// Attach signs to the word they belong to, whose times stay.
fn join_punctuation(words: &mut [(usize, Word)]) {
    let mut next = words.len().saturating_sub(1);
    for at in (0..next).rev() {
        if words[at].1.text.starts_with(' ') && OPENING.contains(words[at].1.text.trim()) {
            let text = std::mem::take(&mut words[at].1.text);
            words[next].1.text.insert_str(0, &text);
        } else {
            next = at;
        }
    }
    let mut last = 0;
    for at in 1..words.len() {
        if !words[last].1.text.ends_with(' ') && CLOSING.contains(&*words[at].1.text) {
            let text = std::mem::take(&mut words[at].1.text);
            words[last].1.text += &text;
        } else {
            last = at;
        }
    }
}
