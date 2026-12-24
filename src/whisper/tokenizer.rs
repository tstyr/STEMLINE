//! Text and special tokens of the multilingual Whisper models.
use std::{collections::HashMap, sync::LazyLock};

/// Vocabulary published with Whisper (MIT): base64 text of each token and its rank.
static VOCABULARY: &str = include_str!("../../assets/whisper.tiktoken");
const LANGUAGES: &str = "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl mg as tt haw ln ha ba jw su yue";

struct Vocabulary {
    texts: Vec<Vec<u8>>,
    ranks: HashMap<Vec<u8>, usize>,
}
static TOKENS: LazyLock<Vocabulary> = LazyLock::new(|| {
    use base64::prelude::*;
    let texts: Vec<Vec<u8>> = VOCABULARY.lines().filter_map(|line| BASE64_STANDARD.decode(line.split(' ').next()?).ok()).collect();
    Vocabulary { ranks: texts.iter().cloned().zip(0..).collect(), texts }
});

pub struct Tokenizer {
    languages: usize,
}

/// Length of the piece of text that is encoded on its own: a contraction, a word, a number or
/// other signs, each with one space before it, or white space.
fn piece(text: &str) -> usize {
    if let Some(end) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].iter().find(|end| text.starts_with(**end)) {
        return end.len();
    }
    let kind = |c: char| if c.is_whitespace() { 0 } else if c.is_numeric() { 1 } else if c.is_alphabetic() { 2 } else { 3 };
    let word = text.strip_prefix(' ').unwrap_or(text);
    let run = |text: &str, wanted: i32| text.find(|c| kind(c) != wanted).unwrap_or(text.len());
    match word.chars().next().map(kind) {
        Some(found) if found > 0 => text.len() - word.len() + run(word, found),
        _ => {
            let spaces = run(text, 0);
            // The last space belongs to the word after it.
            let last = text[..spaces].chars().next_back().map_or(0, char::len_utf8);
            if spaces < text.len() && spaces > last { spaces - last } else { spaces }
        }
    }
}

pub fn encode(mut text: &str) -> Vec<usize> {
    let ranks = &TOKENS.ranks;
    let mut out = Vec::new();
    while !text.is_empty() {
        let (part, rest) = text.split_at(piece(text));
        text = rest;
        let part = part.as_bytes();
        // Repeatedly join the neighbours that form the most common token.
        let mut cuts: Vec<usize> = (0..=part.len()).collect();
        while let Some((_, at)) = (1..cuts.len() - 1).filter_map(|i| Some((*ranks.get(&part[cuts[i - 1]..cuts[i + 1]])?, i))).min() {
            cuts.remove(at);
        }
        out.extend(cuts.windows(2).map(|w| ranks[&part[w[0]..w[1]]]));
    }
    out
}

/// Text of ordinary tokens.  Incomplete characters become U+FFFD.
pub fn decode(tokens: &[usize]) -> String {
    let bytes: Vec<u8> = tokens.iter().filter_map(|t| TOKENS.texts.get(*t)).flatten().copied().collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

impl Tokenizer {
    pub fn new(vocabulary: usize) -> Self {
        Self { languages: vocabulary - 51766 }
    }
    pub const END: usize = 50257;
    pub const START: usize = 50258;
    /// Tokens of the languages, in the order of their names.
    pub fn languages(&self) -> std::ops::Range<usize> {
        Self::START + 1..Self::START + 1 + self.languages
    }
    pub fn language(&self, token: usize) -> &'static str {
        LANGUAGES.split(' ').nth(token - Self::START - 1).unwrap_or("en")
    }
    pub fn language_token(&self, name: &str) -> Option<usize> {
        LANGUAGES.split(' ').take(self.languages).position(|l| l == name).map(|at| Self::START + 1 + at)
    }
    /// The special tokens after the languages: translate, transcribe, language model, previous
    /// text, no speech, no timestamps, and from there on timestamps in steps of 20 ms.
    fn special(&self, at: usize) -> usize {
        self.languages().end + at
    }
    pub fn transcribe(&self) -> usize {
        self.special(1)
    }
    pub fn no_speech(&self) -> usize {
        self.special(4)
    }
    pub fn no_timestamps(&self) -> usize {
        self.special(5)
    }
    pub fn times(&self) -> usize {
        self.special(6)
    }

    /// Tokens that recognition never writes: special ones, and signs that mark speakers or sounds.
    pub fn suppressed(&self) -> Vec<usize> {
        let mut found: Vec<usize> = [" -", " '"].iter().map(|s| encode(s)[0]).collect();
        let signs = "\" # ( ) * + / : ; < = > @ [ \\ ] ^ _ ` { | } ~ 「 」 『 』 << >> <<< >>> -- --- -( -[ (' (\" (( )) ((( ))) [[ ]] {{ }} ♪♪ ♪♪♪";
        let music = "♩ ♪ ♫ ♬ ♭ ♮ ♯";
        for (sign, is_music) in signs.split(' ').map(|s| (s, false)).chain(music.split(' ').map(|s| (s, true))) {
            for tokens in [encode(sign), encode(&format!(" {sign}"))] {
                if tokens.len() == 1 || is_music {
                    found.push(tokens[0]);
                }
            }
        }
        found.push(Self::START);
        found.extend((0..5).map(|at| self.special(at)));
        found.sort_unstable();
        found.dedup();
        found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_encoded_like_the_reference() {
        // Expected values from OpenAI's tokenizer.
        let tests: &[(&str, &[usize])] = &[("夜空に星が光る", &[30124, 23322, 4108, 20682, 5142, 20690, 4895]), (" I'm sure they'll say: \"it's 12:30\"  now…\n  ok ", &[286, 478, 988, 436, 603, 584, 25, 503, 270, 311, 2272, 25, 3446, 1, 220, 586, 1260, 198, 220, 3133, 220]), (" don't  stop—ﾗﾗﾗ♪ É́tude ①②", &[500, 380, 220, 1590, 2958, 171, 122, 245, 171, 122, 245, 171, 122, 245, 3961, 4922, 32797, 83, 2303, 672, 239, 254, 158, 239, 94]), (" ...", &[1097]), (" 사랑해요 我愛你 grüße ñandú", &[22581, 15788, 8624, 15157, 2166, 677, 774, 11451, 34110, 474, 2481])];
        for (text, tokens) in tests {
            assert_eq!(encode(text), *tokens, "{text}");
            assert_eq!(decode(tokens), *text);
        }
        let t = Tokenizer::new(51866);
        assert_eq!((t.no_timestamps(), t.times(), t.no_speech(), t.transcribe(), t.language_token("ja")), (50364, 50365, 50363, 50360, Some(50266)));
        assert_eq!(Tokenizer::new(51865).suppressed().len(), 88);
    }
}
