//! Readings of Japanese words for the small text above them, from the IPA dictionary.
//!
//! As in MeCab, for which this dictionary was made, the text is divided into the words with the
//! lowest sum of costs for each word and for each pair of neighbours.
use crate::{install::{Download, fetch}, paths, store};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use std::{fs::{self, File}, io::Read, ops::Range, path::{Path, PathBuf}, sync::{Arc, Mutex}};

const ARCHIVE: Download = Download {
    name: "日本語辞書 mecab-ipadic 2.7.0", licence: "NAIST/ICOT（表示条件付き再配布可）", size: 12_208_105,
    url: "https://downloads.sourceforge.net/project/mecab/mecab-ipadic/2.7.0-20070801/mecab-ipadic-2.7.0-20070801.tar.gz",
    sha256: "b62f527d881c504576baed9c6ef6561554658b175ce6ae0096a60307e49e3523",
};
const MAGIC: u32 = 0x3143_4a4d;

fn path() -> PathBuf {
    paths::data().join("runtime").join("ipadic-2.7.0.dictionary")
}

/// Download the dictionary and compile it into one file, unless that was done before.
pub fn install(report: &mut dyn FnMut(&str)) -> Result<()> {
    let path = path();
    if path.is_file() {
        report(&format!("{}: 導入済み", ARCHIVE.name));
        return Ok(());
    }
    report(&format!("{}: {} / {}", ARCHIVE.name, ARCHIVE.licence, ARCHIVE.url));
    let archive = path.with_added_extension("tar.gz");
    fetch(&ARCHIVE, &archive, |_, _| Ok(()))?;
    let content = compile(&unpack(&archive)?)?;
    fs::remove_file(archive)?;
    let partial = path.with_added_extension(format!("{}.part", std::process::id()));
    fs::write(&partial, content)?;
    store::replace(&partial, &path)?;
    report(&format!("{}: SHA-256を確認して保存しました", ARCHIVE.name));
    Ok(())
}

/// The text files of the archive by name.
fn unpack(archive: &Path) -> Result<Vec<(String, String)>> {
    let mut data = Vec::new();
    flate2::read::GzDecoder::new(File::open(archive)?).read_to_end(&mut data)?;
    let (mut files, mut rest) = (Vec::new(), &data[..]);
    while let Some((head, body)) = rest.split_first_chunk::<512>().filter(|(head, _)| head[0] != 0) {
        let field = |range: Range<usize>| String::from_utf8_lossy(&head[range]).trim_matches(['\0', ' ']).to_owned();
        let size = usize::from_str_radix(&field(124..136), 8).context("辞書の形式が不正です")?;
        let content = body.get(..size).context("辞書が途中で切れています")?;
        files.push((field(0..100).rsplit('/').next().unwrap_or_default().to_owned(), encoding_rs::EUC_JP.decode(content).0.into_owned()));
        rest = body.get(size.next_multiple_of(512)..).unwrap_or_default();
    }
    Ok(files)
}

/// One file with words in the order of their text, which can be searched without loading it:
/// three numbers, the start of each word, connection costs, and the words.
fn compile(files: &[(String, String)]) -> Result<Vec<u8>> {
    let costs = &files.iter().find(|(name, _)| name == "matrix.def").context("辞書に連接コストがありません")?.1;
    let mut lines = costs.lines();
    let size: usize = lines.next().and_then(|l| l.split(' ').next()).context("辞書の形式が不正です")?.parse()?;
    let mut matrix = vec![0i16; size * size];
    for line in lines {
        let mut numbers = line.split(' ').map(str::parse::<i32>);
        let mut next = || numbers.next().context("辞書の形式が不正です");
        let (left, right, cost) = (next()?? as usize, next()?? as usize, next()??);
        *matrix.get_mut(left * size + right).context("辞書の形式が不正です")? = cost as i16;
    }
    let mut words: Vec<(String, Vec<u8>)> = Vec::new();
    for (name, text) in files.iter().filter(|(name, _)| name.ends_with(".csv") || name == "unk.def") {
        for line in text.lines() {
            let fields: Vec<&str> = line.split(',').collect();
            ensure!(fields.len() >= 4, "辞書の形式が不正です");
            // Costs of unknown words are stored like a word that no text contains.
            let word = if name == "unk.def" { format!("\0{}", fields[0]) } else { fields[0].to_owned() };
            let (left, right, cost): (u16, u16, i16) = (fields[1].parse()?, fields[2].parse()?, fields[3].parse()?);
            ensure!((left.max(right) as usize) < size && word.len() < 256, "辞書の形式が不正です");
            let reading: String = fields.get(11).map(|r| r.chars().map(hiragana).collect()).unwrap_or_default();
            let mut record = [left.to_le_bytes(), right.to_le_bytes(), cost.to_le_bytes()].concat();
            record.push(word.len() as u8);
            record.extend(word.as_bytes());
            record.extend(reading.as_bytes());
            words.push((word, record));
        }
    }
    words.sort_by(|a, b| a.0.cmp(&b.0));
    let mut out: Vec<u8> = [MAGIC, size as u32, words.len() as u32].into_iter().flat_map(u32::to_le_bytes).collect();
    let mut start = 0u32;
    for record in words.iter().map(|w| &w.1).chain([&Vec::new()]) {
        out.extend(start.to_le_bytes());
        start += record.len() as u32;
    }
    out.extend(matrix.into_iter().flat_map(i16::to_le_bytes));
    words.iter().for_each(|w| out.extend(&w.1));
    Ok(out)
}
fn hiragana(c: char) -> char {
    if ('ァ'..='ヶ').contains(&c) { char::from_u32(c as u32 - 0x60).unwrap_or(c) } else { c }
}

struct Word<'a> {
    left: u16,
    right: u16,
    cost: i16,
    text: &'a [u8],
    reading: &'a str,
}
struct Dictionary<T> {
    data: T,
    size: usize,
    words: usize,
}
impl<T: AsRef<[u8]>> Dictionary<T> {
    fn new(data: T) -> Option<Self> {
        let head: &[u32] = bytemuck::try_cast_slice(data.as_ref().get(..12)?).ok()?;
        let (size, words) = (head[1] as usize, head[2] as usize);
        let found = (head[0] == MAGIC).then_some(Self { data, size, words })?;
        let end = found.text() + *found.starts().last()? as usize;
        (found.data.as_ref().len() == end).then_some(found)
    }
    fn starts(&self) -> &[u32] {
        bytemuck::cast_slice(&self.data.as_ref()[12..][..(self.words + 1) * 4])
    }
    fn text(&self) -> usize {
        12 + (self.words + 1) * 4 + self.size * self.size * 2
    }
    fn word(&self, index: usize) -> Word<'_> {
        let starts = self.starts();
        let record = &self.data.as_ref()[self.text()..][starts[index] as usize..starts[index + 1] as usize];
        let number = |at: usize| u16::from_le_bytes([record[at], record[at + 1]]);
        let (text, reading) = record[7..].split_at(record[6] as usize);
        Word { left: number(0), right: number(2), cost: number(4) as i16, text, reading: std::str::from_utf8(reading).unwrap_or_default() }
    }
    fn connection(&self, right: u16, left: u16) -> i32 {
        let at = 12 + (self.words + 1) * 4 + (right as usize * self.size + left as usize) * 2;
        i16::from_le_bytes([self.data.as_ref()[at], self.data.as_ref()[at + 1]]) as i32
    }
    /// The first of `range` for which `test` fails; it holds for all words before that one.
    fn first(&self, mut range: Range<usize>, test: impl Fn(&[u8]) -> bool) -> usize {
        while !range.is_empty() {
            let middle = range.start.midpoint(range.end);
            if test(self.word(middle).text) { range.start = middle + 1 } else { range.end = middle }
        }
        range.start
    }
    /// All words that `text` starts with, with their length in characters.
    fn prefixes(&self, text: &[char]) -> Vec<(usize, Word<'_>)> {
        let (mut found, mut range, mut prefix) = (Vec::new(), 0..self.words, String::new());
        for (count, c) in text.iter().enumerate() {
            prefix.push(*c);
            range.start = self.first(range.clone(), |word| word < prefix.as_bytes());
            range.end = self.first(range.clone(), |word| word.starts_with(prefix.as_bytes()));
            if range.is_empty() {
                break;
            }
            found.extend(range.clone().map(|i| self.word(i)).take_while(|w| w.text == prefix.as_bytes()).map(|w| (count + 1, w)));
        }
        found
    }

    /// Words of the text with their place and reading, which is empty if unknown.
    fn divide(&self, text: &[char]) -> Vec<(Range<usize>, &str)> {
        struct Node<'a> {
            place: Range<usize>,
            right: u16,
            cost: i32,
            before: usize,
            reading: &'a str,
        }
        let skip = |at: usize| at + text[at..].iter().take_while(|c| **c == ' ').count();
        let mut nodes = vec![Node { place: 0..0, right: 0, cost: 0, before: 0, reading: "" }];
        let mut ending: Vec<Vec<usize>> = vec![Vec::new(); text.len() + 1];
        ending[skip(0)].push(0);
        let best = |nodes: &[Node], ending: &[usize], left: u16| {
            ending.iter().map(|i| (nodes[*i].cost + self.connection(nodes[*i].right, left), *i)).min_by_key(|(cost, _)| *cost)
        };
        for at in 0..text.len() {
            if ending[at].is_empty() {
                continue;
            }
            let mut words = self.prefixes(&text[at..]);
            let kind = Kind::of(text[at]);
            if words.is_empty() || kind.always {
                let run = text[at..].iter().take_while(|c| Kind::of(**c).name == kind.name).count();
                let lengths = (1..=kind.length.clamp(!kind.grouped as usize, run)).chain(Some(run).filter(|run| kind.grouped && *run > kind.length));
                for length in lengths {
                    let name: Vec<char> = format!("\0{}", kind.name).chars().collect();
                    words.extend(self.prefixes(&name).into_iter().filter(|(count, _)| *count == name.len()).map(|(_, word)| (length, word)));
                }
            }
            for (length, word) in words {
                if let Some((cost, before)) = best(&nodes, &ending[at], word.left) {
                    ending[skip(at + length)].push(nodes.len());
                    nodes.push(Node { place: at..at + length, right: word.right, cost: cost + word.cost as i32, before, reading: word.reading });
                }
            }
        }
        let mut found = Vec::new();
        let mut at = best(&nodes, &ending[text.len()], 0).map_or(0, |(_, node)| node);
        while at != 0 {
            found.push((nodes[at].place.clone(), nodes[at].reading));
            at = nodes[at].before;
        }
        found.reverse();
        found
    }
}

/// How characters that are not in the dictionary form words, as defined by its `char.def`.
struct Kind {
    name: &'static str,
    /// Consider unknown words even where the dictionary has some.
    always: bool,
    /// Take all following characters of the kind as one word, and
    grouped: bool,
    /// words of up to this length.
    length: usize,
}
impl Kind {
    fn of(c: char) -> Self {
        let (name, always, grouped, length) = match c {
            '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '百' | '千' | '万' | '億' | '兆' => ("KANJINUMERIC", true, true, 0),
            '\u{2e80}'..='\u{2fd5}' | '々' | '〇' | '\u{3400}'..='\u{4db5}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{fa6a}' => ("KANJI", false, false, 2),
            '\u{3041}'..='\u{309f}' => ("HIRAGANA", false, true, 2),
            '\u{30a1}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}' | '\u{ff66}'..='\u{ff9f}' => ("KATAKANA", true, true, 2),
            '0'..='9' | '０'..='９' => ("NUMERIC", true, true, 0),
            'a'..='z' | 'A'..='Z' | 'ａ'..='ｚ' | 'Ａ'..='Ｚ' | '\u{c0}'..='\u{236}' | '\u{1e00}'..='\u{1ef9}' => ("ALPHA", true, true, 0),
            '\u{374}'..='\u{3fb}' => ("GREEK", true, true, 0),
            '\u{400}'..='\u{50f}' => ("CYRILLIC", true, true, 0),
            _ => ("SYMBOL", true, true, 0),
        };
        Self { name, always, grouped, length }
    }
}

fn is_kanji(c: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&c)
}

/// Places of words written with Chinese characters and how they are read, without the kana that
/// both have in common at their ends.  Empty until the dictionary is installed.
pub fn readings(text: &[char]) -> Vec<(usize, usize, String)> {
    static LOADED: Mutex<Option<Arc<Dictionary<Mmap>>>> = Mutex::new(None);
    if !text.iter().any(|c| is_kanji(*c)) {
        return Vec::new();
    }
    let dictionary = {
        let mut loaded = LOADED.lock().unwrap_or_else(|e| e.into_inner());
        if loaded.is_none() {
            // SAFETY: the file is only ever replaced as a whole.
            *loaded = File::open(path()).ok().and_then(|file| unsafe { Mmap::map(&file) }.ok()).and_then(Dictionary::new).map(Arc::new);
        }
        loaded.clone()
    };
    dictionary.map_or(Vec::new(), |d| spans(text, d.divide(text)))
}
fn spans(text: &[char], mut words: Vec<(Range<usize>, &str)>) -> Vec<(usize, usize, String)> {
    // One and two people have words of their own, which the dictionary finds too unlikely.
    for i in (1..words.len()).rev() {
        let (number, people) = (words[i - 1].0.clone(), words[i].0.clone());
        let alone = number.start.checked_sub(1).is_none_or(|before| Kind::of(text[before]).name != "KANJINUMERIC");
        let word = match text[number.start..people.end] { ['一', '人'] => "ひとり", ['二', '人'] => "ふたり", _ => continue };
        if alone {
            words[i - 1] = (number.start..people.end, word);
            words.remove(i);
        }
    }
    words.into_iter().filter_map(|(place, reading)| {
        let (mut word, mut reading) = (&text[place.clone()], &reading.chars().collect::<Vec<_>>()[..]);
        if !word.iter().any(|c| is_kanji(*c)) {
            return None;
        }
        let mut start = place.start;
        while let ([a, rest @ ..], [b, others @ ..]) = (word, reading) && a == b && !is_kanji(*a) {
            (word, reading, start) = (rest, others, start + 1);
        }
        while let ([rest @ .., a], [others @ .., b]) = (word, reading) && a == b && !is_kanji(*a) {
            (word, reading) = (rest, others);
        }
        (!reading.is_empty()).then(|| (start, start + word.len(), reading.iter().collect()))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readings_stand_above_kanji_only() {
        let words = [("夜", 900, "ヨル"), ("風", 900, "カゼ"), ("夜風", 1500, "ヨカゼ"), ("に", 100, "ニ"), ("吹か", 500, "フカ"), ("れる", 100, "レル"), ("一", 100, "イチ"), ("人", 100, "ニン"), ("十", 100, "ジュウ")];
        let list = words.map(|(word, cost, reading)| format!("{word},1,1,{cost},*,*,*,*,*,*,{word},{reading},{reading}\n")).concat();
        let unknown = ["KANJI", "HIRAGANA", "KANJINUMERIC", "SYMBOL"].map(|kind| format!("{kind},1,1,9000,*,*,*,*,*,*,*\n")).concat();
        let files = [("words.csv", list), ("unk.def", unknown), ("matrix.def", "2 2\n0 0 0\n0 1 0\n1 0 0\n1 1 10\n".into())].map(|(name, text)| (name.to_owned(), text));
        let dictionary = Dictionary::new(compile(&files).unwrap()).unwrap();
        let read = |text: &str| {
            let text: Vec<char> = text.chars().collect();
            spans(&text, dictionary.divide(&text)).into_iter().map(|(a, b, reading)| format!("{}={reading}", text[a..b].iter().collect::<String>())).collect::<Vec<_>>().join(" ")
        };
        assert_eq!(read("夜風に吹かれる"), "夜風=よかぜ 吹=ふ");
        assert_eq!(read("鬱に 一人、十一人"), "一人=ひとり 十=じゅう 一=いち 人=にん");
        assert!(Dictionary::new(compile(&files).unwrap()[1..].to_vec()).is_none());
    }
}
