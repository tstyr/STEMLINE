//! Lyrics of a job: recognition of the singing, or timing of a given text.
use crate::{dsp::{resample, wav}, model::{Model, lyrics::{LyricLine, LyricWord, Lyrics}}, models, nn::Device, whisper::{self, Recognizer, Word}};
use anyhow::{Context, Result, anyhow, ensure};
use regex_lite::Regex;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

const RATE: usize = whisper::RATE;

/// A line of an LRC file with the times between which it is searched.
#[derive(Debug, PartialEq)]
struct Window {
    start: f64,
    end: f64,
    text: String,
    cue: f64,
}

/// Windows for the lines of a text in LRC format, relative to a clip that begins at `origin`.
/// None if the text has no times.
fn windows(text: &str, duration: f64, origin: f64) -> Option<Vec<Window>> {
    let tag = Regex::new(r"^\[(\d{1,4}):([0-5]\d)(?:[.:](\d{1,3}))?\]").expect("constant");
    let shift = Regex::new(r"(?im)^\s*\[offset\s*:\s*([+-]?\d{1,8})\s*\]\s*$").expect("constant");
    let offset = shift.captures(text).and_then(|c| c[1].parse::<f64>().ok()).unwrap_or(0.) / 1000.;
    // Texts by time in milliseconds.  An empty text ends the line before it.
    let mut cues: BTreeMap<i64, Vec<&str>> = BTreeMap::new();
    for line in text.lines() {
        let mut line = line.trim_start_matches(['\u{feff}', ' ']).trim_end();
        let mut times = Vec::new();
        while let Some(found) = tag.captures(line) {
            let number = |i: usize| found.get(i).map_or("0", |m| m.as_str()).parse::<f64>().unwrap_or(0.);
            let digits = found.get(3).map_or(0, |m| m.len());
            times.push((60. * number(1) + number(2) + number(3) / 10f64.powi(digits as i32) - offset).max(0.));
            line = line[found[0].len()..].trim_start();
        }
        for time in times {
            let texts = cues.entry(((time - origin) * 1000.).round_ties_even() as i64).or_default();
            if !line.is_empty() && !texts.contains(&line) {
                texts.push(line);
            }
        }
    }
    if cues.is_empty() {
        return None;
    }
    let cues: Vec<(f64, Vec<&str>)> = cues.into_iter().map(|(time, texts)| (time as f64 / 1000., texts)).collect();
    Some(cues.iter().enumerate().filter(|(_, (time, texts))| !texts.is_empty() && (0. ..duration).contains(time)).filter_map(|(i, (time, texts))| {
        let following = cues.get(i + 1).map(|(t, _)| *t);
        // Neighbouring windows share a border shortly before the next line.
        let lead = i.checked_sub(1).map_or(0.65, |i| ((time - cues[i].0) * 0.25).min(0.65));
        let next_lead = following.map_or(0., |t| ((t - time) * 0.25).min(0.65));
        let (start, end) = ((time - lead).max(0.), duration.min(following.unwrap_or(duration) - next_lead).min(time + 14.));
        (end - start >= 0.08).then(|| Window { start, end, text: texts.join(" "), cue: *time })
    }).collect())
}

/// The parts of words between two times.
fn clip(words: &[Word], start: f64, end: f64) -> Vec<LyricWord> {
    words.iter().map(|w| LyricWord { start: w.start.max(start), end: w.end.min(end), text: w.text.clone() }).filter(|w| w.end > w.start && !w.text.trim().is_empty()).collect()
}

/// Whether a line needs a look.  The score of the model is a hint, not a calibrated confidence.
fn weak(words: &[Word]) -> bool {
    let sung: Vec<f64> = words.iter().filter(|w| w.end > w.start + 0.005).map(|w| w.probability).collect();
    sung.is_empty() || sung.iter().sum::<f64>() / (sung.len() as f64) < 0.49
}

fn line(start: f64, end: f64, text: &str, words: Vec<LyricWord>, needs_review: bool) -> LyricLine {
    let word_timing = if words.is_empty() { "none" } else { "estimated" }.into();
    LyricLine { start, end, text: text.into(), ruby: String::new(), words, word_timing, needs_review }
}

fn percentile(sorted: &[f64], percent: f64) -> f64 {
    let at = (sorted.len() - 1) as f64 * percent / 100.;
    let low = sorted[at as usize];
    low + (sorted[at.ceil() as usize] - low) * at.fract()
}

/// Drop recognized lines where a separated voice is nearly silent.
fn drop_silent(audio: &[f32], lines: &mut Vec<LyricLine>) {
    // Loudness in steps of 20 ms.
    let levels: Vec<f64> = audio.chunks_exact(RATE / 50).map(|part| (part.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / part.len() as f64).sqrt()).collect();
    if levels.is_empty() {
        return;
    }
    let sorted = |values: &[f64]| {
        let mut values = values.to_vec();
        values.sort_by(f64::total_cmp);
        values
    };
    let all = sorted(&levels);
    let (floor, active) = (percentile(&all, 20.), percentile(&all, 90.));
    let threshold = (active * 0.13).min((active * 0.08).max(floor * 3.)).max(0.00012);
    lines.retain(|line| {
        let start = ((line.start - 0.2) * 50.).floor().max(0.) as usize;
        let end = (((line.end + 0.2) * 50.).ceil() as usize).min(levels.len());
        let region = levels.get(start..end).unwrap_or_default();
        // Short pauses and quiet consonants are part of a sung phrase.
        region.len() < 32 || percentile(&sorted(region), 95.) > threshold
    });
}

struct Request<'a> {
    align: bool,
    thorough: bool,
    language: &'a str,
    text: &'a str,
    origin: f64,
}

/// Lines of the clip, their language, and whether times of an LRC file were used.
fn lines(model: &mut Recognizer, audio: &[f32], wanted: &Request, duration: f64, report: &mut dyn FnMut(f64, f64)) -> Result<(Vec<LyricLine>, String, bool)> {
    let (found, language) = if wanted.align {
        ensure!(wanted.language != "auto", "入力歌詞の同期には言語を指定してください");
        if let Some(windows) = windows(wanted.text, duration, wanted.origin) {
            ensure!(!windows.is_empty(), "LRCの時刻が解析区間に含まれていません");
            let seeds: Vec<(f64, f64, &str)> = windows.iter().map(|w| (w.start, w.end, &*w.text)).collect();
            let found = model.align_within(audio, &seeds, wanted.language, 0.14, report)?;
            return Ok((windows.iter().zip(found).map(|(w, words)| anchored(w, &words)).collect(), wanted.language.into(), true));
        }
        let (shortest, error) = if wanted.thorough { (0.22, 0.14) } else { (0., 0.1) };
        (model.align(audio, wanted.text, wanted.language, shortest, error, report)?, wanted.language.to_owned())
    } else {
        let language = Some(wanted.language).filter(|name| *name != "auto");
        let (language, found) = model.transcribe(audio, language, wanted.thorough, report)?;
        (found, language.unwrap_or(wanted.language).to_owned())
    };
    let lines = found.iter().filter_map(|words| {
        let (start, end) = (words.first()?.start.max(0.), words.last()?.end.min(duration));
        let text: String = words.iter().map(|w| &*w.text).collect();
        (!text.trim().is_empty() && end > start).then(|| line(start, end, text.trim(), clip(words, start, end), weak(words)))
    }).collect();
    Ok((lines, language, false))
}

/// A line of an LRC file with the times of its words, or with its own time if they are doubtful.
fn anchored(window: &Window, words: &[Word]) -> LyricLine {
    let usable = clip(words, window.start, window.end);
    let letters = |text: &str| text.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let is_complete = letters(&usable.iter().map(|w| &*w.text).collect::<String>()) == letters(&window.text);
    match (usable.first(), usable.last()) {
        (Some(first), Some(last)) if is_complete && !weak(words) => {
            // A large distance from the given time needs a look even if the words are clear.
            let (start, end) = (first.start, last.end);
            line(start, end, &window.text, usable, (start - window.cue).abs() > 1.)
        }
        _ => line(window.cue.min(window.end - 0.05).max(window.start), window.end, &window.text, Vec::new(), true),
    }
}

/// Words of `stem_vocals.wav` or `audio.wav` with their times.  `report` gets the part that is done.
pub fn extract(folder: &Path, options: &Value, device: &Device, report: &mut dyn FnMut(f64, &str)) -> Result<Value> {
    report(0., "歌詞モデルを読み込んでいます（初回はダウンロード）");
    let path = models::lyrics(options["lyrics_model"].as_str().unwrap_or("small"), |stage| {
        report(0., stage);
        Ok(())
    })?;
    recognize(&mut Recognizer::load(&path, device)?, folder, options, report)
}

pub fn recognize(model: &mut Recognizer, folder: &Path, options: &Value, report: &mut dyn FnMut(f64, &str)) -> Result<Value> {
    let option = |name: &str, default: &'static str| options[name].as_str().unwrap_or(default).to_owned();
    let (source, mode, size) = (option("lyrics_source", "original"), option("lyrics_mode", "extract"), option("lyrics_model", "small"));
    let mut reader = wav::Reader::open(&folder.join(if source == "vocals" { "stem_vocals.wav" } else { "audio.wav" }))?;
    let duration = reader.frames as f64 / reader.rate as f64;
    let all = reader.read(0, reader.frames)?;
    let mono: Vec<f32> = all.chunks_exact(reader.channels).map(|frame| frame.iter().sum::<f32>() / frame.len() as f32).collect();
    let audio = resample::sinc(&mono, reader.rate, RATE, &resample::TORCHAUDIO);
    let (language, text) = (option("lyrics_language", "auto"), option("lyrics_text", ""));
    let wanted = Request { align: mode == "align", thorough: options["lyrics_quality"] == "quality", language: &language, text: &text, origin: options["start"].as_f64().unwrap_or(0.) };
    let stage = if wanted.align { "歌詞の同期" } else { "歌詞の抽出・時刻付け" };
    report(0.2, stage);
    let mut report = |at: f64, total: f64| if total > 0. {
        let at = at.clamp(0., total);
        report(0.2 + 0.75 * at / total, &format!("{stage} · {at:.1}/{total:.1}秒"));
    };
    let (mut segments, language, anchored) = lines(model, &audio, &wanted, duration, &mut report)?;
    let mut warnings = vec!["歌唱・ハモリ・長い母音・伴奏で誤認識や同期ずれが生じることがあります。".to_owned()];
    if !wanted.align && wanted.thorough && source == "vocals" {
        let count = segments.len();
        drop_silent(&audio, &mut segments);
        if segments.len() < count {
            warnings.push(format!("歌声の根拠が薄い自動認識候補を{}行除外しました。", count - segments.len()));
        }
    }
    if anchored {
        warnings.push("LRCの行時刻を使って同期しました。要確認の行は、曲の版と時刻を確認してください。".into());
    }
    segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    // The name stays as it is, because saved projects contain it.
    let mut lyrics = Lyrics { mode, language, model: format!("stable-ts/{size}"), source, segments, warnings, edited: false };
    lyrics.check().map_err(|e| anyhow!("{e:?}"))?;
    serde_json::to_value(lyrics).context("歌詞を保存できません")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lrc_lines_get_windows() {
        let text = "\u{feff}[ti:x]\n[offset:+500]\n[00:01.50][00:21.5]Again\n[00:04.5] one\n[00:04.50]two\n[00:09.50]\n[59:00.00]late";
        let found = windows(text, 30., 0.).unwrap();
        let times: Vec<(f64, f64, f64, &str)> = found.iter().map(|w| (w.start, w.end, w.cue, &*w.text)).collect();
        assert_eq!(times, [(0.35, 3.35, 1., "Again"), (3.35, 8.35, 4., "one two"), (20.35, 30., 21., "Again")]);
        assert_eq!(windows("plain\ntext", 30., 0.), None);
        assert_eq!(windows(text, 30., 100.).unwrap(), []);
    }
}
