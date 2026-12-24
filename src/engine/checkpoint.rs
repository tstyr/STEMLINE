//! Transcription in optional overlapping sections that are saved one by one.
use super::{activity::{Activity, analyze}, cache::Cache, emit, resources};
use crate::{dsp::wav, install::digest, model::music::Note, nn::{Device, muscriptor::Transcriber, tokens::Heard}, store};
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::{cell::{Cell, RefCell}, collections::HashMap, path::{Path, PathBuf}, time::{Duration, Instant}};

/// One transcribed section: the owned range, and the range that was heard.
pub struct Section {
    pub start: f64,
    pub stop: f64,
    pub left: f64,
    pub right: f64,
    pub notes: Vec<Note>,
}

/// Keep the onsets each section owns, and extend notes cut at a seam only if the next section
/// agrees.  A later attack of the same pitch always wins over an extrapolated tail.
pub fn merge_sections(sections: &[Section]) -> Vec<Note> {
    let (mut owned, mut context) = (Vec::<Note>::new(), HashMap::<(&str, i64), Vec<(f64, f64, Note)>>::new());
    for s in sections {
        for note in &s.notes {
            let n = Note { start: note.start + s.left, end: s.right.min(note.end + s.left), ..note.clone() };
            if n.end <= n.start {
                continue;
            }
            if (s.start..s.stop).contains(&n.start) {
                owned.push(n);
            } else if n.start < s.start && n.end > s.start {
                context.entry((&note.instrument, note.pitch)).or_default().push((s.start, s.left, n));
            }
        }
    }
    context.values_mut().for_each(|list| list.sort_by(|a, b| a.0.total_cmp(&b.0)));
    sort(&mut owned);
    let mut next = HashMap::<(String, i64), f64>::new();
    for n in owned.iter_mut().rev() {
        let limit = next.insert((n.instrument.clone(), n.pitch), n.start).unwrap_or(f64::INFINITY);
        if n.instrument == "drums" {
            continue;
        }
        for (seam, left, tail) in context.get(&(&*n.instrument, n.pitch)).into_iter().flatten().filter(|(seam, ..)| *seam >= n.start) {
            if *seam > n.end + 0.08 {
                break;
            }
            let same = (tail.start - n.start).abs() <= 0.08 || n.start < *left && (tail.start - left).abs() <= 0.08;
            if same && tail.end > n.end && tail.start < n.end {
                n.end = limit.min(tail.end);
            }
        }
    }
    owned
}

/// Order of notes in every result.
pub fn sort(notes: &mut [Note]) {
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then_with(|| (&a.instrument, a.pitch).cmp(&(&b.instrument, b.pitch))));
}

/// The note model, loaded when first needed.
pub struct Engine<'a> {
    pub cache: &'a Cache,
    pub device: &'a Device,
    pub weights: PathBuf,
    pub model: String,
    /// Part of every cache key.
    pub settings: Settings,
    pub loaded: RefCell<Option<Transcriber>>,
    /// Problems and how they were handled, for the result.
    pub events: &'a RefCell<Vec<Value>>,
}
#[derive(Clone)]
pub struct Settings {
    /// Model, device and precision.
    pub runtime: Value,
    pub chunk_seconds: i64,
    pub retry: bool,
    pub skip_silence: bool,
    pub silence_db: f64,
}
/// What to transcribe, and its share of the progress bar.
pub struct Task<'a> {
    pub path: &'a Path,
    pub instruments: &'a [String],
    pub stage: &'a str,
    pub begin: f64,
    pub end: f64,
    pub activity: Option<&'a Activity>,
}

impl Engine<'_> {
    /// Whether half precision is used.  It halves the memory of the large model; the smaller
    /// ones fit without it and are as fast.
    pub fn half(weights: &Path) -> bool {
        match std::env::var("STEMLINE_PRECISION").as_deref() {
            Ok("half") => true,
            Ok("full") => false,
            _ => std::fs::metadata(weights).is_ok_and(|m| m.len() > 2 << 30),
        }
    }

    fn hear(&self, path: &Path, label: &str, task: &Task, (begin, end): (f64, f64), offset: f64, duration: f64) -> Result<Vec<Note>> {
        let mut slot = self.loaded.borrow_mut();
        if slot.is_none() {
            emit(0.2, "採譜モデルを読み込んでいます");
            let loaded = Transcriber::load(&self.weights, self.device, Self::half(&self.weights), |done, total| {
                emit(0.2, &format!("{} を読み込み中 · 重み {done}/{total}", self.model));
                Ok(())
            })?;
            *slot = Some(loaded);
        }
        let shown = Cell::new(Instant::now());
        let heard = slot.as_mut().unwrap().transcribe(path, task.instruments, |done, total, chunk, notes| {
            if chunk || shown.get().elapsed() >= Duration::from_secs(2) {
                emit(begin + (end - begin) * done as f64 / total.max(1) as f64, &format!("{label} · 処理ブロック {done}/{total} 完了 · ノート {} 件", notes.len()));
                live_roll(&self.cache.folder, label, offset, duration, notes);
                shown.set(Instant::now());
            }
            Ok(())
        })?;
        live_roll(&self.cache.folder, label, offset, duration, &heard);
        Ok(heard.into_iter().map(note).collect())
    }

    fn once(&self, task: &Task, chunk_seconds: i64, source: &str) -> Result<Vec<Note>> {
        let (cache, settings) = (self.cache, &self.settings);
        let key = json!({"runtime": settings.runtime, "chunk_seconds": chunk_seconds, "skip_silence": settings.skip_silence, "silence_db": settings.silence_db,
            "instruments": task.instruments, "source_sha256": source});
        if let Some(saved) = cache.get(task.stage, &key) {
            emit(task.end, &format!("{}：保存済み結果を再利用", task.stage));
            return Ok(saved);
        }
        let own = if task.activity.is_none() && settings.skip_silence { Some(analyze(task.path, settings.silence_db)?) } else { None };
        let activity = task.activity.or(own.as_ref());
        if activity.is_some_and(|a| a.silent) {
            emit(task.end, &format!("{}：無音のため省略", task.stage));
            cache.put(task.stage, &key, &Vec::<Note>::new())?;
            return Ok(Vec::new());
        }
        let mut audio = wav::Reader::open(task.path)?;
        let duration = audio.frames as f64 / audio.rate as f64;
        let part = |at: f64| task.begin + (task.end - task.begin) * at / duration;
        let result = if chunk_seconds == 0 {
            self.hear(task.path, task.stage, task, (task.begin, task.end), 0., duration)?
        } else {
            let (size, total) = (chunk_seconds as f64, (duration.ceil() / chunk_seconds as f64).ceil() as usize);
            let mut sections = Vec::new();
            for index in 0..total {
                let start = index as f64 * size;
                let stop = duration.min(start + size);
                let (left, right) = ((start - 5.).max(0.), duration.min(stop + 5.));
                let label = format!("{} · 区間 {}/{total}（{start:.0}〜{stop:.1}秒）", task.stage, index + 1);
                let mut section_key = key.clone();
                (section_key["left"], section_key["right"]) = (left.into(), right.into());
                let (stage, saved) = (format!("{}-chunk", task.stage), cache.get(&format!("{}-chunk", task.stage), &section_key));
                let notes = match saved {
                    Some(notes) => notes,
                    None => {
                        let notes = if activity.is_some_and(|a| !a.intersects(left, right)) { Vec::new() } else {
                            let at = |seconds: f64| (seconds * audio.rate as f64).round_ties_even() as usize;
                            let folder = cache.folder.join("checkpoints");
                            std::fs::create_dir_all(&folder)?;
                            let file = folder.join("working-chunk.wav");
                            let mut out = wav::Writer::create(&file, audio.rate, audio.channels, wav::Format::Float32)?;
                            out.write(&audio.read(at(left), at(right) - at(left))?)?;
                            out.finish()?;
                            let notes = self.hear(&file, &label, task, (part(start), part(stop)), left, duration);
                            let _ = std::fs::remove_file(file);
                            notes?
                        };
                        cache.put(&stage, &section_key, &notes)?;
                        notes
                    }
                };
                sections.push(Section { start, stop, left, right, notes });
                emit(part(stop), &format!("{label} · 区間完了"));
            }
            merge_sections(&sections)
        };
        cache.put(task.stage, &key, &result)?;
        Ok(result)
    }

    /// Transcribe or reuse a saved result.  If memory runs out, try once more in short sections.
    pub fn transcribe(&self, task: &Task) -> Result<Vec<Note>> {
        let source = digest(task.path)?;
        let key = json!({"runtime": self.settings.runtime, "stage": task.stage, "instruments": task.instruments, "chunk_seconds": self.settings.chunk_seconds, "source_sha256": source});
        let earlier: Option<Value> = if self.settings.retry { self.cache.get("transcription-recovery", &key) } else { None };
        if let Some(earlier) = &earlier {
            let mut event = earlier.clone();
            event["resumed"] = true.into();
            self.events.borrow_mut().push(event);
        }
        let chunk = if earlier.is_some() { 30 } else { self.settings.chunk_seconds };
        let error = match self.once(task, chunk, &source) {
            Err(error) if resources::is_memory(&error) => error,
            other => return other,
        };
        eprintln!("{error:#}");
        let duration = wav::Reader::open(task.path).map(|a| a.frames as f64 / a.rate as f64)?;
        let retry = self.settings.retry && earlier.is_none() && chunk != 30 && duration > 30.;
        let mut notice = json!({"kind": "out_of_memory", "stage": task.stage, "retry_chunk_seconds": 30, "cache_enabled": self.cache.enabled, "automatic_retry": retry,
            "message": "メモリ不足です。保存済み工程は保持しています。区間を短くするか、より小さいモデルで再実行してください。"});
        resources::write_recovery(&self.cache.folder, &notice)?;
        self.loaded.take();
        if !retry {
            self.events.borrow_mut().push(notice.clone());
            bail!(resources::Limit(notice["message"].as_str().unwrap().to_owned()));
        }
        emit(task.begin, &format!("{}：メモリ不足のため30秒区間で再開しています", task.stage));
        self.cache.put("transcription-recovery", &key, &notice)?;
        match self.once(task, 30, &source) {
            Ok(notes) => {
                notice["recovered"] = true.into();
                notice["message"] = "メモリ不足から30秒区間の採譜で復帰しました。".into();
                self.cache.put("transcription-recovery", &key, &notice)?;
                resources::write_recovery(&self.cache.folder, &notice)?;
                self.events.borrow_mut().push(notice);
                Ok(notes)
            }
            Err(error) if resources::is_memory(&error) => {
                notice["automatic_retry"] = false.into();
                resources::write_recovery(&self.cache.folder, &notice)?;
                bail!(resources::Limit(notice["message"].as_str().unwrap().to_owned()))
            }
            Err(error) => Err(error),
        }
    }
}

fn note(heard: Heard) -> Note {
    Note { pitch: heard.pitch.into(), start: heard.start.max(0.), end: heard.end.max(heard.start + 0.01), velocity: 80, articulation: None, instrument: heard.instrument }
}

/// The latest seconds of the notes found so far, for the piano roll shown during a job.
fn live_roll(folder: &Path, stage: &str, offset: f64, duration: f64, notes: &[Heard]) {
    let span = duration.min(20.);
    let recent = &notes[notes.len().saturating_sub(640)..];
    let last = duration.min(offset + recent.iter().map(|n| n.end).fold(0., f64::max));
    let start = offset.max(last - span * 0.8).min(duration - span);
    let shown: Vec<Value> = recent.iter().filter(|n| n.end + offset > start && n.start + offset < duration)
        .map(|n| json!({"instrument": n.instrument, "pitch": n.pitch, "start": n.start + offset, "end": duration.min(n.end + offset)})).collect();
    // A missed display update must not interrupt transcription.
    let _ = store::write_json(&folder.join("live-roll.json"), &json!({"stage": stage, "start": start, "span": span, "notes": shown}));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(instrument: &str, start: f64, end: f64) -> Note {
        Note { instrument: instrument.into(), pitch: 60, start, end, velocity: 80, articulation: None }
    }
    fn section(start: f64, stop: f64, left: f64, right: f64, notes: Vec<Note>) -> Section {
        Section { start, stop, left, right, notes }
    }

    #[test]
    fn seams() {
        let merged = merge_sections(&[section(0., 60., 0., 65., vec![n("voice", 58., 65.), n("drums", 59., 59.1)]), section(60., 90., 55., 90., vec![n("voice", 3., 15.), n("voice", 20., 21.), n("drums", 4., 4.1)])]);
        assert_eq!(merged, [n("voice", 58., 70.), n("drums", 59., 59.1), n("voice", 75., 76.)]);
        // A note that began before the context of the next section continues from its start.
        let merged = merge_sections(&[section(0., 30., 0., 35., vec![n("voice", 10., 35.)]), section(30., 60., 25., 60., vec![n("voice", 0., 13.)])]);
        assert_eq!(merged, [n("voice", 10., 38.)]);
        // A repeated attack is not swallowed by the tail of the note before it.
        let merged = merge_sections(&[section(0., 30., 0., 35., vec![n("voice", 29., 31.)]), section(30., 60., 25., 60., vec![n("voice", 4., 8.), n("voice", 6., 7.)])]);
        assert_eq!(merged, [n("voice", 29., 31.), n("voice", 31., 32.)]);
    }
}
