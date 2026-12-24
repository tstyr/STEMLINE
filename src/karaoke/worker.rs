//! Karaoke stages in a process of their own: `stemline run-karaoke <folder of the run>`.
use super::{audio::{Report, aligned, build, lyrics, melody, parts, prepare, save_melody}, catalog, scene::Scene, settings::{Settings, audio_key}, video};
use crate::{dsp::wav::{self, Reader, Writer}, lyrics as recognition, model::{self, Model, lyrics::Lyrics, music::Note, parse}, store, vst};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{fs, path::{Path, PathBuf}};

/// Everything a run needs, so that later edits do not affect it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Request {
    pub kind: String,
    pub duration: f64,
    pub all_stems: bool,
    pub replace_stems: bool,
    /// Options of the analysis with those of the run.
    pub options: Value,
    pub settings: Settings,
    pub notes: Vec<Note>,
    pub lyrics: Option<Lyrics>,
    /// Seconds whose lyrics are recognized again.
    pub lyrics_range: Option<(f64, f64)>,
    pub audio_key: String,
    pub scene: Option<Scene>,
    pub background: Option<PathBuf>,
    /// Exported performance that replaces the accompaniment.
    pub vst_zip: Option<PathBuf>,
    /// Plugin chain that plays the guide.
    pub vst_guide: Option<Value>,
    #[serde(skip)]
    pub vst_guide_gain: f64,
}
impl Request {
    /// Files of virtual instruments that the generated audio depends on.
    pub fn sources(&self) -> Vec<&Path> {
        let sound = self.vst_guide.as_ref().and_then(|chain| chain["state"].as_str().or(chain["amp_state"].as_str())).map(Path::new);
        sound.into_iter().chain(self.vst_zip.as_deref()).collect()
    }
}

/// Generate guide, accompaniment and mix unless they exist.  One older version is kept.
fn cached_audio(folder: &Path, work: &Path, request: &mut Request, report: Report) -> Result<PathBuf> {
    let root = folder.join("karaoke/audio");
    fs::create_dir_all(&root)?;
    let target = root.join(&request.audio_key);
    if ["mix", "guide", "backing"].iter().all(|name| target.join(format!("{name}.wav")).is_file()) {
        return Ok(target);
    }
    let scratch = work.join("audio-work");
    fs::create_dir(&scratch)?;
    if let Some(chain) = request.vst_guide.as_ref().filter(|_| !request.notes.is_empty()) {
        let shift = 12 * request.settings.octave;
        let instrument = chain["instrument"].as_str().unwrap_or("acoustic_piano");
        let notes: Vec<Note> = request.notes.iter().map(|n| Note { pitch: (n.pitch + shift).clamp(0, 127), instrument: instrument.to_owned(), ..n.clone() }).collect();
        let path = scratch.join("vst-guide.wav");
        vst::render(chain, &notes, request.duration + 0.1, &path).context("VSTガイドを生成できませんでした")?;
        let (rate, channels) = wav::read(&path)?;
        let peak = channels.iter().flatten().fold(0f32, |peak, v| if v.is_finite() { peak.max(v.abs()) } else { f32::INFINITY });
        ensure!(rate == 44100 && (1e-5..f32::INFINITY).contains(&peak), "VSTガイドが無音、または形式が一致しません");
        request.vst_guide_gain = (0.35 / peak as f64).min(1.);
    }
    build(folder, &scratch, request, report)?;
    for entry in fs::read_dir(&scratch)?.flatten() {
        if !["mix.wav", "guide.wav", "backing.wav"].iter().any(|name| entry.file_name() == *name) {
            fs::remove_file(entry.path())?;
        }
    }
    let _ = fs::remove_dir_all(&target);
    store::replace(&scratch, &target)?;
    let mut older: Vec<_> = fs::read_dir(&root)?.flatten().filter(|e| e.path() != target && e.path().is_dir()).filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path()))).collect();
    older.sort_by(|a, b| b.cmp(a));
    for (_, path) in older.iter().skip(1) {
        let _ = fs::remove_dir_all(path);
    }
    Ok(target)
}

/// Lyrics of the whole song, or of a part that then replaces the lines there.
fn sync_lyrics(folder: &Path, work: &Path, request: &Request, report: Report) -> Result<Value> {
    let path = folder.join("karaoke/lyrics.json");
    let Some((start, end)) = request.lyrics_range else {
        let found = lyrics(folder, &request.options, report)?;
        store::write_json(&path, &found)?;
        return Ok(found);
    };
    let part = tempfile::Builder::new().prefix("lyrics-").tempdir_in(work)?;
    let mut source = Reader::open(&folder.join("stem_vocals.wav"))?;
    let sample = |seconds: f64| (seconds * source.rate as f64).round_ties_even() as usize;
    let (first, last) = (sample(start), sample(end));
    let offset = first as f64 / source.rate as f64;
    let mut target = Writer::create(&part.path().join("stem_vocals.wav"), source.rate, source.channels, wav::Format::Float32)?;
    for at in (first..last).step_by(source.rate) {
        target.write(&source.read(at, source.rate.min(last - at))?)?;
    }
    target.finish()?;
    let mut options = request.options.clone();
    options["start"] = (options["start"].as_f64().unwrap_or(0.) + offset).into();
    let found: Lyrics = parse(lyrics(part.path(), &options, report)?)?;
    let merged = merge(request.lyrics.as_ref(), found, (start, end), offset)?;
    store::write_json(&path, &merged)?;
    Ok(model::dump(&merged))
}
/// Put lines found in a part of the song, with times from `offset`, between the existing ones.
fn merge(existing: Option<&Lyrics>, mut found: Lyrics, (start, end): (f64, f64), offset: f64) -> Result<Lyrics> {
    for line in &mut found.segments {
        (line.start, line.end) = (line.start + offset, line.end + offset);
        line.words.iter_mut().for_each(|w| (w.start, w.end) = (w.start + offset, w.end + offset));
    }
    let mut merged = existing.unwrap_or(&found).clone();
    merged.segments = existing.iter().flat_map(|l| &l.segments).filter(|l| l.end <= start || l.start >= end).cloned().chain(found.segments).collect();
    merged.segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    merged.edited = true;
    merged.check()?;
    Ok(merged)
}

/// Language of lyrics from the catalogue, judged by their script.
fn script(text: &str) -> &'static str {
    let any = |range: std::ops::RangeInclusive<char>| text.chars().any(|c| range.contains(&c));
    if any('\u{3040}'..='\u{30ff}') { "ja" } else if any('\u{ac00}'..='\u{d7af}') { "ko" } else if any('\u{3400}'..='\u{9fff}') { "zh" } else { "en" }
}

/// Lyrics given by the user or found in the catalogue are aligned, others recognized.
fn recognize(folder: &Path, options: &Value, report: Report) -> Result<()> {
    ensure!(recognition::ready(), "歌詞エンジンを導入してください");
    let with = |changes: Value| {
        let mut options = options.clone();
        options.as_object_mut().unwrap().extend(changes.as_object().cloned().unwrap_or_default());
        options
    };
    let is_empty = |found: &Value| found["segments"].as_array().is_none_or(Vec::is_empty);
    let own = options["lyrics_text"].as_str().map(str::trim).filter(|t| !t.is_empty()).map(str::to_owned);
    let given = own.is_some();
    let text = own.or_else(|| {
        (options["karaoke_lookup"] == true).then(|| {
            report(0., "歌詞を照合しています");
            catalog::lookup(&options["karaoke_metadata"])
        })?
    });
    let path = folder.join("karaoke/lyrics.json");
    if let Some(text) = text {
        report(0.05, "歌詞同期");
        let language = options["lyrics_language"].as_str().filter(|l| *l != "auto").unwrap_or_else(|| script(&text));
        match lyrics(folder, &with(json!({"lyrics_mode": "align", "lyrics_text": text, "lyrics_language": language})), report) {
            Ok(found) if !is_empty(&found) => return store::write_json(&path, &found),
            Ok(_) if given => bail!("歌詞を同期できませんでした"),
            Err(error) if given => return Err(error),
            _ => (),
        }
    }
    report(0.06, "歌詞認識");
    let found = lyrics(folder, &with(json!({"lyrics_mode": "extract"})), report)?;
    ensure!(!is_empty(&found), "歌詞を認識できませんでした。モデルまたは入力歌詞を確認してください");
    store::write_json(&path, &found)
}

/// Run the missing stages one after another.  What a stage delivers stays usable if another fails.
pub fn produce(folder: &Path, work: &Path, mut request: Request, report: Report) -> Result<Value> {
    let root = folder.join("karaoke");
    fs::create_dir_all(&root)?;
    let mut issues: Vec<Value> = Vec::new();
    let mut stage = |label: &str, left: f64, right: f64, failure: &str, action: &mut dyn FnMut(Report) -> Result<()>| {
        report(left, label);
        let outcome = action(&mut |done, text| report(left + (right - left) * done, text));
        if let Err(error) = &outcome {
            // Details stay on this computer; the user reads what to do.
            eprintln!("{label}: {error:?}");
            issues.push(json!({"stage": label, "message": failure}));
        }
        outcome.is_ok()
    };
    let sung = || parts(folder).contains(&"vocals");
    let all = request.settings.backing == "sum" || !sung();
    stage("音源分離", 0.02, 0.41, "分離できませんでした。空き容量を確認し、CPUに切り替えて再試行できます。", &mut |report| {
        let parts = prepare(folder, &request.options, report, all, false)?;
        note_separation(&root, &parts)
    });
    let published = |name: &str| store::read_optional(&root.join(name));
    let take = published("melody.json")?;
    let edited = take.as_ref().is_some_and(|t| t["source"] == "edited");
    if let Some(take) = &take {
        request.notes = notes(take)?;
    }
    let mut searched = true;
    if request.notes.is_empty() && sung() && !edited {
        searched = stage("メロディ解析", 0.42, 0.59, "歌唱音程を抽出できませんでした。", &mut |report| {
            melody(folder, &request.options, report)?;
            request.notes = notes(&store::read_json(&root.join("melody.json"))?)?;
            Ok(())
        });
    }
    if !request.notes.is_empty() && !root.join("melody.json").is_file() {
        save_melody(&root, &request.notes, "project")?;
    }
    if sung() || request.settings.backing == "vst" {
        stage("ガイド生成", 0.6, 0.69, "試聴音を生成できませんでした。音色と空き容量を確認してください。", &mut |report| {
            request.audio_key = audio_key(folder, &request.settings, &request.notes, &request.sources())?;
            cached_audio(folder, work, &mut request, report).map(|_| ())
        });
    }
    if request.lyrics.is_none() && sung() && published("lyrics.json")?.is_none_or(|l| l["segments"].as_array().is_none_or(Vec::is_empty)) {
        stage("歌詞認識・同期", 0.7, 0.98, "歌詞を生成できませんでした。詳細編集でモデルや歌詞を変更して再試行できます。",
            &mut |report| recognize(folder, &request.options, report));
    }
    if request.notes.is_empty() && sung() && searched && !edited {
        issues.push(json!({"stage": "メロディ解析", "message": "歌唱ノートが見つかりませんでした。"}));
    }
    let result = json!({"issues": issues, "stems": parts(folder)});
    store::write_json(&root.join("production.json"), &result)?;
    Ok(result)
}
fn notes(take: &Value) -> Result<Vec<Note>> {
    Ok(serde_json::from_value(take["notes"].clone())?)
}
/// Remember how the parts were made, unless they were there before.
fn note_separation(root: &Path, parts: &Value) -> Result<()> {
    let path = root.join("separation.json");
    if parts["reused"] == true && path.is_file() { Ok(()) } else { store::write_json(&path, parts) }
}
/// A stage succeeded that had failed before.
fn clear_issue(folder: &Path, stage: &str) -> Result<()> {
    let path = folder.join("karaoke/production.json");
    let Some(mut result) = store::read_optional(&path)? else { return Ok(()) };
    result["issues"].as_array_mut().context("production.json")?.retain(|issue| issue["stage"] != stage);
    store::write_json(&path, &result)
}

fn run(work: &Path) -> Result<()> {
    let folder = work.ancestors().nth(3).context("フォルダーが不正です")?;
    let mut request: Request = serde_json::from_value(store::read_json(&work.join("request.json"))?)?;
    let mut report = |progress: f64, stage: &str| {
        // A missed update must not interrupt the work.
        let _ = store::write_json(&work.join("progress.json"), &json!({"progress": (progress.clamp(0., 1.) * 1e4).round_ties_even() / 1e4, "stage": stage}));
    };
    let (kind, options) = (request.kind.clone(), request.options.clone());
    let result = match &*kind {

        "produce" => produce(folder, work, request, &mut report)?,
        "prepare" => {
            let parts = prepare(folder, &options, &mut report, request.all_stems, request.replace_stems)?;
            note_separation(&folder.join("karaoke"), &parts)?;
            clear_issue(folder, "音源分離")?;
            parts
        }
        kind @ ("melody" | "lyrics") => {
            if !aligned(&folder.join("stem_vocals.wav"), &folder.join("audio.wav")) {
                prepare(folder, &options, &mut |done, stage| report(0.45 * done, stage), false, false)?;
            }
            let mut report = |done: f64, stage: &str| report(0.45 + 0.55 * done, stage);
            let (result, count, stage) = if kind == "melody" {
                let found = melody(folder, &options, &mut report)?;
                (found.clone(), found["notes"].as_u64(), "メロディ解析")
            } else {
                let found = sync_lyrics(folder, work, &request, &mut report)?;
                let lines = found["segments"].as_array().map(|s| s.len() as u64);
                (json!({"lines": lines}), lines, "歌詞認識・同期")
            };
            if count.is_some_and(|count| count > 0) {
                clear_issue(folder, stage)?;
            }
            result
        }
        kind => {
            let audio = cached_audio(folder, work, &mut request, &mut |done, stage| report(0.2 * done, stage))?;
            clear_issue(folder, "ガイド生成")?;
            let mut result = json!({"audio_key": request.audio_key});
            if kind == "video" {
                let encoder = video::encode(work, &request, &audio.join("mix.wav"), &mut |done, stage| report(0.2 + 0.8 * done, stage))?;
                let settings = &request.settings;
                result = json!({"audio_key": request.audio_key, "encoder": encoder, "width": settings.width(), "height": settings.height, "fps": settings.fps, "duration": request.duration});
            }
            result
        }
    };
    store::write_json(&work.join("result.json"), &result)?;
    report(1., "完了");
    Ok(())
}
/// The last words of a failed process are shown to the user.
pub fn main(work: &Path) -> Result<()> {
    if let Err(error) = run(work) {
        eprintln!("{error:#}");
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognized_part_replaces_the_lines_there() {
        let lyrics = |segments: Value| parse::<Lyrics>(json!({"mode": "align", "language": "ja", "model": "test", "source": "vocals", "segments": segments})).unwrap();
        let existing = lyrics(json!([{"start": 0.1, "end": 0.4, "text": "前"}, {"start": 0.8, "end": 1, "text": "古い"}, {"start": 1.25, "end": 2, "text": "後"}]));
        let found = lyrics(json!([{"start": 0.125, "end": 0.25, "text": "次", "words": [{"start": 0.125, "end": 0.25, "text": "次"}]}]));
        let merged = merge(Some(&existing), found, (0.75, 1.25), 0.75).unwrap();
        assert_eq!(merged.segments.iter().map(|l| (&*l.text, l.start)).collect::<Vec<_>>(), [("前", 0.1), ("次", 0.875), ("後", 1.25)]);
        assert_eq!((merged.segments[1].words[0].end, merged.edited), (1., true));
    }

    #[test]
    fn another_attempt_keeps_what_is_finished() {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path();
        for name in ["audio", "stem_vocals", "stem_bass", "stem_drums", "stem_other"] {
            let mut file = Writer::create(&folder.join(format!("{name}.wav")), 44100, 2, wav::Format::Pcm16).unwrap();
            file.write(&[0.1; 8820]).unwrap();
            file.finish().unwrap();
        }
        let (root, work) = (folder.join("karaoke"), folder.join("run"));
        fs::create_dir_all(&root).unwrap();
        fs::create_dir(&work).unwrap();
        let notes: Vec<Note> = serde_json::from_value(json!([{"instrument": "voice", "pitch": 69, "start": 0.01, "end": 0.08}])).unwrap();
        save_melody(&root, &notes, "f0").unwrap();
        store::write_json(&root.join("lyrics.json"), &json!({"segments": [{"start": 0.02, "end": 0.09, "text": "風"}]})).unwrap();
        let mut attempt = || {
            let result = produce(folder, &work, Request { duration: 0.1, ..Request::default() }, &mut |_, _| ()).unwrap();
            assert_eq!(result["issues"], json!([]));
            let audio = fs::read_dir(root.join("audio")).unwrap().flatten().flat_map(|e| fs::read_dir(e.path()).unwrap().flatten()).map(|e| e.path());
            audio.chain([root.join("melody.json")]).map(|path| (fs::metadata(&path).unwrap().modified().unwrap(), path)).collect::<Vec<_>>()
        };
        let first = attempt();
        assert_eq!((first.len(), attempt()), (4, first));
    }
}
