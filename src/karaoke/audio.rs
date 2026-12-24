//! Sound of a karaoke project: separated parts, melody, lyrics, and the mix with a guide tone.
use super::{STEMS, pitch, readings, settings::Settings, worker::{self, Request}};
use crate::{dsp::wav::{Format, Reader, Writer}, engine::{cache::Cache, emit, resources::{available_ram, free_disk, is_memory}}, install::digest, lyrics, media,
    model::{music::{Note, midi}, timeline::Timeline}, models, nn::{self, Device}, npz, paths, process, separation::{self, Wanted}, store};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, f64::consts::PI, fs, path::Path, time::Duration};

/// Gets the finished part of a stage and what is being done.
pub type Report<'a> = &'a mut dyn FnMut(f64, &str);

/// Whether a separated part has the format and length of the project's audio.
pub fn aligned(path: &Path, original: &Path) -> bool {
    let layout = |path: &Path| Reader::open(path).map(|r| (r.rate, r.channels, r.frames)).ok();
    layout(path).is_some_and(|found| Some(found) == layout(original))
}
/// Names of the usable parts of a job.
pub fn parts(folder: &Path) -> Vec<&'static str> {
    STEMS.into_iter().filter(|name| aligned(&folder.join(format!("stem_{name}.wav")), &folder.join("audio.wav"))).collect()
}

const MISSING: &str = "推論エンジンが未導入です。scripts/Install-Engine.ps1 を実行してください";

fn choose(options: &Value) -> Result<Device> {

    Device::choose(if options["device"] == "cpu" { "cpu" } else { "auto" })
}
fn text<'a>(options: &'a Value, key: &str, default: &'a str) -> &'a str {
    options[key].as_str().unwrap_or(default)
}

/// Separate the audio unless usable parts exist.  They are replaced together, and only once all
/// of them are complete.
pub fn prepare(folder: &Path, options: &Value, report: Report, all: bool, replace: bool) -> Result<Value> {
    let original = folder.join("audio.wav");
    let required = if all { &STEMS[..] } else { &["vocals"] };
    let present = parts(folder);
    if required.iter().all(|name| present.contains(name)) && !replace {
        return Ok(json!({"stems": present, "device": null, "reused": true}));
    }
    let audio = Reader::open(&original)?;
    ensure!((audio.rate, audio.channels) == (44100, 2), "分離には44.1kHzステレオのプロジェクト音声が必要です");
    let needed = audio.frames * 2 * 4 * (required.len() * 2 + 2);
    ensure!(free_disk(folder).is_none_or(|free| free >= needed as u64), "分離用の空き容量が不足しています");
    let memory = available_ram();
    ensure!(memory.is_none_or(|m| m >= 512 << 20), "音源分離に使えるメモリが不足しています");
    let model = text(options, "karaoke_separation_model", "htdemucs");
    nn::load(&paths::runtime()).context(MISSING)?;
    let weights = models::separation(model, |text| { report(0., text); Ok(()) })?;
    let mut cache = Cache::new(folder, options["use_cache"] != false)?;
    let root = folder.join("karaoke");
    fs::create_dir_all(&root)?;
    let mut run = |device: &Device, window: usize, report: Report| -> Result<()> {
        let mut settings = separation::Settings::preset(text(options, "separation_quality", "standard"), Some(model));
        settings.window_seconds = window;
        let work = tempfile::Builder::new().prefix("separation-").tempdir_in(&root)?;
        cache.folder = work.path().to_owned();
        let key = json!({"device": if device.is_gpu() { "cuda" } else { "cpu" }, "settings": settings, "input_sha256": digest(&original)?});
        if !all || cache.restore_stems("stems", &key, &STEMS).is_none() {
            let wanted = if all { Wanted::All } else { Wanted::Vocals };
            let names = separation::separate(&original, work.path(), &weights, device, &settings, wanted, |(start, _, duration, index, total)| {
                report(start / duration.max(0.1), &format!("音源分離 · {index}/{total} · {}", if device.is_gpu() { "GPU" } else { "CPU" }));
                Ok(())
            })?;
            if all {
                cache.save_stems("stems", &key, &names)?;
            }
        }
        let files = required.iter().map(|name| format!("stem_{name}.wav"));
        ensure!(files.clone().all(|name| aligned(&work.path().join(name), &original)), "分離音源と原曲のサンプル位置が一致しません");
        files.map(|name| store::replace(&work.path().join(&name), &folder.join(&name))).collect()
    };
    let mut device = choose(options)?;
    let mut fallback = options["device"] == "cuda" && !device.is_gpu();
    let window = if memory.is_some_and(|m| m < 4 << 30) { 30 } else { 60 };
    if let Err(error) = run(&device, window, report) {
        if !device.is_gpu() && (!is_memory(&error) || window == 30) {
            return Err(error);
        }
        eprintln!("音源分離: {error:?}");
        fallback |= device.is_gpu();
        device = Device::Cpu;
        report(0., "CPU・30秒区間で再試行しています");
        run(&device, 30, report)?;
    }
    Ok(json!({"stems": required, "device": if device.is_gpu() { "cuda" } else { "cpu" }, "fallback": fallback, "reused": false, "model": model}))
}

/// Separate only the voice of `source`, for audio exports that need it.  `folder` is the working
/// folder and gets `progress.json`; the finished file moves to `target`.
pub fn export_vocals(source: &Path, folder: &Path, target: &Path) -> Result<()> {
    nn::load(&paths::runtime()).context(MISSING)?;
    let weights = models::separation("htdemucs", |_| Ok(()))?;
    separation::separate(source, folder, &weights, &Device::choose("auto")?, &separation::Settings::preset("fast", None), Wanted::Vocals, |(_, _, _, index, total)| {
        // A missed update must not interrupt the work.
        let _ = store::write_json(&folder.join("progress.json"), &json!({"phase": "vocals", "vocal_window": index, "vocal_windows": total}));
        Ok(())
    })?;
    store::replace(&folder.join("stem_vocals.wav"), target)
}

/// Store a melody as notes and as a MIDI file.
pub fn save_melody(folder: &Path, notes: &[Note], source: &str) -> Result<()> {
    store::write_json(&folder.join("melody.json"), &json!({"notes": notes, "source": source}))?;
    let partial = folder.join("melody.mid.tmp");
    fs::write(&partial, midi(notes, &Timeline::default(), None))?;
    store::replace(&partial, &folder.join("melody.mid"))
}

/// Find the melody in the separated voice.
pub fn melody(folder: &Path, options: &Value, report: Report) -> Result<Value> {
    let root = folder.join("karaoke");
    fs::create_dir_all(&root)?;
    let source = folder.join("stem_vocals.wav");
    let (values, name, backend, confidence) = if options["pitch_backend"] == "rmvpe" {
        (pitch::rmvpe(&source, report)?, "rmvpe-directml", "rmvpe-directml", 0.35)
    } else {
        (pitch::yin(&source, report)?, "f0", "yin-cpu", 0.78)
    };
    let partial = root.join("f0.npz.tmp");
    npz::write(&partial, &values)?;
    store::replace(&partial, &root.join("f0.npz"))?;
    let audio = Reader::open(&source)?;
    let notes = pitch::notes(&values, audio.frames as f64 / audio.rate as f64, true, confidence);
    save_melody(&root, &notes, name)?;
    Ok(json!({"notes": notes.len(), "backend": backend}))
}

/// Recognize or align the words of `stem_vocals.wav` in `folder`, if necessary with a smaller
/// model on the CPU.
pub fn lyrics(folder: &Path, options: &Value, report: Report) -> Result<Value> {
    let mut options = options.clone();
    options["lyrics_source"] = "vocals".into();
    let device = choose(&options)?;
    nn::load(&paths::runtime()).context(MISSING)?;
    let found = lyrics::extract(folder, &options, &device, report).or_else(|error| {
        if !device.is_gpu() {
            return Err(error);
        }
        eprintln!("歌詞処理: {error:?}");
        if options["lyrics_model"] == "large-v3" {
            options["lyrics_model"] = "small".into();
        }
        report(0., &format!("歌詞処理をCPU・{}で再試行しています", text(&options, "lyrics_model", "small")));
        lyrics::extract(folder, &options, &Device::Cpu, report)
    })?;
    if found["language"] == "ja" && let Err(error) = readings::install(&mut |_| ()) {
        eprintln!("読み仮名の辞書を準備できませんでした: {error:?}");
    }
    Ok(found)
}

/// All stages for a new project, which goes through the queue like other analyses.
pub fn initial(folder: &Path, options: &Value) -> Result<()> {
    let root = folder.join("karaoke");
    fs::create_dir_all(&root)?;
    let produced = {
        let work = tempfile::Builder::new().prefix("production-").tempdir_in(&root)?;
        let audio = Reader::open(&folder.join("audio.wav"))?;
        let request = Request { options: options.clone(), settings: Settings::default(), duration: audio.frames as f64 / audio.rate as f64, ..Request::default() };
        worker::produce(folder, work.path(), request, &mut |progress, stage| emit(progress, stage))?
    };
    let mut result = json!({"candidates": {"direct": {"label": "カラオケ制作", "notes": []}}, "default_candidate": "direct", "stems": produced["stems"], "accuracy_verified": false});
    if let Some(lyrics) = store::read_optional(&root.join("lyrics.json"))? {
        result["lyrics"] = lyrics;
    }
    if produced["issues"].as_array().is_some_and(|i| !i.is_empty()) {
        result["lyrics_error"] = "一部の処理を完了できませんでした。カラオケ制作から再開できます。".into();
    }
    store::write_json(&folder.join("result.json"), &result)?;
    emit(1., "カラオケ素材の準備完了");
    Ok(())
}

/// The melody played by a simple synthesizer, computed second by second.
struct Guide<'a> {
    /// Notes with their first sample and the one after the last, by start.
    notes: Vec<(usize, usize, &'a Note)>,
    rate: usize,
    tone: &'a str,
    octave: i64,
}
impl<'a> Guide<'a> {
    fn new(notes: &'a [Note], rate: usize, tone: &'a str, octave: i64) -> Self {
        let sample = |seconds: f64| (seconds * rate as f64).round_ties_even() as usize;
        let mut notes: Vec<_> = notes.iter().map(|n| (sample(n.start), sample(n.end), n)).collect();
        notes.sort_by(|a, b| a.2.start.total_cmp(&b.2.start));
        Self { notes, rate, tone, octave }
    }
    fn block(&self, start: usize, length: usize) -> Vec<f32> {
        let (rate, mut out) = (self.rate as f64, vec![0f32; length]);
        for (onset, end, note) in self.notes.iter().take_while(|n| n.0 < start + length).filter(|n| n.1 > start) {
            let interval = 2f64.powf((note.pitch + 12 * self.octave - 69) as f64 / 12.);
            let level = 0.5 + note.velocity as f64 / 254.;
            for at in start.max(*onset)..(start + length).min(*end) {
                let seconds = (at - onset) as f64 / rate;
                let phase = seconds * 2. * PI * 440. * interval;

                let wave = match self.tone {
                    "triangle" => phase.sin().asin() * (2. / PI),
                    "soft" => 0.82 * phase.sin() + 0.13 * (2. * phase).sin() + 0.05 * (3. * phase).sin(),
                    _ => phase.sin(),
                };
                let envelope = (seconds / 0.009).min(((end - onset) as f64 / rate - seconds) / 0.028).min(1.);
                let out = &mut out[at - start];
                *out = (*out as f64 + wave * envelope * 0.27 * level) as f32;
            }
        }
        out.iter_mut().for_each(|v| *v = v.clamp(-0.88, 0.88));
        out
    }
}

/// Samples as pairs of left and right.
fn stereo(source: &mut Reader, start: usize, length: usize) -> Result<Vec<f32>> {
    let samples = source.read(start, length)?;
    Ok(if source.channels == 1 { samples.iter().flat_map(|v| [*v; 2]).collect() } else { samples })
}

/// Performances of the instruments in an archive of exported parts, decoded into `work`.
fn performance(archive: &Path, work: &Path) -> Result<Vec<Reader>> {
    let mut archive = zip::ZipArchive::new(fs::File::open(archive)?)?;
    let mut files: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for name in archive.file_names() {
        let Some((part, suffix)) = name.rsplit_once('.') else { continue };
        let Some(rank) = ["wav", "flac", "mp3"].iter().position(|s| *s == suffix) else { continue };
        if !["voice", "vocals", "mix"].contains(&part) && files.get(part).is_none_or(|found| rank < found.0) {
            files.insert(part.to_owned(), (rank, name.to_owned()));
        }
    }
    ensure!(!files.is_empty(), "VST書き出しに伴奏パートがありません");
    files.values().enumerate().map(|(index, (_, name))| {
        let (packed, target) = (work.join(format!("part-{index}")), work.join(format!("part-{index}.wav")));
        std::io::copy(&mut archive.by_name(name)?, &mut fs::File::create(&packed)?)?;
        let (status, ..) = process::output(process::command(media::ffmpeg()?).args(["-nostdin", "-v", "error", "-i"]).arg(&packed).args(["-c:a", "pcm_f32le"]).arg(&target), Duration::from_secs(600))?;
        ensure!(status.success(), "VST伴奏の音声形式が原曲と一致しません");
        fs::remove_file(packed)?;
        Reader::open(&target)
    }).collect()
}

/// Write `guide.wav`, `backing.wav` and `mix.wav` into `work`, second by second.
pub fn build(folder: &Path, work: &Path, request: &Request, report: Report) -> Result<()> {
    let settings = &request.settings;
    let mut original = Reader::open(&folder.join("audio.wav"))?;
    let (rate, frames) = (original.rate, original.frames);
    let present = parts(folder);
    let method = match &*settings.backing {
        "auto" if STEMS[1..].iter().all(|name| present.contains(name)) => "sum",
        "auto" => "subtract",
        chosen => chosen,
    };
    let mut open = |name: &&str| -> Result<Reader> {
        ensure!(present.contains(name), "選択した方式に必要な分離音源がありません。音源分離を実行してください");
        Reader::open(&folder.join(format!("stem_{name}.wav")))
    };
    let mut accompaniment: Vec<Reader> = match method {
        "sum" => STEMS[1..].iter().map(&mut open).collect::<Result<_>>()?,
        "vst" => performance(request.vst_zip.as_deref().context("伴奏に使うVST書き出しを選んでください")?, work)?,
        _ => Vec::new(),
    };
    ensure!(accompaniment.iter().all(|part| part.rate == rate && part.frames >= frames), "VST伴奏の音声形式が原曲と一致しません");
    let mut voice = (method == "subtract" || settings.vocals != 0.).then(|| open(&"vocals")).transpose()?;
    let external = work.join("vst-guide.wav");
    let mut external = external.is_file().then(|| Reader::open(&external)).transpose()?;
    let synthesizer = Guide::new(&request.notes, rate, &settings.tone, settings.octave);
    let names = ["guide", "backing", "mix"];
    let create = |name: &str, channels| Writer::create(&work.join(format!("{name}.tmp.wav")), rate, channels, Format::Pcm16);
    let (mut guide_file, mut backing_file, mut mix_file) = (create(names[0], 1)?, create(names[1], 2)?, create(names[2], 2)?);
    let (volume, singing, guiding) = (settings.backing_volume as f32, settings.vocals as f32, settings.guide as f32);
    for (index, start) in (0..frames).step_by(rate).enumerate() {
        let length = rate.min(frames - start);
        let vocal = voice.as_mut().map(|v| stereo(v, start, length)).transpose()?;
        let mut backing = vec![0f32; length * 2];
        if method == "subtract" {
            backing = stereo(&mut original, start, length)?;
            backing.iter_mut().zip(vocal.iter().flatten()).for_each(|(b, v)| *b -= v);
        }
        for part in &mut accompaniment {
            backing.iter_mut().zip(stereo(part, start, length)?).for_each(|(b, v)| *b += v);
        }
        backing.iter_mut().for_each(|v| *v *= volume);
        let guide = match &mut external {
            Some(guide) => {
                let gain = request.vst_guide_gain as f32;
                let mut samples: Vec<f32> = stereo(guide, start, length)?.chunks_exact(2).map(|v| (v[0] + v[1]) / 2. * gain).collect();
                samples.resize(length, 0.);
                samples
            }
            None => synthesizer.block(start, length),
        };
        guide_file.write(&guide)?;
        backing_file.write(&backing.iter().map(|v| v.clamp(-0.999, 0.999)).collect::<Vec<_>>())?;
        let mut mix = backing;
        if let Some(vocal) = vocal.filter(|_| singing != 0.) {
            mix.iter_mut().zip(vocal).for_each(|(m, v)| *m += v * singing);
        }
        for (frame, guide) in mix.chunks_exact_mut(2).zip(&guide) {
            for value in frame {
                *value += guide * guiding;
                ensure!(value.is_finite(), "ミックスに不正なサンプルがあります");
                // Untouched in normal use, limited softly only above -1.4 dBFS.
                if value.abs() > 0.85 {
                    *value = value.signum() * (0.85 + 0.149 * ((value.abs() - 0.85) / 0.149).tanh());
                }
            }
        }
        mix_file.write(&mix)?;
        if index % 5 == 0 {
            report(start as f64 / frames as f64, "伴奏・ガイドをミックスしています");
        }
    }
    [guide_file, backing_file, mix_file].into_iter().try_for_each(Writer::finish)?;
    names.iter().try_for_each(|name| store::replace(&work.join(format!("{name}.tmp.wav")), &work.join(format!("{name}.wav"))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::karaoke::settings::audio_key;

    #[test]
    fn both_accompaniments_stay_aligned_with_the_original() {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path();
        for (name, peak) in [("audio", 0.4), ("stem_vocals", 0.15), ("stem_drums", 0.15), ("stem_bass", 0.06), ("stem_other", 0.04)] {
            let mut samples = vec![0f32; 88200];
            samples[17400..17402].fill(peak);
            let mut file = Writer::create(&folder.join(format!("{name}.wav")), 44100, 2, Format::Float32).unwrap();
            file.write(&samples).unwrap();
            file.finish().unwrap();
        }
        let note = |pitch: i64, start: f64, end: f64| serde_json::from_value::<Note>(json!({"instrument": "voice", "pitch": pitch, "start": start, "end": end})).unwrap();
        let mut request = Request { notes: vec![note(69, 0.31, 0.68)], ..Request::default() };
        let mut mixes = Vec::new();
        for method in ["sum", "subtract"] {
            request.settings.backing = method.into();
            build(folder, folder, &request, &mut |_, _| ()).unwrap();
            let read = |name: &str| Reader::open(&folder.join(name)).unwrap().read(0, 44100).unwrap();
            let mix = read("mix.wav");
            assert_eq!(mix.iter().step_by(2).enumerate().filter(|(_, v)| **v > 0.2).map(|(i, _)| i).collect::<Vec<_>>(), [8700]);
            let sounding = read("guide.wav").iter().position(|v| *v != 0.).unwrap();
            assert!((13671..13680).contains(&sounding), "{sounding}");
            mixes.push(mix);
        }
        assert!(mixes[0].iter().zip(&mixes[1]).all(|(a, b)| (a - b).abs() < 1. / 32767.));

        let key = |request: &Request| audio_key(folder, &request.settings, &request.notes, &[]).unwrap();
        let before = key(&request);
        request.settings.accent = "#123456".into();
        assert_eq!(key(&request), before);
        request.notes = vec![note(72, 0.48, 0.77)];
        assert_ne!(key(&request), before);
    }
}
