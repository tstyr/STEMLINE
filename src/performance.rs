//! Plays the parts of a project on local plugins and exports them as audio files:
//! `stemline run-export <folder of the run>`.
use crate::{dsp::wav::{self, Format, Reader, Writer}, engine::resources::is_gpu_failure, media, mix::{Part, blend_gain, expressive_notes, reference_levels}, model::music::Note, models, nn::{self, Device}, paths, process,
    separation::{self, Settings, Wanted}, store, vst::{self, host::RATE}};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs::{self, File}, io::{Read, Seek, SeekFrom, Write}, path::{Path, PathBuf}, time::Duration};

pub const FORMATS: [&str; 3] = ["wav", "flac", "mp3"];
/// Working files in the folder of a run.
pub const SCRATCH: [&str; 5] = ["audio.tmp", "track.tmp", "track-compressed.tmp", "mix.tmp", "stem_vocals.wav"];
/// Seconds for notes to fade out after the end of the song.
const TAIL: f64 = 1.5;

pub fn run(folder: &Path) -> Result<()> {
    let request = store::read_json(&folder.join("request.json"))?;
    let song = request["duration"].as_f64().context("duration")?;
    let samples = |seconds: f64| (seconds * RATE as f64).round_ties_even() as usize;
    let frames = samples(song + TAIL);
    let report = |value: Value| store::write_json(&folder.join("progress.json"), &value);
    let vocals = request["vocals"].as_str().map(PathBuf::from);
    if let Some(path) = vocals.as_ref().filter(|p| !p.is_file()) {
        separate(folder, path, &report).context("ボーカル音源分離に失敗しました")?;
    }
    let tracks: Vec<Track> = request["tracks"].as_array().context("tracks")?.iter().map(Track::new).collect::<Result<_>>()?;
    let levels = reference_levels(&tracks.iter().map(Track::part).collect::<Vec<_>>(), RATE)?;
    let formats: Vec<&str> = request["formats"].as_array().context("formats")?.iter().filter_map(Value::as_str).collect();
    let mut archive = Archive { zip: zip::ZipWriter::new(File::create(folder.join("audio.tmp"))?), folder, formats: &formats, names: Vec::new() };
    let mut mix = None;
    if let Some(path) = vocals {
        let mut sum = Mix::new(folder, frames)?;
        sum.add_vocals(&path, samples(song))?;
        archive.add("vocals", 2, &mut |sink| sum.play(sink))?;
        mix = Some(sum);
    }
    for (index, track) in tracks.iter().enumerate() {
        report(json!({"phase": "render", "completed_tracks": index, "total_tracks": tracks.len(), "current_track": track.instrument}))?;
        let notes = expressive_notes(&track.part(), RATE)?;
        let mut audio = vst::play(track.chain, track.instrument, &notes, frames as f64 / RATE as f64).with_context(|| format!("{} のVSTを実行できませんでした", track.instrument))?;
        ensure!((1..=2).contains(&audio.len()), "{} のVST出力チャンネル数が不正です", track.instrument);
        ensure!(audio.iter().all(|c| c.len() + 2 >= frames), "{} のVST出力が短すぎます", track.instrument);
        audio.iter_mut().for_each(|c| c.resize(frames, 0.));
        let peak = audio.iter().flatten().fold(0f32, |peak, v| if v.is_finite() { peak.max(v.abs()) } else { f32::INFINITY }) as f64;
        ensure!((1e-7..f64::INFINITY).contains(&peak), "{} のVST出力が無音、または不正です", track.instrument);
        let gain = blend_gain(&audio, levels.get(track.instrument).copied(), peak);
        archive.add(track.instrument, audio.len(), &mut |sink| (0..frames).step_by(RATE).try_for_each(|start| sink(&wav::interleaved(&audio, start, RATE, gain))))?;
        if let Some(mix) = &mut mix {
            mix.add(&audio, gain)?;
        }
    }
    if let Some(mut mix) = mix {
        report(json!({"phase": "mix", "completed_tracks": tracks.len(), "current_track": null}))?;
        archive.add("mix", 2, &mut |sink| mix.play(sink))?;
    }
    let names = archive.finish()?;
    store::replace(&folder.join("audio.tmp"), &folder.join("audio.zip"))?;
    report(json!({"phase": "render", "completed_tracks": tracks.len(), "total_tracks": tracks.len(), "current_track": null}))?;
    store::write_json(&folder.join("result.json"), &json!({"files": names, "sample_rate": RATE, "duration": frames as f64 / RATE as f64}))
}

/// Separate the vocals of the job, which later exports use again.
fn separate(folder: &Path, target: &Path, report: &dyn Fn(Value) -> Result<()>) -> Result<()> {
    nn::load(&paths::runtime()).context("推論エンジンが未導入です。scripts/Install-Engine.ps1 を実行してください")?;
    let weights = models::separation("htdemucs", |_| Ok(()))?;
    let source = target.with_file_name("audio.wav");
    let run = |device: Device| separation::separate(&source, folder, &weights, &device, &Settings::preset("fast", None), Wanted::Vocals,
        |(.., index, total)| report(json!({"phase": "vocals", "vocal_window": index, "vocal_windows": total})));
    run(Device::choose("auto")?).or_else(|error| if is_gpu_failure(&error) { run(Device::Cpu) } else { Err(error) })?;
    store::replace(&folder.join("stem_vocals.wav"), target)
}

/// One part of the export: a chain from [`vst::route`] with what it plays.
struct Track<'a> {
    chain: &'a Value,
    instrument: &'a str,
    notes: Vec<Note>,
    reference: Option<PathBuf>,
}
impl<'a> Track<'a> {
    fn new(value: &'a Value) -> Result<Self> {
        Ok(Self {
            chain: value, instrument: value["instrument"].as_str().context("instrument")?, notes: serde_json::from_value(value["notes"].clone())?,
            reference: value["reference"].as_str().map(PathBuf::from),
        })
    }
    fn part(&self) -> Part<'_> {
        Part { instrument: self.instrument, notes: &self.notes, reference: self.reference.as_deref() }
    }
}

/// Receives interleaved audio in pieces.
type Sink<'a> = dyn FnMut(&[f32]) -> Result<()> + 'a;

/// The result: every part in every format.
struct Archive<'a> {
    zip: zip::ZipWriter<File>,
    folder: &'a Path,
    formats: &'a [&'a str],
    names: Vec<String>,
}
impl Archive<'_> {
    /// Add the audio that `play` sends.
    fn add(&mut self, name: &str, channels: usize, play: &mut dyn FnMut(&mut Sink) -> Result<()>) -> Result<()> {
        let [plain, compressed] = ["track.tmp", "track-compressed.tmp"].map(|name| self.folder.join(name));
        let mut writer = Writer::create(&plain, RATE, channels, Format::Pcm24)?;
        play(&mut |block| writer.write(block))?;
        writer.finish()?;
        for format in self.formats {
            let options: &[&str] = match *format { "flac" => &["-c:a", "flac"], "mp3" => &["-c:a", "libmp3lame", "-q:a", "2"], _ => &[] };
            let path = if options.is_empty() { &plain } else {
                let mut command = process::command(media::ffmpeg()?);
                command.args(["-nostdin", "-v", "error", "-y", "-i"]).arg(&plain).args(options).args(["-f", format]).arg(&compressed);
                let (status, _, errors) = process::output(&mut command, Duration::from_secs(1800))?;
                ensure!(status.success(), "{name} を{format}に変換できませんでした: {}", String::from_utf8_lossy(&errors));
                &compressed
            };
            let file = format!("{name}.{format}");
            // Not compressed again, so that single files can be read directly.
            self.zip.start_file(&*file, zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored).large_file(true))?;
            std::io::copy(&mut File::open(path)?, &mut self.zip)?;
            self.names.push(file);
        }
        SCRATCH[1..3].iter().for_each(|name| { let _ = fs::remove_file(self.folder.join(name)); });
        Ok(())
    }
    fn finish(self) -> Result<Vec<String>> {
        self.zip.finish()?;
        Ok(self.names)
    }
}

/// Stereo sum of all parts, kept on disk as interleaved floats.
struct Mix {
    file: File,
    frames: usize,
}
impl Mix {
    fn new(folder: &Path, frames: usize) -> Result<Self> {
        let file = File::options().read(true).write(true).create(true).truncate(true).open(folder.join("mix.tmp"))?;
        file.set_len(frames as u64 * 8)?;
        Ok(Self { file, frames })
    }
    /// One second from frame `start`, or less at the end.
    fn read(&mut self, start: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0; RATE.min(self.frames - start) * 8];
        self.file.seek(SeekFrom::Start(start as u64 * 8))?;
        self.file.read_exact(&mut bytes)?;
        Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }
    fn write(&mut self, start: usize, samples: &[f32]) -> Result<()> {
        self.file.seek(SeekFrom::Start(start as u64 * 8))?;
        Ok(self.file.write_all(bytemuck::cast_slice(samples))?)
    }
    fn add_vocals(&mut self, path: &Path, song: usize) -> Result<()> {
        let mut source = Reader::open(path)?;
        ensure!(source.rate == RATE && source.channels <= 2 && source.frames.abs_diff(song) <= 2, "分離ボーカルと採譜結果の長さが一致しません");
        for start in (0..song.min(source.frames)).step_by(RATE) {
            let block = source.read(start, RATE.min(song - start))?;
            ensure!(block.iter().all(|v| v.is_finite()), "分離ボーカルに不正なサンプルがあります");
            self.write(start, &if source.channels == 1 { block.iter().flat_map(|v| [*v; 2]).collect() } else { block })?;
        }
        Ok(())
    }
    fn add(&mut self, audio: &[Vec<f32>], gain: f64) -> Result<()> {
        for start in (0..self.frames).step_by(RATE) {
            let mut block = self.read(start)?;
            for (i, frame) in block.chunks_exact_mut(2).enumerate() {
                frame.iter_mut().enumerate().for_each(|(c, v)| *v += audio[c % audio.len()][start + i] * gain as f32);
            }
            self.write(start, &block)?;
        }
        Ok(())
    }
    /// Send everything, quieter if it would clip.
    fn play(&mut self, sink: &mut Sink) -> Result<()> {
        let mut peak = 1e-7f32;
        for start in (0..self.frames).step_by(RATE) {
            peak = self.read(start)?.iter().fold(peak, |peak, v| peak.max(v.abs()));
        }
        let gain = (0.93 / peak as f64).min(1.) as f32;
        for start in (0..self.frames).step_by(RATE) {
            sink(&self.read(start)?.iter().map(|v| v * gain).collect::<Vec<_>>())?;
        }
        Ok(())
    }
}
