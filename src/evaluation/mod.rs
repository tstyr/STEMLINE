//! `stemline evaluate …`: notes of this program and others against reference MIDI files.
mod compare;
mod matching;
mod multtipop;
mod pipeline;
mod rwc_band;

use crate::{media, model::music::{Note, smf}, process::{self, Process}, store};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use std::{collections::{BTreeMap, HashMap, VecDeque}, fs::{self, File}, path::{Path, PathBuf}, process::Stdio, time::{Duration, Instant}};

const USAGE: &str = "使い方:
  stemline evaluate compare 比較.json [--output report.json]
  stemline evaluate pipeline 音源.json --output 空のフォルダー [--model small|medium|large] [--device auto|cpu|cuda]
      [--qualities fast standard quality] [--experts auto|off|only] [--refine-other] [--specialists] [--auto-select]
      [--legacy-accompaniment] [--chunk-seconds 0|30|60] [--cache-mode cold|warm]
  stemline evaluate multtipop --output フォルダー [--split dev|test] [--song-ids ID…] [--download-audio]
  stemline evaluate rwc-band --audio フォルダー --annotations フォルダー --output フォルダー
      [--collections P G] [--songs 番号…] [--device auto|cpu|cuda]";

pub fn run(args: &[String]) -> Result<()> {
    let (tool, args) = args.split_first().context(USAGE)?;
    match &**tool {
        "compare" => compare::main(Args::parse(args, "output=")?),
        "pipeline" => pipeline::main(Args::parse(args, "output= model= device= qualities* experts= refine-other specialists auto-select legacy-accompaniment chunk-seconds= cache-mode=")?),
        "multtipop" => multtipop::main(Args::parse(args, "output= split= song-ids* download-audio")?),
        "rwc-band" => rwc_band::main(Args::parse(args, "audio= annotations= output= collections* songs* device=")?),
        _ => bail!(USAGE),
    }
}

/// Values by option name; those without an option are under the empty name.
struct Args(BTreeMap<String, Vec<String>>);
impl Args {
    /// `known` lists switches, options with one value (`=`) and options with several (`*`).
    fn parse(args: &[String], known: &str) -> Result<Self> {
        let mut found = BTreeMap::<String, Vec<String>>::new();
        let (mut name, mut room) = ("", usize::MAX);
        for arg in args {
            if let Some(option) = arg.strip_prefix("--") {
                name = option;
                room = known.split(' ').find_map(|k| match k.strip_prefix(option)? { "" => Some(0), "=" => Some(1), "*" => Some(usize::MAX), _ => None })
                    .with_context(|| format!("不明な引数です: {arg}\n{USAGE}"))?;
                found.insert(name.into(), Vec::new());
                continue;
            }
            if room == 0 {
                (name, room) = ("", usize::MAX);
            }
            found.entry(name.into()).or_default().push(arg.clone());
            room -= 1;
        }
        if let Some((name, _)) = found.iter().find(|(name, values)| values.is_empty() && !known.split(' ').any(|k| k == **name)) {
            bail!("--{name} の値がありません");
        }
        Ok(Self(found))
    }
    fn has(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
    fn path(&self, name: &str) -> Result<PathBuf> {
        let value = self.0.get(name).with_context(|| format!("{}を指定してください\n{USAGE}", if name.is_empty() { "ファイル".into() } else { format!("--{name} ") }))?;
        ensure!(value.len() == 1, "不明な引数です: {}\n{USAGE}", value[1..].join(" "));
        Ok(std::path::absolute(&value[0])?)
    }
    /// Values of an option that must be among `allowed`, or `default`.
    fn choices(&self, name: &str, allowed: &[&str], default: &[&str]) -> Result<Vec<String>> {
        let Some(values) = self.0.get(name) else { return Ok(default.iter().map(|v| v.to_string()).collect()) };
        match values.iter().find(|v| !allowed.contains(&&***v)) {
            Some(value) => bail!("--{name} には {} を指定してください: {value}", allowed.join(" / ")),
            None => Ok(values.clone()),
        }
    }
    fn choice(&self, name: &str, allowed: &[&str], default: &str) -> Result<String> {
        Ok(self.choices(name, allowed, &[default])?.remove(0))
    }
}

/// The songs of a list in which every one has a different identifier.
fn songs(manifest: &Value) -> Option<&Vec<Value>> {
    let songs = manifest["songs"].as_array().filter(|s| !s.is_empty())?;
    let distinct = songs.iter().enumerate().all(|(i, song)| song["id"].is_string() && songs[..i].iter().all(|other| other["id"] != song["id"]));
    distinct.then_some(songs)
}
/// The file that `song` names, relative to the folder of the list.
fn file(folder: &Path, song: &Value, field: &str) -> Result<PathBuf> {
    let missing = || format!("{}: {field} がありません", song["id"].as_str().unwrap_or_default());
    Some(folder.join(song[field].as_str().with_context(missing)?)).filter(|p| p.is_file()).with_context(missing)
}

fn midi(path: &Path) -> Result<smf::Midi> {
    let midi = fs::read(path).map_err(Into::into).and_then(|data| smf::read(&data)).with_context(|| path.display().to_string())?;
    ensure!(midi.division > 0 && midi.format != 2, "SMPTEまたは非同期MIDIは未対応です: {}", path.display());
    Ok(midi)
}

/// Name of a General MIDI program as the engine groups instruments.
fn instrument(program: u8) -> String {
    match program {
        0 | 1 | 3 | 6 | 7 => "acoustic_piano", 2 | 4 | 5 => "electric_piano", 8..=15 => "chromatic_percussion", 16..=23 => "organ",
        24 | 25 => "acoustic_guitar", 26..=28 => "clean_electric_guitar", 29..=31 => "distorted_electric_guitar",
        32 | 35 => "acoustic_bass", 33..=39 => "electric_bass", 40 => "violin", 41 => "viola", 42 => "cello", 43 => "contrabass",
        44 | 45 | 48 | 49 => "string_ensemble", 46 => "orchestral_harp", 47 => "timpani", 50 | 51 => "synth_strings", 52..=54 => "voice",
        55 => "orchestra_hit", 56 | 59 => "trumpet", 57 => "trombone", 58 => "tuba", 60 => "french_horn", 61..=63 => "brass_section",
        64 | 65 => "soprano_and_alto_sax", 66 => "tenor_sax", 67 => "baritone_sax", 68 => "oboe", 69 => "english_horn", 70 => "bassoon",
        71 => "clarinet", 72..=79 => "flutes", 80..=87 => "synth_lead", 88..=95 => "synth_pad",
        _ => return format!("gm_{program}"),
    }.into()
}

/// All notes of a file in seconds.  Notes without an end are refused instead of repaired, and
/// the sustain pedal does not lengthen them.
fn notes(path: &Path) -> Result<Vec<Note>> {
    let midi = midi(path)?;
    let mut tempos = BTreeMap::from([(0, 500_000)]);
    tempos.extend(midi.tracks.iter().flatten().filter_map(|(tick, event)| if let smf::Event::Tempo(tempo) = event { Some((*tick, *tempo)) } else { None }));
    let span = |ticks: i64, tempo: u32| ticks as f64 * (tempo as f64 * 1e-6 / midi.division as f64);
    let mut parts: Vec<(i64, f64, u32)> = Vec::new();
    for (tick, tempo) in tempos {
        parts.push((tick, parts.last().map_or(0., |(from, seconds, tempo)| seconds + span(tick - from, *tempo)), tempo));
    }
    let seconds = |tick: i64| {
        let (from, seconds, tempo) = parts[parts.partition_point(|p| p.0 <= tick) - 1];
        seconds + span(tick - from, tempo)
    };
    let mut notes = Vec::new();
    for track in &midi.tracks {
        let (mut port, mut programs, mut sounding) = (0, HashMap::new(), HashMap::<_, VecDeque<_>>::new());
        for (tick, event) in track {
            match *event {
                smf::Event::Port(number) => port = number,
                smf::Event::Program { channel, program } => { programs.insert((port, channel), program); }
                smf::Event::On { channel, pitch, .. } => {
                    let name = if channel == 9 { "drums".into() } else { instrument(programs.get(&(port, channel)).copied().unwrap_or(0)) };
                    sounding.entry((port, channel, pitch)).or_default().push_back((seconds(*tick), name));
                }
                smf::Event::Off { channel, pitch } => if let Some((start, instrument)) = sounding.get_mut(&(port, channel, pitch)).and_then(VecDeque::pop_front) {
                    notes.push(Note { instrument, pitch: pitch.into(), start, end: seconds(*tick).max(start + 0.0001), velocity: 80, articulation: None });
                },
                _ => (),
            }
        }
        ensure!(sounding.values().all(VecDeque::is_empty), "note_offのないノートが残っています: {}", path.display());
    }
    Ok(notes)
}

/// Convert exactly the given part to what the engine reads.
fn clip(source: &Path, target: &Path, part: Option<(f64, f64)>) -> Result<()> {
    let mut command = process::command(media::ffmpeg()?);
    command.args(["-nostdin", "-v", "error", "-y", "-i"]).arg(source);
    if let Some((start, length)) = part {
        // Behind the input, FFmpeg decodes from the beginning instead of jumping to a nearby frame.
        command.args(["-ss", &start.to_string(), "-t", &length.to_string()]);
    }
    let (status, _, error) = process::output(command.args(["-vn", "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le"]).arg(target), Duration::from_secs(600))?;
    ensure!(status.success(), "{}: {}", source.display(), String::from_utf8_lossy(&error).trim());
    Ok(())
}

/// Analyse `audio.wav` in `folder` as the server does.  Returns the result and the seconds it took.
fn analyse(folder: &Path, options: &Value) -> Result<(Value, f64)> {
    fs::write(folder.join("options.json"), options.to_string())?;
    let log = File::create(folder.join("engine.log"))?;
    let clock = Instant::now();
    let process = Process::start(process::own()?.arg("run-job").arg(folder).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log))?;
    let done = process.wait(None).is_some_and(|status| status.success());
    let seconds = clock.elapsed().as_secs_f64();
    ensure!(done, "推論失敗: {} を実機で確認してください", folder.join("engine.log").display());
    Ok((store::read_json(&folder.join("result.json"))?, seconds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{music, parse, timeline::Timeline};
    use serde_json::json;

    fn read(data: &[u8]) -> Result<Vec<(String, i64, f64, f64)>> {
        let file = tempfile::NamedTempFile::new()?;
        fs::write(file.path(), data)?;
        let rounded = |seconds: f64| (seconds * 1000.).round() / 1000.;
        Ok(notes(file.path())?.into_iter().map(|n| (n.instrument, n.pitch, rounded(n.start), rounded(n.end))).collect())
    }

    #[test]
    fn times_follow_the_tempo_of_all_tracks() {
        let (mut head, mut part) = (smf::Track::default(), smf::Track::default());
        head.meta(0, 0x51, &smf::tempo(120.));
        head.meta(480, 0x51, &smf::tempo(60.));
        // The pedal does not lengthen notes, and a second attack without velocity ends the first.
        part.message(0, &[0xb0, 64, 127]);
        part.message(480, &[0x90, 60, 90]);
        part.message(960, &[0x90, 60, 0]);
        part.message(960, &[0x99, 36, 90]);
        part.message(960, &[0x89, 36, 0]);
        let data = smf::file(1, 480, vec![head, part]);
        assert_eq!(read(&data).unwrap(), [("acoustic_piano".into(), 60, 0.5, 1.5), ("drums".into(), 36, 1.5, 1.5)]);
        assert!(read(&data[..data.len() - 6]).is_err());
        assert!(read(&smf::file(2, 480, Vec::new())).unwrap_err().to_string().starts_with("SMPTE"));
        assert!(read(&smf::file(1, 0xe728, Vec::new())).unwrap_err().to_string().starts_with("SMPTE"));
    }

    #[test]
    fn reads_what_the_program_writes() {
        let note = |instrument: &str, pitch, start, end| parse::<Note>(json!({"instrument": instrument, "pitch": pitch, "start": start, "end": end})).unwrap();
        // More instruments than channels, an overlap that is cut, and a program without a name.
        let mut written: Vec<Note> = music::instruments().map(|name| note(name, 40, 0.5, 1.5)).collect();
        written.extend([note("voice", 60, 0., 2.), note("voice", 60, 1., 3.), note("program_100", 50, 3., 4.)]);
        let timeline: Timeline = parse(json!({"bpm": 73})).unwrap();
        let mut found = read(&music::midi(&written, &timeline, None)).unwrap();
        found.iter_mut().for_each(|n| (n.2, n.3) = ((n.2 * 100.).round() / 100., (n.3 * 100.).round() / 100.));
        let mut expected: Vec<_> = music::instruments().map(|name| (name.to_owned(), 40, 0.5, 1.5)).collect();
        expected.extend([("voice".into(), 60, 0., 1.), ("voice".into(), 60, 1., 3.), ("gm_100".into(), 50, 3., 4.)]);
        let sorted = |mut notes: Vec<(String, i64, f64, f64)>| { notes.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.total_cmp(&b.2))); notes };
        assert_eq!(sorted(found), sorted(expected));
    }

    #[test]
    fn options_are_checked() {
        let parse = |line: &str| Args::parse(&line.split(' ').map(str::to_owned).collect::<Vec<_>>(), "output= qualities* specialists");
        let args = parse("--specialists songs.json --qualities fast quality --output x").unwrap();
        assert!(args.has("specialists") && args.path("").unwrap().ends_with("songs.json") && args.path("output").unwrap().ends_with("x"));
        assert_eq!(args.choices("qualities", &["fast", "quality"], &[]).unwrap(), ["fast", "quality"]);
        assert!(args.choice("qualities", &["fast"], "fast").is_err());
        assert!(parse("--unknown").is_err() && parse("songs.json --output").is_err() && parse("a b").unwrap().path("").is_err());
    }
}
