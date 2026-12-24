//! The drum and bass models on the held-out RWC songs of `docs/band-experts.md`.
//!
//! Needs the RWC 2.0 audio (CC BY-NC 4.0) and <https://github.com/rwc-music/rwc-annotations>, both
//! obtained by the user; nothing is downloaded here.  MuScriptor is not used.
use super::{Args, analyse, clip, matching::{Counts, add, count, f1, metrics, pick}, midi};
use crate::{dsp::stats::median, json, model::{dump, music::{Note, smf::Event}, options::Options}, store};
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::{collections::{BTreeMap, BTreeSet, HashMap, VecDeque}, fs, path::Path};

// Fixed before any inference on these songs.
const WINDOW: (f64, f64) = (30., 75.);
const GENRE: [u32; 24] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 22, 23, 24, 25, 26, 27, 34, 35, 36, 43, 44, 45];

const CLASSES: [&str; 5] = ["kick", "snare", "hihat", "tom", "cymbal"];
fn class(pitch: i64) -> Option<&'static str> {
    Some(match pitch {
        35 | 36 => "kick", 37..=40 => "snare", 42 | 44 | 46 => "hihat", 41 | 43 | 45 | 47 | 48 | 50 => "tom",
        49 | 51 | 52 | 53 | 55 | 57 | 59 => "cymbal",
        _ => return None,
    })
}

pub fn main(args: Args) -> Result<()> {
    let (audio, annotations, output) = (args.path("audio")?, args.path("annotations")?, args.path("output")?);
    let device = args.choice("device", &["auto", "cpu", "cuda"], "auto")?;
    let only: Vec<u32> = args.0.get("songs").into_iter().flatten().map(|n| n.parse().with_context(|| format!("--songs は番号で指定してください: {n}"))).collect::<Result<_>>()?;
    let annotations = annotations.join("01_annotations_preprocessed/MIDI_aligned");
    let vocals = vocals(&annotations.join("metadata_mapping_vocals.csv"))?;
    let options = dump(&Options { experts: "only".into(), device, use_cache: false, ..Options::default() });
    let mut report = Map::new();
    for collection in args.choices("collections", &["P", "G"], &["P", "G"])? {
        let numbers: Vec<u32> = if collection == "P" { (4..=100).step_by(4).collect() } else { GENRE.into() };
        let (mut totals, mut songs) = ([[0; 3]; MEASURES.len()], Map::new());
        for number in numbers.into_iter().filter(|n| only.is_empty() || only.contains(n)) {
            let name = format!("RWC_{collection}{number:03}");
            let source = ["wav", "flac"].map(|kind| audio.join(format!("{name}.{kind}"))).into_iter().find(|p| p.is_file()).with_context(|| format!("{name}: audio not found"))?;
            let folder = output.join(&name);
            // Finished songs are reused.
            let result = if folder.join("result.json").is_file() { store::read_json(&folder.join("result.json"))? } else {
                fs::create_dir_all(&folder)?;
                clip(&source, &folder.join("audio.wav"), Some((WINDOW.0, WINDOW.1 - WINDOW.0)))?;
                analyse(&folder, &options)?.0
            };
            let predicted: Vec<Note> = serde_json::from_value(result["candidates"]["band"]["notes"].clone()).context("採譜結果の形式が不正です")?;
            let truth = reference(&annotations.join(format!("RWC-{collection}/{name}.mid")), vocals.get(&name).unwrap_or(&BTreeSet::new()))?;
            let counts = measure(&truth, &prepare(predicted));
            totals.iter_mut().zip(counts).for_each(|(total, counts)| add(total, counts));
            println!("{name} bass {:.3} drums {:.3}", f1(counts[0]), f1(counts[7]));
            songs.insert(name, json!({"experts": MEASURES.iter().zip(counts).map(|(name, counts)| (name.to_string(), json!(counts))).collect::<Map<_, _>>()}));
        }
        let scores: Map<String, Value> = MEASURES.iter().zip(totals).filter(|_| !songs.is_empty()).map(|(name, counts)| (format!("experts/{name}"), metrics(counts))).collect();
        scores.iter().for_each(|(name, value)| println!("RWC-{collection} {name}: F1 {:.4}", value["f1"].as_f64().unwrap_or(0.)));
        report.insert(collection, json!({"scores": scores, "songs": songs}));
    }
    fs::write(output.join("rwc-band.json"), json::pretty(&report.into(), 1))?;
    Ok(())
}

/// Tracks with the melody of the singer, by song.
fn vocals(table: &Path) -> Result<BTreeMap<String, BTreeSet<usize>>> {
    let text = fs::read_to_string(table).with_context(|| table.display().to_string())?;
    let mut lines = text.lines().map(|line| line.split(';').collect::<Vec<_>>());
    let header = lines.next().unwrap_or_default();
    let column = |name: &str| header.iter().position(|h| *h == name).with_context(|| format!("{}: {name} がありません", table.display()));
    let (song, track) = (column("RWCID")?, column("MIDITrackNo")?);
    let mut found = BTreeMap::<String, BTreeSet<usize>>::new();
    for line in lines {
        if let (Some(song), Some(Ok(track))) = (line.get(song), line.get(track).map(|t| t.trim().parse())) {
            found.entry(song.to_string()).or_default().insert(track);
        }
    }
    Ok(found)
}

/// Bass and drum notes that start in the window, in seconds from its start.
fn reference(path: &Path, vocals: &BTreeSet<usize>) -> Result<Vec<Note>> {
    let midi = midi(path)?;
    let mut tempos = BTreeMap::from([(0, 500_000)]);
    tempos.extend(midi.tracks.iter().flatten().filter_map(|(tick, event)| if let Event::Tempo(tempo) = event { Some((*tick, *tempo as i64)) } else { None }));
    // Microseconds times ticks per beat stay whole numbers.
    let mut parts: Vec<(i64, i64, i64)> = Vec::new();
    for (tick, tempo) in tempos {
        parts.push((tick, parts.last().map_or(0, |(from, elapsed, tempo)| elapsed + (tick - from) * tempo), tempo));
    }
    let seconds = |tick: i64| {
        let (from, elapsed, tempo) = parts[parts.partition_point(|p| p.0 <= tick) - 1];
        (elapsed + (tick - from) * tempo) as f64 / 1e6 / midi.division as f64
    };
    let mut notes = Vec::new();
    for (index, track) in midi.tracks.iter().enumerate() {
        let name = track.iter().find_map(|(_, event)| if let Event::Name(name) = event { Some(name.to_uppercase()) } else { None }).unwrap_or_default();
        // RWC keeps some drum loops outside channel 10; track names identify them.
        let drum_track = !name.contains("STEEL") && (["DRUM", "HIHAT", "KICK", "SNARE", "PERC", "TAMB"].iter().any(|part| name.contains(part))
            || name.split(|c: char| !c.is_alphanumeric() && c != '_').any(|word| word == "DR"));
        let (mut programs, mut sounding, mut rows) = (HashMap::new(), HashMap::<_, VecDeque<_>>::new(), Vec::new());
        for (tick, event) in track {
            match *event {
                Event::Program { channel, program } => { programs.insert(channel, program); }
                Event::On { channel, pitch, velocity } => sounding.entry((channel, pitch)).or_default().push_back((*tick, programs.get(&channel).copied().unwrap_or(0), velocity)),
                Event::Off { channel, pitch } => if let Some((start, program, velocity)) = sounding.get_mut(&(channel, pitch)).and_then(VecDeque::pop_front) {
                    rows.push((start, *tick, pitch as i64, program, velocity, channel == 9 || drum_track));
                },
                _ => (),
            }
        }
        for &(start, end, pitch, program, velocity, drum) in &rows {
            // Tracks with a bass program but a melody range are synthesizer leads.
            let low = || median(&rows.iter().filter(|r| r.3 == program).map(|r| r.2 as f64).collect::<Vec<_>>()) < 60.;
            let (start, end) = (seconds(start), seconds(end).min(WINDOW.1));
            if !(WINDOW.0..WINDOW.1).contains(&start) || !drum && (vocals.contains(&index) || !(32..40).contains(&program) || end - start < 0.01 || !low()) {
                continue;
            }
            notes.push(Note { instrument: if drum { "drums" } else { "bass" }.into(), pitch, start: start - WINDOW.0, end: end - WINDOW.0, velocity: velocity.into(), articulation: None });
        }
    }
    Ok(prepare(notes))
}

/// Name the kinds of drums, and count notes that several tracks play within 30 ms once.
fn prepare(mut notes: Vec<Note>) -> Vec<Note> {
    notes.sort_by(|a, b| a.start.total_cmp(&b.start));
    let mut kept = Vec::<Note>::new();
    let mut last = HashMap::<(&str, i64), usize>::new();
    for note in notes {
        let (name, pitch) = if note.instrument != "drums" { ("bass", note.pitch) } else if let Some(name) = class(note.pitch) { (name, 60) } else { continue };
        let end = note.end.max(note.start + 1e-4);
        match last.get(&(name, pitch)).map(|at| &mut kept[*at]).filter(|before| note.start - before.start < 0.03) {
            Some(before) => before.end = before.end.max(end),
            None => {
                last.insert((name, pitch), kept.len());
                kept.push(Note { instrument: name.into(), pitch, end, ..note });
            }
        }
    }
    kept
}

/// Bass, each kind of drum, bass with note ends, and all kinds of drums together.
const MEASURES: [&str; 8] = ["bass", CLASSES[0], CLASSES[1], CLASSES[2], CLASSES[3], CLASSES[4], "bass_offset", "drums"];
fn measure(truth: &[Note], predicted: &[Note]) -> [Counts; MEASURES.len()] {
    let (truth, predicted): (Vec<&Note>, Vec<&Note>) = (truth.iter().collect(), predicted.iter().collect());
    let compare = |name: &str, ends: bool| count(&pick(&truth, name), &pick(&predicted, name), true, ends);
    let mut drums = [0; 3];
    let kinds = CLASSES.map(|name| {
        let counts = compare(name, false);
        add(&mut drums, counts);
        counts
    });
    let [kick, snare, hihat, tom, cymbal] = kinds;
    [compare("bass", false), kick, snare, hihat, tom, cymbal, compare("bass", true), drums]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::music::smf;

    #[test]
    fn finds_bass_and_drum_tracks() {
        let folder = tempfile::tempdir().unwrap();
        let mut head = smf::Track::default();
        head.meta(0, 0x51, &smf::tempo(60.));
        head.meta(480 * 30, 0x51, &smf::tempo(120.));
        let mut tracks = vec![head];
        // One second after the window opens, in the new tempo.
        let after = 480 * 32;
        for (channel, (name, program, pitch, start)) in [
            ("BASS", 33, 40, after),
            ("BASS", 33, 40, after + 10), // doubled part: one audible note
            ("LEAD", 38, 72, after),      // bass program, melody range
            ("DRUM LOOP", 48, 36, after), // drums outside channel 10
            ("VOCAL", 33, 45, after),
            ("BASS", 33, 41, 480),        // before the window
        ].into_iter().enumerate() {
            let (mut track, channel) = (smf::Track::default(), channel as u8);
            track.meta(0, 0x03, name.as_bytes());
            track.message(0, &[0xc0 | channel, program]);
            track.message(start, &[0x90 | channel, pitch, 90]);
            track.message(start + 480, &[0x80 | channel, pitch, 64]);
            tracks.push(track);
        }
        let path = folder.path().join("a.mid");
        fs::write(&path, smf::file(1, 480, tracks)).unwrap();
        let notes = reference(&path, &BTreeSet::from([5])).unwrap();
        assert_eq!(notes.iter().map(|n| (&*n.instrument, n.pitch)).collect::<Vec<_>>(), [("bass", 40), ("kick", 60)]);
        assert!(notes.iter().all(|n| (n.start - 1.).abs() < 1e-9) && (notes[0].end - 1.51).abs() < 0.01);
        let note = |instrument: &str, pitch, start, end| Note { instrument: instrument.into(), pitch, start, end, velocity: 80, articulation: None };
        let counts = measure(&notes, &prepare(vec![note("acoustic_bass", 40, 1.03, 1.5), note("drums", 35, 1.2, 1.3)]));
        assert_eq!((counts[0], counts[6], counts[7]), ([1, 1, 1], [1, 1, 1], [0, 1, 1]));
    }
}
