//! Canonical note format and MIDI files.  Times are seconds, programs are zero-based.
use super::{Checked, Model, articulation::{Articulation, BASSES, STRINGS}, lax, limit, lyrics::LyricLine, require, timeline::{BeatMap, Timeline}};
use crate::{json, nn::tokens::GROUPS};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::json;
use std::collections::BTreeMap;

pub fn instruments() -> impl Iterator<Item = &'static str> {
    GROUPS.iter().map(|g| g.0)
}
pub fn is_instrument(name: &str) -> bool {
    instruments().any(|known| known == name)
}
/// Name shown to the user; instruments without one keep their identifier.
pub fn label(instrument: &str) -> &str {
    match instrument {
        "voice" => "ボーカル", "drums" => "ドラム", "acoustic_piano" => "ピアノ", "electric_piano" => "エレピ",
        "acoustic_guitar" => "アコースティックギター", "clean_electric_guitar" => "クリーンギター",
        "distorted_electric_guitar" => "歪みギター", "acoustic_bass" => "ウッドベース", "electric_bass" => "ベース",
        "string_ensemble" => "ストリングス", "synth_lead" => "シンセリード", "synth_pad" => "パッド",
        other => other,
    }
}
/// General MIDI program, 128 for drums.
pub fn program(instrument: &str) -> Option<i64> {
    GROUPS.iter().find(|g| g.0 == instrument).map(|g| g.2 as i64).or_else(|| {
        let digits = instrument.strip_prefix("program_")?;
        ((1..=3).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit())).then(|| digits.parse().ok()).flatten().filter(|p| *p <= 127)
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Note {
    pub instrument: String,
    #[serde(deserialize_with = "lax")]
    pub pitch: i64,
    #[serde(deserialize_with = "lax")]
    pub start: f64,
    #[serde(deserialize_with = "lax")]
    pub end: f64,
    #[serde(default = "loudness", deserialize_with = "lax")]
    pub velocity: i64,
    #[serde(default, skip_serializing_if = "Option::is_none", serialize_with = "compact")]
    pub articulation: Option<Articulation>,
}
fn loudness() -> i64 {
    80
}
pub fn compact<S: Serializer>(value: &Option<Articulation>, out: S) -> Result<S::Ok, S::Error> {
    value.as_ref().map(Articulation::compact).serialize(out)
}
impl Model for Note {
    fn check(&mut self) -> Checked {
        limit((0..=127).contains(&self.pitch), "pitch")?;
        limit((0. ..=1200.).contains(&self.start), "start")?;
        limit(self.end > 0. && self.end <= 1201., "end")?;
        limit((1..=127).contains(&self.velocity), "velocity")?;
        if let Some(articulation) = &mut self.articulation {
            articulation.check()?;
        }
        require(program(&self.instrument).is_some(), "未対応の楽器です")?;
        require(self.end > self.start, "終了時刻は開始時刻より後にしてください")?;
        if let Some(a) = &self.articulation {
            require(STRINGS.contains(&&*self.instrument), "奏法はギター・ベースのノートに指定してください")?;
            require(!matches!(&*a.kind, "slap" | "pop") || BASSES.contains(&&*self.instrument), "スラップ・ポップはベース専用です")?;
            let distance = a.target_pitch.map(|t| (t - self.pitch).abs());
            require(a.kind != "slide" || distance.is_some_and(|d| (1..=24).contains(&d)), "スライドの到達音高は元の音から1〜24半音にしてください")?;
        }
        Ok(())
    }
}

/// Part of a note between two times, relative to `origin`.
pub fn clipped(note: &Note, start: f64, end: f64, origin: f64) -> Note {
    let mut out = note.clone();
    let left = note.start.max(start);
    (out.start, out.end) = (left - origin, note.end.min(end) - origin);
    if let Some(a) = out.articulation.as_mut().filter(|_| left > note.start) {
        a.offset_seconds += left - note.start;
    }
    out
}

/// Standard MIDI file writer.
pub mod smf {
    /// Messages of one track with absolute ticks in playing order.
    #[derive(Default)]
    pub struct Track {
        last: i64,
        status: Option<u8>,
        data: Vec<u8>,
    }
    fn number(value: u32, out: &mut Vec<u8>) {
        for shift in [28, 21, 14, 7] {
            if value >> shift != 0 {
                out.push((value >> shift) as u8 & 0x7f | 0x80);
            }
        }
        out.push(value as u8 & 0x7f);
    }
    impl Track {
        fn time(&mut self, tick: i64) {
            number((tick - self.last).max(0) as u32, &mut self.data);
            self.last = tick;
        }
        pub fn meta(&mut self, tick: i64, kind: u8, content: &[u8]) {
            self.time(tick);
            self.data.extend([0xff, kind]);
            number(content.len() as u32, &mut self.data);
            self.data.extend(content);
            self.status = None;
        }
        pub fn message(&mut self, tick: i64, bytes: &[u8]) {
            self.time(tick);
            let skip = (self.status == Some(bytes[0])) as usize;
            self.data.extend(&bytes[skip..]);
            self.status = Some(bytes[0]);
        }
    }
    pub fn file(format: u16, division: u16, tracks: Vec<Track>) -> Vec<u8> {
        let mut out = b"MThd\0\0\0\x06".to_vec();
        for value in [format, tracks.len() as u16, division] {
            out.extend(value.to_be_bytes());
        }
        for mut track in tracks {
            let end = track.last;
            track.meta(end, 0x2f, &[]);
            out.extend(b"MTrk");
            out.extend((track.data.len() as u32).to_be_bytes());
            out.extend(track.data);
        }
        out
    }
    pub fn tempo(bpm: f64) -> [u8; 3] {
        let value = (60. * 1e6 / bpm * 4. / 4.).round_ties_even() as u32;
        [(value >> 16) as u8, (value >> 8) as u8, value as u8]
    }
}

/// One track per instrument, each on its own MIDI port when channels run out.
pub fn midi(notes: &[Note], timeline: &Timeline, lyrics: Option<&[LyricLine]>) -> Vec<u8> {
    write(notes, timeline, lyrics, None)
}
/// Notes for a plugin, whose sound is chosen by its state and not by a program, on one `channel`
/// (1 to 16) if given.
pub fn phrase(notes: &[Note], channel: Option<i64>) -> Vec<u8> {
    write(notes, &Timeline::default(), None, Some(channel.map(|c| (c - 1) as u8)))
}
fn write(notes: &[Note], timeline: &Timeline, lyrics: Option<&[LyricLine]>, plugin: Option<Option<u8>>) -> Vec<u8> {
    let map = BeatMap::new(timeline);
    let tick = |seconds: f64| (map.to_beats(seconds) * 480.).round_ties_even() as i64;
    let mut events = vec![(0, 0x58, vec![timeline.numerator as u8, timeline.denominator.ilog2() as u8, 24, 8])];
    events.extend(map.times.iter().zip(&map.bpms).map(|(time, bpm)| (tick(*time), 0x51, smf::tempo(*bpm).to_vec())));
    events.push((tick(timeline.first_downbeat), 0x06, b"first_downbeat".to_vec()));
    events.sort_by_key(|e| e.0);
    let mut track = smf::Track::default();
    events.iter().for_each(|(at, kind, data)| track.meta(*at, *kind, data));
    let mut tracks = vec![track];
    if let Some(lines) = lyrics.filter(|l| !l.is_empty()) {
        let mut lines: Vec<_> = lines.iter().collect();
        lines.sort_by(|a, b| a.start.total_cmp(&b.start));
        let mut track = smf::Track::default();
        track.meta(0, 0x03, b"lyrics");
        lines.iter().for_each(|line| track.meta(tick(line.start), 0x05, line.text.as_bytes()));
        tracks.push(track);
    }
    let mut groups: BTreeMap<&str, Vec<&Note>> = BTreeMap::new();
    notes.iter().for_each(|n| groups.entry(&n.instrument).or_default().push(n));
    let mut melodic = 0;
    for (instrument, group) in groups {
        let drums = instrument == "drums";
        let (port, channel) = if drums { (0, 9) } else {
            let slot = melodic % 15;
            let place = ((melodic / 15) as u8, (slot + (slot >= 9) as usize) as u8);
            melodic += 1;
            place
        };
        let channel = plugin.flatten().unwrap_or(channel);
        let mut track = smf::Track::default();
        track.meta(0, 0x03, instrument.as_bytes());
        track.meta(0, 0x21, &[port]);
        if !drums && plugin.is_none() {
            track.message(0, &[0xc0 | channel, program(instrument).unwrap_or(0) as u8]);
        }
        // Overlaps of one pitch are cut: most players cannot represent them.
        let mut pitches: Vec<(i64, Vec<&Note>)> = Vec::new();
        for note in group {
            match pitches.iter_mut().find(|p| p.0 == note.pitch) {
                Some(p) => p.1.push(note),
                None => pitches.push((note.pitch, vec![note])),
            }
        }
        let (mut events, mut remarks) = (Vec::new(), Vec::new());
        for (pitch, mut sequence) in pitches {
            sequence.sort_by(|a, b| a.start.total_cmp(&b.start));
            for (i, note) in sequence.iter().enumerate() {
                let end = sequence.get(i + 1).map_or(note.end, |next| note.end.min(next.start));
                if end <= note.start {
                    continue;
                }
                let start = tick(note.start);
                events.push((start, 1, pitch, note.velocity));
                events.push((tick(end).max(start + 1), 0, pitch, 0));
                if let Some(a) = &note.articulation {
                    let text = json::python(&json!({"pitch": pitch, "articulation": a.compact()}), json::Style { sorted: false, ascii: true, compact: false });
                    remarks.push((start, format!("STEMLINE_ARTICULATION:{text}")));
                }
            }
        }
        events.sort_unstable();
        remarks.sort_by_key(|r| r.0);
        let mut remarks = remarks.into_iter().peekable();
        for (at, on, pitch, velocity) in events {
            while let Some((at, text)) = remarks.next_if(|r| r.0 <= at) {
                track.meta(at, 0x01, text.as_bytes());
            }
            track.message(at, &[if on == 1 { 0x90 } else { 0x80 } | channel, pitch as u8, velocity as u8]);
        }
        tracks.push(track);
    }
    smf::file(1, 480, tracks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::parse;

    #[test]
    fn midi_matches_the_python_writer() {
        // Written by mido 1.3 through the previous implementation.
        let expected = include_str!("testdata/music.hex").trim();
        let notes: Vec<Note> = serde_json::from_str::<Vec<serde_json::Value>>(include_str!("testdata/music.json")).unwrap().into_iter().map(|n| parse(n).unwrap()).collect();
        let timeline = parse(json!({"bpm": 97.3, "numerator": 3, "denominator": 8, "first_downbeat": 0.4, "changes": [{"time": 2.5, "bpm": 141.7}]})).unwrap();
        let lines: Vec<LyricLine> = vec![parse(json!({"start": 1.0, "end": 2.0, "text": "歌詞"})).unwrap()];
        assert_eq!(crate::install::hex(&midi(&notes, &timeline, Some(&lines))), expected);
    }

    #[test]
    fn notes_follow_the_documented_rules() {
        let note = |v: serde_json::Value| parse::<Note>(v).map(|_| ()).map_err(|e| e.to_string());
        assert_eq!(note(json!({"instrument": "program_64", "pitch": "60", "start": 0, "end": 1})), Ok(()));
        assert_eq!(note(json!({"instrument": "kazoo", "pitch": 60, "start": 0, "end": 1})), Err("未対応の楽器です".into()));
        assert_eq!(note(json!({"instrument": "voice", "pitch": 60, "start": 1, "end": 1})), Err("終了時刻は開始時刻より後にしてください".into()));
        assert!(note(json!({"instrument": "voice", "pitch": 60.5, "start": 0, "end": 1})).is_err());
        assert_eq!(note(json!({"instrument": "electric_bass", "pitch": 40, "start": 0, "end": 1, "articulation": {"kind": "slide", "target_pitch": 40}})),
            Err("スライドの到達音高は元の音から1〜24半音にしてください".into()));
    }
}
