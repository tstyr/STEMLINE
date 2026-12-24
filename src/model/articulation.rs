//! Playing techniques of guitar and bass notes, and how a local instrument performs them.
//!
//! Techniques are never detected. Key switches and controllers belong to the profile of an
//! instrument; the notes of a project hold no commands for a particular plugin.
#![expect(dead_code, reason = "performances are played by the tone and audio exports")]
use super::{Checked, Invalid, Lax, Model, lax, limit, music::{Note, smf}, one_of, require, rule, within};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};
use serde_json::{Map, Value};
use std::{collections::{BTreeMap, BTreeSet, HashMap}, f64::consts::PI};

pub const STRINGS: [&str; 5] = ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar", "acoustic_bass", "electric_bass"];
pub const BASSES: [&str; 2] = ["acoustic_bass", "electric_bass"];
pub const KINDS: [&str; 11] = ["palm_mute", "staccato", "harmonic", "hammer_on", "pull_off", "slide", "bend", "vibrato", "slap", "pop", "dead_note"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Articulation {
    pub kind: String,
    #[serde(default, deserialize_with = "lax")]
    pub semitones: Option<f64>,
    #[serde(default, deserialize_with = "lax")]
    pub target_pitch: Option<i64>,
    #[serde(default = "transition", deserialize_with = "lax")]
    pub transition_seconds: f64,
    #[serde(default = "rate", deserialize_with = "lax")]
    pub rate_hz: f64,
    /// Keeps the phase of a curve when a held note is cropped.
    #[serde(default, deserialize_with = "lax")]
    pub offset_seconds: f64,
}
fn transition() -> f64 {
    0.12
}
fn rate() -> f64 {
    5.
}

impl Model for Articulation {
    fn check(&mut self) -> Checked {
        one_of(&self.kind, &KINDS, "kind")?;
        limit(self.semitones.is_none_or(|v| (-12. ..=12.).contains(&v)), "semitones")?;
        limit(self.target_pitch.is_none_or(|v| (0..=127).contains(&v)), "target_pitch")?;
        within(self.transition_seconds, 0.01..=2., "transition_seconds")?;
        within(self.rate_hz, 0.1..=12., "rate_hz")?;
        within(self.offset_seconds, 0. ..=1201., "offset_seconds")?;
        require(self.kind != "slide" || self.target_pitch.is_some(), "スライドの到達音高を指定してください")?;
        require(self.kind == "slide" || self.target_pitch.is_none(), "到達音高はスライド専用です")?;
        require(self.semitones.is_none_or(|v| matches!(&*self.kind, "bend" | "vibrato") && v != 0.), "半音幅はベンド・ビブラートに0以外で指定してください")
    }
}

impl Articulation {
    /// Only the values that differ from their defaults, as stored in projects and MIDI files.
    pub fn compact(&self) -> Value {
        let mut out = Map::new();
        out.insert("kind".into(), self.kind.clone().into());
        if let Some(v) = self.semitones {
            out.insert("semitones".into(), v.into());
        }
        if let Some(v) = self.target_pitch {
            out.insert("target_pitch".into(), v.into());
        }
        for (name, value, default) in [("transition_seconds", self.transition_seconds, transition()), ("rate_hz", self.rate_hz, rate()), ("offset_seconds", self.offset_seconds, 0.)] {
            if value != default {
                out.insert(name.into(), value.into());
            }
        }
        out.into()
    }
}

/// Short name of a technique, as written into scores.
pub fn label(kind: &str) -> &'static str {
    match kind {
        "palm_mute" => "P.M.", "staccato" => "stacc.", "harmonic" => "harm.", "hammer_on" => "H", "pull_off" => "P", "slide" => "slide",
        "bend" => "bend", "vibrato" => "vib.", "slap" => "slap", "pop" => "pop", _ => "dead",
    }
}

/// How an instrument switches to one technique.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ArticulationMap {
    #[serde(deserialize_with = "lax")]
    pub keyswitch: Option<i64>,
    #[serde(deserialize_with = "lax")]
    pub keyswitch_velocity: i64,
    #[serde(deserialize_with = "lax")]
    pub keyswitch_seconds: f64,
    /// Controllers and their values in the order of the profile.
    #[serde(serialize_with = "write_controls", deserialize_with = "read_controls")]
    pub cc: Vec<(i64, i64)>,
    #[serde(deserialize_with = "lax")]
    pub lead_seconds: f64,
    #[serde(deserialize_with = "lax")]
    pub gate: f64,
    #[serde(deserialize_with = "lax")]
    pub velocity_scale: f64,
    #[serde(deserialize_with = "lax")]
    pub overlap_seconds: f64,
}
impl Default for ArticulationMap {
    fn default() -> Self {
        Self { keyswitch: None, keyswitch_velocity: 1, keyswitch_seconds: 0.01, cc: Vec::new(), lead_seconds: 0.03, gate: 1., velocity_scale: 1., overlap_seconds: 0. }
    }
}
fn write_controls<S: Serializer>(controls: &[(i64, i64)], out: S) -> Result<S::Ok, S::Error> {
    out.collect_map(controls.iter().copied())
}
fn read_controls<'de, D: Deserializer<'de>>(source: D) -> Result<Vec<(i64, i64)>, D::Error> {
    let entries = Map::deserialize(source)?.into_iter();
    entries.map(|(cc, value)| Some((cc.trim().parse().ok()?, i64::lax(value)?))).collect::<Option<_>>().ok_or_else(|| D::Error::custom("CCは整数で指定してください"))
}
impl Model for ArticulationMap {
    fn check(&mut self) -> Checked {
        limit(self.keyswitch.is_none_or(|v| (0..=127).contains(&v)), "keyswitch")?;
        limit((1..=127).contains(&self.keyswitch_velocity), "keyswitch_velocity")?;
        within(self.keyswitch_seconds, 0.002..=0.1, "keyswitch_seconds")?;
        limit(self.cc.len() <= 8, "cc")?;
        within(self.lead_seconds, 0. ..=0.15, "lead_seconds")?;
        within(self.gate, 0.05..=1., "gate")?;
        within(self.velocity_scale, 0.1..=1.5, "velocity_scale")?;
        within(self.overlap_seconds, 0. ..=0.1, "overlap_seconds")?;
        require(self.cc.iter().all(|(cc, value)| (0..=119).contains(cc) && (0..=127).contains(value)), "奏法CCは0〜119、値は0〜127で指定してください")
    }
}

/// Seconds before the first note of articulated MIDI, needed to switch techniques in time.
pub const LEAD: f64 = 0.2;
const CURVE_STEP: f64 = 0.01;

/// The part of an instrument profile that performs techniques.
pub struct Performer<'a> {
    /// 1 to 16.
    pub midi_channel: Option<i64>,
    pub articulations: &'a BTreeMap<String, ArticulationMap>,
    /// Semitones of a full pitch bend.
    pub pitch_bend_range: i64,
    pub send_bend_range: bool,
}

impl Performer<'_> {
    pub fn is_needed(&self, notes: &[Note]) -> bool {
        !self.articulations.is_empty() || notes.iter().any(|n| n.articulation.is_some())
    }

    /// Expressive MIDI on a single channel; voices that would disturb each other are refused.
    pub fn midi(&self, notes: &[Note]) -> Result<Vec<u8>, Invalid> {
        require(notes.len() <= 4096, "奏法再生は4096音以内で指定してください")?;
        let notes = without_overlaps(notes);
        let plain = ArticulationMap::default();
        // Switches and controllers can latch, so there is always a normal state to return to.
        let normal = self.articulations.get("normal").unwrap_or(&plain);
        let kind = |i: usize| notes[i].articulation.as_ref().map_or("normal", |a| &a.kind);
        let mut rules = Vec::with_capacity(notes.len());
        for (i, note) in notes.iter().enumerate() {
            require(note.articulation.is_none() || STRINGS.contains(&&*note.instrument), "奏法再生はギター・ベースのノート専用です")?;
            rules.push(match self.articulations.get(kind(i)) {
                Some(found) => found,
                None if kind(i) == "normal" => normal,
                None if bends(kind(i)) => &plain,
                None => return Err(rule(format!("音源プロファイルに奏法マップがありません: {}", kind(i)))),
            });
        }
        let clash = self.articulations.values().filter_map(|m| m.keyswitch).any(|key| notes.iter().any(|n| n.pitch == key));
        require(!clash, "キースイッチと演奏ノートの音高が重複しています")?;
        let mut ends: Vec<f64> = notes.iter().zip(&rules).map(|(n, r)| (n.start + 0.001).max(n.start + (n.end - n.start) * r.gate)).collect();
        let transitions = legato(&notes, &rules, &mut ends)?;
        // Pitch bend and controllers act on the whole channel: never bend the rest of a chord
        // and never drop an annotation silently.
        for i in 0..notes.len() {
            for j in i + 1..notes.len() {
                if notes[j].start >= ends[i] - 1e-6 {
                    break;
                }
                require(!bends(kind(i)) && !bends(kind(j)), "ベンド・スライド・ビブラートは単音で指定してください。和音内の個別ベンドは未対応です")?;
                require(kind(i) == kind(j) || transitions.contains(&(i, j)), "重なるノートの奏法が異なります。パートを分けるか同じ奏法にしてください")?;
            }
        }

        let mut events = Events { channel: (self.midi_channel.unwrap_or(1) - 1) as u8, normal, list: Vec::new() };
        if self.send_bend_range && (0..notes.len()).any(|i| bends(kind(i))) {
            for (cc, value) in [(101, 0), (100, 0), (6, self.pitch_bend_range), (38, 0), (101, 127), (100, 127)] {
                events.add(0., 1, 0xb0, cc, value);
            }
        }
        events.control(0.01, normal);
        events.switch(0.01, normal);
        events.bend(0., 1, 0);
        let mut points = 0;
        for (i, (note, rule)) in notes.iter().zip(&rules).enumerate() {
            let (on, off) = (note.start + LEAD, ends[i] + LEAD);
            events.control(on, rule);
            events.switch(on - rule.lead_seconds, rule);
            let curve = note.articulation.as_ref().filter(|a| bends(&a.kind));
            if let Some(a) = curve {
                let vibrato = a.kind == "vibrato";
                let amount = a.target_pitch.map(|t| (t - note.pitch) as f64).or(a.semitones).unwrap_or(if vibrato { 0.25 } else { 2. });
                require(amount.abs() <= self.pitch_bend_range as f64, "音高変化がプロファイルのpitch_bend_rangeを超えています")?;
                let steps = ((off - on) / CURVE_STEP).ceil().max(1.) as usize;
                points += steps + 1;
                require(points <= 50000, "奏法の制御点が多すぎます。区間を短くしてください")?;
                let last = (((off * 960.).round_ties_even() - 1.) / 960. - on).max(0.);
                let mut times: Vec<f64> = (0..steps).map(|step| last.min(step as f64 * CURVE_STEP)).chain([last]).collect();
                times.dedup();
                for time in times {
                    let age = time + a.offset_seconds;
                    let value = if vibrato { amount * (2. * PI * a.rate_hz * age).sin() } else { amount * (age / a.transition_seconds).min(1.) };
                    events.bend(on + time, 3, (value / self.pitch_bend_range as f64 * 8192.).round_ties_even().clamp(-8192., 8191.) as i64);
                }
            } else {
                events.bend(on, 3, 0);
            }
            let velocity = (note.velocity as f64 * rule.velocity_scale).round_ties_even().clamp(1., 127.) as i64;
            events.add(on, 4, 0x90, note.pitch, velocity);
            events.add(off, 0, 0x80, note.pitch, 0);
            if curve.is_some() {
                events.bend(off, 1, 0);
            }
        }
        let last = ends.iter().copied().reduce(f64::max).unwrap_or(0.) + LEAD + 0.01;
        events.control(last, normal);
        events.switch(last, normal);
        events.bend(last, 1, 0);
        Ok(events.file())
    }
}

/// Whether a technique bends the pitch while the note sounds.
fn bends(kind: &str) -> bool {
    matches!(kind, "slide" | "bend" | "vibrato")
}

/// Notes in playing order; a note ends where the same key is struck again.
fn without_overlaps(notes: &[Note]) -> Vec<Note> {
    let mut sorted = notes.to_vec();
    sorted.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.pitch.cmp(&b.pitch)).then(a.end.total_cmp(&b.end)));
    let mut last: HashMap<(String, i64), usize> = HashMap::new();
    for i in 0..sorted.len() {
        if let Some(previous) = last.insert((sorted[i].instrument.clone(), sorted[i].pitch), i) {
            sorted[previous].end = sorted[previous].end.min(sorted[i].start);
        }
    }
    sorted.retain(|n| n.end > n.start);
    sorted
}

/// Let the note before a hammer-on or pull-off overlap it, and return those pairs.
fn legato(notes: &[Note], rules: &[&ArticulationMap], ends: &mut [f64]) -> Result<BTreeSet<(usize, usize)>, Invalid> {
    let mut pairs = BTreeSet::new();
    for (i, note) in notes.iter().enumerate() {
        let Some(a) = note.articulation.as_ref().filter(|a| matches!(&*a.kind, "hammer_on" | "pull_off") && a.offset_seconds == 0.) else { continue };
        let earlier = notes.partition_point(|n| n.start < note.start);
        let Some(j) = earlier.checked_sub(1) else { return Err(rule("ハンマリング／プリングの直前のノートがありません")) };
        let previous = &notes[j];
        let alone = notes[..earlier].iter().filter(|n| (n.start - previous.start).abs() < 1e-6).count() == 1;
        let step = (note.pitch - previous.pitch) * if a.kind == "hammer_on" { 1 } else { -1 };
        require(alone && note.start - previous.end <= 0.08 && (1..=12).contains(&step), "ハンマリング／プリングは近接する単音を上行／下行に指定してください")?;
        if rules[i].overlap_seconds > 0. {
            ends[j] = ends[i].min(note.start + rules[i].overlap_seconds);
            pairs.insert((j, i));
        }
    }
    Ok(pairs)
}

/// Channel messages with 960 ticks per second; at one tick they follow their priority.
struct Events<'a> {
    channel: u8,
    normal: &'a ArticulationMap,
    list: Vec<(i64, u8, [u8; 3])>,
}
impl Events<'_> {
    fn add(&mut self, time: f64, priority: u8, status: u8, first: i64, second: i64) {
        self.list.push(((time * 960.).round_ties_even().max(0.) as i64, priority, [status | self.channel, first as u8, second as u8]));
    }
    fn bend(&mut self, time: f64, priority: u8, value: i64) {
        let value = value + 8192;
        self.add(time, priority, 0xe0, value & 0x7f, value >> 7);
    }
    fn control(&mut self, time: f64, rule: &ArticulationMap) {
        let mut state = self.normal.cc.clone();
        for (cc, value) in &rule.cc {
            match state.iter_mut().find(|known| known.0 == *cc) {
                Some(known) => known.1 = *value,
                None => state.push((*cc, *value)),
            }
        }
        for (cc, value) in state {
            self.add(time, 2, 0xb0, cc, value);
        }
    }
    fn switch(&mut self, time: f64, rule: &ArticulationMap) {
        if let Some(key) = rule.keyswitch.or(self.normal.keyswitch) {
            self.add(time, 2, 0x90, key, rule.keyswitch_velocity);
            self.add(time + rule.keyswitch_seconds, 0, 0x80, key, 0);
        }
    }
    fn file(mut self) -> Vec<u8> {
        self.list.sort_by_key(|e| (e.0, e.1));
        let mut track = smf::Track::default();
        track.meta(0, 0x51, &smf::tempo(120.));
        self.list.iter().for_each(|(tick, _, message)| track.message(*tick, message));
        smf::file(1, 480, vec![track])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{install::hex, model::parse};
    use serde_json::json;

    fn maps(value: &Value) -> BTreeMap<String, ArticulationMap> {
        value.as_object().unwrap().iter().map(|(kind, map)| (kind.clone(), parse(map.clone()).unwrap())).collect()
    }
    fn notes(value: &Value) -> Vec<Note> {
        value.as_array().unwrap().iter().map(|n| parse(n.clone()).unwrap()).collect()
    }

    #[test]
    fn performance_matches_the_python_writer() {
        // Written by the previous implementation: switches, controllers, legato, curves and gates.
        let case: Value = serde_json::from_str(include_str!("testdata/articulated.json")).unwrap();
        let performer = Performer { midi_channel: Some(2), articulations: &maps(&case["articulations"]), pitch_bend_range: 12, send_bend_range: true };
        assert_eq!(hex(&performer.midi(&notes(&case["notes"])).unwrap()), include_str!("testdata/articulated.hex").trim());
    }

    #[test]
    fn unplayable_annotations_are_refused() {
        let maps = maps(&json!({"normal": {"keyswitch": 24}, "palm_mute": {"keyswitch": 25}, "hammer_on": {}}));
        let performer = Performer { midi_channel: None, articulations: &maps, pitch_bend_range: 2, send_bend_range: false };
        let refused = |list: Value| performer.midi(&notes(&list)).unwrap_err().to_string();
        let note = |pitch: i64, start: f64, end: f64, technique: Value| json!({"instrument": "electric_bass", "pitch": pitch, "start": start, "end": end, "articulation": technique});
        let bend = json!({"kind": "bend"});
        assert!(refused(json!([note(40, 0., 0.5, bend.clone()), note(47, 0., 0.5, Value::Null)])).contains("単音で指定"));
        assert!(refused(json!([note(40, 0., 0.5, json!({"kind": "palm_mute"})), note(47, 0., 0.5, Value::Null)])).contains("奏法が異なります"));
        assert!(refused(json!([note(40, 0., 0.5, json!({"kind": "bend", "semitones": 3}))])).contains("pitch_bend_range"));
        assert!(refused(json!([note(40, 0., 0.5, json!({"kind": "slap"}))])).ends_with(": slap"));
        assert!(refused(json!([note(40, 0., 0.5, json!({"kind": "hammer_on"}))])).contains("直前のノート"));
        assert!(refused(json!([note(25, 0., 0.5, Value::Null)])).contains("キースイッチ"));
        assert!(parse::<ArticulationMap>(json!({"cc": {"123": 0}})).unwrap_err().to_string().contains("奏法CC"));
    }
}
