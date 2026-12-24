//! Writes bars as MusicXML 4.0.
use super::{ScoreSettings, notation::{BEAT, Beam, Item, Layout, SHORTEST, Sign, Sound, Voice, written}, spelling::Pitch};
use crate::{json, model::{Invalid, lyrics::LyricLine, music::{self, Note}, require, timeline::{BeatMap, Timeline}}, tablature::fingerings};
use std::{collections::{BTreeMap, HashMap}, fmt::Write};

/// MusicXML divisions per tick; 10080 divisions make a quarter note.
const DIVISIONS: i64 = 10080 / BEAT;
const STEPS: [&str; 7] = ["C", "D", "E", "F", "G", "A", "B"];
const FIGURES: [&str; 11] = ["128th", "64th", "32nd", "16th", "eighth", "quarter", "half", "whole", "breve", "long", "maxima"];
fn figure(length: i64) -> &'static str {
    FIGURES[(length / SHORTEST).ilog2() as usize]
}

/// Indented XML text.
#[derive(Default)]
struct Xml {
    out: String,
    open: Vec<&'static str>,
}
type Attributes<'a> = &'a [(&'a str, &'a str)];
impl Xml {
    fn start(&mut self, tag: &str, attributes: Attributes) {
        write!(self.out, "\n{:1$}<{tag}", "", 2 * self.open.len()).unwrap();
        for (name, value) in attributes {
            write!(self.out, " {name}=\"{}\"", escaped(value)).unwrap();
        }
    }
    fn within(&mut self, tag: &'static str, attributes: Attributes, content: impl FnOnce(&mut Self)) {
        self.start(tag, attributes);
        self.out.push('>');
        self.open.push(tag);
        content(self);
        self.open.pop();
        write!(self.out, "\n{:1$}</{tag}>", "", 2 * self.open.len()).unwrap();
    }
    fn mark(&mut self, tag: &str, attributes: Attributes) {
        self.start(tag, attributes);
        self.out.push_str("/>");
    }
    fn text(&mut self, tag: &str, attributes: Attributes, text: impl std::fmt::Display) {
        self.start(tag, attributes);
        write!(self.out, ">{}</{tag}>", escaped(&text.to_string())).unwrap();
    }
}
/// Characters that XML cannot hold are left out.
fn escaped(text: &str) -> String {
    let allowed = |c: &char| !matches!(c, '\0'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{fffe}' | '\u{ffff}');
    text.chars().filter(allowed).collect::<String>().replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Places on the neck per pitch: beat, string and fret.
type Places = HashMap<i64, Vec<(f64, i64, i64)>>;

/// A score of all parts, or with `tab` the tablature of a single one.
pub fn musicxml(notes: &[Note], timeline: &Timeline, lyrics: &[LyricLine], settings: &ScoreSettings, tab: bool) -> Result<String, Invalid> {
    require([1, 2, 3, 4, 6, 8].contains(&settings.grid), "楽譜のグリッドを確認してください")?;
    let mut parts: BTreeMap<&str, Vec<&Note>> = BTreeMap::new();
    notes.iter().for_each(|n| parts.entry(&n.instrument).or_default().push(n));
    require(!parts.is_empty(), "楽譜にするノートがありません")?;
    require(notes.len() <= 50000, "楽譜出力は50000音以内で区間を指定してください")?;
    require(!tab || parts.len() == 1, "TAB譜はギターまたはベースの1パートを選んでください")?;
    let map = BeatMap::new(timeline);
    let layout = Layout { map: &map, numerator: timeline.numerator, denominator: timeline.denominator, grid: settings.grid };
    let places = tab.then(|| {
        let mut places = Places::new();
        for note in fingerings(notes, &settings.tab).notes {
            if let (Some(string), Some(fret)) = (note.string, note.fret) {
                places.entry(note.pitch).or_default().push((map.to_beats(note.start), string, fret));
            }
        }
        places
    });

    let mut xml = Xml::default();
    xml.out.push_str("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 4.0 Partwise//EN\" \"http://www.musicxml.org/dtds/partwise.dtd\">");
    xml.within("score-partwise", &[("version", "4.0")], |xml| {
        xml.within("work", &[], |xml| xml.text("work-title", &[], &settings.title));
        xml.text("movement-title", &[], &settings.title);
        xml.within("identification", &[], |xml| {
            xml.text("creator", &[("type", "composer")], "STEMLINE");
            xml.within("encoding", &[], |xml| xml.text("software", &[], format!("STEMLINE {}", crate::web::VERSION)));
        });
        xml.within("defaults", &[], |xml| xml.within("scaling", &[], |xml| {
            xml.text("millimeters", &[], 7);
            xml.text("tenths", &[], 40);
        }));
        xml.within("part-list", &[], |xml| parts.keys().enumerate().for_each(|(i, name)| part_header(xml, i, name)));
        for (i, (name, notes)) in parts.iter().enumerate() {
            let lyrics = if *name == "voice" { lyrics } else { &[] };
            xml.within("part", &[("id", &format!("P{}", i + 1))], |xml| {
                let bars = layout.bars(notes, lyrics);
                for (k, bar) in bars.iter().enumerate() {
                    let start = k as i64 * layout.bar();
                    xml.within("measure", &[("implicit", "no"), ("number", &(k + 1).to_string())], |xml| {
                        if k == 0 {
                            attributes(xml, name, timeline, tab.then_some(settings));
                        }
                        voices(xml, bar, layout.bar(), |xml, item, voice| note(xml, item, voice, layout.bar(), start, places.as_ref()));
                        if k + 1 == bars.len() {
                            xml.within("barline", &[("location", "right")], |xml| xml.text("bar-style", &[], "light-heavy"));
                        }
                    });
                }
            });
        }
    });
    xml.out.push('\n');
    Ok(xml.out)
}

fn part_header(xml: &mut Xml, index: usize, name: &str) {
    let (part, instrument) = (format!("P{}", index + 1), format!("P{}-I1", index + 1));
    let title = name.replace('_', " ");
    // Channel 10 is reserved for drums.
    let channel = match index { _ if name == "drums" => 10, 0..9 => index + 1, 9..15 => index + 2, _ => 1 };
    xml.within("score-part", &[("id", &part)], |xml| {
        xml.text("part-name", &[], &title);
        xml.within("score-instrument", &[("id", &instrument)], |xml| xml.text("instrument-name", &[], &title));
        xml.within("midi-instrument", &[("id", &instrument)], |xml| {
            xml.text("midi-channel", &[], channel);
            xml.text("midi-program", &[], music::program(name).unwrap_or(0).min(127) + 1);
        });
    });
}

/// Divisions, meter and clef of a part; `tab` describes the strings.
fn attributes(xml: &mut Xml, name: &str, timeline: &Timeline, tab: Option<&ScoreSettings>) {
    let (sign, line) = match name {
        _ if tab.is_some() => ("TAB", Some(5)),
        "drums" => ("percussion", None),
        "cello" | "contrabass" | "tuba" => ("F", Some(4)),
        _ if name.contains("bass") => ("F", Some(4)),
        _ => ("G", Some(2)),
    };
    xml.within("attributes", &[], |xml| {
        xml.text("divisions", &[], DIVISIONS * BEAT);
        xml.within("time", &[], |xml| {
            xml.text("beats", &[], timeline.numerator);
            xml.text("beat-type", &[], timeline.denominator);
        });
        xml.within("clef", &[], |xml| {
            xml.text("sign", &[], sign);
            line.iter().for_each(|line| xml.text("line", &[], line));
        });
        let Some(tab) = tab.map(|settings| &settings.tab) else { return };
        xml.within("staff-details", &[], |xml| {
            xml.text("staff-lines", &[], tab.tuning.len());
            for (i, pitch) in tab.tuning.iter().enumerate() {
                let sharp = [1, 3, 6, 8, 10].contains(&(pitch % 12));
                xml.within("staff-tuning", &[("line", &(i + 1).to_string())], |xml| {
                    xml.text("tuning-step", &[], STEPS[Pitch::new(pitch - sharp as i64).step]);
                    if sharp {
                        xml.text("tuning-alter", &[], 1);
                    }
                    xml.text("tuning-octave", &[], pitch / 12 - 1);
                });
            }
            xml.text("capo", &[], tab.capo);
        });
    });
}

fn voices(xml: &mut Xml, bar: &super::notation::Bar, length: i64, note: impl Fn(&mut Xml, &Item, &Voice)) {
    let mut marks = bar.marks.iter().peekable();
    // Marks between notes are placed relative to the end of the note before.
    let mut place = |xml: &mut Xml, until: f64, time: i64| {
        while let Some(mark) = marks.next_if(|m| m.at <= until) {
            xml.within("direction", &[], |xml| {
                xml.within("direction-type", &[], |xml| match mark.sign {
                    Sign::Words(text) => xml.text("words", &[], text),
                    Sign::Tempo(bpm) => xml.within("metronome", &[("parentheses", "no")], |xml| {
                        xml.text("beat-unit", &[], "quarter");
                        xml.text("per-minute", &[], number(bpm));
                    }),
                });
                let distance = (mark.at - time as f64) * DIVISIONS as f64;
                let distance = if (distance - distance.round()).abs() < 1e-5 { distance.round() } else { distance.trunc() };
                let tempo = if let Sign::Tempo(bpm) = mark.sign { Some(number(bpm)) } else { None };
                if mark.at != time as f64 {
                    xml.text("offset", if tempo.is_some() { &[("sound", "yes")] } else { &[] }, distance as i64);
                }
                tempo.iter().for_each(|tempo| xml.mark("sound", &[("tempo", tempo)]));
            });
        }
    };
    if bar.voices.len() > 1 {
        place(xml, f64::MAX, 0);
    }
    for (i, voice) in bar.voices.iter().enumerate() {
        if i > 0 {
            xml.within("backup", &[], |xml| xml.text("duration", &[], length * DIVISIONS));
        }
        let mut time = 0;
        for item in &voice.items {
            place(xml, item.at as f64, time);
            note(xml, item, voice);
            time = item.at + item.length;
        }
        place(xml, f64::MAX, time);
    }
}
/// Whole numbers without decimals.
fn number(value: f64) -> String {
    if (value - value.round()).abs() <= 1e-6 { format!("{}", value.round()) } else { json::float(value) }
}

/// All `<note>` elements of a chord, a note or a rest in a bar that begins at tick `start`.
fn note(xml: &mut Xml, item: &Item, voice: &Voice, bar: i64, start: i64, places: Option<&Places>) {
    let hidden = item.sound == Sound::Rest { hidden: true };
    let whole_bar = item.is_rest() && item.length == bar;
    let size = match &item.sound { Sound::Rest { .. } => 1, Sound::Pitches(list) => list.len(), Sound::Drums(count) => *count };
    let written = written(item.length);
    for i in 0..size {
        xml.within("note", if hidden { &[("print-object", "no"), ("print-spacing", "yes")] } else { &[] }, |xml| {
            if i > 0 {
                xml.mark("chord", &[]);
            }
            let pitch = if let Sound::Pitches(list) = &item.sound { Some(list[i]) } else { None };
            match (&item.sound, pitch) {
                (_, Some(Pitch { step, alter, octave, .. })) => xml.within("pitch", &[], |xml| {
                    xml.text("step", &[], STEPS[step]);
                    if alter != 0 {
                        xml.text("alter", &[], alter);
                    }
                    // The lowest octave of MIDI has no name in MusicXML.
                    xml.text("octave", &[], octave.max(0));
                }),
                (Sound::Rest { .. }, _) => xml.mark("rest", if whole_bar { &[("measure", "yes")] } else { &[] }),
                _ => xml.within("unpitched", &[], |xml| {
                    xml.text("display-step", &[], "B");
                    xml.text("display-octave", &[], 4);
                }),
            }
            xml.text("duration", &[], item.length * DIVISIONS);
            let ties = [(item.tie.0, "stop"), (item.tie.1, "start")].into_iter().filter(|t| t.0).map(|t| t.1);
            ties.clone().for_each(|kind| xml.mark("tie", &[("type", kind)]));
            voice.number.iter().for_each(|number| xml.text("voice", &[], number));
            if !whole_bar {
                xml.text("type", &[], figure(written.figures[0].length));
                (0..written.figures[0].dots).for_each(|_| xml.mark("dot", &[]));
            }
            if let Some(pitch) = pitch.filter(|p| item.accidentals.contains(p)) {
                xml.text("accidental", &[], ["flat-flat", "flat", "natural", "sharp", "double-sharp"][(pitch.alter + 2) as usize]);
            }
            if let Some(tuplet) = written.tuplet {
                xml.within("time-modification", &[], |xml| {
                    xml.text("actual-notes", &[], tuplet.actual);
                    xml.text("normal-notes", &[], tuplet.normal);
                    xml.text("normal-type", &[], figure(tuplet.unit));
                });
            }
            for (level, beam) in item.beams.iter().enumerate().filter(|_| i == 0) {
                let kind = match beam { Beam::Begin => "begin", Beam::Continue => "continue", Beam::End => "end", Beam::ForwardHook => "forward hook", Beam::BackwardHook => "backward hook" };
                xml.text("beam", &[("number", &(level + 1).to_string())], kind);
            }
            let (opens, closes) = if i == 0 { item.bracket } else { (false, false) };
            let time = (start + item.at) as f64 / BEAT as f64;
            let place = places.zip(pitch).and_then(|(places, pitch)| places.get(&pitch.midi)?.iter().min_by(|a, b| (a.0 - time).abs().total_cmp(&(b.0 - time).abs())));
            if item.tie != (false, false) || opens || closes || place.is_some() {
                xml.within("notations", &[], |xml| {
                    ties.for_each(|kind| xml.mark("tied", &[("type", kind)]));
                    if let Some(tuplet) = written.tuplet.filter(|_| opens) {
                        xml.within("tuplet", &[("type", "start"), ("number", "1"), ("bracket", if closes { "no" } else { "yes" }), ("placement", "above")], |xml| {
                            for (tag, count) in [("tuplet-actual", tuplet.actual), ("tuplet-normal", tuplet.normal)] {
                                xml.within(tag, &[], |xml| {
                                    xml.text("tuplet-number", &[], count);
                                    xml.text("tuplet-type", &[], figure(tuplet.unit));
                                });
                            }
                        });
                    }
                    if closes {
                        xml.mark("tuplet", &[("type", "stop"), ("number", "1")]);
                    }
                    if let Some((_, string, fret)) = place {
                        xml.within("technical", &[], |xml| {
                            xml.text("string", &[], string);
                            xml.text("fret", &[], fret);
                        });
                    }
                });
            }
            if let Some(lyric) = item.lyric.as_ref().filter(|_| i == 0) {
                // A hyphen marks a part of a word.
                let (after, before) = (lyric.starts_with('-'), lyric.ends_with('-'));
                let text = lyric.strip_prefix('-').unwrap_or(lyric);
                xml.within("lyric", &[("number", "1")], |xml| {
                    xml.text("syllabic", &[], match (after, before) { (false, false) => "single", (false, true) => "begin", (true, false) => "end", (true, true) => "middle" });
                    xml.text("text", &[], text.strip_suffix('-').unwrap_or(text));
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::parse;

    /// One entry per bar, direction and note, in the order of the document.
    fn summary(xml: &str) -> Vec<String> {
        let xml = ["<measure ", "<direction>", "<note>", "<note "].iter().fold(xml.to_owned(), |text, tag| text.replace(tag, &format!("\u{1}{tag}")));
        xml.split('\u{1}').skip(1).map(|part| {
            let value = |tag: &str| regex_lite::Regex::new(&format!("<{tag}(?: [^>]*)?>([^<]*)<")).unwrap().captures(part).map_or("", |c| c.get(1).unwrap().as_str());
            let given = |tag: &str, text: String| if value(tag).is_empty() { String::new() } else { text };
            let has = |text: &str, sign: &'static str| if part.contains(text) { sign } else { "" };
            if part.starts_with("<measure") {
                return format!("|{}{}{}", value("sign"), value("beats"), given("capo", format!(" {}{}", value("tuning-step"), value("capo"))));
            }
            if part.starts_with("<direction") {
                return format!("{}{}", value("words"), value("per-minute"));
            }
            let name = if part.contains("print-object=\"no\"") { "hidden".into() } else if part.contains("<rest") { "rest".into() } else if part.contains("<unpitched") { "drum".into() } else {
                format!("{}{}{}", value("step"), match value("alter") { "1" => "#", "-1" => "b", _ => "" }, value("octave"))
            };
            let length = value("duration").parse::<i64>().unwrap() / 420;
            format!("{}{name}:{length}{}{}{}{}{}{}{}", has("<chord", "+"), value("type").chars().take(3).collect::<String>(), ".".repeat(part.matches("<dot").count()), given("actual-notes", format!(" {}/{}", value("actual-notes"), value("normal-notes"))),
                has("<tied type=\"stop\"", " s"), has("<tied type=\"start\"", " t"), given("text", format!(" {} {}", value("syllabic"), value("text"))), given("fret", format!(" {}/{}", value("string"), value("fret"))))
        }).collect()
    }

    /// The expected facts come from scores written with music21.
    #[test]
    fn scores_and_tablature_keep_their_content() {
        let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("testdata.json")).unwrap();
        for case in cases {
            let list = |name: &str| case[name].as_array().unwrap().clone();
            let notes: Vec<Note> = list("notes").into_iter().map(|n| parse(n).unwrap()).collect();
            let lyrics: Vec<LyricLine> = list("lyrics").into_iter().map(|n| parse(n).unwrap()).collect();
            let xml = musicxml(&notes, &parse(case["timeline"].clone()).unwrap(), &lyrics, &parse(case["settings"].clone()).unwrap(), case["tab"] == true).unwrap();
            assert_eq!(serde_json::json!(summary(&xml)), case["expected"]);
        }
    }

    #[test]
    fn invalid_requests_are_refused_and_text_is_escaped() {
        let note = |instrument: &str| parse::<Note>(serde_json::json!({"instrument": instrument, "pitch": 0, "start": 0, "end": 1})).unwrap();
        let write = |notes: &[Note], settings: &ScoreSettings, tab| musicxml(notes, &Timeline::default(), &[], settings, tab).map_err(|e| e.to_string());
        let settings = ScoreSettings { title: "a\u{1}<&\">".into(), ..Default::default() };
        assert_eq!(write(&[], &settings, false).unwrap_err(), "楽譜にするノートがありません");
        assert_eq!(write(&[note("voice"), note("violin")], &settings, true).unwrap_err(), "TAB譜はギターまたはベースの1パートを選んでください");
        assert_eq!(write(&[note("voice")], &ScoreSettings { grid: 5, ..Default::default() }, false).unwrap_err(), "楽譜のグリッドを確認してください");
        let xml = write(&[note("voice"), note("drums"), note("drums")], &settings, false).unwrap();
        assert!(xml.contains("<work-title>a&lt;&amp;&quot;&gt;</work-title>"));
        assert!(xml.contains("<midi-channel>10</midi-channel>"));
    }
}
