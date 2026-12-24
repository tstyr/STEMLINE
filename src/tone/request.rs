//! What the user asks for: a search for the sound of one part, or a demo of several found sounds.
use crate::{install::hex, json, model::{Checked, Model, dump, lax, limit, music::{Note, clipped}, one_of, require, rule, within, yes}, store::is_identifier, vst::profile::{PARTS, is_profile_id}};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchRequest {
    pub instrument: String,
    /// Separated recording to compare with.
    pub source: String,
    pub profile_id: String,
    #[serde(default, deserialize_with = "lax")]
    pub start: f64,
    #[serde(deserialize_with = "lax")]
    pub end: f64,
    #[serde(default = "trials", deserialize_with = "lax")]
    pub trials: i64,
}
fn trials() -> i64 {
    24
}
fn range(start: f64, end: f64) -> Checked {
    within(start, 0. ..=1200., "start")?;
    limit(end > 0. && end <= 1200., "end")
}
impl Model for MatchRequest {
    fn check(&mut self) -> Checked {
        one_of(&self.source, &["bass", "guitar", "other", "accompaniment", "drums"], "source")?;
        limit(is_profile_id(&self.profile_id), "profile_id")?;
        range(self.start, self.end)?;
        limit((3..=96).contains(&self.trials), "trials")?;
        require(PARTS.contains(&&*self.instrument) && (0.25..=12.).contains(&(self.end - self.start)), "対象楽器と0.25〜12秒の区間を指定してください")?;
        require((self.instrument == "drums") == (self.source == "drums"), "ドラムの音色合わせには分離したdrumsを選択してください")
    }
}
impl MatchRequest {
    /// Notes of the part, with times from its start.
    pub fn notes(&self, notes: &[Note]) -> Result<Vec<Note>> {
        let own = || notes.iter().filter(|n| n.instrument == self.instrument);
        // Do not invent an attack for a note that already sounds at the start.
        ensure!(self.instrument == "drums" || !own().any(|n| n.start < self.start && self.start < n.end), rule("音の途中から始まっています。開始位置をノートの開始より前にしてください"));
        let found: Vec<Note> = own().filter(|n| (self.start..self.end).contains(&n.start)).map(|n| clipped(n, self.start, self.end, self.start)).collect();
        ensure!((1..=256).contains(&found.len()), rule("区間内の対象ノートを1〜256音にしてください"));
        Ok(found)
    }
    pub fn fingerprint(&self, notes: &[Note]) -> Result<String> {
        Ok(fingerprint(&dump(&self.notes(notes)?)))
    }
}

/// A sound found by a search.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemoLayer {
    pub run_id: String,
    pub candidate: String,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DemoRequest {
    #[serde(default, deserialize_with = "lax")]
    pub start: f64,
    #[serde(deserialize_with = "lax")]
    pub end: f64,
    pub layers: Vec<DemoLayer>,
    #[serde(default = "yes", deserialize_with = "lax")]
    pub include_vocals: bool,
    #[serde(default, deserialize_with = "lax")]
    pub vocal_gain_db: f64,
    #[serde(default = "strength", deserialize_with = "lax")]
    pub strength: f64,
    #[serde(default = "yes", deserialize_with = "lax")]
    pub stereo: bool,
}
fn strength() -> f64 {
    0.65
}
impl Model for DemoRequest {
    fn check(&mut self) -> Checked {
        range(self.start, self.end)?;
        limit((1..=9).contains(&self.layers.len()), "layers")?;
        let is_candidate = |text: &str| text.strip_prefix("candidate-").is_some_and(|n| (1..=3).contains(&n.len()) && n.bytes().all(|b| b.is_ascii_digit()));
        limit(self.layers.iter().all(|l| is_identifier(&l.run_id) && is_candidate(&l.candidate)), "layers")?;
        within(self.vocal_gain_db, -12. ..=12., "vocal_gain_db")?;
        within(self.strength, 0. ..=0.85, "strength")?;
        require((0.25..=30.).contains(&(self.end - self.start)), "デモは0.25〜30秒の区間を指定してください")?;
        let different: BTreeSet<_> = self.layers.iter().map(|l| (&l.run_id, &l.candidate)).collect();
        require(different.len() == self.layers.len(), "同じ音色候補が重複しています")
    }
}
impl DemoRequest {
    /// Notes of a part from up to two seconds before the start, for those that still sound
    /// there, and the length of that time.
    pub fn notes(&self, notes: &[Note], instrument: &str) -> Result<(Vec<Note>, f64)> {
        let origin = (self.start - 2.).max(0.);
        let found: Vec<Note> = notes.iter().filter(|n| n.instrument == instrument && n.end > origin && n.start < self.end).map(|n| clipped(n, origin, self.end, origin)).collect();
        ensure!((1..=1024).contains(&found.len()), rule("各パートのデモ区間を1〜1024音にしてください"));
        Ok((found, self.start - origin))
    }
    pub fn fingerprint(&self, notes: &[Note], instruments: &[String]) -> Result<String> {
        let parts: Vec<_> = instruments.iter().map(|i| Ok(self.notes(notes, i)?.0)).collect::<Result<_>>()?;
        Ok(fingerprint(&dump(&parts)))
    }
}
/// Hash of the notes that a result was made from, to notice later edits.
fn fingerprint(notes: &Value) -> String {
    hex(&Sha256::digest(json::python(notes, json::Style { sorted: true, ascii: true, compact: false })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::parse;
    use serde_json::json;

    fn note(start: f64, end: f64) -> Note {
        parse(json!({"instrument": "electric_bass", "pitch": 45, "start": start, "end": end})).unwrap()
    }
    fn request(change: Value) -> Result<MatchRequest, crate::model::Invalid> {
        let mut value = json!({"instrument": "electric_bass", "source": "bass", "profile_id": "bass", "start": 0, "end": 1});
        value.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
        parse(value)
    }

    #[test]
    fn requests_are_bounded_and_hold_no_paths() {
        for change in [json!({"end": 0.1}), json!({"end": 13}), json!({"trials": 97}), json!({"source": "original"}), json!({"instrument": "drums"}), json!({"profile_id": "../x"}), json!({"plugin": "/any"}), json!({"end": "inf"})] {
            assert!(request(change.clone()).is_err(), "{change}");
        }
        let layer = json!({"run_id": "a".repeat(32), "candidate": "candidate-1"});
        let demo = |change: Value| {
            let mut value = json!({"end": 4, "layers": [layer]});
            value.as_object_mut().unwrap().extend(change.as_object().unwrap().clone());
            parse::<DemoRequest>(value)
        };
        assert!(demo(json!({})).is_ok_and(|d| d.include_vocals && d.strength == 0.65));
        for change in [json!({"end": 31}), json!({"layers": [layer, layer]}), json!({"strength": 0.9}), json!({"vocal_gain_db": 13}), json!({"layers": []}), json!({"layers": [{"run_id": "../x", "candidate": "candidate-1"}]})] {
            assert!(demo(change.clone()).is_err(), "{change}");
        }
    }

    #[test]
    fn held_notes_are_never_struck_again() {
        let part = request(json!({"start": 1, "end": 2})).unwrap();
        assert!(part.notes(&[note(0., 2.)]).unwrap_err().to_string().contains("途中"));
        assert_eq!(part.notes(&[note(1., 3.)]).unwrap(), [note(0., 1.)]);
        assert!(part.notes(&[]).is_err());
        let demo: DemoRequest = parse(json!({"start": 3, "end": 4, "layers": [{"run_id": "a".repeat(32), "candidate": "candidate-1"}]})).unwrap();
        assert_eq!(demo.notes(&[note(0.5, 3.5)], "electric_bass").unwrap(), (vec![note(0., 2.5)], 2.));
    }
}
