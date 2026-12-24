//! What a file says about its song, and lyrics from LRCLIB.  Only title, artist, album and
//! length are ever sent there, and only when the user asked for it.
use crate::media;
use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};
use std::{path::Path, sync::Mutex, time::{Duration, Instant, SystemTime}};
use unicode_normalization::UnicodeNormalization;

fn first(text: &str, count: usize) -> String {
    text.chars().take(count).collect()
}

/// A tag of the file, or else of its sound, in FFmpeg's description.  Chapters and embedded
/// pictures have titles too.
fn tag<'a>(described: &'a str, key: &str) -> Option<&'a str> {
    let mut found = [None; 2];
    let mut place = None;
    for line in described.lines() {
        let start = line.trim_start();
        if start.starts_with("Input #") {
            place = Some(0);
        } else if start.starts_with("Chapter") || start.starts_with("Stream #") {
            place = start.contains(": Audio:").then_some(1);
        } else if let (Some(place), Some((name, value))) = (place, line.split_once(':')) {
            if name.trim().eq_ignore_ascii_case(key) && !value.trim().is_empty() {
                found[place].get_or_insert(value.trim());
            }
        }
    }
    found[0].or(found[1])
}

/// Title, artist, album and seconds.  Without tags, a name like `artist - title` is divided.
pub fn track_metadata(path: &Path, name: &str) -> Map<String, Value> {
    let described = media::describe(path).unwrap_or_default();
    let mut found = Map::new();
    for key in ["title", "artist", "album"] {
        if let Some(value) = tag(&described, key) {
            found.insert(key.into(), first(value, 180).into());
        }
    }
    if let Some(seconds) = media::length(&described).filter(|s| *s > 0.) {
        found.insert("duration".into(), seconds.into());
    }
    if !found.contains_key("title") && !found.contains_key("artist") {
        let stem = name.rfind('.').filter(|at| *at > 0).map_or(name, |at| &name[..at]);
        let dash = stem.char_indices().find(|(at, c)| {
            matches!(c, '-' | '–' | '—') && stem[..*at].ends_with(char::is_whitespace) && stem[at + c.len_utf8()..].starts_with(char::is_whitespace)
        });
        if let Some((at, c)) = dash {
            found.insert("artist".into(), first(stem[..at].trim(), 180).into());
            found.insert("title".into(), first(stem[at + c.len_utf8()..].trim(), 180).into());
        }
    }
    found
}

fn get(path: &str, query: &[(&str, &str)], limit: u64) -> Result<ureq::http::Response<ureq::Body>> {
    let agent: ureq::Agent = ureq::Agent::config_builder().user_agent(concat!("STEMLINE/", env!("CARGO_PKG_VERSION"), " (https://github.com/tstyr/STEMLINE)"))
        .timeout_global(Some(Duration::from_secs(limit))).max_redirects(0).http_status_as_error(false).build().into();
    Ok(agent.get(format!("https://lrclib.net/api/{path}")).query_pairs(query.iter().copied()).call()?)
}
fn content(mut response: ureq::http::Response<ureq::Body>) -> Result<Value> {
    ensure!(response.status().is_success(), "LRCLIB: HTTP {}", response.status().as_u16());
    Ok(serde_json::from_reader(response.body_mut().as_reader())?)
}
fn text<'a>(item: &'a Value, key: &str) -> Option<&'a str> {
    item[key].as_str().filter(|t| !t.is_empty())
}
fn truthy(value: &Value) -> bool {
    !matches!(value, Value::Null | Value::Bool(false)) && value != 0 && value != ""
}

/// Lyrics of exactly this recording, timed ones if there are any.
pub fn lookup(metadata: &Value) -> Option<String> {
    let (title, artist) = (text(metadata, "title")?, text(metadata, "artist")?);
    let seconds = metadata["duration"].as_f64().filter(|d| *d > 0.)?;
    let length = seconds.round_ties_even().to_string();
    let mut query = vec![("track_name", title), ("artist_name", artist), ("duration", &length)];
    query.extend(text(metadata, "album").map(|album| ("album_name", album)));
    matching(&get("get", &query, 8).and_then(content).ok()?, title, artist, seconds)
}
/// The answer's lyrics if it is about the song that was asked for.
fn matching(item: &Value, title: &str, artist: &str, seconds: f64) -> Option<String> {
    // Upper case first, so that letters with several small forms become equal.
    let plain = |text: &str| text.nfkc().collect::<String>().to_uppercase().to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    let same = |key: &str, wanted: &str| item[key].as_str().is_some_and(|found| plain(found) == plain(wanted));
    let right = !truthy(&item["instrumental"]) && (item["duration"].as_f64()? - seconds).abs() <= 2. && same("trackName", title) && same("artistName", artist);
    let lyrics = text(item, "syncedLyrics").or(text(item, "plainLyrics")).filter(|_| right)?;
    (1..=20000).contains(&lyrics.trim().chars().count()).then(|| lyrics.to_owned())
}

/// Why a search has no answer.
pub enum Refusal {
    /// This program asks too often.
    Early,
    /// The service is busy for this many seconds.
    Busy(u64),
    Failed,
}
/// Songs in the catalogue, those of similar length first.
pub fn search(track: &str, artist: &str, seconds: Option<f64>) -> Result<Vec<Value>, Refusal> {
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let response = {
        let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
        if next.is_some_and(|next| Instant::now() < next) {
            return Err(Refusal::Early);
        }
        let response = get("search", &[("track_name", track), ("artist_name", artist)], 10);
        *next = Some(Instant::now() + Duration::from_millis(400));
        let response = response.map_err(|_| Refusal::Failed)?;
        if matches!(response.status().as_u16(), 429 | 503) {
            let wait = pause(response.headers().get("retry-after").and_then(|v| v.to_str().ok()).unwrap_or(""), SystemTime::now());
            *next = Instant::now().checked_add(Duration::from_secs(wait)).or(*next);
            return Err(Refusal::Busy(wait));
        }
        response
    };
    content(response).and_then(|found| results(&found, seconds)).map_err(|_| Refusal::Failed)
}
/// Seconds from a `Retry-After` header, which holds a number or a date.
fn pause(header: &str, now: SystemTime) -> u64 {
    header.parse().ok().or_else(|| {
        let date = httpdate::parse_http_date(header).ok()?;
        Some(date.duration_since(now).unwrap_or_default().as_secs_f64().round_ties_even() as u64)
    }).unwrap_or(10).max(1)
}
fn results(found: &Value, seconds: Option<f64>) -> Result<Vec<Value>> {
    let mut results = Vec::new();
    for item in found.as_array().context("LRCLIBの応答が不正です")?.iter().take(20) {
        let (plain, timed) = (text(item, "plainLyrics"), text(item, "syncedLyrics"));
        if plain.or(timed).is_none() || truthy(&item["instrumental"]) {
            continue;
        }
        let name = |key: &str| item.get(key).cloned().context("LRCLIBの応答が不正です");
        results.push(json!({"title": name("trackName")?, "artist": name("artistName")?, "album": item["albumName"], "duration": item["duration"],
            "text": first(plain.unwrap_or(""), 20000), "lrc": first(timed.unwrap_or(""), 20000)}));
    }
    if let Some(seconds) = seconds {
        let distance = |item: &Value| (item["duration"].as_f64().unwrap_or(0.) - seconds).abs();
        results.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_of_pictures_and_chapters_are_not_the_song() {
        let file = "Input #0, mp3, from 'x':\n  Metadata:\n    artist          : 歌手\n  Duration: 00:00:01.00\n  Chapters:\n    Chapter #0:0: start 0.0, end 1.0\n      Metadata:\n        title           : 序章\n\
            \x20 Stream #0:0: Audio: mp3, 44100 Hz\n    Metadata:\n      TITLE           : 曲: 名\n  Stream #0:1: Video: png (attached pic)\n    Metadata:\n      title           : 表紙\n      album           : 表紙";
        assert_eq!((tag(file, "title"), tag(file, "artist"), tag(file, "album")), (Some("曲: 名"), Some("歌手"), None));
    }

    #[test]
    fn lyrics_must_belong_to_the_same_recording() {
        let mut item = json!({"trackName": "Ｓtraße　の 日暮れ", "artistName": "作曲家", "duration": 183, "syncedLyrics": "[00:17.00]夜の風が吹く", "plainLyrics": "夜の風が吹く"});
        let ask = |item: &Value| matching(item, " strasse の 日暮れ", "作曲家", 184.9);
        assert_eq!(ask(&item).as_deref(), Some("[00:17.00]夜の風が吹く"));
        item["syncedLyrics"] = Value::Null;
        assert_eq!(ask(&item).as_deref(), Some("夜の風が吹く"));
        for (key, value) in [("duration", json!(187)), ("artistName", json!("別人")), ("trackName", json!("日暮")), ("instrumental", json!(true)), ("plainLyrics", json!("  ")), ("duration", Value::Null)] {
            let mut other = item.clone();
            other[key] = value;
            assert_eq!(ask(&other), None, "{key}");
        }
    }

    #[test]
    fn search_results_keep_songs_with_lyrics_by_length() {
        let song = |title: &str, seconds: i64, lyrics: &str| json!({"trackName": title, "artistName": "a", "duration": seconds, "plainLyrics": lyrics, "instrumental": false});
        let found = json!([song("long", 300, "x"), song("none", 180, ""), song("near", 181, "y"), {"trackName": "i", "artistName": "a", "plainLyrics": "z", "instrumental": true}]);
        let titles = |seconds| results(&found, seconds).unwrap().iter().map(|r| r["title"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!((titles(Some(180.)), titles(None)), (vec!["near".to_owned(), "long".into()], vec!["long".to_owned(), "near".into()]));
        assert!(results(&json!({"error": 1}), None).is_err());
    }

    #[test]
    fn busy_service_is_left_alone_as_long_as_it_asks() {
        let now = httpdate::parse_http_date("Thu, 24 Dec 2026 10:00:00 GMT").unwrap();
        assert_eq!(["4", "0", "", "soon", "Thu, 24 Dec 2026 10:01:30 GMT", "Thu, 24 Dec 2026 09:00:00 GMT"].map(|h| pause(h, now)), [4, 1, 10, 10, 90, 1]);
    }
}
