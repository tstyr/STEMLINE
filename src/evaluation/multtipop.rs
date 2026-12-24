//! Real band excerpts and their aligned MIDI for a local evaluation.
//!
//! The MIDI files are CC BY 4.0; the copyrights of the recordings are separate.  Audio is never
//! packaged or uploaded, and only downloaded with `--download-audio`.
use super::{Args, clip, notes};
use crate::{dsp::wav::{Format, Reader}, install::digest, json, media, process::{self, Process}, store};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs::{self, File}, path::Path, process::Stdio, time::Duration};

const REPOSITORY: &str = "gclef-cmu/multtipop";
const REVISION: &str = "341cd7f31d29d092862fe7bdd49f9ccdce7825b0";
// Chosen before inference, by band, section and validity of the MIDI file, never by score.
const SONGS: [&str; 3] = ["Abm_bYrLoak", "JkmZBLQamqn", "ROmNKwQzgNw"];
const YTDLP: &str = "yt-dlp[default]==2026.10.26";

pub fn main(args: Args) -> Result<()> {
    let split = args.choice("split", &["dev", "test"], "dev")?;
    let songs = args.0.get("song-ids").cloned().unwrap_or(SONGS.map(str::to_owned).into());
    let client: ureq::Agent = ureq::Agent::config_builder().user_agent("STEMLINE").proxy(None).timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(30))).timeout_recv_body(Some(Duration::from_secs(60))).build().into();
    let fetch = |url: &str| Ok(client.get(url).call().with_context(|| url.to_owned())?.body_mut().read_to_vec()?);
    prepare(&args.path("output")?, args.has("download-audio"), &songs, &split, &fetch)
}

/// Continue an earlier download without replacing different content.
fn preserve(path: &Path, data: &[u8]) -> Result<()> {
    if path.exists() {
        ensure!(fs::read(path)? == data, "既存ファイルが取得元と異なります: {}", path.display());
        return Ok(());
    }
    Ok(fs::write(path, data)?)
}

/// Length of the excerpt and the number of notes in its MIDI file, if both belong together.
fn validate(folder: &Path, metadata: &Value) -> Result<(Value, usize)> {
    let reference = folder.join("aligned.mid");
    ensure!(metadata["aligned_midi_checksum"] == digest(&reference)?, "正解MIDIのSHA-256が公式metadataと一致しません");
    let notes = notes(&reference)?;
    ensure!(!notes.is_empty(), "正解MIDIが空です");
    let (start, end) = (&metadata["youtube"]["start"], &metadata["youtube"]["end"]);
    let expected = match (start.as_i64(), end.as_i64()) {
        (Some(start), Some(end)) => json!(end - start),
        _ => json!(end.as_f64().zip(start.as_f64()).map(|(end, start)| end - start).context("metadataに区間がありません")?),
    };
    let seconds = expected.as_f64().unwrap_or(0.);
    let audio = Reader::open(&folder.join("audio.wav"))?;
    ensure!((audio.frames as f64 / audio.rate as f64 - seconds).abs() <= 0.1 && (audio.rate, audio.channels, audio.format) == (44100, 2, Format::Pcm16),
        "音源の長さまたはWAV形式が指定区間と一致しません");
    ensure!(notes.iter().all(|n| n.end <= seconds + 0.1), "正解MIDIが指定区間を超えています");
    Ok((expected, notes.len()))
}

/// Save the excerpt of a video as `audio.wav`.
fn download(folder: &Path, tools: &Path, youtube: &Value) -> Result<()> {
    let text = |field: &str| youtube[field].as_str().map_or_else(|| youtube[field].to_string(), str::to_owned);
    // The log may contain temporary signed addresses, so it stays here.
    let log = File::create(folder.join("download.log"))?;
    let mut command = process::command("uvx");
    command.args(["--from", YTDLP, "yt-dlp", "--ignore-config", "--js-runtimes", "node", "--no-playlist", "--socket-timeout", "15",
        "--retries", "1", "--fragment-retries", "1", "--extractor-retries", "1", "-f", "ba", "--force-keyframes-at-cuts"])
        .args(["--download-sections", &format!("*{}-{}", text("start"), text("end"))]).arg("--ffmpeg-location").arg(tools)
        .arg("-o").arg(folder.join("audio.%(ext)s")).arg(format!("https://www.youtube.com/watch?v={}", text("ytid")));
    let process = Process::start(command.stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log))?;
    ensure!(process.wait(None).is_some_and(|status| status.success()), "音源を取得できません: {} を確認してください", folder.join("download.log").display());
    let encoded: Vec<_> = ["webm", "m4a", "opus"].iter().map(|kind| folder.join(format!("audio.{kind}"))).filter(|p| p.is_file()).collect();
    let [encoded] = &encoded[..] else { anyhow::bail!("取得した音声ファイルを確認してください") };
    clip(encoded, &folder.join("audio.wav"), None)
}

fn prepare(output: &Path, audio: bool, songs: &[String], split: &str, fetch: &dyn Fn(&str) -> Result<Vec<u8>>) -> Result<()> {
    let distinct = songs.iter().enumerate().all(|(i, song)| !songs[..i].contains(song));
    ensure!(["dev", "test"].contains(&split) && !songs.is_empty() && distinct, "splitと重複しない音源IDを確認してください");
    let valid = |id: &String| (1..=80).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    ensure!(songs.iter().all(valid), "音源IDの形式を確認してください");
    ensure!(!audio || process::find("uvx").is_some(), "音源取得にはuvxが必要です");
    fs::create_dir_all(output)?;
    // yt-dlp knows FFmpeg by its file name.
    let tool = output.join("tools").join(format!("ffmpeg{}", std::env::consts::EXE_SUFFIX));
    if audio && !tool.exists() {
        fs::create_dir_all(output.join("tools"))?;
        fs::copy(media::ffmpeg()?, &tool)?;
    }
    let (mut list, mut origins) = (Vec::new(), Vec::new());
    for id in songs {
        let folder = output.join(id);
        fs::create_dir_all(&folder)?;
        let source = format!("https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{split}/{id}");
        for name in ["meta.json", "aligned.mid"] {
            preserve(&folder.join(name), &fetch(&format!("{source}/{name}"))?)?;
        }
        let metadata = store::read_json(&folder.join("meta.json"))?;
        ensure!(metadata["split_name"] == split && metadata["id"] == **id, "metadataのIDまたはsplitが一致しません");
        // Check the MIDI file before downloading a copyrighted recording.
        let (reference, recording) = (folder.join("aligned.mid"), folder.join("audio.wav"));
        ensure!(metadata["aligned_midi_checksum"] == digest(&reference)?, "正解MIDIのSHA-256が公式metadataと一致しません");
        notes(&reference)?;
        if audio && !recording.exists() {
            download(&folder, &tool, &metadata["youtube"])?;
        }
        ensure!(recording.exists(), "{} に指定区間を用意するか --download-audio を指定してください", recording.display());
        let (duration, count) = validate(&folder, &metadata)?;
        println!("{id}: {:.3}s / reference {count} notes", duration.as_f64().unwrap_or(0.));
        list.push(json!({"id": id, "audio": format!("{id}/audio.wav"), "reference": format!("{id}/aligned.mid"), "start": 0, "duration": duration, "instruments": []}));
        origins.push(json!({"id": id, "metadata_url": format!("{source}/meta.json"), "youtube": metadata["youtube"], "reference_sha256": digest(&reference)?,
            "metadata_sha256": digest(&folder.join("meta.json"))?, "audio_sha256": digest(&recording)?, "reference_notes": count, "duration": duration}));
    }
    let (kind, scope) = if split == "dev" { ("development", "Three selected development excerpts are not a held-out representative benchmark") }
        else { ("test-holdout", "Selected test excerpts alone are not a representative full benchmark") };
    let manifest = json!({"dataset_kind": format!("real-recordings-{kind}-MulTTiPop"), "songs": list});
    let provenance = json!({"repository": REPOSITORY, "revision": REVISION, "split": split, "source": "https://gclef-cmu.org/multtipop/", "midi_license": "CC-BY-4.0",
        "audio_license": "Original recording copyrights; local evaluation only; do not redistribute",
        "reference_policy": "Original aligned MIDI unchanged; reject unclosed notes",
        "limitations": ["Aligned community MIDI may omit or duplicate parts and use surrogate GM programs", scope, "This dataset and its reference MIDI must not be used to train models"],
        "songs": origins});
    preserve(&output.join("manifest.json"), (json::pretty(&manifest, 2) + "\n").as_bytes())?;
    preserve(&output.join("provenance.json"), (json::pretty(&provenance, 2) + "\n").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dsp::wav, model::{music::{self, Note, smf}, parse, timeline::Timeline}};

    /// One second of silence with a matching MIDI file.
    fn pair(folder: &Path) -> Value {
        silence(folder, 44100);
        let note: Note = parse(json!({"instrument": "electric_bass", "pitch": 45, "start": 0.1, "end": 0.8})).unwrap();
        fs::write(folder.join("aligned.mid"), music::midi(&[note], &Timeline::default(), None)).unwrap();
        json!({"id": "song", "split_name": "dev", "aligned_midi_checksum": digest(&folder.join("aligned.mid")).unwrap(), "youtube": {"ytid": "x", "start": 15, "end": 16}})
    }
    fn silence(folder: &Path, frames: usize) {
        wav::write(&folder.join("audio.wav"), 44100, &[vec![0.; frames], vec![0.; frames]], Format::Pcm16).unwrap();
    }

    #[test]
    fn refuses_other_midi_files_and_unaligned_audio() {
        let folder = tempfile::tempdir().unwrap();
        let mut metadata = pair(folder.path());
        let error = |metadata: &Value| validate(folder.path(), metadata).unwrap_err().to_string();
        assert_eq!(validate(folder.path(), &metadata).unwrap(), (json!(1), 1));
        silence(folder.path(), 22050);
        assert!(error(&metadata).contains("長さ"));
        // A note without an end is not repaired.
        let mut track = smf::Track::default();
        track.message(0, &[0x90, 45, 80]);
        fs::write(folder.path().join("aligned.mid"), smf::file(1, 480, vec![track])).unwrap();
        assert!(error(&metadata).contains("SHA-256"));
        metadata["aligned_midi_checksum"] = digest(&folder.path().join("aligned.mid")).unwrap().into();
        assert!(error(&metadata).contains("note_off"));
    }

    #[test]
    fn continues_only_with_the_same_files() {
        let folder = tempfile::tempdir().unwrap();
        let output = folder.path().join("data");
        fs::create_dir_all(output.join("song")).unwrap();
        let metadata = pair(&output.join("song"));
        let midi = fs::read(output.join("song/aligned.mid")).unwrap();
        let run = |metadata: &Value| prepare(&output, false, &["song".into()], "dev", &|url| Ok(if url.ends_with(".mid") { midi.clone() } else { metadata.to_string().into() }));
        run(&metadata).unwrap();
        run(&metadata).unwrap();
        assert_eq!(store::read_json(&output.join("manifest.json")).unwrap()["songs"][0]["duration"], 1);
        let before = fs::read(output.join("song/meta.json")).unwrap();
        assert!(run(&json!({"id": "song"})).unwrap_err().to_string().starts_with("既存ファイル"));
        assert_eq!(fs::read(output.join("song/meta.json")).unwrap(), before);
    }

    #[test]
    fn checks_the_choice_before_network_and_files() {
        let folder = tempfile::tempdir().unwrap();
        let output = folder.path().join("data");
        for (songs, split) in [(&["../escape"][..], "test"), (&["same", "same"], "test"), (&["valid"], "train"), (&[], "dev")] {
            let songs: Vec<String> = songs.iter().map(|s| s.to_string()).collect();
            assert!(prepare(&output, false, &songs, split, &|_| panic!("network")).is_err());
        }
        assert!(!output.exists());
    }
}
