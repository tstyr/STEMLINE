"""Prepare three real band excerpts and aligned reference MIDI for local evaluation.

References are CC-BY-4.0; recording copyrights are separate. Audio is never
packaged or uploaded. Downloads require the explicit --download-audio option.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

from evaluation.compare import read_midi

REPOSITORY = "gclef-cmu/multtipop"
REVISION = "341cd7f31d29d092862fe7bdd49f9ccdce7825b0"
BASE = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
# Selected before inference, by band/section and reference validity, never score.
SONGS = ("Abm_bYrLoak", "JkmZBLQamqn", "ROmNKwQzgNw")
YTDLP = "yt-dlp[default]==2026.10.26"


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def preserve(path, data):
    """Resume a pinned download without replacing different local content."""
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"既存ファイルが取得元と異なります: {path}")
        return
    path.write_bytes(data)


def validate_pair(folder, metadata):
    import soundfile as sf
    reference = folder / "aligned.mid"
    if digest(reference) != metadata["aligned_midi_checksum"]:
        raise ValueError("正解MIDIのSHA-256が公式metadataと一致しません")
    notes = read_midi(reference)  # Reject unclosed notes; never silently repair labels.
    if not notes:
        raise ValueError("正解MIDIが空です")
    expected = metadata["youtube"]["end"] - metadata["youtube"]["start"]
    info = sf.info(folder / "audio.wav")
    if (abs(info.duration - expected) > .1 or info.samplerate != 44100
            or info.channels != 2 or info.subtype != "PCM_16"):
        raise ValueError("音源の長さまたはWAV形式が指定区間と一致しません")
    if any(n["end"] > expected + .1 for n in notes):
        raise ValueError("正解MIDIが指定区間を超えています")
    return expected, len(notes)


def prepare(output, download_audio=False, song_ids=SONGS, split="dev"):
    import httpx
    import imageio_ffmpeg

    if split not in {"dev", "test"} or not song_ids or len(set(song_ids)) != len(song_ids):
        raise ValueError("splitと重複しない音源IDを確認してください")
    if any(not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", identifier) for identifier in song_ids):
        raise ValueError("音源IDの形式を確認してください")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if download_audio and not shutil.which("uvx"):
        raise ValueError("音源取得にはuvxが必要です")
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if download_audio:
        # yt-dlp identifies ffmpeg by basename; imageio uses a versioned filename.
        tools = output / "tools"
        tools.mkdir(exist_ok=True)
        local_ffmpeg = tools / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not local_ffmpeg.exists():
            shutil.copy2(ffmpeg, local_ffmpeg)
    songs, provenance = [], []
    with httpx.Client(follow_redirects=True, timeout=30, trust_env=False) as client:
        for identifier in song_ids:
            folder = output / identifier
            folder.mkdir(exist_ok=True)
            for name in ("meta.json", "aligned.mid"):
                response = client.get(f"{BASE}/{split}/{identifier}/{name}")
                response.raise_for_status()
                preserve(folder / name, response.content)
            metadata = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if metadata["split_name"] != split or metadata["id"] != identifier:
                raise ValueError("metadataのIDまたはsplitが一致しません")
            # Validate references before downloading a copyrighted audio excerpt.
            if digest(folder / "aligned.mid") != metadata["aligned_midi_checksum"]:
                raise ValueError("正解MIDIのSHA-256が公式metadataと一致しません")
            read_midi(folder / "aligned.mid")
            youtube = metadata["youtube"]
            recording = folder / "audio.wav"
            if download_audio and not recording.exists():
                command = ["uvx", "--from", YTDLP, "yt-dlp", "--ignore-config",
                    "--js-runtimes", "node", "--no-playlist", "--socket-timeout", "15",
                    "--retries", "1", "--fragment-retries", "1", "--extractor-retries", "1",
                    "-f", "ba", "--download-sections", f"*{youtube['start']}-{youtube['end']}",
                    "--force-keyframes-at-cuts", "--ffmpeg-location", str(local_ffmpeg),
                    "-o", str(folder / "audio.%(ext)s"),
                    f"https://www.youtube.com/watch?v={youtube['ytid']}"]
                # ffmpeg logs may include temporary signed URLs: keep them local.
                with (folder / "download.log").open("wb") as log:
                    subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
                encoded = [p for p in folder.glob("audio.*") if p.suffix in {".webm", ".m4a", ".opus"}]
                if len(encoded) != 1:
                    raise ValueError("取得した音声ファイルを確認してください")
                subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-i", str(encoded[0]),
                    "-vn", "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(recording)], check=True)
            if not recording.exists():
                raise ValueError(f"{folder}/audio.wav に指定区間を用意するか --download-audio を指定してください")
            duration, count = validate_pair(folder, metadata)
            songs.append({"id": identifier, "audio": f"{identifier}/audio.wav",
                "reference": f"{identifier}/aligned.mid", "start": 0,
                "duration": duration, "instruments": []})
            provenance.append({"id": identifier, "metadata_url": f"{BASE}/{split}/{identifier}/meta.json",
                "youtube": youtube, "reference_sha256": digest(folder / "aligned.mid"),
                "metadata_sha256": digest(folder / "meta.json"), "audio_sha256": digest(recording),
                "reference_notes": count, "duration": duration})
            print(f"{identifier}: {duration:.3f}s / reference {count} notes", flush=True)
    kind = "development" if split == "dev" else "test-holdout"
    manifest = {"dataset_kind": f"real-recordings-{kind}-MulTTiPop", "songs": songs}
    record = {"repository": REPOSITORY, "revision": REVISION, "split": split,
        "source": "https://gclef-cmu.org/multtipop/", "midi_license": "CC-BY-4.0",
        "audio_license": "Original recording copyrights; local evaluation only; do not redistribute",
        "reference_policy": "Original aligned MIDI unchanged; reject unclosed notes",
        "limitations": ["Aligned community MIDI may omit or duplicate parts and use surrogate GM programs",
            ("Three selected development excerpts are not a held-out representative benchmark" if split == "dev"
             else "Selected test excerpts alone are not a representative full benchmark"),
            "This dataset and its reference MIDI must not be used to train models"], "songs": provenance}
    for name, data in (("manifest.json", manifest), ("provenance.json", record)):
        preserve(output / name, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download-audio", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--song-ids", nargs="+", default=SONGS)
    args = parser.parse_args()
    prepare(args.output, args.download_audio, args.song_ids, args.split)


if __name__ == "__main__":
    main()
