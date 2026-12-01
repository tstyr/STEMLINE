"""Run long karaoke stages in the existing local subprocess lifecycle."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from server.karaoke_audio import aligned, build_audio, lyrics, melody, prepare, write_json


def cached_audio(directory, folder, request, report):
    root = directory/"karaoke"/"audio"
    root.mkdir(exist_ok=True)
    target = root/request["audio_key"]
    if all((target/f"{name}.wav").is_file() for name in ("mix", "guide", "backing")):
        return target
    scratch = folder/"audio-work"
    scratch.mkdir()
    if request.get("vst_guide"):
        import numpy as np
        import soundfile as sf
        from server.karaoke_audio import RATE

        guide = request["vst_guide"]
        guide["notes"] = [{**n, "pitch": min(127, max(0, n["pitch"]+12*request["settings"]["octave"])),
                           "instrument": guide["instrument"]} for n in request["notes"]]
        if guide["notes"]:
            write_json(scratch/"isolated-track.json", {"track": guide, "duration": request["duration"]+.1})
            with subprocess.Popen([request["tone_python"], "-m", "server.audio_export_worker", "--track", str(scratch)],
                                  stdin=subprocess.PIPE, stdout=subprocess.DEVNULL) as process:
                if process.wait():
                    raise ValueError("VSTガイドを生成できませんでした")
            audio, rate = sf.read(scratch/"isolated-track.wav", dtype="float32", always_2d=True)
            if rate != RATE or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-5:
                raise ValueError("VSTガイドが無音、または形式が一致しません")
            (scratch/"isolated-track.wav").replace(scratch/"vst-guide.wav")
            request["vst_guide_gain"] = min(1., .35/float(np.max(np.abs(audio))))
    build_audio(directory, scratch, request, report)
    for name in ("vst-guide.wav", "isolated-track.json"):
        (scratch/name).unlink(missing_ok=True)
    scratch.replace(target)
    older = sorted((path for path in root.iterdir() if path.is_dir() and path != target),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for obsolete in older[1:]:
        shutil.rmtree(obsolete, ignore_errors=True)
    return target


def sync_lyrics(directory, folder, request, report):
    if "lyrics_range" not in request:
        return lyrics(directory, request["options"], report)
    import soundfile as sf
    from server.lyrics import Lyrics

    start, end = request["lyrics_range"]
    with tempfile.TemporaryDirectory(prefix="lyrics-", dir=folder) as work:
        work = Path(work)
        with sf.SoundFile(directory/"stem_vocals.wav") as source:
            first, last = round(start*source.samplerate), round(end*source.samplerate)
            offset = first/source.samplerate
            source.seek(first)
            with sf.SoundFile(work/"stem_vocals.wav", "w", source.samplerate, source.channels, subtype="FLOAT") as target:
                for frame in range(first, last, source.samplerate):
                    target.write(source.read(min(source.samplerate, last-frame), dtype="float32", always_2d=True))
        options = {**request["options"], "start": request["options"].get("start", 0)+offset}
        data = lyrics(work, options, report, persist=False)
    existing = request.get("lyrics") or data
    outside = [line for line in (request.get("lyrics") or {}).get("segments", [])
               if line["end"] <= start or line["start"] >= end]
    for line in data["segments"]:
        for entry in [line, *line["words"]]:
            entry["start"] += offset
            entry["end"] += offset
    merged = Lyrics.model_validate({**existing, "edited": True,
                                    "segments": sorted(outside+data["segments"], key=lambda n: n["start"])}).model_dump()
    write_json(directory/"karaoke"/"lyrics.json", merged)
    return merged


def run(folder):
    directory = folder.parents[2]
    request = json.loads((folder/"request.json").read_bytes())
    kind, options = request["kind"], request.get("options", {})

    def report(progress, stage):
        write_json(folder/"progress.json", {"progress": round(max(0, min(.999, progress)), 4), "stage": stage})

    if kind == "prepare":
        result = prepare(directory, options, report, all_stems=request["all_stems"])
        write_json(directory/"karaoke"/"separation.json", result)
    elif kind in {"melody", "lyrics"}:
        if not aligned(directory/"stem_vocals.wav", directory/"audio.wav"):
            prepare(directory, options, lambda p, message: report(.45*p, message), all_stems=False)
        if kind == "melody":
            result = melody(directory, lambda p, message: report(.45+.55*p, message))
        else:
            data = sync_lyrics(directory, folder, request, lambda p, message: report(.45+.55*p, message))
            result = {"lines": len(data["segments"])}
    else:
        audio = cached_audio(directory, folder, request, lambda p, message: report(.2*p, message))
        result = {"audio_key": request["audio_key"]}
        if kind == "video":
            from server.karaoke_video import encode
            result.update(encoder=encode(folder, request, audio/"mix.wav", lambda p, stage: report(.2+.8*p, stage)),
                          width=request["settings"]["width"], height=request["settings"]["height"],
                          fps=request["settings"]["fps"], duration=request["duration"])
    write_json(folder/"result.json", result)
    write_json(folder/"progress.json", {"progress": 1, "stage": "完了"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
