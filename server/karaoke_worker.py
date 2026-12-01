"""Run long karaoke stages in the existing local subprocess lifecycle."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from server.karaoke_audio import aligned, build_audio, lyrics, melody, prepare, write_json
from server.karaoke_settings import STEMS, audio_key


def catalog_language(text):
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u3400-\u9fff]", text):
        return "zh"
    return "en"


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


def produce(directory, work, request, report):
    """Resume missing stages in order, retaining independently usable results."""
    root = directory/"karaoke"
    root.mkdir(exist_ok=True)
    audio = directory/"audio.wav"
    vocal = directory/"stem_vocals.wav"
    options = request["options"]
    issues = []

    def stage(label, left, right, action, failure):
        report(left, label)
        try:
            return action(lambda progress, message: report(left+(right-left)*progress, message))
        except (OSError, ValueError, RuntimeError, MemoryError, ImportError):
            # Worker diagnostics stay local. The UI receives a stable retry message.
            import traceback
            traceback.print_exc()
            issues.append({"stage": label, "message": failure})
            return None

    settings = request["settings"]
    required = STEMS if settings["backing"] == "sum" or not aligned(vocal, audio) else ("vocals",)
    parts = stage("音源分離", .02, .41, lambda notify: prepare(directory, options, notify, len(required) == 4),
                  "分離できませんでした。空き容量を確認し、CPUに切り替えて再試行できます。")
    if parts and (not parts["reused"] or not (root/"separation.json").is_file()):
        write_json(root/"separation.json", parts)
    take = request.get("notes") or []
    published = json.loads((root/"melody.json").read_bytes()) if (root/"melody.json").is_file() else None
    if published is not None:
        take = published["notes"]
    if not take and aligned(vocal, audio) and (not published or published["source"] != "edited"):
        if stage("メロディ解析", .42, .59, lambda notify: melody(directory, notify, options),
                 "歌唱音程を抽出できませんでした。"):
            take = json.loads((root/"melody.json").read_bytes())["notes"]
    if take and not (root/"melody.json").is_file():
        from server.karaoke_audio import save_melody
        save_melody(root, take, "project")
    request["notes"] = take

    if aligned(vocal, audio) or settings["backing"] == "vst":
        def guide(notify):
            routing = request.get("vst_guide", {})
            request["audio_key"] = audio_key(directory, settings, take, routing.get("state") or routing.get("amp_state"),
                                             request.get("vst_zip"))
            return cached_audio(directory, work, request, notify)

        stage("ガイド生成", .60, .69, guide, "試聴音を生成できませんでした。音色と空き容量を確認してください。")

    if not request.get("lyrics") and aligned(vocal, audio):
        existing = json.loads((root/"lyrics.json").read_bytes()) if (root/"lyrics.json").is_file() else None
        if not existing or not existing.get("segments"):
            def recognize(notify):
                if not importlib.util.find_spec("stable_whisper"):
                    raise RuntimeError("歌詞エンジンを導入してください")
                text = options.get("lyrics_text", "").strip()
                if not text and options.get("karaoke_lookup"):
                    from server.karaoke_catalog import lookup
                    notify(0, "歌詞を照合しています")
                    text = lookup(options.get("karaoke_metadata"))
                if text:
                    notify(.05, "歌詞同期")
                    language = options.get("lyrics_language", "auto")
                    if language == "auto":
                        language = catalog_language(text)
                    try:
                        aligned_text = lyrics(directory, {**options, "lyrics_mode": "align", "lyrics_text": text,
                                                          "lyrics_language": language}, notify, persist=False)
                        if aligned_text["segments"]:
                            write_json(root/"lyrics.json", aligned_text)
                            return aligned_text
                        if options.get("lyrics_text", "").strip():
                            raise RuntimeError("歌詞を同期できませんでした")
                    except (LookupError, OSError, ValueError, RuntimeError) as error:
                        if options.get("lyrics_text", "").strip():
                            raise error
                notify(.06, "歌詞認識")
                result = lyrics(directory, {**options, "lyrics_mode": "extract"}, notify, persist=False)
                if not result["segments"]:
                    raise RuntimeError("歌詞を認識できませんでした。モデルまたは入力歌詞を確認してください")
                write_json(root/"lyrics.json", result)
                return result

            stage("歌詞認識・同期", .70, .98, recognize,
                  "歌詞を生成できませんでした。詳細編集でモデルや歌詞を変更して再試行できます。")
    if not take and aligned(vocal, audio) and not any(item["stage"] == "メロディ解析" for item in issues):
        if not published or published["source"] != "edited":
            issues.append({"stage": "メロディ解析", "message": "歌唱ノートが見つかりませんでした。"})
    result = {"issues": issues, "stems": [name for name in STEMS if aligned(directory/f"stem_{name}.wav", audio)]}
    write_json(root/"production.json", result)
    return result


def clear_issue(directory, stage):
    path = directory/"karaoke"/"production.json"
    if path.is_file():
        result = json.loads(path.read_bytes())
        result["issues"] = [item for item in result["issues"] if item["stage"] != stage]
        write_json(path, result)


def run(folder):
    directory = folder.parents[2]
    request = json.loads((folder/"request.json").read_bytes())
    kind, options = request["kind"], request.get("options", {})

    def report(progress, stage):
        try:
            write_json(folder/"progress.json", {"progress": round(max(0, min(1., progress)), 4), "stage": stage})
        except PermissionError:
            # A reader with an open progress file must not interrupt an audio stage.
            pass

    if kind == "produce":
        result = produce(directory, folder, request, report)
    elif kind == "prepare":
        result = prepare(directory, options, report, all_stems=request["all_stems"], replace=request.get("replace_stems", False))
        if not result["reused"] or not (directory/"karaoke"/"separation.json").is_file():
            write_json(directory/"karaoke"/"separation.json", result)
        clear_issue(directory, "音源分離")
    elif kind in {"melody", "lyrics"}:
        if not aligned(directory/"stem_vocals.wav", directory/"audio.wav"):
            prepare(directory, options, lambda p, message: report(.45*p, message), all_stems=False)
        if kind == "melody":
            result = melody(directory, lambda p, message: report(.45+.55*p, message), options)
            if result["notes"]:
                clear_issue(directory, "メロディ解析")
        else:
            data = sync_lyrics(directory, folder, request, lambda p, message: report(.45+.55*p, message))
            result = {"lines": len(data["segments"])}
            if result["lines"]:
                clear_issue(directory, "歌詞認識・同期")
    else:
        audio = cached_audio(directory, folder, request, lambda p, message: report(.2*p, message))
        clear_issue(directory, "ガイド生成")
        result = {"audio_key": request["audio_key"]}
        if kind == "video":
            from server.karaoke_video import encode
            result.update(encoder=encode(folder, request, audio/"mix.wav", lambda p, stage: report(.2+.8*p, stage)),
                          width=request["settings"]["width"], height=request["settings"]["height"],
                          fps=request["settings"]["fps"], duration=request["duration"])
    write_json(folder/"result.json", result)
    report(1, "完了")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
