"""Portable, validated projects. Imports never queue inference or restore credentials."""
import hashlib
import json
import math
import re
import shutil
import stat
import tempfile
import time
import uuid
import wave
import zipfile

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from server.lyrics import Lyrics
from server.music import Note
from server.options import Options
from server.timeline import Timeline

router = APIRouter(prefix="/api")
STEMS = {f"stem_{name}.wav" for name in ("vocals", "bass", "drums", "other", "piano", "guitar", "accompaniment")}
ALLOWED = {"project.json", "audio.wav", *STEMS}
KARAOKE_BACKGROUNDS = {f"karaoke/background.{ext}" for ext in ("png", "jpg", "mp4", "webm")}
ALLOWED |= KARAOKE_BACKGROUNDS
MAX_UPLOAD = 500*1024**2
MAX_EXPANDED = 1200*1024**2


def context():
    from server import app
    return app


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clean_result(result, duration):
    if not isinstance(result, dict):
        raise ValueError("採譜結果の形式を確認してください")
    candidates = result.get("candidates", {})
    if not isinstance(candidates, dict) or not 1 <= len(candidates) <= 12:
        raise ValueError("採譜候補の形式を確認してください")
    cleaned = {}
    for key, candidate in candidates.items():
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,50}", key) or not isinstance(candidate, dict):
            raise ValueError("採譜候補の識別名が不正です")
        notes = validate_notes(candidate.get("notes"), duration)
        cleaned[key] = {"notes": notes, "label": str(candidate.get("label", key))[:200]}
    default = result.get("default_candidate", "direct")
    if default not in cleaned:
        raise ValueError("既定の採譜候補がありません")
    output = {"candidates": cleaned, "default_candidate": default, "accuracy_verified": False, "stems": []}
    if result.get("lyrics") is not None:
        output["lyrics"] = validate_lyrics(result["lyrics"], duration)
    return output


def validate_notes(notes, duration):
    if not isinstance(notes, list) or len(notes) > 100000:
        raise ValueError("ノート数・形式を確認してください")
    parsed = [Note.model_validate(n).model_dump() for n in notes]
    if any(n["end"] > duration+.1 for n in parsed):
        raise ValueError("音符が音声の範囲を超えています")
    return parsed


def validate_lyrics(value, duration):
    value = Lyrics.model_validate(value).model_dump()
    if any(line["end"] > duration+.1 for line in value["segments"]):
        raise ValueError("歌詞が音声の範囲を超えています")
    return value


def audio_duration(path, legacy_demo=False, stem=False):
    if stem:
        import soundfile as sf
        info = sf.info(path)
        duration = info.frames / info.samplerate
        if (info.format != "WAV" or info.subtype not in {"PCM_16", "FLOAT"}
                or info.samplerate != 44100 or info.channels != 2 or not .1 <= duration <= 1200.1):
            raise ValueError("分離音声は44.1kHzステレオWAVである必要があります")
        return duration
    with wave.open(str(path)) as audio:
        duration = audio.getnframes()/audio.getframerate()
        layout = (audio.getframerate(), audio.getnchannels())
        if layout not in ({(44100, 2), (22050, 1)} if legacy_demo else {(44100, 2)}) or audio.getsampwidth() != 2 or not .1 <= duration <= 1200.1:
            raise ValueError("プロジェクトの音声は44.1kHz・16bit・ステレオWAVである必要があります")
        return duration


@router.get("/jobs/{job_id}/project")
def export_project(job_id: str, include_stems: bool = False):
    app = context()
    with app.JOB_EDIT_LOCK:
        job = app.detail(job_id)
        if job["status"] != "done":
            raise HTTPException(409, "完了した解析を選択してください")
        folder = app.DATA/"jobs"/job_id
        names = {"audio.wav"} | ({n for n in STEMS if (folder/n).is_file()} if include_stems else set())
        # Whitelisted data only: no access keys, provider state, executable files, logs or model weights.
        options = Options.model_validate({**job["options"], "accompaniment_auto": job["options"].get("accompaniment_auto", False), "mode": job["options"].get("mode") if job["options"].get("mode") in {"separated", "direct", "compare"} else "direct",
                                          "remote_consent": False}).model_dump()
        result = clean_result(job["result"], job["duration"])
        result["stems"] = [n[5:-4] for n in sorted(names & STEMS)]
        metadata = {"format": "stemline-project", "version": 1, "app_version": "0.4.0", "name": job["name"],
                    "duration": job["duration"], "demo": bool(job["demo"]), "options": options, "result": result}
        if "edited" in job:
            metadata["edited"] = {"notes": validate_notes(job["edited"]["notes"], job["duration"]), "bpm": job["edited"].get("bpm", 120)}
        if job.get("lyrics_edited"):
            metadata["lyrics_edited"] = validate_lyrics(job["lyrics_edited"], job["duration"])
        if (folder/"timeline.json").exists():
            metadata["timeline"] = Timeline.model_validate_json((folder/"timeline.json").read_text(encoding="utf-8")).model_dump()
        karaoke = folder/"karaoke"
        karaoke_data = {key: json.loads((karaoke/f"{key}.json").read_bytes())
                        for key in ("settings", "melody", "lyrics", "background") if (karaoke/f"{key}.json").is_file()}
        if (karaoke/"f0.npz").is_file():
            import numpy as np
            with np.load(karaoke/"f0.npz", allow_pickle=False) as raw:
                karaoke_data["f0"] = raw["values"].tolist()
        if karaoke_data:
            media = karaoke_data.get("background", {})
            background = f"karaoke/background.{media.get('ext')}"
            if background in KARAOKE_BACKGROUNDS and (folder/background).is_file():
                names.add(background)
            else:
                karaoke_data.pop("background", None)
            metadata["karaoke"] = karaoke_data
        metadata["sha256"] = {n: digest(folder/n) for n in sorted(names)}
        encoded = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
        if len(encoded) > 32*1024**2:
            raise HTTPException(413, "採譜候補が多すぎるためプロジェクト情報が32MBを超えています")
        exports = app.DATA/"project-exports"
        exports.mkdir(exist_ok=True)
        path = exports/(uuid.uuid4().hex+".zip")
        try:
            with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("project.json", encoded)
                for name in sorted(names):
                    archive.write(folder/name, name)
            if path.stat().st_size > MAX_UPLOAD:
                raise HTTPException(413, "プロジェクトZIPが500MBを超えます。分離音声を含めずに保存してください")
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return FileResponse(path, media_type="application/zip", filename="stemline-project.zip",
                        background=BackgroundTask(path.unlink, missing_ok=True))


def restore(app, archive_path):
    identifier = uuid.uuid4().hex
    directory = app.DATA/"jobs"/identifier
    try:
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            names = [n.filename for n in entries]
            if len(names) != len(set(names)) or set(names)-ALLOWED or not {"project.json", "audio.wav"} <= set(names):
                raise ValueError("プロジェクトZIPのファイル構成が不正です")
            if sum(n.file_size for n in entries) > MAX_EXPANDED or any(n.flag_bits & 1 or stat.S_ISLNK(n.external_attr >> 16) for n in entries):
                raise ValueError("プロジェクトZIPの容量・形式が不正です")
            if archive.getinfo("project.json").file_size > 32*1024**2:
                raise ValueError("プロジェクト情報が大きすぎます")
            metadata = json.loads(archive.read("project.json"))
            if not isinstance(metadata, dict) or metadata.get("format") != "stemline-project" or type(metadata.get("version")) is not int or metadata["version"] != 1:
                raise ValueError("対応するSTEMLINEプロジェクトではありません")
            if not isinstance(metadata.get("options"), dict) or not isinstance(metadata.get("sha256"), dict):
                raise ValueError("解析設定・ハッシュの形式が不正です")
            # Validate options before creating files; restored jobs are completed, never submitted.
            options = Options.model_validate({**metadata["options"],
                "accompaniment_auto": metadata["options"].get("accompaniment_auto", False), "remote_consent": False}).model_dump()
            directory.mkdir()
            for name in set(names)-{"project.json"}:
                (directory/name).parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, (directory/name).open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=1024**2)
                if digest(directory/name) != metadata.get("sha256", {}).get(name):
                    raise ValueError("音声のハッシュが一致しません。ZIPが破損しています")
            duration = audio_duration(directory/"audio.wav", legacy_demo=bool(metadata.get("demo")))
            if not math.isfinite(float(metadata["duration"])) or abs(duration-float(metadata["duration"])) > .01:
                raise ValueError("音声の長さとプロジェクト情報が一致しません")
            for name in set(names) & STEMS:
                if abs(audio_duration(directory/name, stem=True)-duration) > .1:
                    raise ValueError("分離音声の長さが一致しません")
            result = clean_result(metadata["result"], duration)
            result["stems"] = [n[5:-4] for n in sorted(set(names) & STEMS)]
            # Historical backend is metadata only. A restored project must explicitly choose a new execution target.
            historical_backend = options["backend"]
            options.update(backend="local", remote_consent=False)
            options["restored"] = {"source_backend": historical_backend, "time": time.time()}
            app.atomic_json(directory/"options.json", options)
            app.atomic_json(directory/"result.json", result)
            if "edited" in metadata:
                edited = app.Edit.model_validate(metadata["edited"])
                validate_notes(metadata["edited"]["notes"], duration)
                app.atomic_json(directory/"edited.json", edited.model_dump())
            if "lyrics_edited" in metadata:
                if "lyrics" not in result:
                    raise ValueError("元の歌詞がありません")
                app.atomic_json(directory/"lyrics_edited.json", validate_lyrics(metadata["lyrics_edited"], duration))
            if "timeline" in metadata:
                timeline = Timeline.model_validate(metadata["timeline"])
                if timeline.first_downbeat > duration or any(p.time > duration for p in timeline.changes):
                    raise ValueError("テンポ設定が音声を超えています")
                app.atomic_json(directory/"timeline.json", timeline.model_dump())
            if "karaoke" in metadata or set(names) & KARAOKE_BACKGROUNDS:
                restore_karaoke(app, directory, metadata.get("karaoke", {}), duration, set(names) & KARAOKE_BACKGROUNDS)
            name = str(metadata.get("name", "復元プロジェクト")).replace("\\", "/").split("/")[-1][:180]
            with app.db() as conn:
                conn.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)", (identifier, name, time.time(), "done", 1,
                    "プロジェクトから復元", json.dumps(options), duration, None, int(bool(metadata.get("demo")))))
    except Exception:
        if directory.exists():
            # Only this freshly allocated UUID directory is removed.
            if directory.resolve().parent != (app.DATA/"jobs").resolve() or directory.name != identifier:
                raise RuntimeError("新規プロジェクトの削除先を確認できません")
            shutil.rmtree(directory)
        raise
    return {"id": identifier, "submitted": False}


def restore_karaoke(app, directory, data, duration, backgrounds):
    from server.karaoke import MEDIA, Settings, project_notes, validate_background
    from server.karaoke_audio import save_melody

    if not isinstance(data, dict):
        raise ValueError("カラオケ制作情報が不正です")
    target = directory/"karaoke"
    target.mkdir(exist_ok=True)
    settings = Settings.model_validate(data.get("settings", {})).model_dump()
    if settings["backing"] == "vst":
        # A portable project cannot refer to a render ID on the originating PC.
        settings.update(backing="auto", vst_run=None)
    media = data.get("background")
    if backgrounds:
        ext = media.get("ext") if isinstance(media, dict) else None
        if ext not in MEDIA or backgrounds != {f"karaoke/background.{ext}"}:
            raise ValueError("カラオケ背景の形式が不正です")
        validate_background(target/f"background.{ext}", ext)
        app.atomic_json(target/"background.json", {"ext": ext, "kind": MEDIA[ext].split("/")[0]})
    else:
        settings["background_mode"] = "solid"
    app.atomic_json(target/"settings.json", settings)
    if "melody" in data:
        save_melody(target, project_notes(data["melody"]["notes"], duration), "restored")
    if "lyrics" in data:
        app.atomic_json(target/"lyrics.json", validate_lyrics(data["lyrics"], duration))
    if "f0" in data:
        import numpy as np
        from server.karaoke_audio import HOP
        values = np.asarray(data["f0"], dtype="float32")
        if (values.ndim != 2 or values.shape[1] != 2 or len(values) > math.ceil(duration/HOP)+1
                or not np.isfinite(values).all() or np.any(values < 0)
                or np.any(values[:, 0] > 1200) or np.any(values[:, 1] > 1)):
            raise ValueError("歌唱F0が不正です")
        np.savez_compressed(target/"f0.npz", values=values)


@router.post("/projects/import", status_code=201)
async def import_project(file: UploadFile = File(...)):
    app = context()
    import asyncio
    try:
        with tempfile.TemporaryDirectory(prefix="stemline-import-") as temporary:
            from pathlib import Path
            path = Path(temporary)/"project.zip"
            size = 0
            with path.open("wb") as handle:
                while chunk := await file.read(1024**2):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "プロジェクトZIPは500MB以内にしてください")
                    handle.write(chunk)
            try:
                return await asyncio.to_thread(restore, app, path)
            except (ValueError, KeyError, TypeError, OSError, EOFError, RuntimeError, zipfile.BadZipFile, wave.Error):
                raise HTTPException(422, "プロジェクトZIPを復元できません。形式・音声・ハッシュを確認してください") from None
    finally:
        await file.close()
