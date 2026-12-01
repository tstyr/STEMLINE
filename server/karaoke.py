"""Karaoke workspace on top of authenticated STEMLINE jobs."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Literal
import uuid

import httpx
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from server import audio_exports, tones
from server.karaoke_audio import aligned, f0_notes, save_melody
from server.karaoke_pitch import installation as pitch_installation
from server.karaoke_settings import STEMS, Settings, audio_key
from server.karaoke_video import fftools, scene_data
from server.lyrics import Lyrics, export as export_lyrics
from server.music import Note, midi_bytes
from server.studio import completed

router = APIRouter(prefix="/api/jobs")
SHA = re.compile(r"[a-f0-9]{32}")
MEDIA = {"png": "image/png", "jpg": "image/jpeg", "mp4": "video/mp4", "webm": "video/webm"}
SIZES = {720: 1280, 1080: 1920, 1440: 2560, 2160: 3840}
SEARCH_LOCK = threading.Lock()
SEARCH_AFTER = 0.


class Update(BaseModel):
    model_config = ConfigDict(extra="forbid")
    settings: Settings | None = None
    notes: list[Note] | None = Field(default=None, max_length=30000)
    candidate: str | None = Field(default=None, max_length=50)
    lyrics: Lyrics | None = None


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["produce", "prepare", "melody", "lyrics", "guide", "video"]
    all_stems: bool = True
    device: Literal["auto", "cpu", "cuda"] = "auto"
    lyrics_model: Literal["tiny", "base", "small", "medium", "large-v3"] = "medium"
    lyrics_quality: Literal["standard", "quality"] = "quality"
    lyrics_language: Literal["ja", "en", "ko", "zh", "auto"] = "ja"
    lyrics_text: str = Field(default="", max_length=20000)
    karaoke_lookup: bool = False
    separation_quality: Literal["fast", "standard", "quality"] = "standard"
    karaoke_separation_model: Literal["htdemucs", "htdemucs_ft"] = "htdemucs"
    pitch_backend: Literal["yin", "rmvpe"] = "yin"
    start: float = Field(default=0, ge=0, le=1200)
    end: float | None = Field(default=None, gt=0, le=1200)


class Search(BaseModel):
    track: str = Field(min_length=1, max_length=180)
    artist: str = Field(default="", max_length=180)
    duration: float | None = Field(default=None, gt=0, le=86400)


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def saved(folder, filename):
    return read(folder/filename)


def project_notes(notes, duration):
    if not isinstance(notes, list) or len(notes) > 30000:
        raise ValueError("歌唱ノート数が不正です")
    validated = [Note.model_validate(n).model_dump() for n in notes]
    if any(n["instrument"] != "voice" or n["end"] > duration+.001 for n in validated):
        raise ValueError("歌唱ノート・区間を確認してください")
    return sorted(validated, key=lambda n: (n["start"], n["pitch"]))


def current(job_id):
    app, job, edited, lyrics, _ = completed(job_id)
    directory = app.DATA/"jobs"/job_id
    folder = directory/"karaoke"
    settings = Settings.model_validate(saved(folder, "settings.json") or {}).model_dump()
    take = saved(folder, "melody.json")
    if take is None:
        take = {"notes": [n for n in edited if n["instrument"] == "voice"], "source": "project"}
    return app, job, folder, settings, take, saved(folder, "lyrics.json") or lyrics


def bin_audio(app, job, settings):
    result = {}
    if settings["backing"] == "vst":
        run_id = settings["vst_run"]
        if not run_id:
            raise HTTPException(422, "伴奏に使うVST書き出しを選んでください")
        folder = audio_exports.folder_for(job["id"], run_id)
        if tones.read_status(folder)["status"] != "done" or not (folder/"audio.zip").is_file():
            raise HTTPException(422, "完了したVST書き出しを選んでください")
        result["vst_zip"] = str(folder/"audio.zip")
    if settings["tone"] in {"piano", "vst"}:
        part = "acoustic_piano" if settings["tone"] == "piano" else settings["vst_instrument"]
        if part == "drums":
            raise HTTPException(422, "ガイドには音程のあるVST音源を選んでください")
        chain = dict(audio_exports.routes([part])).get(part)
        if not chain or not tones.probe():
            raise HTTPException(422, "VSTのガイド音源を登録してください")
        result.update(vst_guide={**chain, "instrument": part}, tone_python=str(tones.python()))
    return result


def key_for(folder, settings, take, extras):
    chain = extras.get("vst_guide", {})
    state = chain.get("state") or chain.get("amp_state")
    return audio_key(folder.parent, settings, take["notes"], state, extras.get("vst_zip"))


@router.get("/{job_id}/karaoke")
def workspace(job_id: str):
    app, job, folder, settings, take, lyrics = current(job_id)
    directory = folder.parent
    background = saved(folder, "background.json")
    vst_root = directory/"audio-exports"
    choices = [r for p in sorted(vst_root.glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:12]
               if (r := tones.read_status(p.parent))["status"] == "done"]
    try:
        key = key_for(folder, settings, take, bin_audio(app, job, settings))
    except HTTPException:
        key = None
    return {"settings": settings, "melody": take, "lyrics": lyrics,
            "scene": scene_data(take["notes"], lyrics, settings, job["duration"]),
            "stems": [name for name in STEMS if aligned(directory/f"stem_{name}.wav", directory/"audio.wav")],
            "duration": job["duration"], "offset": job["options"].get("start", 0), "name": job["name"],
            "metadata": karaoke_metadata(job, directory),
            "separation": saved(folder, "separation.json"),
            "production": saved(folder, "production.json"),
            "available_candidates": {key: value.get("label", key) for key, value in job["result"]["candidates"].items()
                                     if any(n["instrument"] == "voice" for n in value["notes"])},
            "raw_available": (folder/"f0.npz").is_file(), "background": background["kind"] if background else None,
            "background_version": background.get("version") if background else None,
            "audio_key": key if key and (folder/"audio"/key/"mix.wav").is_file() else None,
            "vst_exports": [{"id": item["id"], "created": item["created"]} for item in choices]}


def karaoke_metadata(job, directory):
    metadata = job["options"].get("karaoke_metadata")
    if metadata is not None:
        return metadata
    original = next(directory.glob("upload.*"), None)
    from server.karaoke_catalog import track_metadata

    return track_metadata(original, job["name"]) if original is not None else {}


@router.put("/{job_id}/karaoke")
def update_workspace(job_id: str, body: Update):
    app, job, folder, settings, take, lyrics = current(job_id)
    with tones.LOCK:
        if any(Path(key).parent.parent == folder for key in tones.ACTIVE):
            raise HTTPException(409, "実行中のカラオケ処理が完了するまでお待ちください")
        folder.mkdir(exist_ok=True)
        try:
            if body.candidate is not None:
                take = {"notes": project_notes([n for n in job["result"]["candidates"][body.candidate]["notes"]
                                                 if n["instrument"] == "voice"], job["duration"]), "source": "project"}
            if body.notes is not None:
                take = {"notes": project_notes([n.model_dump() for n in body.notes], job["duration"]), "source": "edited"}
            if body.lyrics is not None:
                old = {(line["start"], line["end"], line["text"]): line["words"] for line in (lyrics or {}).get("segments", [])}
                data = body.lyrics.model_dump()
                for line in data["segments"]:
                    if line["end"] > job["duration"]+.001:
                        raise ValueError("歌詞の時刻が音声の範囲を超えています")
                    if line["word_timing"] != "manual":
                        line["words"] = old.get((line["start"], line["end"], line["text"]), [])
                    else:
                        line["needs_review"] = False
                    if not line["words"]:
                        line["word_timing"] = "none"
                data.update(edited=True)
            if body.settings is not None:
                app.atomic_json(folder/"settings.json", body.settings.model_dump())
            if body.candidate is not None or body.notes is not None:
                save_melody(folder, take["notes"], take["source"])
            if body.lyrics is not None:
                app.atomic_json(folder/"lyrics.json", data)
        except (ValueError, KeyError) as error:
            raise HTTPException(422, str(error)) from None
    return workspace(job_id)


@router.get("/{job_id}/karaoke/raw")
def raw_melody(job_id: str):
    import numpy as np
    _, job, folder, _, _, _ = current(job_id)
    if not (folder/"f0.npz").is_file():
        raise HTTPException(404, "生の音程データがありません")
    with np.load(folder/"f0.npz", allow_pickle=False) as data:
        return {"notes": f0_notes(data["values"], job["duration"], corrected=False)}


@router.get("/{job_id}/karaoke/melody.mid")
def download_melody(job_id: str):
    _, _, _, _, take, _ = current(job_id)
    return Response(midi_bytes(take["notes"]), media_type="audio/midi",
                    headers={"Content-Disposition": 'attachment; filename="melody.mid"'})


@router.get("/{job_id}/karaoke/lyrics.lrc")
def download_lyrics(job_id: str, timeline: Literal["clip", "original"] = "clip"):
    _, job, _, _, _, lyrics = current(job_id)
    if not lyrics:
        raise HTTPException(404, "歌詞がありません")
    return Response(export_lyrics(lyrics, "lrc", job["options"].get("start", 0) if timeline == "original" else 0),
                    media_type="text/plain", headers={"Content-Disposition": 'attachment; filename="lyrics.lrc"'})


def run_folder(job_id, run_id):
    app = tones.context()
    app.get_job(job_id)
    path = app.DATA/"jobs"/job_id/"karaoke"/"runs"/run_id
    if not SHA.fullmatch(run_id) or not (path/"status.json").is_file():
        raise HTTPException(404, "カラオケ処理が見つかりません")
    return path


def monitor(path, process):
    try:
        tones.monitor(path, process, timeout=10800, timeout_message="カラオケ処理が3時間の上限に達しました")
    finally:
        shutil.rmtree(path/"audio-work", ignore_errors=True)
        for leftover in path.glob("lyrics-*"):
            if leftover.is_dir():
                shutil.rmtree(leftover, ignore_errors=True)
        for name in ("video.tmp.mp4", "ffmpeg.log"):
            try:
                (path/name).unlink(missing_ok=True)
            except PermissionError:
                # An encoder can still be closing its pipe after the worker was cancelled.
                pass


@router.post("/{job_id}/karaoke/runs", status_code=201)
def start(job_id: str, body: Run):
    with tones.LOCK:
        app, job, folder, settings, take, lyrics = current(job_id)
        with app.db() as database:
            if tones.ACTIVE or app.PROCESSES or database.execute("SELECT 1 FROM jobs WHERE status='running' LIMIT 1").fetchone():
                raise HTTPException(409, "処理PCで別の処理が実行中です")
        if body.kind in {"produce", "melody"} and body.pitch_backend == "rmvpe" and pitch_installation() is None:
            raise HTTPException(422, "RMVPE DirectMLを導入するか、YINを選択してください")
        if body.kind == "lyrics":
            if not app.probe().get("lyrics"):
                raise HTTPException(503, "stable-ts歌詞エンジンが未導入です")
            if body.lyrics_text.strip() and body.lyrics_language == "auto":
                raise HTTPException(422, "同期する歌詞の言語を指定してください")
            if body.end is not None and not body.start+.1 <= body.end <= job["duration"]:
                raise HTTPException(422, "歌詞を再同期する区間を確認してください")
        requires_separation = False
        replace_stems = False
        if body.kind in {"produce", "prepare", "melody", "lyrics"}:
            needed = STEMS if (body.kind == "prepare" and body.all_stems or
                               body.kind == "produce" and settings["backing"] == "sum") else ("vocals",)
            requires_separation = any(not aligned(folder.parent/f"stem_{name}.wav", folder.parent/"audio.wav") for name in needed)
            if body.kind == "prepare":
                previous = saved(folder, "separation.json") or {}
                replace_stems = body.karaoke_separation_model != previous.get("model", "htdemucs")
                requires_separation = requires_separation or replace_stems
            if requires_separation:
                if not app.probe().get("demucs"):
                    raise HTTPException(503, "Demucs分離エンジンが未導入です")
        request = {"kind": body.kind, "duration": job["duration"], "all_stems": body.all_stems, "replace_stems": replace_stems,
                   "options": {**job["options"], **body.model_dump(exclude={"kind", "all_stems", "start", "end"}),
                               "lyrics_mode": "align" if body.lyrics_text.strip() else "extract"}}
        if body.kind == "lyrics" and body.end is not None:
            request["lyrics_range"] = [body.start, body.end]
            request["lyrics"] = lyrics
        if body.kind in {"produce", "guide", "video"}:
            room = job["duration"]*(44100*18 + (settings["bitrate"]*128 if body.kind == "video" else 0))
            if shutil.disk_usage(folder.parent).free < room:
                raise HTTPException(507, "カラオケ書き出し用の空き容量が不足しています")
            extras = bin_audio(app, job, settings)
            settings["width"] = SIZES[settings["height"]]
            request.update(settings=settings, notes=take["notes"], **extras)
            if body.kind == "produce":
                if not (folder/"melody.json").is_file():
                    request["notes"] = []
                request["lyrics"] = lyrics if lyrics and lyrics.get("segments") else None
                if body.karaoke_lookup:
                    request["options"]["karaoke_metadata"] = karaoke_metadata(job, folder.parent)
                if body.lyrics_text.strip() and body.lyrics_language == "auto":
                    raise HTTPException(422, "同期する歌詞の言語を指定してください")
            else:
                request["audio_key"] = key_for(folder, settings, take, extras)
            if body.kind == "video":
                request["scene"] = scene_data(take["notes"], lyrics, settings, job["duration"])
            background = saved(folder, "background.json")
            if body.kind == "video" and settings["background_mode"] != "solid":
                if not background or background["kind"] != settings["background_mode"]:
                    raise HTTPException(422, "選択した背景メディアをアップロードしてください")
                request["background"] = str(folder/f"background.{background['ext']}")
        run_id = uuid.uuid4().hex
        path = folder/"runs"/run_id
        path.mkdir(parents=True)
        data = {"id": run_id, "status": "running", "kind": body.kind, "created": time.time(),
                "progress": 0, "stage": "起動中"}
        app.atomic_json(path/"request.json", request)
        app.atomic_json(path/"status.json", data)
        uses_engine = body.kind == "lyrics" or requires_separation or (body.kind == "produce" and not request.get("lyrics"))
        python = app.engine_python() if uses_engine else sys.executable
        try:
            process = audio_exports.start([python, "-m", "server.karaoke_worker", str(path)])
        except OSError:
            app.atomic_json(path/"status.json", {**data, "status": "failed", "error": "処理を起動できませんでした"})
            raise HTTPException(503, "処理を起動できませんでした") from None
        tones.ACTIVE[str(path)] = process
        threading.Thread(target=monitor, args=(path, process), daemon=True).start()
        return data


@router.get("/{job_id}/karaoke/runs")
def history(job_id: str):
    _, _, folder, _, _, _ = current(job_id)
    paths = sorted((folder/"runs").glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [tones.read_status(p.parent) for p in paths[:20]]


@router.get("/{job_id}/karaoke/runs/{run_id}")
def status(job_id: str, run_id: str):
    return tones.read_status(run_folder(job_id, run_id))


@router.post("/{job_id}/karaoke/runs/{run_id}/cancel")
def cancel(job_id: str, run_id: str):
    return tones.cancel_run(run_folder(job_id, run_id))


@router.get("/{job_id}/karaoke/runs/{run_id}/download")
def download(job_id: str, run_id: str):
    folder = run_folder(job_id, run_id)
    if tones.read_status(folder)["status"] != "done" or not (folder/"video.mp4").is_file():
        raise HTTPException(404, "書き出し済みの動画がありません")
    return FileResponse(folder/"video.mp4", media_type="video/mp4", filename="stemline-karaoke.mp4")


@router.get("/{job_id}/karaoke/audio/{key}/{track}")
def audio(job_id: str, key: str, track: Literal["mix", "guide", "backing"]):
    _, _, folder, _, _, _ = current(job_id)
    path = folder/"audio"/key/f"{track}.wav"
    if not SHA.fullmatch(key) or not path.is_file():
        raise HTTPException(404, "ガイド音・ミックスを生成してください")
    return FileResponse(path, media_type="audio/wav")


def validate_background(path, ext):
    if ext in {"png", "jpg"}:
        from PIL import Image
        with Image.open(path, formats=["PNG" if ext == "png" else "JPEG"]) as image:
            if not 1 <= image.width <= 8192 or not 1 <= image.height <= 8192 or image.width*image.height > 36_000_000:
                raise ValueError("背景画像の解像度が上限を超えています")
            image.verify()
    else:
        with path.open("rb") as handle:
            header = handle.read(16)
        if not (header[4:8] == b"ftyp" if ext == "mp4" else header.startswith(b"\x1a\x45\xdf\xa3")):
            raise ValueError("背景動画の形式を確認してください")
        process = subprocess.run([fftools()[0], "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
                                  "-i", str(path), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
        if process.returncode:
            raise ValueError("背景動画を読み込めませんでした")


@router.post("/{job_id}/karaoke/background")
def upload_background(job_id: str, file: UploadFile = File(...)):
    app, _, folder, _, _, _ = current(job_id)
    ext = Path(file.filename or "").suffix.lower().lstrip(".")
    ext = "jpg" if ext == "jpeg" else ext
    if ext not in MEDIA:
        raise HTTPException(422, "背景はPNG、JPEG、MP4、WebMを選択してください")
    with tones.LOCK:
        if any(Path(key).parent.parent == folder for key in tones.ACTIVE):
            raise HTTPException(409, "処理中は背景を変更できません")
        folder.mkdir(exist_ok=True)
        temporary = folder/f"background-{uuid.uuid4().hex}.upload"
        try:
            size = 0
            with temporary.open("wb") as target:
                while block := file.file.read(1024**2):
                    size += len(block)
                    if size > (100 if ext in {"mp4", "webm"} else 15)*1024**2:
                        raise HTTPException(413, "背景画像は15MB、動画は100MBまでです")
                    target.write(block)
            validate_background(temporary, ext)
            temporary.replace(folder/f"background.{ext}")
            info = {"kind": "image" if ext in {"png", "jpg"} else "video", "ext": ext, "version": uuid.uuid4().hex}
            app.atomic_json(folder/"background.json", info)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            raise HTTPException(422, "背景を読み込めませんでした") from error
        finally:
            temporary.unlink(missing_ok=True)
            file.file.close()
    return info


@router.get("/{job_id}/karaoke/background")
def background(job_id: str):
    _, _, folder, _, _, _ = current(job_id)
    info = saved(folder, "background.json")
    if not info or info["ext"] not in MEDIA:
        raise HTTPException(404, "背景がありません")
    ext = info["ext"]
    return FileResponse(folder/f"background.{ext}", media_type=MEDIA[ext],
                        headers={"X-Content-Type-Options": "nosniff"})


@router.post("/{job_id}/karaoke/lyrics/search")
def search(job_id: str, body: Search):
    global SEARCH_AFTER
    tones.context().get_job(job_id)
    try:
        with SEARCH_LOCK:
            if time.monotonic() < SEARCH_AFTER:
                raise HTTPException(429, "LRCLIBの次の検索まで時間を置いてください")
            try:
                response = httpx.get("https://lrclib.net/api/search", params={"track_name": body.track, "artist_name": body.artist},
                                     headers={"User-Agent": "STEMLINE/0.4 (https://github.com/tstyr/STEMLINE)"}, timeout=10)
            finally:
                SEARCH_AFTER = time.monotonic()+.4
            if response.status_code in (429, 503):
                retry = response.headers.get("Retry-After", "")
                if retry.isdigit():
                    wait = max(1, int(retry))
                else:
                    from email.utils import parsedate_to_datetime
                    try:
                        wait = max(1, parsedate_to_datetime(retry).timestamp()-time.time())
                    except (TypeError, ValueError, OverflowError):
                        wait = 10
                SEARCH_AFTER = time.monotonic()+wait
                raise HTTPException(429, "LRCLIBが混雑しています。時間を置いて再試行してください",
                                    headers={"Retry-After": str(round(wait))})
        response.raise_for_status()
        found = response.json()
        results = [{"title": item["trackName"], "artist": item["artistName"], "album": item.get("albumName"),
                    "duration": item.get("duration"), "text": (item.get("plainLyrics") or "")[:20000],
                    "lrc": (item.get("syncedLyrics") or "")[:20000]}
                   for item in found[:20] if (item.get("plainLyrics") or item.get("syncedLyrics")) and not item.get("instrumental")]
        if body.duration:
            results.sort(key=lambda item: abs(float(item["duration"] or 0)-body.duration))
        return results
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        raise HTTPException(502, "LRCLIBの検索に失敗しました。時間を置くか入力歌詞・自動認識を使ってください") from None
