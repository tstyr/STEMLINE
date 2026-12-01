"""Use trusted local VST chains to export saved instrument parts."""
import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from server import tones
from server.music import program_for
from server.review import stem_for
from server.studio import completed

router = APIRouter(prefix="/api")


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    formats: set[Literal["wav", "flac", "mp3"]] = Field(min_length=1, max_length=3)
    part: str | None = Field(default=None, max_length=50)
    include_vocals: bool = False
    match_dynamics: bool = True


def routes(parts):
    app = tones.context()
    setup = app.DATA/"audio-vst"/"configuration.json"
    config = json.loads(setup.read_bytes()) if setup.is_file() else {}
    plugin, state = config.get("plugin"), config.get("state")
    gm_ready = plugin and state and Path(plugin).is_file() and Path(state).is_file()
    defaults = config.get("parts", {})
    profiles = tones.profiles()
    for part in parts:
        profile = next((p for p in profiles if part in p.instruments and
                        all(Path(c.plugin).exists() and Path(c.state).is_file() for c in p.chain)), None)
        if profile:
            yield part, {"profile": profile.model_dump(), "name": profile.name}
            continue
        selected = defaults.get(part, {})
        native = selected.get("plugin")
        preset = selected.get("state")
        native_ready = native and Path(native).exists() and (not preset or Path(preset).is_file())
        if gm_ready or native_ready:
            amp = selected.get("amp")
            amp = amp if amp and Path(amp).exists() else None
            amp_name = selected.get("amp_name", Path(amp).stem) if amp else None
            yield part, {"plugin": native if native_ready else plugin,
                         "state": preset if native_ready else state,
                         "general_midi": not native_ready, "amp": amp, "amp_state": selected.get("amp_state"),
                         "note_map": selected.get("note_map", {}) if part == "drums" and native_ready else {},
                         "name": (selected.get("name", Path(native).stem) if native_ready else "GeneralUser GS")+
                                 (f" → {amp_name}" if amp_name else "")}


def folder_for(job_id, run_id):
    app = tones.context()
    app.get_job(job_id)
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(404, "書き出しが見つかりません")
    folder = app.DATA/"jobs"/job_id/"audio-exports"/run_id
    if not (folder/"status.json").is_file():
        raise HTTPException(404, "書き出しが見つかりません")
    return folder


@router.get("/jobs/{job_id}/audio-exports")
def history(job_id: str):
    app, _, notes, _, _ = completed(job_id)
    paths = sorted((app.DATA/"jobs"/job_id/"audio-exports").glob("*/status.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    try:
        available = dict(routes(sorted({note["instrument"] for note in notes})))
    except (OSError, ValueError):
        available = {}
    return {"parts": {part: chain["name"] for part, chain in available.items()},
            "runs": [tones.read_status(p.parent) for p in paths[:12]]}


@router.post("/jobs/{job_id}/audio-exports", status_code=201)
def create(job_id: str, body: ExportRequest):
    app, job, notes, _, _ = completed(job_id)
    if body.include_vocals and body.part is not None:
        raise HTTPException(422, "分離ボーカルを重ねるには全パートを選んでください")
    groups = defaultdict(list)
    for note in notes:
        if body.part is None or note["instrument"] == body.part:
            groups[note["instrument"]].append(note)
    root = app.DATA/"jobs"/job_id
    vocals = None
    needs_vocals = False
    if body.include_vocals:
        groups.pop("voice", None)
        stem = root/"stem_vocals.wav"
        vocals = stem if "vocals" in job["result"].get("stems", []) and stem.is_file() else root/"export-vocals.wav"
        needs_vocals = not vocals.is_file()
        if needs_vocals and not app.probe().get("demucs"):
            raise HTTPException(409, "処理PCにボーカル分離エンジンがありません")
    if not groups and not vocals:
        raise HTTPException(422, "書き出すノートがありません")
    try:
        chains = dict(routes(sorted(groups)))
        for part in groups:
            program_for(part)
    except (OSError, ValueError):
        raise HTTPException(409, "処理PCのVST設定を確認してください") from None
    missing = groups.keys()-chains.keys()
    if missing:
        raise HTTPException(409, "音源が未設定です。処理PCで scripts/Install-AudioExport.ps1 を実行してください")
    references = {part: stem_for(part, root, job["result"].get("stems", []))
                  for part in chains} if body.match_dynamics else {}
    # Reserve enough space for uncompressed stereo 24-bit audio and an encoder scratch file.
    output_parts = len(chains)+2*body.include_vocals
    needed = (job["duration"]+2)*44100*2*(3*(output_parts*len(body.formats)+1)+8*body.include_vocals+4)
    if needed > shutil.disk_usage(app.DATA).free:
        raise HTTPException(507, "書き出し先の空き容量を確保してください")
    with tones.LOCK:
        if tones.ACTIVE or tones.karaoke_initial_active():
            raise HTTPException(409, "処理PCで別のVST処理が実行中です")
        if not tones.probe():
            raise HTTPException(409, "処理PCのVSTエンジンをセットアップしてください")
        run_id = uuid.uuid4().hex
        folder = root/"audio-exports"/run_id
        folder.mkdir(parents=True)
        data = {"id": run_id, "status": "running", "created": time.time(),
                "formats": sorted(body.formats), "include_vocals": body.include_vocals,
                "matched_parts": [part for part, path in references.items() if path],
                "phase": "vocals" if needs_vocals else "render",
                "parts": {part: chain["name"] for part, chain in chains.items()}}
        app.atomic_json(folder/"request.json", {"formats": data["formats"], "duration": job["duration"],
            "vocals": str(vocals) if vocals else None,
            "tracks": [{**chain, "instrument": part, "notes": groups[part],
                        "reference": str(references[part]) if references.get(part) else None}
                       for part, chain in chains.items()]})
        app.atomic_json(folder/"status.json", data)
        command = ([app.engine_python(), "-m", "server.export_vocals", str(root/"audio.wav"), str(folder), str(vocals)]
                   if needs_vocals else render_command(folder))
        try:
            process = start(command)
        except OSError:
            data.update(status="failed", error="VSTエンジンを起動できませんでした")
            app.atomic_json(folder/"status.json", data)
            raise HTTPException(409, data["error"]) from None
        tones.ACTIVE[str(folder)] = process
        threading.Thread(target=monitor, args=(folder, process, needs_vocals), daemon=True).start()
    return data


def render_command(folder):
    return [tones.python(), "-m", "server.audio_export_worker", str(folder)]


def start(command):
    return tones.context().command(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                    encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})


def monitor(folder, process, needs_vocals):
    app = tones.context()
    try:
        if needs_vocals:
            _, error = process.communicate(timeout=3600)
            with tones.LOCK:
                current = tones.read_status(folder)
                if current["status"] != "running":
                    return
                if process.returncode:
                    raise RuntimeError(error or "ボーカル音源分離に失敗しました")
                (folder/"progress.json").unlink(missing_ok=True)
                process = start(render_command(folder))
                tones.ACTIVE[str(folder)] = process
                current.update(phase="render")
                app.atomic_json(folder/"status.json", current)
        tones.monitor(folder, process, timeout=3600, timeout_message="音声書き出しが1時間の上限に達しました")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        if process.poll() is None:
            process.kill()
            process.communicate()
        with tones.LOCK:
            current = tones.read_status(folder)
            if current["status"] == "running":
                current.update(status="failed", error=app.redact(str(error)))
                app.atomic_json(folder/"status.json", current)
    finally:
        with tones.LOCK:
            tones.ACTIVE.pop(str(folder), None)
        for name in ("audio.tmp", "track.tmp", "mix-work.wav", "stem_vocals.wav",
                     "isolated-track.json", "isolated-track.wav"):
            try:
                (folder/name).unlink(missing_ok=True)
            except PermissionError:
                # A cancelled Windows plugin host may still be closing its file.
                pass


@router.get("/jobs/{job_id}/audio-exports/{run_id}")
def status(job_id: str, run_id: str):
    return tones.read_status(folder_for(job_id, run_id))


@router.post("/jobs/{job_id}/audio-exports/{run_id}/cancel")
def cancel(job_id: str, run_id: str):
    return tones.cancel_run(folder_for(job_id, run_id))


@router.get("/jobs/{job_id}/audio-exports/{run_id}/download")
def download(job_id: str, run_id: str, file: str | None = None):
    folder = folder_for(job_id, run_id)
    data = tones.read_status(folder)
    if data["status"] != "done":
        raise HTTPException(409, "書き出しの完了を待ってください")
    if file is not None:
        if file not in data["result"]["files"]:
            raise HTTPException(404, "演奏ファイルが見つかりません")
        from zipfile import ZipFile

        def stream():
            with ZipFile(folder/"audio.zip") as archive, archive.open(file) as source:
                while block := source.read(256*1024):
                    yield block

        types = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}
        return StreamingResponse(stream(), media_type=types[file.rsplit(".", 1)[-1]],
                                 headers={"Content-Disposition": f'attachment; filename="{file}"'})
    return FileResponse(folder/"audio.zip", media_type="application/zip", filename="stemline-performance.zip")
