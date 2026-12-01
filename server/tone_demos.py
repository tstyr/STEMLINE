"""Authenticated multi-part VST demos from previously matched, trusted profiles."""
import hashlib
import json
import subprocess
import threading
import time
import uuid
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from server import tones
from server.tone import DemoRequest, Profile, demo_notes

router = APIRouter(prefix="/api")


def fingerprint(notes, body, instruments):
    seq = [demo_notes(notes, instrument, body.start, body.end)[0] for instrument in instruments]
    return hashlib.sha256(json.dumps(seq, sort_keys=True).encode()).hexdigest()


def clip(path, start, end):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        f.seek(round(start*sr))
        a = f.read(round((end-start)*sr), dtype="float32", always_2d=True)
    if sr != 44100:
        divisor = gcd(44100, sr)
        a = resample_poly(a, 44100//divisor, sr//divisor, axis=0)
    count = round((end-start)*44100)
    if a.shape[1] not in (1, 2) or len(a) < count-2 or not np.isfinite(a).all():
        raise ValueError("分離音の長さ・形式が不正です")
    return np.pad(a[:count], ((0, max(0, count-len(a))), (0, 0)))


def folder_for(job_id, run_id):
    # Reuse the existing job/id validation before choosing the demo namespace.
    import re
    app = tones.context()
    app.get_job(job_id)
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(404, "デモが見つかりません")
    folder = app.DATA/"jobs"/job_id/"tone-demos"/run_id
    if not (folder/"status.json").is_file():
        raise HTTPException(404, "デモが見つかりません")
    return folder


@router.post("/jobs/{job_id}/tone-demos", status_code=201)
def create(job_id: str, body: DemoRequest):
    from server.studio import completed
    app, job, notes, _, _ = completed(job_id)
    if body.end > job["duration"]:
        raise HTTPException(422, "デモ区間が音声を超えています")
    layers, sources, instruments = [], set(), []
    try:
        for selected in body.layers:
            folder = tones.folder_for(job_id, selected.run_id)
            data = tones.read_status(folder)
            if data["status"] != "done" or selected.candidate not in {c["id"] for c in data["result"]["candidates"]}:
                raise ValueError("完了した音色候補を選択してください")
            saved = json.loads((folder/"request.json").read_text(encoding="utf-8"))
            instrument, source = data["request"]["instrument"], data["request"]["source"]
            if instrument in instruments:
                raise ValueError("各パートの音色候補は1つずつ選択してください")
            candidate = folder/selected.candidate
            config = saved["profile"]
            config = {**config, "chain": [{**p, "state": str(candidate/f"processor-{i}.state")}
                                         for i, p in enumerate(config["chain"])]}
            profile = Profile.model_validate(config)
            if not all(Path(p.plugin).exists() and Path(p.state).is_file() for p in profile.chain):
                raise ValueError("処理PCに音源または候補のstateがありません")
            settings = json.loads((candidate/"settings.json").read_text(encoding="utf-8"))
            if not isinstance(settings, list) or len(settings) != len(profile.chain):
                raise ValueError("候補のsettings.jsonを復元できません。音色探索を再実行してください")
            seq, preroll = demo_notes(notes, instrument, body.start, body.end)
            from server.articulations import uses_articulations
            if uses_articulations(seq, profile):
                from server.tone import phrase_midi
                phrase_midi(seq, profile)
            layers.append({"instrument": instrument, "source": source, "run_id": selected.run_id,
                           "candidate": selected.candidate, "profile": profile.model_dump(),
                           "settings": settings, "notes": seq, "preroll": preroll})
            sources.add(source); instruments.append(instrument)
        if sum(len(p["notes"]) for p in layers) > 4096:
            raise ValueError("デモ全体のノートを4096音以内にしてください")
        if "other" in sources and sources & {"guitar", "accompaniment"}:
            raise ValueError("otherと、その追加分離結果guitar/accompanimentは同時に使用できません")
        root = app.DATA/"jobs"/job_id
        paths = {s: root/f"stem_{s}.wav" for s in sources}
        if body.include_vocals:
            paths["vocals"] = root/"stem_vocals.wav"
        if not all(p.is_file() for p in paths.values()):
            raise ValueError("必要な分離音がありません。ボーカル付きには分離したvocalsが必要です")
        digest = fingerprint(notes, body, instruments)
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(422, app.redact(str(error)))
    with tones.LOCK:
        if tones.ACTIVE or tones.karaoke_initial_active():
            raise HTTPException(409, "別の音色探索・デモが動作中です")
        if not tones.probe():
            raise HTTPException(409, "処理PCに音色エンジンがありません")
        run_id = uuid.uuid4().hex
        folder = root/"tone-demos"/run_id
        folder.mkdir(parents=True)
        try:
            for source, path in paths.items():
                a = clip(path, body.start, body.end)
                sf.write(folder/("vocals.wav" if source == "vocals" else f"reference-{source}.wav"), a, 44100, subtype="FLOAT")
        except (OSError, ValueError, RuntimeError) as error:
            import shutil
            shutil.rmtree(folder)
            raise HTTPException(422, app.redact(str(error)))
        app.atomic_json(folder/"request.json", {**body.model_dump(), "layers": layers})
        data = {"id": run_id, "status": "running", "created": time.time(), "request": body.model_dump(),
                "instruments": instruments, "notes_sha256": digest}
        app.atomic_json(folder/"status.json", data)
        try:
            process = app.command([tones.python(), "-m", "server.tone_worker", "--demo-dir", str(folder)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        except OSError:
            data.update(status="failed", error="デモエンジンを起動できませんでした")
            app.atomic_json(folder/"status.json", data)
            raise HTTPException(409, data["error"])
        tones.ACTIVE[str(folder)] = process
        threading.Thread(target=tones.monitor, args=(folder, process), daemon=True).start()
    return data


@router.get("/jobs/{job_id}/tone-demos")
def history(job_id: str):
    app = tones.context(); app.get_job(job_id)
    paths = sorted((app.DATA/"jobs"/job_id/"tone-demos").glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [tones.read_status(p.parent) for p in paths[:20]]


@router.get("/jobs/{job_id}/tone-demos/{run_id}")
def status(job_id: str, run_id: str):
    from server.studio import completed
    data = tones.read_status(folder_for(job_id, run_id))
    _, _, notes, _, _ = completed(job_id)
    try:
        data["stale"] = fingerprint(notes, DemoRequest.model_validate(data["request"]), data["instruments"]) != data["notes_sha256"]
    except ValueError:
        data["stale"] = True
    return data


@router.post("/jobs/{job_id}/tone-demos/{run_id}/cancel")
def cancel(job_id: str, run_id: str):
    folder = folder_for(job_id, run_id)
    with tones.LOCK:
        data = tones.read_status(folder)
        if data["status"] == "running":
            data.pop("result", None); data["status"] = "cancelled"
            tones.context().atomic_json(folder/"status.json", data)
            process = tones.ACTIVE.get(str(folder))
            if process and process.poll() is None:
                process.kill()
        return data


def completed_audio(job_id, run_id, kind):
    if kind not in {"mix", "instrumental", "reference"}:
        raise HTTPException(404, "デモ音声が見つかりません")
    folder = folder_for(job_id, run_id)
    if tones.read_status(folder)["status"] != "done":
        raise HTTPException(409, "デモの完了を待ってください")
    return folder/f"{kind}.wav"


@router.get("/jobs/{job_id}/tone-demos/{run_id}/audio")
def audio(job_id: str, run_id: str, kind: str = "mix"):
    return FileResponse(completed_audio(job_id, run_id, kind), media_type="audio/wav")


@router.get("/jobs/{job_id}/tone-demos/{run_id}/download")
def download(job_id: str, run_id: str):
    return FileResponse(completed_audio(job_id, run_id, "mix"), media_type="audio/wav", filename="stemline-vst-demo.wav")
