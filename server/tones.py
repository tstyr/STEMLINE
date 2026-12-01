"""Authenticated tone-matching routes, separate from transcription and remote GPUs."""
import io
import json
import os
import re
import subprocess
import threading
import time
import uuid
import zipfile
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response

from server.tone import MatchRequest, clip_notes, fingerprint, load_profiles

router = APIRouter(prefix="/api")
LOCK = threading.RLock()
ACTIVE = {}


def context():
    from server import app
    return app


def karaoke_initial_active():
    with context().db() as connection:
        return connection.execute("SELECT 1 FROM jobs WHERE status='running' AND json_extract(options, '$.task')='karaoke' LIMIT 1").fetchone() is not None


def profiles():
    app = context()
    path = Path(os.environ.get("STEMLINE_TONE_PROFILES", str(app.DATA/"tone-profiles.json")))
    return load_profiles(path)


def python():
    if os.environ.get("STEMLINE_TONE_PYTHON"):
        return os.environ["STEMLINE_TONE_PYTHON"]
    candidate = context().ROOT/".tones"/("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(candidate) if candidate.exists() else context().engine_python()


def probe():
    try:
        result = subprocess.run([python(), "-m", "server.tone_worker", "--probe"], cwd=context().ROOT,
                                capture_output=True, timeout=15, check=False)
        return result.returncode == 0 and b'"dawdreamer": true' in result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


@router.get("/tones/capabilities")
def capabilities():
    try:
        available = profiles()
    except (OSError, ValueError):
        return {"ready": False, "profiles": [], "message": "処理PCの音色プロファイル設定を確認してください"}
    ready = probe() if available else False
    public = [{"id": p.id, "name": p.name, "instruments": p.instruments,
               "articulations": sorted(set(p.articulations)-{"normal"}), "pitch_bend_range": p.pitch_bend_range,
               "available": all(Path(c.plugin).exists() and Path(c.state).is_file() for c in p.chain)} for p in available]
    return {"ready": ready and any(p["available"] for p in public), "profiles": public,
            "message": "実験的な音色探索です。処理PC上の音源・エフェクトを使います。" if ready
            else "処理PCで音色エンジンとプロファイルを準備してください。手順：docs/tone-matching.md"}


def folder_for(job_id, run_id):
    context().get_job(job_id)
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise HTTPException(404, "音色探索が見つかりません")
    folder = context().DATA/"jobs"/job_id/"tones"/run_id
    if not (folder/"status.json").is_file():
        raise HTTPException(404, "音色探索が見つかりません")
    return folder


def read_status(folder):
    with LOCK:
        path = folder/"status.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["status"] == "running" and str(folder) not in ACTIVE:
            data.update(status="interrupted", error="サーバー再起動で中断しました。再実行してください")
            context().atomic_json(path, data)
        if (folder/"progress.json").is_file():
            data.update(json.loads((folder/"progress.json").read_text(encoding="utf-8")))
        if data["status"] == "done":
            data["result"] = json.loads((folder/"result.json").read_text(encoding="utf-8"))
        return data


def stop_run_process(folder, process):
    """Stop the Windows Python launcher and the codec/engine children for karaoke runs."""
    if process.poll() is not None:
        return
    if os.name == "nt" and folder.parent.name == "runs" and folder.parent.parent.name == "karaoke":
        stop_tree(process)
    else:
        process.kill()


def stop_tree(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        taskkill = Path(os.environ.get("SystemRoot", "C:/Windows"))/"System32/taskkill.exe"
        try:
            result = subprocess.run([str(taskkill), "/PID", str(process.pid), "/T", "/F"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        process.kill()


def monitor(folder, process, timeout=300, timeout_message="音色探索が5分の上限に達しました。区間・探索回数を減らしてください"):
    try:
        _, errors = process.communicate(timeout=timeout)
        with LOCK:
            data = json.loads((folder/"status.json").read_text(encoding="utf-8"))
            if data["status"] == "running":
                if process.returncode == 0 and (folder/"result.json").is_file():
                    data["status"] = "done"
                else:
                    data.update(status="failed", error=context().redact(errors or "音色エンジンが終了しました"))
                context().atomic_json(folder/"status.json", data)
    except subprocess.TimeoutExpired:
        stop_run_process(folder, process)
        process.communicate()
        with LOCK:
            data = json.loads((folder/"status.json").read_text(encoding="utf-8"))
            if data["status"] == "running":
                data.update(status="failed", error=timeout_message)
                context().atomic_json(folder/"status.json", data)
    finally:
        with LOCK:
            ACTIVE.pop(str(folder), None)


def shutdown():
    with LOCK:
        for key, process in list(ACTIVE.items()):
            folder = Path(key)
            stop_run_process(folder, process)
            data = json.loads((folder/"status.json").read_text(encoding="utf-8"))
            if data["status"] == "running":
                data.update(status="interrupted", error="サーバー停止で中断しました")
                context().atomic_json(folder/"status.json", data)


@router.post("/jobs/{job_id}/tones", status_code=201)
def create(job_id: str, body: MatchRequest):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from math import gcd
    from server.studio import completed
    from server.tone import features

    app, job, notes, _, _ = completed(job_id)
    if body.end > job["duration"]:
        raise HTTPException(422, "音色探索の区間が音声を超えています")
    try:
        profile = next((p for p in profiles() if p.id == body.profile_id), None)
        if not profile or body.instrument not in profile.instruments:
            raise ValueError("対象楽器に対応する音色プロファイルを選択してください")
        if not all(Path(p.plugin).exists() and Path(p.state).is_file() for p in profile.chain):
            raise ValueError("処理PCにプラグインまたは初期stateがありません")
        seq = clip_notes(notes, body)
        from server.articulations import uses_articulations
        if uses_articulations(seq, profile):
            from server.tone import phrase_midi
            phrase_midi(seq, profile)  # Fail before starting native code on unsupported techniques.
        source = app.DATA/"jobs"/job_id/f"stem_{body.source}.wav"
        if not source.is_file():
            raise ValueError("選択した分離音がありません。分離・伴奏の追加分離を実行してください")
        with sf.SoundFile(source) as audio:
            sr = audio.samplerate
            audio.seek(round(body.start*sr))
            samples = audio.read(round((body.end-body.start)*sr), dtype="float32", always_2d=True)
        if sr != 44100:
            divisor = gcd(44100, sr)
            samples = resample_poly(samples, 44100//divisor, sr//divisor, axis=0)
        count = round((body.end-body.start)*44100)
        if len(samples) < count-2:
            raise ValueError("分離音の長さが不足しています")
        samples = samples[:count]
        if len(samples) < count:
            samples = np.pad(samples, ((0, count-len(samples)), (0, 0)))
        features(samples.T, 44100)  # Fail early on silence/invalid data.
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error))
    with LOCK:
        if ACTIVE or karaoke_initial_active():
            raise HTTPException(409, "別の音色探索が動作中です。完了または中止後に開始してください")
        if not probe():
            raise HTTPException(409, "処理PCに音色エンジンがありません。docs/tone-matching.mdを確認してください")
        run_id = uuid.uuid4().hex
        folder = app.DATA/"jobs"/job_id/"tones"/run_id
        folder.mkdir(parents=True)
        sf.write(folder/"reference.wav", samples, 44100, subtype="FLOAT")
        app.atomic_json(folder/"request.json", {"profile": profile.model_dump(), "notes": seq, "trials": body.trials})
        data = {"id": run_id, "status": "running", "created": time.time(), "request": body.model_dump(),
                "profile_name": profile.name, "notes_sha256": fingerprint(notes, body)}
        app.atomic_json(folder/"status.json", data)
        try:
            process = app.command([python(), "-m", "server.tone_worker", "--run-dir", str(folder)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                  text=True, encoding="utf-8", errors="replace")
        except OSError:
            data.update(status="failed", error="音色エンジンを起動できませんでした")
            app.atomic_json(folder/"status.json", data)
            raise HTTPException(409, data["error"])
        ACTIVE[str(folder)] = process
        threading.Thread(target=monitor, args=(folder, process), daemon=True).start()
    return data


@router.get("/jobs/{job_id}/tones")
def history(job_id: str):
    app = context()
    app.get_job(job_id)
    paths = sorted((app.DATA/"jobs"/job_id/"tones").glob("*/status.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [read_status(p.parent) for p in paths[:20]]


@router.get("/jobs/{job_id}/tones/{run_id}")
def status(job_id: str, run_id: str):
    from server.studio import completed
    folder = folder_for(job_id, run_id)
    data = read_status(folder)
    _, _, notes, _, _ = completed(job_id)
    try:
        data["stale"] = fingerprint(notes, MatchRequest.model_validate(data["request"])) != data["notes_sha256"]
    except ValueError:
        data["stale"] = True
    return data


@router.post("/jobs/{job_id}/tones/{run_id}/cancel")
def cancel(job_id: str, run_id: str):
    return cancel_run(folder_for(job_id, run_id))


def cancel_run(folder):
    with LOCK:
        data = read_status(folder)
        if data["status"] == "running":
            data.pop("result", None)
            data["status"] = "cancelled"
            context().atomic_json(folder/"status.json", data)
            process = ACTIVE.get(str(folder))
            if process:
                stop_run_process(folder, process)
        return data


@router.get("/jobs/{job_id}/tones/{run_id}/audio")
def preview(job_id: str, run_id: str, candidate: str = "reference"):
    folder = folder_for(job_id, run_id)
    data = read_status(folder)
    if candidate == "reference":
        path = folder/"reference.wav"
    elif data["status"] == "done" and candidate in {c["id"] for c in data["result"]["candidates"]}:
        path = folder/candidate/"preview.wav"
    else:
        raise HTTPException(404, "試聴候補が見つかりません")
    return FileResponse(path, media_type="audio/wav")


@router.get("/jobs/{job_id}/tones/{run_id}/download")
def download(job_id: str, run_id: str):
    folder = folder_for(job_id, run_id)
    data = status(job_id, run_id)
    if data["status"] != "done":
        raise HTTPException(409, "音色探索の完了を待ってください")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(data, ensure_ascii=False))
        archive.write(folder/"reference.wav", "reference.wav")
        request = json.loads((folder/"request.json").read_text(encoding="utf-8"))
        from server.music import midi_bytes
        archive.writestr("phrase.mid", midi_bytes(request["notes"]))
        from server.tone import Profile, phrase_midi
        profile = Profile.model_validate(request["profile"])
        archive.writestr("playback.mid", phrase_midi(request["notes"], profile))
        from server.articulations import uses_articulations, LEAD
        archive.writestr("playback.json", json.dumps({"note_map": profile.note_map,
                          "midi_channel": profile.midi_channel or (10 if "drums" in profile.instruments else 1),
                          "lead_seconds": LEAD if uses_articulations(request["notes"], profile) else 0,
                          "pitch_bend_range": profile.pitch_bend_range, "send_bend_range": profile.send_bend_range,
                          "articulations": profile.model_dump()["articulations"]}))
        for candidate in data["result"]["candidates"]:
            child = folder/candidate["id"]
            for path in child.iterdir():
                if path.is_file() and (path.name in {"settings.json", "preview.wav"} or re.fullmatch(r"processor-[0-4]\.state", path.name)):
                    archive.write(path, candidate["id"]+"/"+path.name)
        archive.writestr("README.txt", "探索結果は実験的です。stateはDawDreamer専用形式で、DAW共通プリセットではありません。\n"
                          "settings.jsonのnormalized_valueは0〜1のホスト値です。実単位・ノブ表示値とは異なります。\n"
                          "同じプラグイン・バージョンと元のサンプルライブラリが必要です。\n"
                          "奏法付きplayback.midには0.2秒の準備区間があります（playback.jsonのlead_secondsを参照）。VSTデモでは除去済みです。\n"
                          "phrase.midは通常のノートと奏法注記、playback.midは音源固有のキースイッチ・CC・ベンドを含みます。\n"
                          "音源・エフェクト本体は含みません。プロジェクトZIPとは別に保存してください。\n")
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="stemline-tones.zip"'})
