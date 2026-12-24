import asyncio
import io
import ipaddress
import json
import logging
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import tempfile
import time
import uuid
import wave
import zipfile
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from typing import Literal

from server.music import LABELS, PROGRAMS, Note, midi_bytes
from server.lyrics import Lyrics, export as export_lyrics
from server.midi_checkpoint import read_midi_checkpoint
from server import remote, budget
from server.options import Options, needs_stems

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("STEMLINE_DATA", str(ROOT / ".data"))).resolve()
DATA.mkdir(parents=True, exist_ok=True)
(DATA / "jobs").mkdir(exist_ok=True)
CONFIG = DATA / "config.json"
if not CONFIG.exists():
    CONFIG.write_text(json.dumps({"access_key": secrets.token_urlsafe(32)}), encoding="utf-8")
ACCESS_KEY = json.loads(CONFIG.read_text(encoding="utf-8"))["access_key"]
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif", ".opus", ".webm"}
MAX_AUDIO_BYTES = 250 * 1024 * 1024
SESSIONS: dict[str, float] = {}
LOGIN_ATTEMPTS: dict[str, list[float]] = {}
STOP = threading.Event()
PROCESSES: dict[str, subprocess.Popen] = {}
PROCESS_LOCK = threading.Lock()
PROBE_LOCK = threading.Lock()
JOB_EDIT_LOCK = threading.RLock()
PROBE_CACHE = (0.0, {})
LOGGER = logging.getLogger(__name__)


@contextmanager
def db():
    conn = sqlite3.connect(DATA / "jobs.sqlite3", timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


with db() as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, name TEXT, created REAL, status TEXT,
        progress REAL, stage TEXT, options TEXT, duration REAL, error TEXT, demo INTEGER DEFAULT 0)""")
    budget.initialize(conn)


def update(job_id, **fields):
    with db() as conn:
        conn.execute("UPDATE jobs SET " + ",".join(f"{key}=?" for key in fields) + " WHERE id=?",
                     [*fields.values(), job_id])


def get_job(job_id):
    if not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise HTTPException(404, "解析が見つかりません")
    with db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(404, "解析が見つかりません")
    item = dict(row)
    item["options"] = json.loads(item["options"])
    return item


def engine_python():
    configured = os.environ.get("STEMLINE_ENGINE_PYTHON")
    if configured:
        return configured
    candidate = ROOT / ".engine" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(candidate) if candidate.exists() else sys.executable


def command(args, **kwargs):
    return subprocess.Popen(args, cwd=ROOT, shell=False,
                            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0, **kwargs)


def probe(force=False):
    global PROBE_CACHE
    with PROBE_LOCK:
        if not force and time.time() - PROBE_CACHE[0] < 60:
            return PROBE_CACHE[1]
        try:
            process = command([engine_python(), "-m", "server.engine", "--probe"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
            try:
                stdout, _ = process.communicate(timeout=40)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise RuntimeError("診断がタイムアウトしました")
            lines = [line[2:] for line in stdout.splitlines() if line.startswith("@@")]
            result = json.loads(lines[-1]) if lines and process.returncode == 0 else {"error": "エンジンの診断に失敗しました"}
        except (OSError, ValueError, RuntimeError) as error:
            result = {"error": str(error), "muscriptor": False, "device": "cpu"}
        result["engine_ready"] = bool(result.get("muscriptor"))
        result["message"] = ("モデルの利用許諾と短い音源での動作確認が必要です" if result["engine_ready"]
                             else "処理PCで scripts/Install-Engine.ps1 を実行してください")
        PROBE_CACHE = (time.time(), result)
        return result


def redact(text):
    text = re.sub(r"hf_[A-Za-z0-9]+", "[REDACTED]", text).replace(ACCESS_KEY, "[REDACTED]")
    for name in ("STEMLINE_RUNPOD_API_KEY", "STEMLINE_GPU_API_KEY"):
        if os.environ.get(name):
            text = text.replace(os.environ[name], "[REDACTED]")
    return text[-2500:]


def worker():
    from server import tones
    while not STOP.wait(0.8):
        try:
            with tones.LOCK, db() as conn:
                if any(Path(key).parent.name == "runs" and Path(key).parent.parent.name == "karaoke" for key in tones.ACTIVE):
                    continue
                row = conn.execute("""SELECT id, CASE WHEN json_valid(options) THEN json_extract(options, '$.task') END AS task
                                    FROM jobs WHERE status='queued' ORDER BY created LIMIT 1""").fetchone()
                if not row:
                    continue
                if tones.ACTIVE and row["task"] == "karaoke":
                    continue
                job_id = row["id"]
                changed = conn.execute("UPDATE jobs SET status='running', stage='エンジンを起動しています' WHERE id=? AND status='queued'", (job_id,)).rowcount
        except sqlite3.Error:
            LOGGER.exception("解析キューを読み込めませんでした")
            STOP.wait(5)
            continue
        if not changed:
            continue
        directory = DATA / "jobs" / job_id
        errors = []
        process = None
        options = {}
        try:
            options = get_job(job_id)["options"]
            if options.get("backend", "local") != "local":
                result = remote.run(directory, options,
                    emit=lambda **data: update(job_id, progress=data["progress"], stage=data["stage"]) if get_job(job_id)["status"] == "running" else None,
                    cancelled=lambda: STOP.is_set() or get_job(job_id)["status"] != "running",
                    before_submit=lambda: budget.authorize_submission(sys.modules[__name__], job_id, options))
                atomic_json(directory / "result.json", result)
            else:
                with PROCESS_LOCK:
                    if get_job(job_id)["status"] == "cancelled":
                        continue
                    process = command([engine_python(), "-u", "-m", "server.engine", "--job-dir", str(directory)],
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
                    PROCESSES[job_id] = process
                for line in process.stdout:
                    if line.startswith("@@"):
                        data = json.loads(line[2:])
                        if isinstance(data.get("error"), str):
                            errors.append(redact(data["error"]))
                        if "progress" in data:
                            try:
                                with db() as conn:
                                    conn.execute("UPDATE jobs SET progress=max(progress, ?), stage=? WHERE id=? AND status='running'",
                                                 (min(0.99, float(data["progress"])), data["stage"], job_id))
                            except sqlite3.Error:
                                LOGGER.exception("解析の進捗を保存できませんでした")
                    else:
                        errors.append(redact(line.strip()))
                        errors = errors[-25:]
                code = process.wait()
                if code != 0:
                    result = read_midi_checkpoint(directory, options)
                    if result is None:
                        raise RuntimeError("\n".join(errors) or "エンジンが終了しました")
                    if get_job(job_id)["status"] != "running":
                        continue
                    result["lyrics_error"] = "歌詞の処理に失敗しました。MIDIは保存済みです。"
                    atomic_json(directory / "result.json", result)
            status = get_job(job_id)["status"]
            if status != "running":
                continue
            if not (directory / "result.json").exists():
                raise RuntimeError("\n".join(errors) or "エンジンが結果を返さず終了しました")
            result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            duration = get_job(job_id)["duration"]
            for candidate in result["candidates"].values():
                if len(candidate["notes"]) > 100000:
                    raise ValueError("ノート数が上限を超えました")
                # The final model chunk is padded; trim predictions to the requested audio.
                candidate["notes"] = [Note.model_validate({**n, "end": min(n["end"], duration)}).model_dump()
                                      for n in candidate["notes"] if 0 <= n["start"] < duration]
            if "lyrics" in result:
                lyrics = Lyrics.model_validate(result["lyrics"])
                if any(line.end > duration + .1 for line in lyrics.segments):
                    raise ValueError("歌詞の時刻が音声の範囲を超えています")
                result["lyrics"] = lyrics.model_dump()
            atomic_json(directory / "result.json", result)
            if options.get("task") == "karaoke":
                stage = "完了" if not result.get("lyrics_error") else "一部に要確認"
            else:
                stage = "MIDI完了 · 歌詞は失敗" if result.get("lyrics_error") else "完了"
            update(job_id, status="done", progress=1, stage=stage)
        except Exception as error:
            try:
                failed_job = get_job(job_id)
                if isinstance(error, remote.RemoteCancelled):
                    update(job_id, status="cancelled", stage=str(error))
                elif failed_job["status"] == "running":
                    update(job_id, status="failed", stage="処理に失敗しました", error=redact(str(error)))
                elif failed_job["status"] == "cancelled" and failed_job["options"].get("backend", "local") != "local":
                    update(job_id, stage="中止の到達を確認できません", error="外部サービス側で停止状況を確認してください。")
            except sqlite3.Error:
                LOGGER.exception("解析の失敗状態を保存できませんでした")
        finally:
            if process and process.poll() is None:
                try:
                    try:
                        process.terminate()
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    LOGGER.exception("処理エンジンを停止できませんでした")
            if options.get("task") == "karaoke" and (process is None or process.poll() is not None):
                for pattern in ("separation-*", "production-*", "pitch-*"):
                    for scratch in (directory/"karaoke").glob(pattern):
                        if scratch.is_dir():
                            shutil.rmtree(scratch, ignore_errors=True)
            with PROCESS_LOCK:
                PROCESSES.pop(job_id, None)


def atomic_json(path, value):
    with JOB_EDIT_LOCK:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temp.replace(path)


@asynccontextmanager
async def lifespan(app):
    STOP.clear()
    with db() as conn:
        conn.execute("UPDATE jobs SET status='interrupted', stage='サーバー再起動で中断しました。再実行できます' WHERE status='running'")
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    yield
    STOP.set()
    from server.tones import shutdown as shutdown_tones
    shutdown_tones()
    with PROCESS_LOCK:
        for process in PROCESSES.values():
            if process.poll() is None:
                process.terminate()
    thread.join(timeout=12)


app = FastAPI(title="STEMLINE", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def local_access(request: Request):
    """Direct loopback access needs no key; proxies and remote hosts still do."""
    if not request.client or any(name in request.headers for name in (
            "forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip")):
        return False
    if request.headers.get("sec-fetch-site") == "cross-site":
        return False
    try:
        peer = ipaddress.ip_address(request.client.host)
        peer = getattr(peer, "ipv4_mapped", None) or peer
        if not peer.is_loopback:
            return False
        host = request.url.hostname
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except (ValueError, TypeError):
        return False


@app.middleware("http")
async def authentication(request: Request, call_next):
    path = request.url.path
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            return JSONResponse({"detail": "接続元を確認できません。画面を開き直してください"}, status_code=403)
    if path.startswith("/api/") and path not in {"/api/health", "/api/session"}:
        session = request.cookies.get("stemline_session", "")
        if SESSIONS.get(session, 0) < time.time() and not local_access(request):
            return JSONResponse({"detail": "アクセスキーで接続してください"}, status_code=401)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


class Login(BaseModel):
    key: str = Field(max_length=200)


@app.get("/api/health")
def health():
    return {"status": "ok", "name": "STEMLINE", "version": "0.4.0"}


@app.post("/api/session")
def login(body: Login, request: Request):
    remote = request.client.host if request.client else "unknown"
    attempts = [t for t in LOGIN_ATTEMPTS.get(remote, []) if time.time() - t < 300]
    if len(attempts) >= 10:
        raise HTTPException(429, "少し時間をおいてから接続してください")
    if not secrets.compare_digest(body.key.encode("utf-8"), ACCESS_KEY.encode("utf-8")):
        LOGIN_ATTEMPTS[remote] = attempts + [time.time()]
        raise HTTPException(401, "アクセスキーが違います")
    LOGIN_ATTEMPTS.pop(remote, None)
    for key, expiry in list(SESSIONS.items()):
        if expiry < time.time():
            SESSIONS.pop(key, None)
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = time.time() + 7 * 86400
    response = JSONResponse({"ok": True})
    response.set_cookie("stemline_session", token, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https", max_age=7 * 86400)
    return response


@app.delete("/api/session")
def logout(request: Request):
    SESSIONS.pop(request.cookies.get("stemline_session", ""), None)
    response = JSONResponse({"ok": True})
    response.delete_cookie("stemline_session")
    return response


@app.get("/api/system")
def system(request: Request):
    from server.karaoke_pitch import installation

    from server.engine import model_source
    from server.setup import server_port
    port = server_port()
    return {"engine": probe(), "instruments": [{"id": n, "label": LABELS.get(n, n)} for n in PROGRAMS],
            "providers": remote.available_providers(), "local_access": local_access(request),
            "local_large": isinstance(model_source("large"), Path), "karaoke_rmvpe": installation() is not None,
            "connection": {"scheme": f"Tailscale Serve → 127.0.0.1:{port}", "port": port},
            "accuracy_verified": False}


@app.post("/api/system/probe")
def refresh_probe():
    return probe(force=True)


@app.get("/api/jobs")
def jobs():
    with db() as conn:
        return [dict(row) for row in conn.execute("SELECT id,name,status,progress,stage,created,duration,demo FROM jobs ORDER BY created DESC LIMIT 100")]


def audio_filename(file):
    name = (file.filename or "audio.wav").replace("\\", "/").split("/")[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        raise HTTPException(422, "対応する音声ファイルを選択してください")
    return name[:180], suffix


async def save_audio_upload(file, destination):
    size = 0
    with destination.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_AUDIO_BYTES:
                raise HTTPException(413, "音源は250 MB以内にしてください")
            handle.write(chunk)


@app.post("/api/audio/metadata")
async def audio_metadata(file: UploadFile = File(...)):
    """Use FFmpeg for formats for which the browser can't read duration."""
    _, suffix = audio_filename(file)
    def inspect(path):
        import imageio_ffmpeg
        process = command([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-i", str(path)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            _, output = process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            raise HTTPException(422, "音源の長さを読み取れませんでした") from None
        match = re.search(rb"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", output)
        if not match or not re.search(rb"Stream #.*: Audio:", output):
            raise HTTPException(422, "音源の長さを読み取れませんでした")
        hours, minutes, seconds = map(float, match.groups())
        return hours * 3600 + minutes * 60 + seconds

    with tempfile.TemporaryDirectory(prefix="stemline-metadata-", dir=DATA) as temporary:
        path = Path(temporary) / ("audio" + suffix)
        await save_audio_upload(file, path)
        return {"duration": await asyncio.to_thread(inspect, path)}


@app.get("/api/jobs/{job_id}")
def detail(job_id: str):
    job = get_job(job_id)
    error = job.get("error") or ""
    if job["options"].get("model") == "large" and (
            "ModelDownloadError" in error or "large の取得権限" in error):
        job["model_access_error"] = True
        job["error"] = "large の取得権限がありません。mediumで再実行するか、Hugging Faceでlargeの利用条件を確認してください。"
    directory = DATA / "jobs" / job_id
    if job["status"] == "done":
        job["result"] = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        if (directory / "edited.json").exists():
            job["edited"] = json.loads((directory / "edited.json").read_text(encoding="utf-8"))
        if (directory / "lyrics_edited.json").exists():
            job["lyrics_edited"] = json.loads((directory / "lyrics_edited.json").read_text(encoding="utf-8"))
    reports = {"resources": "resources.json", "recovery": "recovery.json"}
    if job["status"] == "running":
        reports["live_roll"] = "live-roll.json"
    for name, filename in reports.items():
        path = directory/filename
        if path.is_file():
            try:
                job[name] = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError,OSError):
                pass
    remote_state = remote.read_state(directory)
    if remote_state:
        job["remote"] = {key: remote_state.get(key) for key in ("provider", "id", "status")}
    return job


@app.post("/api/jobs", status_code=201)
async def create_job(file: UploadFile = File(...), options: str = Form(...),
                     analysis_range: Literal["segment", "full", "preview"] = Form("segment")):
    try:
        selected = Options.model_validate_json(options)
    except ValidationError as error:
        reason = next((e["msg"].removeprefix("Value error, ") for e in error.errors() if e["type"] == "value_error"), None)
        raise HTTPException(422, reason or "解析設定を確認してください")
    opts = selected.model_dump()
    full = analysis_range == "full"
    start = 0 if full else selected.start
    limit = 1200 if selected.backend == "local" else 300
    if analysis_range == "preview" and selected.duration > 60:
        raise HTTPException(422, "プレビューは60秒以内にしてください")
    if selected.model not in {"small", "medium", "large"} or selected.device not in {"auto", "cpu", "cuda"} or selected.mode not in {"separated", "direct", "compare"}:
        raise HTTPException(422, "未対応の解析設定です")
    if set(selected.instruments) - set(PROGRAMS):
        raise HTTPException(422, "楽器の指定を確認してください")
    if selected.backend not in {"local", "runpod", "http"} or selected.task not in {"midi", "lyrics", "both", "karaoke"}:
        raise HTTPException(422, "実行先・解析内容を確認してください")
    do_midi, do_lyrics = selected.task in {"midi", "both"}, selected.task in {"lyrics", "both", "karaoke"}
    if selected.lyrics_mode not in {"extract", "align"} or selected.lyrics_source not in {"original", "vocals"} or selected.lyrics_language not in {"auto", "ja", "en", "ko", "zh", "fr", "de", "es", "it", "pt"} or selected.lyrics_model not in {"tiny", "base", "small", "medium", "large-v3"}:
        raise HTTPException(422, "歌詞の設定を確認してください")
    if do_lyrics and selected.lyrics_mode == "align" and (not selected.lyrics_text.strip() or selected.lyrics_language == "auto"):
        raise HTTPException(422, "歌詞の同期には、入力歌詞と言語の指定が必要です")
    if not do_lyrics or selected.lyrics_mode != "align":
        opts["lyrics_text"] = ""  # Do not retain or transmit unused pasted lyrics.
    if selected.backend == "local":
        info = await asyncio.to_thread(probe)
        if do_midi and selected.experts == "only":
            if not info.get("band_models"):
                raise HTTPException(503, "楽器専門モデルが未導入です。Install-Engine.ps1 -WithBandModels を実行してください")
        elif do_midi and not info.get("engine_ready"):
            raise HTTPException(503, "採譜エンジンが未導入です。接続・設定タブを確認してください")
        if do_lyrics and selected.task != "karaoke" and not info.get("lyrics"):
            raise HTTPException(503, "歌詞エンジンが未導入です。Install-Engine.ps1 -WithLyrics を実行してください")
        if needs_stems(opts) and not info.get("demucs"):
            raise HTTPException(503, "分離エンジンが未導入です。Install-Engine.ps1 -WithSeparation を実行してください")
        if do_midi and (selected.specialists or selected.auto_select) and not info.get("specialists"):
            raise HTTPException(503, "専門処理にはlibrosaが必要です。Install-Engine.ps1を再実行してください")
        if selected.task != "karaoke" and selected.device == "cuda" and info.get("device") != "cuda":
            raise HTTPException(422, "GPUを利用できません。CPUまたは自動を選択してください")
        if do_midi and selected.model == "large" and selected.experts != "only" and (selected.device == "cpu" or (selected.device == "auto" and info.get("device") != "cuda")):
            raise HTTPException(422, "largeには動作確認済みGPUが必要です")
    else:
        if not selected.remote_consent:
            raise HTTPException(422, "外部GPUへ音声・入力歌詞を送信し、料金が発生することを確認してください")
        try:
            remote.configuration(selected.backend)
        except remote.RemoteError as error:
            raise HTTPException(503, str(error))
        if not full and selected.duration > limit:
            raise HTTPException(422, "外部GPUは1回300秒以内で指定してください。音声サイズによってはさらに短縮が必要です")
    with db() as conn:
        count = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
    if count >= 3:
        raise HTTPException(429, "解析待ちが3件あります。完了後に追加してください")
    name, suffix = audio_filename(file)
    if selected.task == "karaoke" and selected.pitch_backend == "rmvpe":
        from server.karaoke_pitch import installation

        if installation() is None:
            raise HTTPException(422, "RMVPE DirectMLを導入するか、YINを選択してください")
    job_id = uuid.uuid4().hex
    directory = DATA / "jobs" / job_id
    directory.mkdir()
    upload = directory / ("upload" + suffix)
    try:
        await save_audio_upload(file, upload)
        def normalize():
            import imageio_ffmpeg
            process = command([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y",
                               "-ss", str(start), "-i", str(upload), "-t", str(limit + 1 if full else selected.duration),
                               "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100", str(directory / "audio.wav")],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                _, error = process.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise HTTPException(422, "音声の読み込みがタイムアウトしました")
            if process.returncode:
                raise HTTPException(422, "音声を読み込めません。ファイルや開始位置を確認してください")
            with wave.open(str(directory / "audio.wav")) as wav:
                return wav.getnframes() / wav.getframerate()
        duration = await asyncio.to_thread(normalize)
        if duration < 0.1:
            raise HTTPException(422, "指定した区間に音声がありません")
        if full and duration > limit:
            raise HTTPException(422, f"全曲解析は{limit // 60}分までです。プレビューで区間を指定してください。")
        if selected.task == "karaoke":
            from server.karaoke_catalog import track_metadata
            metadata = await asyncio.to_thread(track_metadata, upload, name)
            if full:
                metadata.setdefault("duration", duration)
            opts["karaoke_metadata"] = metadata
        opts.update(start=start, duration=duration)
        atomic_json(directory / "options.json", opts)
        budget.enqueue(sys.modules[__name__], job_id, name, opts, duration)
    except Exception:
        # Directory is a newly allocated UUID below DATA/jobs; remove only its own files.
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
        directory.rmdir()
        raise
    finally:
        await file.close()
        upload.unlink(missing_ok=True)
    return {"id": job_id}


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    job = get_job(job_id)
    if job["status"] not in {"running", "queued"}:
        return {"ok": True}
    with PROCESS_LOCK:
        if job["status"] in {"running", "queued"}:
            update(job_id, status="cancelled", stage="中止しました")
            if job_id in PROCESSES and PROCESSES[job_id].poll() is None:
                if job["options"].get("task") == "karaoke":
                    from server.tones import stop_tree
                    stop_tree(PROCESSES[job_id])
                else:
                    PROCESSES[job_id].terminate()
    if job["options"].get("backend", "local") != "local":
        try:
            if remote.cancel(DATA / "jobs" / job_id, job["options"]["backend"]):
                update(job_id, stage="外部GPUで中止を確認しました")
            elif job["status"] == "running":
                update(job_id, stage="外部GPUの中止を要求中。サービス側も確認してください")
        except remote.RemoteError:
            update(job_id, stage="中止要求の到達を確認できません", error="サービス側で停止状況を確認してください。停止まで料金が発生する場合があります。")
    return {"ok": True}


class MemoryRetry(BaseModel):
    memory_safe: Literal[True] = True
    chunk_seconds: Literal[30,60] | None = 30
    model: Literal["small","medium","large"] | None = None


@app.post("/api/jobs/{job_id}/retry")
def retry(job_id: str, body: MemoryRetry | None = None):
    with JOB_EDIT_LOCK:
        job = get_job(job_id)
        if job["status"] not in {"failed","cancelled","interrupted"}:
            raise HTTPException(409,"この解析は再実行できません")
        if body and job["options"].get("backend","local")!="local":
            raise HTTPException(422,"外部GPUは送信済みのジョブを再確認します。設定変更による再送は行いません。")
        options = job["options"]
        if body:
            options = Options.model_validate({**options,**body.model_dump(exclude_none=True)}).model_dump()
        state = remote.read_state(DATA/"jobs"/job_id)
        with db() as conn:
            conn.execute("BEGIN IMMEDIATE")
            current = conn.execute("SELECT status FROM jobs WHERE id=?",(job_id,)).fetchone()
            if current["status"] not in {"failed","cancelled","interrupted"}:
                raise HTTPException(409,"この解析は再実行できません")
            if not state:
                budget.reserve(sys.modules[__name__],conn,job_id,options)
            if body:
                atomic_json(DATA/"jobs"/job_id/"options.json",options)
            conn.execute("UPDATE jobs SET status='queued',progress=0,stage='解析待ち',error=NULL,options=? WHERE id=?",
                         (json.dumps(options),job_id))
    return {"ok":True}


class Edit(BaseModel):
    notes: list[Note] = Field(max_length=100000)
    bpm: float = Field(default=120, ge=20, le=400, allow_inf_nan=False)


@app.put("/api/jobs/{job_id}/notes")
def edit(job_id: str, body: Edit):
    job = get_job(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "解析が完了していません")
    if any(n.end > job["duration"] + 0.1 for n in body.notes):
        raise HTTPException(422, "音声区間を超えるノートがあります")
    with JOB_EDIT_LOCK:
        atomic_json(DATA / "jobs" / job_id / "edited.json", body.model_dump())
    return {"ok": True}


@app.put("/api/jobs/{job_id}/lyrics")
def edit_lyrics(job_id: str, body: Lyrics):
    job = detail(job_id)
    if job["status"] != "done" or "lyrics" not in job["result"]:
        raise HTTPException(409, "歌詞の解析結果がありません")
    if any(line.end > job["duration"] + .1 for line in body.segments):
        raise HTTPException(422, "歌詞が音声の範囲を超えています")
    previous = job.get("lyrics_edited") or job["result"]["lyrics"]
    unchanged = {(line["start"], line["end"], line["text"]): line.get("words", []) for line in previous["segments"]}
    data = body.model_dump()
    for line in data["segments"]:
        # A changed line no longer has valid word timings; never preserve stale karaoke timing.
        if line.get("word_timing") != "manual":
            line["words"] = unchanged.get((line["start"], line["end"], line["text"]), [])
        if not line["words"]:
            line["word_timing"] = "none"
    for key in ("mode", "model", "source", "language", "warnings"):
        data[key] = previous[key]
    data["edited"] = True
    atomic_json(DATA / "jobs" / job_id / "lyrics_edited.json", data)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/lyrics/download")
def download_lyrics(job_id: str, format: str = "lrc", timeline: str = "clip"):
    job = detail(job_id)
    if job["status"] != "done" or "lyrics" not in job["result"]:
        raise HTTPException(409, "歌詞の解析結果がありません")
    if format not in {"lrc", "srt", "vtt", "txt", "json"} or timeline not in {"clip", "original"}:
        raise HTTPException(422, "形式・時間の基準を確認してください")
    lyrics = job.get("lyrics_edited") or job["result"]["lyrics"]
    offset = job["options"].get("start", 0) if timeline == "original" else 0
    return Response(export_lyrics(lyrics, format, offset), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="lyrics.{format}"'})


@app.get("/api/jobs/{job_id}/audio")
def audio(job_id: str, stem: str = "original"):
    get_job(job_id)
    if stem not in {"original", "vocals", "drums", "bass", "other", "piano", "guitar", "accompaniment"}:
        raise HTTPException(404)
    path = DATA / "jobs" / job_id / ("audio.wav" if stem == "original" else f"stem_{stem}.wav")
    if not path.exists():
        raise HTTPException(404, "分離音声はまだありません")
    return FileResponse(path, media_type="audio/wav")


@app.get("/api/jobs/{job_id}/download")
def download(job_id: str, source: str = "edited", bundle: bool = False):
    job = detail(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "解析が完了していません")
    bpm = 120
    if source == "edited":
        notes = job.get("edited", {}).get("notes", job["result"]["candidates"][job["result"].get("default_candidate", "direct")]["notes"])
        bpm = job.get("edited", {}).get("bpm", 120)
    elif source in job["result"]["candidates"]:
        notes = job["result"]["candidates"][source]["notes"]
    else:
        raise HTTPException(404, "候補が見つかりません")
    lyrics = job.get("lyrics_edited") or job["result"].get("lyrics")
    lyric_lines = lyrics["segments"] if lyrics else None
    timeline_path = DATA / "jobs" / job_id / "timeline.json"
    timeline = json.loads(timeline_path.read_text(encoding="utf-8")) if timeline_path.exists() else None
    if not bundle:
        return Response(midi_bytes(notes, bpm, lyric_lines, timeline), media_type="audio/midi",
                        headers={"Content-Disposition": 'attachment; filename="transcription.mid"'})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("all.mid", midi_bytes(notes, bpm, lyric_lines, timeline))
        for instrument in sorted({n["instrument"] for n in notes}):
            archive.writestr(instrument + ".mid", midi_bytes([n for n in notes if n["instrument"] == instrument], bpm, timeline=timeline))
        archive.writestr("notes.json", json.dumps(notes, ensure_ascii=False))
        if lyrics:
            for format in ("lrc", "srt", "vtt", "txt", "json"):
                archive.writestr("lyrics." + format, export_lyrics(lyrics, format))
        archive.writestr("provenance.json", json.dumps({"options": job["options"], "demo": bool(job["demo"]),
            "source": source, "clip_start_seconds": job["options"].get("start", 0),
            "bpm": bpm, "tempo_is_manual": True, "accuracy_verified": False}, ensure_ascii=False))
    return Response(buffer.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="stemline-midi.zip"'})


@app.post("/api/demo", status_code=201)
def demo():
    """Known synthetic notes for editor QA; this never calls or imitates AI inference."""
    job_id = uuid.uuid4().hex
    directory = DATA / "jobs" / job_id
    directory.mkdir()
    duration, sample_rate = 12, 44100
    samples = np.zeros(duration * sample_rate)
    notes = []
    for instrument, pitches, spacing, length in [
        ("acoustic_piano", [60, 64, 67, 72, 67, 64, 62, 65, 69, 74, 69, 65], 0.75, 0.6),
        ("electric_bass", [36, 36, 38, 38, 41, 41], 1.5, 1.2)]:
        for i, pitch in enumerate(pitches):
            start = 0.5 + i * spacing
            notes.append(dict(instrument=instrument, pitch=pitch, start=start, end=start + length, velocity=80))
            ts = np.arange(int(length * sample_rate)) / sample_rate
            tone = 0.13 * np.sin(2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * ts) * np.exp(-3 * ts / length)
            tone[:100] *= np.linspace(0, 1, 100)
            tone[-100:] *= np.linspace(1, 0, 100)
            offset = int(start * sample_rate)
            samples[offset:offset + len(tone)] += tone
    with wave.open(str(directory / "audio.wav"), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(np.repeat((samples * 32767).astype("<i2")[:, None], 2, axis=1).tobytes())
    atomic_json(directory / "result.json", {"candidates": {"direct": {"label": "操作デモ（合成音・既知のノート）", "notes": notes}},
        "model": "none", "device": "none", "lyrics": {
            "mode": "demo", "language": "ja", "model": "none", "source": "demo", "warnings": ["字幕表示の例です。音声には歌唱を含みません。"],
            "segments": [
                {"start": .5, "end": 3, "text": "字幕表示の操作デモ", "words": [
                    {"start": .5, "end": 1.5, "text": "字幕表示の"}, {"start": 1.5, "end": 3, "text": "操作デモ"}]},
                {"start": 4, "end": 7, "text": "歌唱・音声認識は含みません", "words": []}
            ]}})
    with db() as conn:
        conn.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)", (job_id, "操作デモ · AI解析ではありません", time.time(),
            "done", 1, "合成音を使った操作デモ", json.dumps({"mode": "demo", "start": 0}), duration, None, 1))
    return {"id": job_id}


from server.studio import router as studio_router
from server.patches import router as patches_router
from server.projects import router as projects_router
from server.setup import router as setup_router
from server.tones import router as tones_router
from server.tone_demos import router as tone_demos_router
from server.audio_exports import router as audio_exports_router
from server.karaoke import router as karaoke_router
app.include_router(studio_router)
app.include_router(patches_router)
app.include_router(projects_router)
app.include_router(setup_router)
app.include_router(tones_router)
app.include_router(tone_demos_router)
app.include_router(audio_exports_router)
app.include_router(karaoke_router)
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

