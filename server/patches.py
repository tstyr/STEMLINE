"""Reviewable partial transcriptions with optimistic conflict detection and undo."""
import hashlib
import json
import shutil
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from server import budget
from server.music import PROGRAMS, Note
from server.articulations import clipped_note
from server.options import Options, experts_cover, needs_stems

router = APIRouter(prefix="/api")


def context():
    from server import app
    return app


def notes_for(job):
    return job.get("edited", {}).get("notes", job["result"]["candidates"][job["result"].get("default_candidate", "direct")]["notes"])


def fingerprint(notes):
    return hashlib.sha256(json.dumps(notes, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def crop_audio(source_path, destination, start, end):
    import soundfile as sf
    with sf.SoundFile(source_path) as source:
        source.seek(round(start*source.samplerate))
        audio = source.read(round((end-start)*source.samplerate), dtype="int16", always_2d=True)
        rate = source.samplerate
    if rate == 22050 and audio.shape[1] == 1:
        # v0.3 operation demos used mono 22.05 kHz; the GPU wire format is stereo 44.1 kHz.
        import numpy as np
        from scipy.signal import resample_poly
        audio = np.repeat(resample_poly(audio.astype("float32")/32768, 2, 1, axis=0), 2, axis=1)
        rate = 44100
    sf.write(destination, audio, rate, subtype="PCM_16")
    return len(audio)/rate


def clean_new_job(app, directory, identifier):
    if directory.name != identifier or directory.resolve().parent != (app.DATA/"jobs").resolve():
        raise RuntimeError("新規ジョブの削除先を確認できません")
    shutil.rmtree(directory)


class RetranscribeRequest(BaseModel):
    start: float = Field(ge=0, le=1200, allow_inf_nan=False)
    end: float = Field(gt=0, le=1200, allow_inf_nan=False)
    instruments: list[str] = Field(min_length=1, max_length=35)
    model: Literal["small", "medium", "large"] = "small"
    mode: Literal["separated", "direct", "compare"] = "separated"
    separation_quality: Literal["fast", "standard", "quality"] = "standard"
    refine_other: bool = False
    memory_safe: bool = True
    skip_silence: bool = True
    silence_db: float = Field(default=-80, ge=-120, le=-40, allow_inf_nan=False)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    backend: Literal["local", "runpod", "http"] = "local"
    remote_consent: bool = False
    remote_hourly_usd: float = Field(default=0, ge=0, le=100, allow_inf_nan=False)
    remote_estimated_seconds: int = Field(default=300, ge=1, le=3600)
    remote_max_seconds: int = Field(default=3600, ge=60, le=3600)

    @model_validator(mode="after")
    def valid(self):
        if self.end-self.start < .1 or set(self.instruments)-set(PROGRAMS) or len(set(self.instruments)) != len(self.instruments):
            raise ValueError("区間と楽器の指定を確認してください")
        return self


def preflight(app, options):
    if options.backend != "local":
        if not options.remote_consent:
            raise HTTPException(422, "区間の外部送信・新規課金を確認してください")
        try:
            app.remote.configuration(options.backend)
        except app.remote.RemoteError as error:
            raise HTTPException(503, str(error))
        if options.duration > 300:
            raise HTTPException(422, "外部GPUの区間は300秒までです")
        return
    info = app.probe()
    if options.experts == "only":
        if not info.get("band_models"):
            raise HTTPException(503, "楽器専門モデルが未導入です")
    elif not info.get("engine_ready"):
        raise HTTPException(503, "採譜エンジンが未導入です")
    if needs_stems(options.model_dump()) and not info.get("demucs"):
        raise HTTPException(503, "音源分離エンジンが未導入です")
    if options.device == "cuda" and info.get("device") != "cuda":
        raise HTTPException(422, "GPUを利用できません")
    if options.model == "large" and options.experts != "only" and (options.device == "cpu" or options.device == "auto" and info.get("device") != "cuda"):
        raise HTTPException(422, "largeには動作確認済みGPUが必要です")


@router.post("/jobs/{job_id}/notes/retranscribe", status_code=201)
def retranscribe(job_id: str, body: RetranscribeRequest):
    app = context()
    with app.JOB_EDIT_LOCK:
        parent = app.detail(job_id)
        if parent["status"] != "done" or body.end > parent["duration"]:
            raise HTTPException(422, "完了した解析と、音声内の区間を指定してください")
        try:
            experts = parent["options"].get("experts", "auto")
            if experts == "only" and (body.backend != "local" or not experts_cover(body.instruments)):
                experts = "auto"  # The new section asks for something the experts alone cannot do.
            opts = Options.model_validate({**parent["options"], **body.model_dump(), "task": "midi", "specialists": False, "experts": experts,
                "auto_select": False, "start": parent["options"].get("start", 0)+body.start, "duration": body.end-body.start}).model_dump()
        except ValueError:
            raise HTTPException(422, "再採譜の区間・開始位置・解析設定を確認してください") from None
        preflight(app, Options.model_validate(opts))
        opts["retranscribe"] = {"parent": job_id, "start": body.start, "end": body.end, "instruments": body.instruments,
                                  "parent_fingerprint": fingerprint(notes_for(parent))}
    identifier = uuid.uuid4().hex
    directory = app.DATA/"jobs"/identifier
    directory.mkdir()
    try:
        duration = crop_audio(app.DATA/"jobs"/job_id/"audio.wav", directory/"audio.wav", body.start, body.end)
        app.atomic_json(directory/"options.json", opts)
        budget.enqueue(app, identifier, parent["name"]+" · 部分再採譜", opts, duration, parent["demo"])
    except Exception:
        clean_new_job(app, directory, identifier)
        raise
    return {"id": identifier, "parent": job_id}


class MergeRequest(BaseModel):
    child_id: str


def merge_plan(app, job_id, child_id):
    parent, child = app.detail(job_id), app.detail(child_id)
    if parent["status"] != "done" or child["status"] != "done":
        raise HTTPException(409, "元の曲と部分再採譜の完了を待ってください")
    info = child["options"].get("retranscribe", {})
    if info.get("parent") != job_id:
        raise HTTPException(422, "この曲の部分再採譜ではありません")
    notes = notes_for(parent)
    if fingerprint(notes) != info["parent_fingerprint"]:
        raise HTTPException(409, "再採譜の開始後に元の音符が変更されています。上書きを避けるため、反映を停止しました")
    start, end, parts = info["start"], info["end"], info["instruments"]
    merged, removed = [], 0
    for note in notes:
        if note["instrument"] not in parts or note["end"] <= start or note["start"] >= end:
            merged.append(note)
            continue
        removed += 1
        # Preserve both outside portions of a sustained note crossing the selected boundaries.
        if note["start"] < start:
            merged.append(clipped_note(note,note["start"],start))
        if note["end"] > end:
            merged.append(clipped_note(note,end,note["end"]))
    additions = []
    for note in notes_for(child):
        if note["instrument"] in parts and note["start"] < end-start:
            additions.append(Note.model_validate({**note, "start": note["start"]+start, "end": min(end, note["end"]+start)}).model_dump())
    merged.extend(additions)
    if len(merged) > 100000:
        raise HTTPException(422, "反映後のノート数が上限を超えます")
    merged.sort(key=lambda n: (n["start"], n["instrument"], n["pitch"]))
    return parent, notes, merged, {"start": start, "end": end, "instruments": parts, "replaced_notes": removed, "new_notes": len(additions)}


@router.post("/jobs/{job_id}/notes/preview-merge")
def preview(job_id: str, body: MergeRequest):
    app = context()
    with app.JOB_EDIT_LOCK:
        _, _, merged, info = merge_plan(app, job_id, body.child_id)
    return {**info, "merged_note_count": len(merged), "note": "対象楽器・区間内の音符を置き換えます。境界をまたぐ音符は区間外の部分を残します。"}


@router.post("/jobs/{job_id}/notes/merge")
def merge(job_id: str, body: MergeRequest):
    app = context()
    with app.JOB_EDIT_LOCK:
        parent, before, merged, info = merge_plan(app, job_id, body.child_id)
        folder = app.DATA/"jobs"/job_id
        history_path = folder/"note_merges.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        if any(h["child"] == body.child_id for h in history):
            raise HTTPException(409, "この部分再採譜は反映済みです")
        revision = {"child": body.child_id, "before": before, "after_fingerprint": fingerprint(merged), **info}
        history.append(revision)
        app.atomic_json(history_path, history[-10:])
        app.atomic_json(folder/"edited.json", {"notes": merged, "bpm": parent.get("edited", {}).get("bpm", 120)})
    return {"ok": True, **info}


@router.post("/jobs/{job_id}/notes/undo-merge")
def undo(job_id: str):
    app = context()
    with app.JOB_EDIT_LOCK:
        parent = app.detail(job_id)
        path = app.DATA/"jobs"/job_id/"note_merges.json"
        history = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if not history:
            raise HTTPException(409, "取り消せる部分再採譜の反映がありません")
        last = history[-1]
        if fingerprint(notes_for(parent)) != last["after_fingerprint"]:
            raise HTTPException(409, "反映後に音符が変更されています。編集を保護するため取り消せません")
        app.atomic_json(path, history[:-1])
        app.atomic_json(path.parent/"edited.json", {"notes": last["before"], "bpm": parent.get("edited", {}).get("bpm", 120)})
    return {"ok": True}
