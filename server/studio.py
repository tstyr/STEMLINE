"""Studio routes: notation, beat maps, fingering, lyric alignment and provider history."""
import io
import json
import time
import uuid
import zipfile
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from server.lyrics import Lyrics
from server.music import Note, midi_bytes
from server.options import Options
from server.scores import ScoreSettings, find_musescore, render_pdf, xml_bytes
from server.tablature import TabSettings, fingerings
from server.timeline import Timeline, analyze, quantize
from server import budget

router = APIRouter(prefix="/api")


def context():
    from server import app
    return app


def completed(job_id):
    app = context()
    job = app.detail(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "解析の完了を待ってください")
    notes = job.get("edited", {}).get("notes", job["result"]["candidates"][job["result"].get("default_candidate", "direct")]["notes"])
    lyrics = job.get("lyrics_edited") or job["result"].get("lyrics")
    timeline = read_timeline(job_id, job)
    return app, job, notes, lyrics, timeline


def read_timeline(job_id, job=None):
    app = context()
    job = job or app.get_job(job_id)
    path = app.DATA/"jobs"/job_id/"timeline.json"
    return Timeline.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else Timeline(bpm=job.get("edited", {}).get("bpm", 120))


@router.get("/studio/capabilities")
def capabilities():
    return {"pdf": bool(find_musescore()), "musicxml": True, "tab": True}


@router.get("/jobs/{job_id}/timeline")
def timeline_get(job_id: str):
    return read_timeline(job_id)


@router.put("/jobs/{job_id}/timeline")
def timeline_put(job_id: str, body: Timeline):
    app = context()
    job = app.get_job(job_id)
    if body.first_downbeat > job["duration"] or any(p.time > job["duration"] for p in body.changes):
        raise HTTPException(422, "テンポ設定が解析区間を超えています")
    app.atomic_json(app.DATA/"jobs"/job_id/"timeline.json", body.model_dump())
    return {"ok": True}


@router.post("/jobs/{job_id}/timeline/analyze")
def timeline_analyze(job_id: str):
    app = context()
    app.get_job(job_id)
    try:
        timeline = analyze(app.DATA/"jobs"/job_id/"audio.wav")
    except ValueError as error:
        raise HTTPException(422, str(error))
    app.atomic_json(app.DATA/"jobs"/job_id/"timeline.json", timeline.model_dump())
    return timeline


class QuantizeRequest(BaseModel):
    notes: list[Note] = Field(max_length=100000)
    timeline: Timeline
    subdivisions: Literal[1, 2, 3, 4, 6, 8] = 4
    strength: float = Field(default=1, ge=0, le=1, allow_inf_nan=False)


@router.post("/jobs/{job_id}/quantize")
def quantize_notes(job_id: str, body: QuantizeRequest):
    job = context().get_job(job_id)
    notes = quantize([n.model_dump() for n in body.notes], body.timeline, body.subdivisions, body.strength)
    for n in notes:
        n["start"] = min(n["start"], max(0, job["duration"]-.01))
        n["end"] = min(job["duration"], max(n["start"]+.01, n["end"]))
    return {"notes": notes}


class ExportRequest(BaseModel):
    format: Literal["band-midi", "part-midi", "musicxml", "xml", "pdf", "tab-musicxml", "tab-xml", "tab-pdf", "bundle"] = "bundle"
    part: str | None = None
    settings: ScoreSettings = Field(default_factory=ScoreSettings)
    include_pdf: bool = False


@router.post("/jobs/{job_id}/export")
def export(job_id: str, body: ExportRequest):
    app, job, notes, lyrics, timeline = completed(job_id)
    if body.part:
        notes = [n for n in notes if n["instrument"] == body.part]
    if not notes:
        raise HTTPException(422, "出力するパートにノートがありません")
    lines = lyrics["segments"] if lyrics else None
    folder = app.DATA/"jobs"/job_id/"exports"
    try:
        if body.format in {"band-midi", "part-midi"}:
            if body.format == "part-midi" and not body.part:
                raise ValueError("個別MIDIのパートを指定してください")
            data, name, media = midi_bytes(notes, lyrics=lines, timeline=timeline), (body.part or "band")+".mid", "audio/midi"
        elif body.format == "bundle":
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("band.mid", midi_bytes(notes, lyrics=lines, timeline=timeline))
                groups = {name: [n for n in notes if n["instrument"] == name] for name in sorted({n["instrument"] for n in notes})}
                sets = {"full_score": notes, **groups}
                warnings = []
                for part, sequence in sets.items():
                    xml = xml_bytes(sequence, timeline, lines, body.settings)
                    archive.writestr(part+".musicxml", xml)
                    if part != "full_score":
                        archive.writestr(part+".mid", midi_bytes(sequence, lyrics=lines if part == "voice" else None, timeline=timeline))
                    if body.include_pdf and find_musescore():
                        archive.writestr(part+".pdf", render_pdf(xml, folder))
                    if part != "full_score" and ("guitar" in part or "bass" in part):
                        settings = body.settings.model_copy(deep=True)
                        if "bass" in part and settings.tab.tuning == [40,45,50,55,59,64]:
                            settings.tab.tuning = [28,33,38,43]
                        tab = fingerings(sequence, settings.tab)
                        warnings.extend(tab["warnings"])
                        archive.writestr(part+"_fingering.json", json.dumps(tab, ensure_ascii=False))
                        xml = xml_bytes(sequence, timeline, lines, settings, tab=True)
                        archive.writestr(part+"_tab.musicxml", xml)
                        if body.include_pdf and find_musescore():
                            archive.writestr(part+"_tab.pdf", render_pdf(xml, folder))
                if body.include_pdf and not find_musescore():
                    warnings.append("MuseScoreがないためPDFを含めていません。MusicXMLは出力済みです。")
                if lyrics:
                    from server.lyrics import export as lyric_export
                    for format in ("txt", "lrc", "srt", "vtt", "json"):
                        archive.writestr("lyrics."+format, lyric_export(lyrics, format))
                archive.writestr("timeline.json", timeline.model_dump_json(indent=2))
                archive.writestr("manifest.json", json.dumps({"version": "0.4.0", "options": job["options"], "warnings": warnings,
                    "demo": bool(job["demo"]), "accuracy_verified": False, "score_settings": body.settings.model_dump()}, ensure_ascii=False, indent=2))
            data, name, media = buffer.getvalue(), "stemline-export.zip", "application/zip"
        else:
            tab = body.format.startswith("tab-")
            if tab and (not body.part or not ("guitar" in body.part or "bass" in body.part)):
                raise ValueError("TABにはギターまたはベースを選択してください")
            xml = xml_bytes(notes, timeline, lines, body.settings, tab=tab)
            if body.format.endswith("pdf"):
                data, name, media = render_pdf(xml, folder), (body.part or "full_score")+("_tab" if tab else "")+".pdf", "application/pdf"
            else:
                extension = ".xml" if body.format in {"xml", "tab-xml"} else ".musicxml"
                data, name, media = xml, (body.part or "full_score")+("_tab" if tab else "")+extension, "application/vnd.recordare.musicxml+xml"
    except (ValueError, RuntimeError) as error:
        raise HTTPException(422, str(error))
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.post("/jobs/{job_id}/fingering")
def fingering(job_id: str, settings: TabSettings, part: str):
    _, _, notes, _, _ = completed(job_id)
    return fingerings([n for n in notes if n["instrument"] == part], settings)


class RealignRequest(BaseModel):
    start: float = Field(ge=0, le=1200, allow_inf_nan=False)
    end: float = Field(gt=0, le=1200, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=20000)
    language: Literal["ja", "en", "ko", "zh", "fr", "de", "es", "it", "pt"] = "ja"
    backend: Literal["local", "runpod", "http"] = "local"
    remote_consent: bool = False


@router.post("/jobs/{job_id}/lyrics/realign", status_code=201)
def realign(job_id: str, body: RealignRequest):
    from server import remote
    from server.patches import crop_audio, clean_new_job
    app, job, _, lyrics, _ = completed(job_id)
    if not lyrics or body.end <= body.start or body.end > job["duration"]:
        raise HTTPException(422, "歌詞と再同期する区間を確認してください")
    if body.backend == "local" and not app.probe().get("lyrics"):
        raise HTTPException(503, "ローカルの歌詞エンジンが未導入です")
    if body.backend != "local":
        if not body.remote_consent:
            raise HTTPException(422, "再同期の外部送信・新規課金を確認してください")
        try:
            remote.configuration(body.backend)
        except remote.RemoteError as error:
            raise HTTPException(503, str(error))
        if body.end-body.start > 300:
            raise HTTPException(422, "外部GPUの区間は300秒までです")
    with app.db() as conn:
        count = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('running','queued')").fetchone()[0]
    if count >= 3:
        raise HTTPException(429, "処理待ちが3件あります")
    identifier = uuid.uuid4().hex
    directory = app.DATA/"jobs"/identifier
    source = app.DATA/"jobs"/job_id/"audio.wav"
    try:
        opts = Options.model_validate({**job["options"], "mode": "direct", "task": "lyrics", "lyrics_mode": "align", "lyrics_text": body.text,
            "lyrics_language": body.language, "lyrics_source": "original", "backend": body.backend, "remote_consent": body.remote_consent,
            "start": job["options"].get("start",0)+body.start, "duration": body.end-body.start}).model_dump()
    except ValueError:
        raise HTTPException(422, "再同期の区間・開始位置・解析設定を確認してください") from None
    opts["realign"] = {"parent": job_id, "start": body.start, "end": body.end}
    directory.mkdir()
    try:
        duration = crop_audio(source, directory/"audio.wav", body.start, body.end)
        app.atomic_json(directory/"options.json", opts)
        budget.enqueue(app, identifier, job["name"]+" · 歌詞再同期", opts, duration, job["demo"])
    except Exception:
        clean_new_job(app, directory, identifier)
        raise
    return {"id": identifier, "parent": job_id}


class MergeRequest(BaseModel):
    child_id: str


@router.post("/jobs/{job_id}/lyrics/merge")
def merge(job_id: str, body: MergeRequest):
    app, parent, _, lyrics, _ = completed(job_id)
    _, child, _, child_lyrics, _ = completed(body.child_id)
    info = child["options"].get("realign", {})
    if info.get("parent") != job_id or not lyrics or not child_lyrics:
        raise HTTPException(422, "この曲の再同期結果ではありません")
    merged = [line for line in lyrics["segments"] if line["end"] <= info["start"] or line["start"] >= info["end"]]
    for line in child_lyrics["segments"]:
        copied = json.loads(json.dumps(line))
        copied["start"] += info["start"]; copied["end"] += info["start"]
        for word in copied.get("words", []):
            word["start"] += info["start"]; word["end"] += info["start"]
        merged.append(copied)
    data = {**lyrics, "segments": sorted(merged, key=lambda n: n["start"]), "edited": True}
    data = Lyrics.model_validate(data).model_dump()
    app.atomic_json(app.DATA/"jobs"/job_id/"lyrics_edited.json", data)
    return {"ok": True, "parent": job_id}


@router.post("/providers/quote")
def quote(options: Options):
    return {"provider": options.backend, "configured": options.backend == "local" or any(p["id"] == options.backend and p["configured"] for p in context().remote.available_providers()),
            "hourly_usd": options.remote_hourly_usd or None,
            "estimated_usd": options.remote_hourly_usd*options.remote_estimated_seconds/3600 if options.remote_hourly_usd else None,
            "time_limit_seconds": options.remote_max_seconds,
            "note": "利用者が設定した単価と所要時間による概算です。サービスの請求額・課金上限ではありません。"}


@router.get("/providers/history")
def provider_history():
    app = context()
    with app.db() as conn:
        rows = conn.execute("SELECT id,name,status,created,options FROM jobs ORDER BY created DESC LIMIT 100").fetchall()
    output = []
    for row in rows:
        opts = json.loads(row["options"])
        if opts.get("backend", "local") == "local":
            continue
        state = app.remote.read_state(app.DATA/"jobs"/row["id"]) or {}
        output.append({"id": row["id"], "name": row["name"], "status": row["status"], "created": row["created"],
                       "provider": opts["backend"], "remote_id": state.get("id"), "execution_ms": state.get("execution_ms"),
                       "hourly_usd": opts.get("remote_hourly_usd") or None,
                       "estimate_usd": state.get("estimate_usd"), "billing_verified": False})
    with app.db() as conn:
        budget.initialize(conn)
        manual = {row["job_id"]: row["amount"] for row in conn.execute("SELECT job_id,amount FROM gpu_reconciliations")}
    for item in output:
        item["manual_usd"] = manual.get(item["id"])
    return output


@router.get("/providers/budget")
def get_budget():
    return budget.snapshot(context())


@router.put("/providers/budget")
def put_budget(body: budget.BudgetSettings):
    budget.save_settings(context(), body)
    return budget.snapshot(context())


@router.post("/providers/budget/{job_id}/reconcile")
def reconcile_budget(job_id: str, body: budget.Reconciliation):
    budget.reconcile(context(), job_id, body)
    return budget.snapshot(context())


class ReviewRequest(BaseModel):
    notes: list[Note] | None = Field(default=None,max_length=100000)
    limit: int = Field(default=100,ge=1,le=500)
    audio_budget: int = Field(default=1000,ge=0,le=2000)


@router.post('/jobs/{job_id}/review')
def note_review(job_id: str, body: ReviewRequest):
    from server.review import review
    app,job,saved,_,_ = completed(job_id)
    notes = [n.model_dump() for n in body.notes] if body.notes is not None else saved
    if any(n['end']>job['duration']+.1 for n in notes):
        raise HTTPException(422,'音声区間を超えるノートがあります')
    return review(notes,job['result']['candidates'],app.DATA/'jobs'/job_id,body.limit,body.audio_budget,job['result'].get('stems',[]))


@router.post('/system/resources/plan')
def resource_plan(body: Options):
    import shutil
    from server.resources import plan,snapshot
    if body.backend!='local':
        return {'local':False,'notice':'外部GPUのメモリ状態は処理ワーカーで確認します。ローカルPCの見積もりは適用しません。'}
    return {'local':True,**plan(body.duration,body.model_dump(),snapshot(),shutil.disk_usage(context().DATA).free)}
