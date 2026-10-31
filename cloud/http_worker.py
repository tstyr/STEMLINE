"""Same run/status/cancel contract on any private GPU host behind HTTPS."""
import os
import secrets
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from cloud.runpod_worker import handle

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
POOL = ThreadPoolExecutor(max_workers=1)
LOCK = threading.Lock()
JOBS = {}


@app.middleware("http")
async def authorize(request: Request, call_next):
    key = os.environ.get("STEMLINE_WORKER_API_KEY", "")
    expected = "Bearer " + key
    if len(key) < 24 or not secrets.compare_digest(request.headers.get("authorization", "").encode("utf-8"), expected.encode("utf-8")):
        return JSONResponse({"detail": "Unauthorized or worker key not configured"}, status_code=401)
    size = 0
    body = bytearray()
    async for chunk in request.stream():
        size += len(chunk)
        if size > 9_000_000:
            return JSONResponse({"detail": "Payload too large"}, status_code=413)
        body.extend(chunk)
    request._body = bytes(body)
    return await call_next(request)


def execute(job_id, payload):
    with LOCK:
        job = JOBS[job_id]
        if job["status"] == "CANCELLED":
            return
        job["status"] = "IN_PROGRESS"
    def remember(process):
        with LOCK:
            job["process"] = process
            if job["status"] == "CANCELLED":
                process.terminate()
    try:
        output = handle(payload, on_process=remember, cancelled=lambda: job["status"] == "CANCELLED")
        with LOCK:
            if job["status"] != "CANCELLED":
                job.update(status="COMPLETED", output=output)
    except Exception:
        with LOCK:
            if job["status"] != "CANCELLED":
                job.update(status="FAILED", error="Worker inference failed; inspect configuration")
    finally:
        with LOCK:
            job.pop("process", None)
            job["finished"] = time.time()


@app.get("/health")
def health():
    return {"protocol": "stemline-v1"}


@app.post("/run")
def submit(payload: dict):
    with LOCK:
        for key in list(JOBS):
            if JOBS[key].get("finished", float("inf")) < time.time() - 3600:
                JOBS.pop(key)
        if sum(j["status"] in {"IN_QUEUE", "IN_PROGRESS"} for j in JOBS.values()) >= 3:
            return JSONResponse({"detail": "Queue full"}, status_code=429)
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {"id": job_id, "status": "IN_QUEUE"}
    POOL.submit(execute, job_id, payload)
    return {"id": job_id, "status": "IN_QUEUE"}


@app.get("/status/{job_id}")
def status(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse({"detail": "Not found or expired"}, status_code=404)
        return {k: v for k, v in job.items() if k != "process"}


@app.post("/cancel/{job_id}")
def cancel(job_id: str):
    with LOCK:
        job = JOBS.get(job_id)
        if not job:
            return JSONResponse({"detail": "Not found"}, status_code=404)
        if job["status"] in {"IN_QUEUE", "IN_PROGRESS"}:
            job.update(status="CANCELLED", finished=time.time())
            process = job.get("process")
            if process and process.poll() is None:
                process.terminate()
    return {"id": job_id, "status": job["status"]}
