"""Local reservations prevent new submissions; they are not provider billing limits."""
import json
import time
from datetime import datetime, timezone

from fastapi import HTTPException
from pydantic import BaseModel, Field


class BudgetSettings(BaseModel):
    enabled: bool = False
    monthly_usd: float = Field(default=10, gt=0, le=10000, allow_inf_nan=False)
    per_job_usd: float = Field(default=1, gt=0, le=1000, allow_inf_nan=False)
    max_remote_jobs: int = Field(default=1, ge=1, le=3)


def month():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def initialize(conn):
    conn.execute("CREATE TABLE IF NOT EXISTS gpu_budget (id INTEGER PRIMARY KEY CHECK(id=1), settings TEXT)")
    conn.execute("""CREATE TABLE IF NOT EXISTS gpu_reservations (
        job_id TEXT PRIMARY KEY, month TEXT, amount REAL, created REAL)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS gpu_reconciliations (
        job_id TEXT PRIMARY KEY, month TEXT, amount REAL, created REAL)""")


def settings(conn):
    initialize(conn)
    row = conn.execute("SELECT settings FROM gpu_budget WHERE id=1").fetchone()
    return BudgetSettings.model_validate_json(row[0]) if row else BudgetSettings()


def save_settings(app, value):
    with app.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        initialize(conn)
        conn.execute("INSERT OR REPLACE INTO gpu_budget VALUES (1,?)", (value.model_dump_json(),))


def totals(app, conn, exclude=None):
    initialize(conn)
    total, active, unknown = 0., 0, 0
    reservations = {r["job_id"]: dict(r) for r in conn.execute("SELECT * FROM gpu_reservations")}
    reconciliations = {r["job_id"]: dict(r) for r in conn.execute("SELECT * FROM gpu_reconciliations")}
    for row in conn.execute("SELECT id,status,created,options FROM jobs"):
        if row["id"] == exclude:
            continue
        opts = json.loads(row["options"])
        if opts.get("backend", "local") == "local":
            continue
        reservation = reservations.get(row["id"])
        reconciliation = reconciliations.get(row["id"])
        if reconciliation and row["status"] not in {"queued", "running"}:
            if reconciliation["month"] == month():
                total += reconciliation["amount"]
            continue
        state = app.remote.read_state(app.DATA/"jobs"/row["id"]) or {}
        submitted = bool(state.get("submission_started") or state.get("id"))
        # Local cancellation does not prove that the provider stopped or did not charge.
        retained = submitted or row["status"] in {"queued", "running", "interrupted"}
        unresolved = submitted and state.get("status") not in {"COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"}
        if row["status"] in {"queued", "running"} or unresolved:
            active += 1
        if retained:
            if not reservation or reservation["amount"] is None:
                recorded_month = reservation["month"] if reservation else datetime.fromtimestamp(row["created"], timezone.utc).strftime("%Y-%m")
                if unresolved or recorded_month == month():
                    unknown += 1
            elif reservation["month"] == month():
                total += reservation["amount"]
    return total, active, unknown


def reserve(app, conn, job_id, options):
    if options.get("backend", "local") == "local":
        return
    config = settings(conn)
    used, active, unknown = totals(app, conn, exclude=job_id)
    rate = options.get("remote_hourly_usd", 0)
    # Reserve the entire configured time limit, rather than the optimistic estimate.
    amount = rate*options.get("remote_max_seconds", 3600)/3600 if rate else None
    if config.enabled:
        if amount is None:
            raise HTTPException(422, "予算管理中は外部GPUの時間単価を設定してください")
        if unknown:
            raise HTTPException(409, "確保額が不明な外部GPU解析があります。履歴とサービス側の状態を確認してください")
        if active >= config.max_remote_jobs:
            raise HTTPException(429, "外部GPUの同時受付上限です。未完了・停止未確認の解析を確認してください")
        if amount > config.per_job_usd + 1e-9:
            raise HTTPException(422, "待機上限までの予算確保額が1件の上限を超えます。単価・待機上限を確認してください")
        if used + amount > config.monthly_usd + 1e-9:
            raise HTTPException(422, "今月の外部GPU予算を超えるため、新規送信を停止しました")
    conn.execute("INSERT OR REPLACE INTO gpu_reservations VALUES (?,?,?,?)", (job_id, month(), amount, time.time()))


def enqueue(app, job_id, name, options, duration, demo=0):
    with app.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        count = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
        if count >= 3:
            raise HTTPException(429, "処理待ちが3件あります")
        reserve(app, conn, job_id, options)
        conn.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)", (job_id, name, time.time(),
                     "queued", 0, "解析待ち", json.dumps(options), duration, None, demo))


def authorize_submission(app, job_id, options):
    """Recheck immediately before a new POST, including month rollover or changed settings."""
    with app.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        reserve(app, conn, job_id, options)


def snapshot(app):
    with app.db() as conn:
        config = settings(conn)
        used, active, unknown = totals(app, conn)
    return {"settings": config.model_dump(), "month": month(), "timezone": "UTC",
            "reserved_usd": round(used, 6), "remaining_usd": round(max(0, config.monthly_usd-used), 6),
            "active_remote_jobs": active, "unknown_reservations": unknown,
            "billing_verified": False,
            "note": "単価×待機上限秒数で予算を確保し、送信済み分は当月中保持します。概算であり、起動・保存料等を含む実請求の上限ではありません。"}


class Reconciliation(BaseModel):
    amount_usd: float = Field(ge=0, le=10000, allow_inf_nan=False)
    provider_stopped_confirmed: bool = False


def reconcile(app, job_id, value):
    job = app.get_job(job_id)
    if job["options"].get("backend", "local") == "local" or job["status"] in {"running", "queued"}:
        raise HTTPException(409, "実行・待機中ではない外部GPU解析を選択してください")
    if not value.provider_stopped_confirmed:
        raise HTTPException(422, "サービス側で処理の終了・停止と料金を確認してください")
    with app.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        initialize(conn)
        row = conn.execute("SELECT month FROM gpu_reservations WHERE job_id=?", (job_id,)).fetchone()
        recorded_month = row["month"] if row else datetime.fromtimestamp(job["created"], timezone.utc).strftime("%Y-%m")
        conn.execute("INSERT OR REPLACE INTO gpu_reconciliations VALUES (?,?,?,?)", (job_id, recorded_month, value.amount_usd, time.time()))
