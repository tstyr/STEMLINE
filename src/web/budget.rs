//! Local reservations that stop new paid submissions.  They are not billing limits of a provider.
use super::{Body, Error, Reply, answer, blocking, refuse, remote};
use crate::{model::{Checked, Model, dump, lax, limit, options::Options, within}, store::{self, Job}};
use axum::{Router, extract::Path, routing::{get, post}};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    #[serde(deserialize_with = "lax")]
    enabled: bool,
    #[serde(deserialize_with = "lax")]
    monthly_usd: f64,
    #[serde(deserialize_with = "lax")]
    per_job_usd: f64,
    #[serde(deserialize_with = "lax")]
    max_remote_jobs: i64,
}
impl Default for Settings {
    fn default() -> Self {
        Self { enabled: false, monthly_usd: 10., per_job_usd: 1., max_remote_jobs: 1 }
    }
}
impl Model for Settings {
    fn check(&mut self) -> Checked {
        limit(self.monthly_usd > 0. && self.monthly_usd <= 10000., "monthly_usd")?;
        limit(self.per_job_usd > 0. && self.per_job_usd <= 1000., "per_job_usd")?;
        limit((1..=3).contains(&self.max_remote_jobs), "max_remote_jobs")
    }
}

/// `2026-12`, in UTC.
pub fn month(time: f64) -> String {
    let days = (time / 86400.).floor() as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let day = days.rem_euclid(146_097);
    let year = (day - day / 1460 + day / 36524 - day / 146_096) / 365;
    let index = (5 * (day - (365 * year + year / 4 - year / 100)) + 2) / 153;
    let month = if index < 10 { index + 3 } else { index - 9 };
    format!("{:04}-{month:02}", year + era * 400 + (month <= 2) as i64)
}

fn settings(db: &Connection) -> Result<Settings, Error> {
    let stored: Option<String> = db.query_row("SELECT settings FROM gpu_budget WHERE id=1", [], |r| r.get(0)).optional()?;
    Ok(stored.map(|s| serde_json::from_str(&s).map_err(anyhow::Error::from)).transpose()?.unwrap_or_default())
}

/// Reserved dollars of this month, unfinished remote jobs, and those with an unknown price.
fn totals(db: &Connection, exclude: Option<&str>) -> Result<(f64, i64, i64), Error> {
    let this_month = month(store::now());
    let table = |name: &str| -> Result<HashMap<String, (String, Option<f64>)>, Error> {
        let mut rows = db.prepare(&format!("SELECT job_id,month,amount FROM {name}"))?;
        Ok(rows.query_map([], |r| Ok((r.get(0)?, (r.get(1)?, r.get(2)?))))?.collect::<Result<_, _>>()?)
    };
    let (reservations, reconciliations) = (table("gpu_reservations")?, table("gpu_reconciliations")?);
    let (mut total, mut active, mut unknown) = (0., 0, 0);
    let mut rows = db.prepare("SELECT id,status,created,options FROM jobs")?;
    let mut rows = rows.query([])?;
    while let Some(row) = rows.next()? {
        let (id, status, created, options): (String, String, f64, String) = (row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?);
        let options: Value = serde_json::from_str(&options).map_err(anyhow::Error::from)?;
        if exclude == Some(&*id) || options["backend"].as_str().is_none_or(|b| b == "local") {
            continue;
        }
        let waiting = matches!(&*status, "queued" | "running");
        if let Some((recorded, amount)) = reconciliations.get(&id).filter(|_| !waiting) {
            total += if *recorded == this_month { amount.unwrap_or(0.) } else { 0. };
            continue;
        }
        let state = remote::state(&store::folder(&id)).unwrap_or(None).unwrap_or(Value::Null);
        let submitted = state["submission_started"] == true || state["id"].as_str().is_some_and(|s| !s.is_empty());
        // Local cancellation does not prove that the provider stopped or did not charge.
        let retained = submitted || waiting || status == "interrupted";
        let unresolved = submitted && !state["status"].as_str().is_some_and(|s| remote::ENDED.contains(&s));
        active += (waiting || unresolved) as i64;
        if retained {
            match reservations.get(&id) {
                Some((recorded, Some(amount))) => total += if *recorded == this_month { *amount } else { 0. },
                other => unknown += (unresolved || other.map_or_else(|| month(created), |r| r.0.clone()) == this_month) as i64,
            }
        }
    }
    Ok((total, active, unknown))
}

/// Set aside the price of the whole time limit of a remote job, or refuse the job.
pub fn reserve(db: &Connection, id: &str, options: &Options) -> Result<(), Error> {
    if options.is_local() {
        return Ok(());
    }
    let (config, (used, active, unknown)) = (settings(db)?, totals(db, Some(id))?);
    let amount = (options.remote_hourly_usd != 0.).then(|| options.remote_hourly_usd * options.remote_max_seconds as f64 / 3600.);
    if config.enabled {
        let Some(amount) = amount else { return Err(refuse(422, "予算管理中は外部GPUの時間単価を設定してください")) };
        if unknown > 0 {
            return Err(refuse(409, "確保額が不明な外部GPU解析があります。履歴とサービス側の状態を確認してください"));
        }
        if active >= config.max_remote_jobs {
            return Err(refuse(429, "外部GPUの同時受付上限です。未完了・停止未確認の解析を確認してください"));
        }
        if amount > config.per_job_usd + 1e-9 {
            return Err(refuse(422, "待機上限までの予算確保額が1件の上限を超えます。単価・待機上限を確認してください"));
        }
        if used + amount > config.monthly_usd + 1e-9 {
            return Err(refuse(422, "今月の外部GPU予算を超えるため、新規送信を停止しました"));
        }
    }
    db.execute("INSERT OR REPLACE INTO gpu_reservations VALUES (?,?,?,?)", params![id, month(store::now()), amount, store::now()])?;
    Ok(())
}

/// Add a job to the queue, which holds at most three.
pub fn enqueue(id: &str, name: &str, options: &Value, duration: f64, demo: bool) -> Result<(), Error> {
    let mut db = store::db()?;
    let change = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let waiting: i64 = change.query_row("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')", [], |r| r.get(0))?;
    if waiting >= 3 {
        return Err(refuse(429, "処理待ちが3件あります"));
    }
    reserve(&change, id, &Options::stored(options))?;
    change.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?)", params![id, name, store::now(), "queued", 0, "解析待ち", options.to_string(), duration, None::<String>, demo as i64])?;
    Ok(change.commit()?)
}
/// Recheck right before a new submission, as the month or the settings may have changed.
pub fn authorize(id: &str, options: &Options) -> Result<(), Error> {
    let mut db = store::db()?;
    let change = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    reserve(&change, id, options)?;
    Ok(change.commit()?)
}

fn snapshot() -> Reply {
    let db = store::db()?;
    let (config, (used, active, unknown)) = (settings(&db)?, totals(&db, None)?);
    let round = |v: f64| (v * 1e6).round_ties_even() / 1e6;
    answer(json!({"settings": dump(&config), "month": month(store::now()), "timezone": "UTC", "reserved_usd": round(used), "remaining_usd": round((config.monthly_usd - used).max(0.)),
        "active_remote_jobs": active, "unknown_reservations": unknown, "billing_verified": false,
        "note": "単価×待機上限秒数で予算を確保し、送信済み分は当月中保持します。概算であり、起動・保存料等を含む実請求の上限ではありません。"}))
}

#[derive(Deserialize)]
struct Reconciliation {
    #[serde(deserialize_with = "lax")]
    amount_usd: f64,
    #[serde(default, deserialize_with = "lax")]
    provider_stopped_confirmed: bool,
}
impl Model for Reconciliation {
    fn check(&mut self) -> Checked {
        within(self.amount_usd, 0. ..=10000., "amount_usd")
    }
}
fn reconcile(id: &str, value: &Reconciliation) -> Result<(), Error> {
    let job = Job::load(id)?.ok_or_else(super::missing)?;
    if job.is_local() || matches!(&*job.status, "running" | "queued") {
        return Err(refuse(409, "実行・待機中ではない外部GPU解析を選択してください"));
    }
    if !value.provider_stopped_confirmed {
        return Err(refuse(422, "サービス側で処理の終了・停止と料金を確認してください"));
    }
    let db = store::db()?;
    let recorded: Option<String> = db.query_row("SELECT month FROM gpu_reservations WHERE job_id=?", [id], |r| r.get(0)).optional()?;
    db.execute("INSERT OR REPLACE INTO gpu_reconciliations VALUES (?,?,?,?)", params![id, recorded.unwrap_or_else(|| month(job.created)), value.amount_usd, store::now()])?;
    Ok(())
}

pub fn routes() -> Router {
    Router::new()
        .route("/api/providers/budget", get(|| async { blocking(snapshot) }).put(|Body(value): Body<Settings>| async move {
            blocking(|| {
                store::db()?.execute("INSERT OR REPLACE INTO gpu_budget VALUES (1,?)", [dump(&value).to_string()])?;
                snapshot()
            })
        }))
        .route("/api/providers/budget/{id}/reconcile", post(|Path(id): Path<String>, Body(value): Body<Reconciliation>| async move {
            blocking(|| { reconcile(&id, &value)?; snapshot() })
        }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn months() {
        for (time, expected) in [(0., "1970-01"), (951_782_400., "2000-02"), (951_868_800., "2000-03"), (1_798_761_599., "2026-12"), (1_798_761_600., "2027-01")] {
            assert_eq!(super::month(time), expected);
        }
    }
}
