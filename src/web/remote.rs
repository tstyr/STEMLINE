//! Optional external GPU service.  There is no automatic fallback, and nothing that could be
//! charged is ever sent twice.
use super::{Error, budget};
use crate::{media, model::options::Options, store};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Map, Value, json};
use std::{io::Read, path::Path, time::Duration};

pub const ENDED: [&str; 4] = ["COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT"];
const TOKEN: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";

fn is_token(text: &str, limit: usize) -> bool {
    (1..=limit).contains(&text.len()) && text.chars().all(|c| TOKEN.contains(c))
}

/// Address and key of a provider, or why it cannot be used.
pub fn configuration(provider: &str) -> Result<(String, String)> {
    let env = |name: &str| std::env::var(name).unwrap_or_default();
    let (url, key) = match provider {
        "runpod" => {
            let (endpoint, key) = (env("STEMLINE_RUNPOD_ENDPOINT"), env("STEMLINE_RUNPOD_API_KEY"));
            ensure!(is_token(&endpoint, 100) && !key.is_empty(), "RunPodのエンドポイントIDとAPIキーを処理PCに設定してください");
            (format!("https://api.runpod.ai/v2/{endpoint}"), key)
        }
        "http" => {
            let (url, key) = (env("STEMLINE_GPU_URL").trim_end_matches('/').to_owned(), env("STEMLINE_GPU_API_KEY"));
            let plain = url.strip_prefix("https://").is_some_and(|rest| !host(&url).is_empty() && !rest.contains(['@', '?', '#']));
            ensure!(plain && !key.is_empty(), "GPU APIは認証付きHTTPSのURLとAPIキーを設定してください");
            (url, key)
        }
        _ => bail!("未対応のGPUサービスです"),
    };
    ensure!(env("STEMLINE_ENABLE_REMOTE") == "1", "外部GPUは無効です。処理PCでSTEMLINE_ENABLE_REMOTE=1を設定してください");
    Ok((url, key))
}
fn host(url: &str) -> &str {
    let rest = url.split_once("://").map_or("", |(_, rest)| rest).split('/').next().unwrap_or("");
    rest.rsplit_once(':').filter(|(_, port)| port.bytes().all(|b| b.is_ascii_digit())).map_or(rest, |(host, _)| host)
}
pub fn providers() -> Vec<Value> {
    [("runpod", "RunPod Serverless"), ("http", "自前GPU API")].into_iter().map(|(id, name)| {
        let destination = configuration(id).ok().map(|(url, _)| host(&url).to_owned());
        json!({"id": id, "name": name, "configured": destination.is_some(), "destination": destination})
    }).collect()
}

/// What is known about the submission of a job, if there was one.
pub fn state(folder: &Path) -> Result<Option<Value>> {
    store::read_optional(&folder.join("remote.json"))
}
fn save(folder: &Path, state: &Value) -> Result<()> {
    store::write_json(&folder.join("remote.json"), state)
}

struct Service {
    agent: ureq::Agent,
    url: String,
    key: String,
}
impl Service {
    fn new(provider: &str, limit: Duration) -> Result<Self> {
        let (url, key) = configuration(provider)?;
        let agent = ureq::Agent::config_builder().user_agent("STEMLINE").timeout_connect(Some(Duration::from_secs(10)))
            // Not for the whole request: audio can take minutes over a slow line, and must arrive once.
            .timeout_per_read(Some(limit)).timeout_per_write(Some(limit))
            .max_redirects(0).max_redirects_will_error(false).http_status_as_error(false).build().into();
        Ok(Self { agent, url, key })
    }
    fn call(&self, path: &str, body: Option<&[u8]>) -> Result<Value> {
        let (url, key) = (format!("{}{path}", self.url), format!("Bearer {}", self.key));
        let response = if path.starts_with("/status/") {
            self.agent.get(&url).header("Authorization", &key).call()
        } else {
            self.agent.post(&url).header("Authorization", &key).header("Content-Type", "application/json").send(body.unwrap_or_default())
        };
        let lost = || anyhow!("外部GPU APIとの通信に失敗しました。課金を伴う自動再送は行いません。");
        let mut response = response.map_err(|_| lost())?;
        ensure!(response.status().as_u16() < 300, "外部GPU APIがHTTP {}を返しました。サービス側を確認してください。", response.status().as_u16());
        let mut content = Vec::new();
        response.body_mut().with_config().limit(u64::MAX).reader().take(20_000_001).read_to_end(&mut content).map_err(|_| lost())?;
        ensure!(content.len() <= 20_000_000, "外部GPUの結果が上限を超えました");
        serde_json::from_slice(&content).map_err(|_| lost())
    }
    /// Ask the provider to stop, and believe only its confirmation.
    fn stop(&self, folder: &Path, state: &mut Value, doubt: &str) -> Result<()> {
        let answer = self.call(&format!("/cancel/{}", state["id"].as_str().unwrap_or("")), None)?;
        ensure!(answer["status"] == "CANCELLED", "{doubt}");
        state["status"] = "CANCELLED".into();
        save(folder, state)
    }
}

/// Stop a submitted job.  `false` means that nothing was submitted yet.
pub fn cancel(folder: &Path, provider: &str) -> Result<bool> {
    let Some(mut state) = state(folder)?.filter(|s| s["id"].as_str().is_some_and(|id| !id.is_empty())) else { return Ok(false) };
    let service = Service::new(provider, Duration::from_secs(10))?;
    ensure!(state["url"] == service.url, "送信時と接続先が違うため中止できません。サービス側で確認してください。");
    service.stop(folder, &mut state, "外部GPUの中止を確認できません。サービス側で確認してください。")?;
    Ok(true)
}

/// The job ended because the user cancelled it.
#[derive(Debug)]
pub struct Cancelled(pub &'static str);
impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Cancelled {}

/// Submit a job, or resume watching one that was submitted earlier, until it ends.
pub fn run(id: &str, options: &Value, emit: impl Fn(f64, &str), cancelled: impl Fn() -> bool) -> Result<Value> {
    let (folder, settings) = (store::folder(id), Options::stored(options));
    let service = Service::new(&settings.backend, Duration::from_secs(60))?;
    ensure!(settings.remote_consent, "音声・入力歌詞の外部送信と課金を許可していません");
    let mut state = match state(&folder)? {
        Some(state) => {
            ensure!(state["url"] == service.url, "送信時と接続先が変わっています。元の設定に戻してください。");
            ensure!(state["id"].as_str().is_some_and(|id| !id.is_empty()), "前回の送信が受理されたか不明です。サービス側で確認してください。二重送信は行いません。");
            state
        }
        None => submit(id, &folder, options, &settings, &service, &cancelled)?,
    };
    emit(0.05, "外部GPUに接続しています（再実行時は同じジョブを確認）");
    loop {
        if cancelled() {
            service.stop(&folder, &mut state, "外部GPUの中止を確認できません。サービス側で確認してください。")?;
            bail!(Cancelled("外部GPUで中止を確認しました"));
        }
        let status = service.call(&format!("/status/{}", state["id"].as_str().unwrap_or("")), None)?;
        let phase = status["status"].as_str().unwrap_or("").to_owned();
        state["status"] = status["status"].clone();
        state["execution_ms"] = status["executionTime"].clone();
        state["delay_ms"] = status["delayTime"].clone();
        let waited = (store::now() - state["submitted_at"].as_f64().unwrap_or_else(store::now)).max(0.);
        let seconds = state["execution_ms"].as_f64().map_or(waited, |ms| ms / 1000.);
        state["estimate_usd"] = if settings.remote_hourly_usd != 0. { (seconds * settings.remote_hourly_usd / 3600.).into() } else { Value::Null };
        save(&folder, &state)?;
        match &*phase {
            "COMPLETED" => {
                let output = &status["output"];
                ensure!(output["protocol"] == "stemline-v1" && output["result"].is_object(), "STEMLINE対応ワーカーではない、または結果形式が不正です。");
                let mut result = output["result"].clone();
                result["remote"] = json!({"provider": settings.backend, "job_id": state["id"], "destination": host(&service.url)});
                result["stems"] = json!([]);
                return Ok(result);
            }
            "FAILED" | "CANCELLED" | "TIMED_OUT" => bail!("外部GPUジョブが{phase}で終了しました。新規課金を伴う再送は自動で行いません。"),
            "IN_QUEUE" | "IN_PROGRESS" => (),
            _ => bail!("外部GPUの状態を確認できません。サービス側を確認してください。"),
        }
        if waited >= settings.remote_max_seconds as f64 {
            service.stop(&folder, &mut state, "待機上限に達しましたが中止を確認できません。サービス側で停止してください。")?;
            bail!("設定した待機上限に達したため外部GPUで中止しました");
        }
        emit(0.1, if phase == "IN_QUEUE" { "外部GPUの起動待ち" } else { "外部GPUで解析中" });
        std::thread::sleep(Duration::from_secs(2));
    }
}

fn submit(id: &str, folder: &Path, options: &Value, settings: &Options, service: &Service, cancelled: &impl Fn() -> bool) -> Result<Value> {
    use base64::Engine;
    let audio = media::flac(&folder.join("audio.wav"))?;
    let mut sent: Map<String, Value> = options.as_object().cloned().unwrap_or_default();
    sent.retain(|name, _| !["remote_consent", "backend", "realign", "retranscribe", "restored"].contains(&&**name));
    sent.insert("device".into(), "auto".into());
    let payload = json!({"input": {"protocol": "stemline-v1", "audio_flac_base64": base64::engine::general_purpose::STANDARD.encode(audio), "options": sent}}).to_string();
    ensure!(payload.len() <= 9_000_000, "外部GPU用の音源が大きすぎます。区間を短くしてください（送信は行っていません）。");
    if cancelled() {
        bail!(Cancelled("外部GPUへの送信前に中止しました"));
    }
    budget::authorize(id, settings).map_err(|Error { detail, .. }| anyhow!("{}", detail.as_str().unwrap_or("予算を確認できません")))?;
    // Saved before sending: a lost answer must never lead to a second charge.
    let submitted = store::now();
    save(folder, &json!({"url": service.url, "provider": settings.backend, "submission_started": true, "submitted_at": submitted}))?;
    let answer = service.call("/run", Some(payload.as_bytes()))?;
    let remote = answer["id"].as_str().filter(|id| is_token(id, 200)).ok_or_else(|| anyhow!("外部GPUのジョブIDを取得できません。サービス側で確認してください。"))?;
    let status = answer["status"].as_str().unwrap_or("IN_QUEUE");
    let state = json!({"url": service.url, "provider": settings.backend, "id": remote, "status": status, "submitted_at": submitted});
    save(folder, &state)?;
    Ok(state)
}
