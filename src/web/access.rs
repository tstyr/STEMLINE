//! Who may use the API.  Programs on this computer need no key; everyone else does, including
//! requests that reach the loopback address through a proxy such as Tailscale Serve.
use super::{Body, Error, Reply, answer, refuse};
use crate::{model::{Checked, Model, at_most}, store};
use axum::{extract::{ConnectInfo, Request}, http::{HeaderMap, HeaderValue, Method, StatusCode, header}, middleware::Next, response::{IntoResponse, Response}};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, net::{IpAddr, SocketAddr}, sync::Mutex};

const WEEK: f64 = 7. * 86400.;
static SESSIONS: Mutex<Option<HashMap<String, f64>>> = Mutex::new(None);
static ATTEMPTS: Mutex<Option<HashMap<String, Vec<f64>>>> = Mutex::new(None);

fn text<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or("")
}
fn loopback(address: IpAddr) -> bool {
    address.to_canonical().is_loopback()
}
/// Host name of the request without its port.
fn host(headers: &HeaderMap) -> &str {
    let host = text(headers, "host");
    match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    }
}
/// A proxy on this computer reports how the browser connected.
fn scheme(headers: &HeaderMap, peer: SocketAddr) -> &'static str {
    if loopback(peer.ip()) && text(headers, "x-forwarded-proto").trim() == "https" { "https" } else { "http" }
}
fn client(headers: &HeaderMap, peer: SocketAddr) -> String {
    let forwarded = text(headers, "x-forwarded-for").rsplit(',').map(str::trim).find(|a| !a.is_empty() && *a != "127.0.0.1");
    forwarded.filter(|_| loopback(peer.ip())).map_or_else(|| peer.ip().to_string(), str::to_owned)
}

/// Direct loopback access needs no key; proxies, remote hosts and other web sites do.
pub fn local(headers: &HeaderMap, peer: SocketAddr) -> bool {
    let proxied = ["forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto", "x-real-ip"].iter().any(|name| headers.contains_key(*name));
    let name = host(headers);
    !proxied && text(headers, "sec-fetch-site") != "cross-site" && loopback(peer.ip()) && (name.eq_ignore_ascii_case("localhost") || name.parse().is_ok_and(loopback))
}
fn session(headers: &HeaderMap) -> &str {
    text(headers, "cookie").split(';').filter_map(|c| c.trim().split_once('=')).find(|(name, _)| *name == "stemline_session").map_or("", |(_, value)| value)
}

pub async fn guard(ConnectInfo(peer): ConnectInfo<SocketAddr>, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let path = request.uri().path().to_owned();
    let api = path.starts_with("/api/");
    let safe = matches!(*request.method(), Method::GET | Method::HEAD | Method::OPTIONS);
    let origin = text(headers, "origin").trim_end_matches('/');
    let mut response = if !safe && !origin.is_empty() && origin != format!("{}://{}", scheme(headers, peer), text(headers, "host")) {
        return refuse(403, "接続元を確認できません。画面を開き直してください").into_response();
    } else if api && path != "/api/health" && path != "/api/session" && !local(headers, peer) && !known(session(headers)) {
        return refuse(401, "アクセスキーで接続してください").into_response();
    } else {
        next.run(request).await
    };
    let headers = response.headers_mut();
    for (name, value) in [
        ("x-content-type-options", "nosniff"), ("referrer-policy", "no-referrer"), ("x-frame-options", "DENY"),
        ("content-security-policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"),
    ] {
        headers.insert(name, HeaderValue::from_static(value));
    }
    if api {
        headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    }
    response
}
fn known(token: &str) -> bool {
    SESSIONS.lock().unwrap().as_ref().and_then(|s| s.get(token)).is_some_and(|expiry| *expiry >= store::now())
}

#[derive(Deserialize)]
pub struct Login {
    key: String,
}
impl Model for Login {
    fn check(&mut self) -> Checked {
        at_most(&self.key, 200, "key")
    }
}

pub async fn login(ConnectInfo(peer): ConnectInfo<SocketAddr>, headers: HeaderMap, Body(body): Body<Login>) -> Reply {
    let (now, client) = (store::now(), client(&headers, peer));
    let mut attempts = ATTEMPTS.lock().unwrap();
    let attempts = attempts.get_or_insert_default();
    attempts.retain(|_, times| { times.retain(|t| now - t < 300.); !times.is_empty() });
    if attempts.get(&client).is_some_and(|times| times.len() >= 10) {
        return Err(refuse(429, "少し時間をおいてから接続してください"));
    }
    // Comparing hashes takes the same time wherever the keys differ.
    if Sha256::digest(&body.key) != Sha256::digest(store::access_key()?) {
        attempts.entry(client).or_default().push(now);
        return Err(refuse(401, "アクセスキーが違います"));
    }
    attempts.remove(&client);
    let token = store::identifier() + &store::identifier();
    let mut sessions = SESSIONS.lock().unwrap();
    let sessions = sessions.get_or_insert_default();
    sessions.retain(|_, expiry| *expiry >= now);
    sessions.insert(token.clone(), now + WEEK);
    let secure = if scheme(&headers, peer) == "https" { "; Secure" } else { "" };
    cookie(&format!("stemline_session={token}; HttpOnly; Max-Age={WEEK}; Path=/; SameSite=strict{secure}"))
}
pub async fn logout(headers: HeaderMap) -> Reply {
    if let Some(sessions) = SESSIONS.lock().unwrap().as_mut() {
        sessions.remove(session(&headers));
    }
    cookie("stemline_session=\"\"; Max-Age=0; Path=/; SameSite=lax")
}
fn cookie(value: &str) -> Result<Response, Error> {
    let mut response = answer(json!({"ok": true}))?;
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(header::SET_COOKIE, HeaderValue::from_str(value).map_err(anyhow::Error::from)?);
    Ok(response)
}
