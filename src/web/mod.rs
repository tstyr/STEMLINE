//! The local web server: routes, access control and the conventions shared by all handlers.
//!
//! Handlers are `async` only to receive the request.  Their work is synchronous and wrapped in
//! [`blocking`], which keeps the server responsive.
mod access;
mod budget;
mod demos;
mod exports;
pub mod jobs;
pub mod karaoke;
mod patches;
mod projects;
mod queue;
pub mod remote;
pub mod runs;
mod setup;
mod studio;
mod tones;

use crate::{media, model::{Invalid, Model}, paths, store};
use anyhow::{Context, Result};
use axum::{
    Router, body::Body as Bytes, extract::{FromRequest, Multipart, Request, multipart::Field},
    http::{HeaderValue, StatusCode, header}, response::{IntoResponse, Response}, routing::{any, get, post, put},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{collections::HashMap, fs::File, io::{Seek, Write}, path::Path};
pub use setup::port;
use tower::ServiceExt;
use tower_http::services::{ServeDir, ServeFile};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// An answer that is not a success.  `detail` is shown to the user if it is text.
#[derive(Debug)]
pub struct Error {
    pub status: u16,
    pub detail: Value,
}
pub type Reply = std::result::Result<Response, Error>;

/// `return Err(refuse(409, "…"))`
pub fn refuse(status: u16, detail: impl Into<String>) -> Error {
    Error { status, detail: Value::String(detail.into()) }
}
pub fn missing() -> Error {
    refuse(404, "解析が見つかりません")
}
impl From<anyhow::Error> for Error {
    fn from(error: anyhow::Error) -> Self {
        eprintln!("処理に失敗しました: {error:?}");
        refuse(500, "Internal Server Error")
    }
}
impl From<rusqlite::Error> for Error {
    fn from(error: rusqlite::Error) -> Self {
        anyhow::Error::from(error).into()
    }
}
impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        anyhow::Error::from(error).into()
    }
}
/// The request itself is malformed, in the form FastAPI reported it.
impl From<Invalid> for Error {
    fn from(error: Invalid) -> Self {
        let kind = if matches!(error, Invalid::Rule(_)) { "value_error" } else { "type_error" };
        Self { status: 422, detail: json!([{"type": kind, "loc": ["body"], "msg": error.to_string()}]) }
    }
}
impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (StatusCode::from_u16(self.status).unwrap(), axum::Json(json!({"detail": self.detail}))).into_response()
    }
}

pub fn blocking<T>(work: impl FnOnce() -> T) -> T {
    tokio::task::block_in_place(work)
}
pub fn answer(value: impl Serialize) -> Reply {
    Ok(axum::Json(value).into_response())
}
pub fn created(value: impl Serialize) -> Reply {
    Ok((StatusCode::CREATED, axum::Json(value)).into_response())
}
/// Generated content that the browser saves under `name`.
pub fn attachment(content: impl Into<Bytes>, media: &str, name: &str) -> Reply {
    let mut response = Response::new(content.into());
    response.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_str(media).context("content type")?);
    response.headers_mut().insert(header::CONTENT_DISPOSITION, HeaderValue::from_str(&format!("attachment; filename=\"{name}\"")).context("file name")?);
    Ok(response)
}
/// A file from disk with support for partial requests; `name` makes it a download.
pub async fn file(path: &Path, media: &str, name: Option<&str>, request: Request) -> Reply {
    if !path.is_file() {
        return Err(refuse(404, "Not Found"));
    }
    let mime = media.parse().map_err(|_| anyhow::anyhow!("content type"))?;
    let mut response = ServeFile::new_with_mime(path, &mime).oneshot(request).await.unwrap_or_else(|e| match e {}).into_response();
    if let Some(name) = name {
        response.headers_mut().insert(header::CONTENT_DISPOSITION, HeaderValue::from_str(&format!("attachment; filename=\"{name}\"")).context("file name")?);
    }
    Ok(response)
}

/// A validated JSON body.
pub struct Body<T>(pub T);
impl<T: Model, S: Send + Sync> FromRequest<S> for Body<T> {
    type Rejection = Error;
    async fn from_request(request: Request, _: &S) -> std::result::Result<Self, Error> {
        // Anyone who reaches the server can send a login.
        let limit = if request.uri().path() == "/api/session" { 4096 } else { 256 << 20 };
        let bytes = axum::body::to_bytes(request.into_body(), limit).await.map_err(|_| refuse(413, "送信内容が大きすぎます"))?;
        let value: Value = serde_json::from_slice(&bytes).map_err(|e| Invalid::Shape(e.to_string()))?;
        Ok(Self(crate::model::parse(value)?))
    }
}
/// As [`Body`], but the request may have none.
pub struct MaybeBody<T>(pub Option<T>);
impl<T: Model, S: Send + Sync> FromRequest<S> for MaybeBody<T> {
    type Rejection = Error;
    async fn from_request(request: Request, _: &S) -> std::result::Result<Self, Error> {
        let bytes = axum::body::to_bytes(request.into_body(), 1 << 20).await.map_err(|_| refuse(413, "送信内容が大きすぎます"))?;
        if bytes.iter().all(u8::is_ascii_whitespace) || &*bytes == b"null" {
            return Ok(Self(None));
        }
        let value: Value = serde_json::from_slice(&bytes).map_err(|e| Invalid::Shape(e.to_string()))?;
        Ok(Self(Some(crate::model::parse(value)?)))
    }
}

/// A file sent by the browser, deleted when dropped.
pub struct Upload {
    pub name: String,
    pub file: tempfile::NamedTempFile,
}
/// Fields of a form; files larger than `limit` are refused with `message`.
pub struct Form {
    pub fields: HashMap<String, String>,
    pub files: HashMap<String, Upload>,
}
impl Form {
    pub async fn read(mut parts: Multipart, limit: u64, message: &str) -> std::result::Result<Self, Error> {
        let broken = |e: axum::extract::multipart::MultipartError| refuse(400, e.body_text());
        let mut form = Self { fields: HashMap::new(), files: HashMap::new() };
        while let Some(mut field) = parts.next_field().await.map_err(broken)? {
            let Some(key) = field.name().map(str::to_owned) else { continue };
            if let Some(name) = field.file_name().map(str::to_owned) {
                let mut file = tempfile::Builder::new().prefix("stemline-upload-").tempfile_in(paths::data())?;
                let mut size = 0;
                while let Some(chunk) = field.chunk().await.map_err(broken)? {
                    size += chunk.len() as u64;
                    if size > limit {
                        return Err(refuse(413, message));
                    }
                    blocking(|| file.write_all(&chunk))?;
                }
                file.flush()?;
                file.rewind()?;
                form.files.insert(key, Upload { name, file });
            } else {
                form.fields.insert(key, text(field).await?);
            }
        }
        Ok(form)
    }
    pub fn take(&mut self, key: &str) -> std::result::Result<Upload, Error> {
        self.files.remove(key).ok_or_else(|| Invalid::Shape(format!("{key}: ファイルがありません")).into())
    }
}
async fn text(mut field: Field<'_>) -> std::result::Result<String, Error> {
    let mut out = Vec::new();
    while let Some(chunk) = field.chunk().await.map_err(|e| refuse(400, e.body_text()))? {
        out.extend(chunk);
        if out.len() > 1 << 20 {
            return Err(refuse(413, "送信内容が大きすぎます"));
        }
    }
    String::from_utf8(out).map_err(|_| refuse(400, "文字コードが不正です"))
}

/// ZIP archive in memory.
pub struct Archive(zip::ZipWriter<std::io::Cursor<Vec<u8>>>);
impl Archive {
    pub fn new() -> Self {
        Self(zip::ZipWriter::new(Default::default()))
    }
    pub fn add(&mut self, name: &str, content: &[u8]) -> Result<()> {
        self.0.start_file(name, zip::write::SimpleFileOptions::default())?;
        Ok(self.0.write_all(content)?)
    }
    pub fn add_file(&mut self, name: &str, path: &Path) -> Result<()> {
        self.0.start_file(name, zip::write::SimpleFileOptions::default())?;
        std::io::copy(&mut File::open(path)?, &mut self.0)?;
        Ok(())
    }
    pub fn finish(self) -> Result<Vec<u8>> {
        Ok(self.0.finish()?.into_inner())
    }
}

fn routes() -> Router {
    Router::new()
        .route("/api/health", get(|| async { answer(json!({"status": "ok", "name": "STEMLINE", "version": VERSION})) }))
        .route("/api/session", post(access::login).delete(access::logout))
        .route("/api/system", get(jobs::system))
        .route("/api/system/probe", post(|| async { blocking(|| answer(jobs::probe(true))) }))
        .route("/api/audio/metadata", post(media::metadata))
        .route("/api/jobs", get(jobs::list).post(jobs::create))
        .route("/api/jobs/{id}", get(jobs::show))
        .route("/api/jobs/{id}/cancel", post(jobs::cancel))
        .route("/api/jobs/{id}/retry", post(jobs::retry))
        .route("/api/jobs/{id}/notes", put(jobs::edit))
        .route("/api/jobs/{id}/lyrics", put(jobs::edit_lyrics))
        .route("/api/jobs/{id}/lyrics/download", get(jobs::download_lyrics))
        .route("/api/jobs/{id}/audio", get(jobs::audio))
        .route("/api/jobs/{id}/download", get(jobs::download))
        .route("/api/demo", post(jobs::demo))
        .route("/api/setup/checklist", get(setup::checklist))
        .merge(budget::routes())
        .merge(karaoke::routes())
        .merge(tones::routes())
        .merge(demos::routes())
        .merge(exports::routes())
        .merge(studio::routes())
        .merge(patches::routes())
        .merge(projects::routes())
        .fallback_service(ServeDir::new(paths::root().join("web")).fallback(any(async || refuse(404, "Not Found"))))
        .layer(axum::extract::DefaultBodyLimit::disable())
        .layer(axum::middleware::from_fn(access::guard))
}

/// Serve on this computer until interrupted.
pub fn serve(port: u16) -> Result<()> {
    tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await.with_context(|| format!("ポート {port} を使えません"))?;
        // Only now, since another server may be working in this folder.
        store::prepare()?;
        store::db()?.execute("UPDATE jobs SET status='interrupted', stage='サーバー再起動で中断しました。再実行できます' WHERE status='running'", [])?;
        let worker = std::thread::spawn(queue::run);
        println!("STEMLINE: http://{}", listener.local_addr()?);
        let app = routes().into_make_service_with_connect_info::<std::net::SocketAddr>();
        // Paused players keep their connections open, so nobody waits for them.
        tokio::select! {
            result = axum::serve(listener, app).into_future() => result?,
            _ = tokio::signal::ctrl_c() => (),
        }
        queue::shutdown();
        runs::shutdown();
        let _ = worker.join();
        Ok(())
    })
}
