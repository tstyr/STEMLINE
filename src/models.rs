//! Model files: where they are, how large they are, and where their authors publish them.
//!
//! Nothing is redistributed.  Files are fetched from the original locations, checked against
//! their published size and SHA-256, and kept in the data folder or the Hugging Face cache.
use crate::{install::{Download, digest, fetch}, paths};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::Serialize;
use serde_json::Value;
use std::{env, fs, path::{Path, PathBuf}, time::Duration};

fn home() -> PathBuf {
    env::home_dir().unwrap_or_default()
}

/// Weights of the separation networks, in the order of the sources they are tuned for.
const SEPARATION: [(&str, &[Download]); 3] = [
    ("htdemucs", &[demucs("955717e8-8726e21a.th", "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th", 84141911, "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4")]),
    ("htdemucs_6s", &[demucs("5c90dfd2-34c22ccb.th", "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/5c90dfd2-34c22ccb.th", 54996327, "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd")]),
    ("htdemucs_ft", &[
        demucs("f7e0c4bc-ba3fe64a.th", "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/f7e0c4bc-ba3fe64a.th", 84141271, "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066"),
        demucs("d12395a8-e57c48e6.th", "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/d12395a8-e57c48e6.th", 84141271, "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6"),
        demucs("92cfc3b6-ef3bcb9c.th", "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/92cfc3b6-ef3bcb9c.th", 84141271, "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2"),
        demucs("04573f0d-f3cf25b2.th", "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/04573f0d-f3cf25b2.th", 84141271, "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49"),
    ]),
];
const fn demucs(name: &'static str, url: &'static str, size: u64, sha256: &'static str) -> Download {
    Download { name, url, size, sha256, licence: "MIT（Demucs / Meta Platforms）" }
}

/// Models that transcribe a single instrument, by separated part.
pub const BAND: [(&str, Download); 2] = [
    ("drums", Download {
        name: "adtof-frame-rnn.data", size: 5419973, licence: "CC BY-NC-SA 4.0（非営利・継承） / ADTOF / Zehren et al.",
        url: "https://raw.githubusercontent.com/MZehren/ADTOF/b3968fb332f69b65ee07c089fc62f436503755db/adtof/models/Frame_RNN_adtofAll_0.data-00000-of-00001",
        sha256: "ff611129cb4a4d30722a54251e893341a58a016a40c419ab1e3786fc77a04779",
    }),
    ("bass", Download {
        name: "hfmt-filobass.pth", size: 98882013, licence: "MIT / hf_midi_transcription / Riley & Dixon",
        url: "https://huggingface.co/xavriley/midi-transcription-models/resolve/b7bec65a2b860aca72856b0feef58b5df407b777/filobass_20000_iterations.pth",
        sha256: "cbc792a1b6b6002a73ee0a433c0fe5e097ee728034fe2ea70b24bd06b5026e84",
    }),
];

/// Pitch tracker for the melody line of karaoke videos.
const PITCH: Download = Download {
    name: "rmvpe.onnx", size: 185845903, licence: "MIT / RMVPE / Scicom-intl",
    url: "https://huggingface.co/Scicom-intl/rmvpe-onnx/resolve/df25b8a1296f183d0bd8ddabeb616f0dcbf26d54/rmvpe.onnx",
    sha256: "648e1a7bf3795f39498841d35c2a100ab4997c045e7d5ed555b02aef0f3dfa32",
};

/// Lyrics models, published by OpenAI.
const LYRICS: [Download; 5] = [
    whisper("tiny.pt", "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt", 75572083, "65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9"),
    whisper("base.pt", "https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt", 145262807, "ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e"),
    whisper("small.pt", "https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt", 483617219, "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794"),
    whisper("medium.pt", "https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt", 1528008539, "345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1"),
    whisper("large-v3.pt", "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v3.pt", 3087371615, "e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb"),
];
const fn whisper(name: &'static str, url: &'static str, size: u64, sha256: &'static str) -> Download {
    Download { name, url, size, sha256, licence: "MIT（Whisper / OpenAI）" }
}

/// Weights of a lyrics model in the cache that Whisper uses itself, fetched on first use.
pub fn lyrics(size: &str, mut report: impl FnMut(&str) -> Result<()>) -> Result<PathBuf> {
    let file = LYRICS.iter().find(|f| f.name.strip_suffix(".pt") == Some(size)).context("未対応の歌詞モデルです")?;
    let path = env::var_os("XDG_CACHE_HOME").map_or_else(|| home().join(".cache"), PathBuf::from).join("whisper").join(file.name);
    if !complete(&path, file) {
        fetch(file, &path, percent("歌詞モデルを取得しています", &mut report))?;
    }
    Ok(path)
}

/// Report a download in steps of 5 %.
fn percent(stage: &str, report: &mut impl FnMut(&str) -> Result<()>) -> impl FnMut(u64, u64) -> Result<()> {
    let mut shown = u64::MAX;
    move |done, total| {
        let percent = done * 100 / total.max(1);
        if percent / 5 == shown / 5 {
            return Ok(());
        }
        shown = percent;
        report(&format!("{stage} · {percent}%"))
    }
}

/// Weights of a separation model, fetched on first use.  Files that an earlier Python
/// installation left in the PyTorch cache are used where they are.
pub fn separation(model: &str, mut report: impl FnMut(&str) -> Result<()>) -> Result<Vec<PathBuf>> {
    let (_, files) = SEPARATION.iter().find(|(name, _)| *name == model).context("未対応の分離モデルです")?;
    let own = paths::data().join("models").join("separation");
    let torch = env::var_os("TORCH_HOME").map_or_else(|| home().join(".cache/torch"), PathBuf::from).join("hub/checkpoints");
    files.iter().map(|file| {
        if let Some(path) = [&own, &torch].into_iter().map(|f| f.join(file.name)).find(|p| complete(p, file)) {
            return Ok(path);
        }
        let path = own.join(file.name);
        fetch(file, &path, percent("分離モデルを取得しています", &mut report))?;
        Ok(path)
    }).collect()
}
fn complete(path: &Path, file: &Download) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == file.size)
}

fn band_path(file: &Download) -> PathBuf {
    paths::data().join("models").join("band").join(file.name)
}
/// Instrument models whose file is present with the published size.
pub fn band_installed() -> Vec<&'static str> {
    let mut names: Vec<_> = BAND.iter().filter(|(_, file)| complete(&band_path(file), file)).map(|(name, _)| *name).collect();
    names.sort_unstable();
    names
}
/// Path of an instrument model after a full hash check.
pub fn band(name: &str) -> Result<PathBuf> {
    let file = &BAND.iter().find(|(n, _)| *n == name).context("未対応の専門モデルです")?.1;
    let path = band_path(file);
    ensure!(digest(&path).is_ok_and(|found| found == file.sha256), "楽器専門モデル {name} が壊れているか未導入です。scripts/Install-Engine.ps1 -WithBandModels を再実行してください");
    Ok(path)
}
pub fn install_band(report: &mut dyn FnMut(&str)) -> Result<()> {
    BAND.iter().try_for_each(|(_, file)| install(file, &band_path(file), None, report))
}
/// Fetch the pitch tracker, or take it from a copy that the user already has.
pub fn install_pitch(copy: Option<&Path>, report: &mut dyn FnMut(&str)) -> Result<()> {
    install(&PITCH, &pitch_path(), copy, report)
}
fn install(file: &Download, path: &Path, copy: Option<&Path>, report: &mut dyn FnMut(&str)) -> Result<()> {
    if digest(path).is_ok_and(|found| found == file.sha256) {
        report(&format!("{}: 導入済み", file.name));
        return Ok(());
    }
    if let Some(copy) = copy {
        ensure!(digest(copy)? == file.sha256, "{} のハッシュが公開値と一致しません", copy.display());
        fs::create_dir_all(path.parent().context("保存先が不正です")?)?;
        fs::copy(copy, path)?;
    } else {
        report(&format!("{}: {} / {:.0} MB\n  {}", file.name, file.licence, file.size as f64 / 1e6, file.url));
        fetch(file, path, |_, _| Ok(()))?;
    }
    report(&format!("{}: SHA-256を確認して保存しました", file.name));
    Ok(())
}

/// In `STEMLINE_RMVPE_HOME`, or where the Python version kept it.
pub fn pitch_path() -> PathBuf {
    env::var_os("STEMLINE_RMVPE_HOME").map_or_else(|| paths::data().join("rmvpe"), PathBuf::from).join(PITCH.name)
}

/// A size of the note model that the user has put into the data folder.
pub fn local_notes(size: &str) -> Option<PathBuf> {
    Some(paths::data().join(format!("models/muscriptor-{size}.safetensors"))).filter(|p| p.is_file())
}
/// The user has to accept the terms of a model before it can be fetched.
#[derive(Debug)]
pub struct Refused(String);
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Refused {}

/// Hugging Face cache, shared with other programs.
pub mod hub {
    use super::*;

    const SITE: &str = "https://huggingface.co";

    fn root() -> PathBuf {
        env::var_os("HF_HOME").map_or_else(|| home().join(".cache/huggingface"), PathBuf::from)
    }
    fn folder(repository: &str) -> PathBuf {
        env::var_os("HF_HUB_CACHE").map_or_else(|| root().join("hub"), PathBuf::from).join(format!("models--{}", repository.replace('/', "--")))
    }
    fn token_path() -> PathBuf {
        env::var_os("HF_TOKEN_PATH").map_or_else(|| root().join("token"), PathBuf::from)
    }
    /// Token of [`login`] or of `hf auth login`.  It is only ever sent to Hugging Face.
    fn token() -> Option<String> {
        let clean = |text: String| Some(text.trim().to_owned()).filter(|t| !t.is_empty());
        ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"].into_iter().find_map(|name| env::var(name).ok().and_then(clean)).or_else(|| fs::read_to_string(token_path()).ok().and_then(clean))
    }
    /// `stemline login`: ask for a token and keep it where all programs of Hugging Face do.
    pub fn login() -> Result<()> {
        println!("https://huggingface.co/settings/tokens で作成した読み取り（Read）用トークンを貼り付けて Enter を押してください。画面には表示されません。");
        let token = crate::process::secret()?;
        ensure!(!token.is_empty() && token.bytes().all(|b| b.is_ascii_graphic()), "トークンが入力されていません");
        let response = agent(0).get(format!("{SITE}/api/whoami-v2")).header("Authorization", format!("Bearer {token}")).call().map_err(|e| anyhow!("Hugging Faceに接続できません: {e}"))?;
        ensure!(response.status().is_success(), "Hugging Faceがこのトークンを受け付けませんでした（HTTP {}）", response.status().as_u16());
        fs::create_dir_all(root())?;
        fs::write(token_path(), token)?;
        println!("ログイン情報を保存しました: {}", token_path().display());
        Ok(())
    }
    pub fn logged_in() -> bool {
        token().is_some()
    }
    /// A file of the current revision, or of any other one that is complete.
    pub fn cached(repository: &str, file: &str) -> Option<PathBuf> {
        let folder = folder(repository);
        let current = fs::read_to_string(folder.join("refs/main")).ok().map(|r| folder.join("snapshots").join(r.trim()).join(file));
        let others = fs::read_dir(folder.join("snapshots")).into_iter().flatten().flatten().map(|e| e.path().join(file));
        current.into_iter().chain(others).find(|p| p.is_file())
    }
    fn agent(redirects: u32) -> ureq::Agent {
        ureq::Agent::config_builder().user_agent("STEMLINE").timeout_connect(Some(Duration::from_secs(15))).timeout_recv_response(Some(Duration::from_secs(60)))
            .max_redirects(redirects).max_redirects_will_error(false).http_status_as_error(false).build().into()
    }

    /// Fetch a file with the user's own access rights and keep it where other programs find it.
    pub fn fetch(repository: &str, file: &str, mut report: impl FnMut(u64, u64) -> Result<()>) -> Result<PathBuf> {
        use sha2::{Digest, Sha256};
        use std::io::{Read, Write};
        if let Some(path) = cached(repository, file) {
            return Ok(path);
        }
        ensure!(!env::var("HF_HUB_OFFLINE").is_ok_and(|v| matches!(&*v, "1" | "true" | "True")), "モデル {repository} が保存されていません（オフライン設定です）");
        let url = format!("{SITE}/{repository}/resolve/main/{file}");
        let lost = |e: ureq::Error| anyhow!("Hugging Faceに接続できません: {e}");
        // The first answer names revision and hash, and redirects to a signed address elsewhere.
        // Redirects are followed by hand so that the token stays with Hugging Face.
        let ask = |url: &str, token: Option<String>| {
            let mut request = agent(0).get(url);
            if let Some(token) = token {
                request = request.header("Authorization", format!("Bearer {token}"));
            }
            request.call().map_err(lost)
        };
        let mut response = ask(&url, token())?;
        let header = |response: &ureq::http::Response<ureq::Body>, name: &str| response.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_owned);
        if matches!(response.status().as_u16(), 401 | 403 | 404) {
            bail!(Refused(format!("{repository} の取得権限がありません。Hugging Faceで利用条件を確認し、処理PCでログインしてください。")));
        }
        let revision = header(&response, "x-repo-commit").filter(|r| r.len() == 40 && r.bytes().all(|b| b.is_ascii_hexdigit())).context("モデルの版を確認できません")?;
        let expected = header(&response, "x-linked-etag").map(|t| t.trim_matches('"').to_owned()).filter(|t| t.len() == 64);
        for _ in 0..4 {
            if !response.status().is_redirection() {
                break;
            }
            let target = header(&response, "location").context("モデルの場所を確認できません")?;
            let (target, own) = if target.starts_with('/') { (format!("{SITE}{target}"), true) } else { (target.clone(), target.starts_with(&format!("{SITE}/"))) };
            ensure!(target.starts_with("https://"), "モデルの場所を確認できません");
            response = ask(&target, token().filter(|_| own))?;
        }
        ensure!(response.status().is_success(), "モデル {repository} を取得できません（HTTP {}）", response.status().as_u16());
        let total = response.body().content_length().unwrap_or(0);
        let path = folder(repository).join("snapshots").join(&revision).join(file);
        fs::create_dir_all(path.parent().context("保存先が不正です")?)?;
        let partial = path.with_added_extension(format!("{}.part", std::process::id()));
        let result = (|| {
            let (mut output, mut hash, mut done, mut block) = (fs::File::create(&partial)?, Sha256::new(), 0, vec![0; 1 << 20]);
            let mut source = response.body_mut().with_config().limit(u64::MAX).reader();
            loop {
                let count = source.read(&mut block).context("モデルの取得が途中で切れました")?;
                if count == 0 {
                    break;
                }
                output.write_all(&block[..count])?;
                hash.update(&block[..count]);
                done += count as u64;
                report(done, total)?;
            }
            output.sync_all()?;
            ensure!((total == 0 || done == total) && expected.is_none_or(|e| e == crate::install::hex(&hash.finalize())), "モデルのハッシュが公開値と一致しません。ファイルは使用しません");
            fs::rename(&partial, &path)?;
            let refs = folder(repository).join("refs");
            fs::create_dir_all(&refs)?;
            Ok(fs::write(refs.join("main"), &revision)?)
        })();
        if result.is_err() {
            let _ = fs::remove_file(&partial);
        }
        result.map(|()| path)
    }
}

const NOTES: &str = "model.safetensors";
fn note_repository(size: &str) -> String {
    format!("MuScriptor/muscriptor-{size}")
}
/// Whether each size of the note model is on this computer.
pub fn notes_cached() -> [(&'static str, bool); 3] {
    ["small", "medium", "large"].map(|size| (size, local_notes(size).is_some() || hub::cached(&note_repository(size), NOTES).is_some()))
}
/// Weights of the note model.  The user must have accepted its terms on Hugging Face.
pub fn notes(size: &str, report: impl FnMut(u64, u64) -> Result<()>) -> Result<PathBuf> {
    if let Some(path) = local_notes(size) {
        return Ok(path);
    }
    hub::fetch(&note_repository(size), NOTES, report)
}

/// Identity of a weights file for cache keys, without reading gigabytes.
#[derive(Serialize)]
pub struct Stamp {
    size: u64,
    modified: u64,
}
pub fn stamp(path: &Path) -> Result<Value> {
    let file = fs::metadata(path)?;
    let modified = file.modified()?.duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
    Ok(serde_json::to_value(Stamp { size: file.len(), modified })?)
}
