//! Read-only setup checks.  No login, model download or network configuration changes.
use super::{Reply, answer, blocking, jobs, remote};
use crate::{engine::resources::free_disk, karaoke, media, models, paths, process, scores};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Duration};

pub fn port() -> u16 {
    std::env::var("STEMLINE_PORT").ok().and_then(|p| p.parse().ok()).filter(|p| *p != 0).unwrap_or(8765)
}

struct Tailscale {
    checked: bool,
    logged_in: bool,
    serving: bool,
}
fn tailscale() -> Tailscale {
    let name = if cfg!(windows) { "tailscale.exe" } else { "tailscale" };
    let search = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).map(|p| p.join(name)).collect::<Vec<_>>()).unwrap_or_default();
    let installed = std::env::var_os("ProgramFiles").map(|p| PathBuf::from(p).join("Tailscale").join(name));
    let Some(program) = search.into_iter().chain(installed).find(|p| p.is_file()) else { return Tailscale { checked: true, logged_in: false, serving: false } };
    let read = |args: &[&str]| -> Result<Value> {
        let (status, out, _) = process::output(process::command(&program).args(args), Duration::from_secs(8))?;
        ensure!(status.success(), "status unavailable");
        serde_json::from_slice(&out).context("status unavailable")
    };
    // Only a proxy to our own port counts, not other services of the network.
    fn serves(value: &Value, targets: &[String]) -> bool {
        match value {
            Value::Object(map) => map.get("Proxy").and_then(Value::as_str).is_some_and(|p| targets.iter().any(|t| t == p.trim_end_matches('/'))) || map.values().any(|v| serves(v, targets)),
            Value::Array(list) => list.iter().any(|v| serves(v, targets)),
            _ => false,
        }
    }
    let targets = ["127.0.0.1", "localhost", "[::1]"].map(|host| format!("http://{host}:{}", port()));
    match (read(&["status", "--json"]), read(&["serve", "status", "--json"])) {
        (Ok(state), Ok(serving)) => Tailscale { checked: true, logged_in: state["BackendState"] == "Running", serving: serves(&serving, &targets) },
        _ => Tailscale { checked: false, logged_in: false, serving: false },
    }
}

pub async fn checklist() -> Reply {
    blocking(|| {
        let (info, tailscale, port) = (jobs::probe(false), tailscale(), port());
        let free = (free_disk(&paths::data()).unwrap_or(0) as f64 / 2f64.powi(30) * 10.).round_ties_even() / 10.;
        let cached = models::notes_cached();
        let on = |name: &str| info[name] == true;
        let band: Vec<&str> = info["band_models"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        let ok = |holds: bool| if holds { "ok" } else { "attention" };
        let network = |holds: bool| if holds { "ok" } else if tailscale.checked { "attention" } else { "unknown" };
        let item = |id: &str, title: &str, status: &str, detail: String, action: &str, optional: bool| json!({"id": id, "title": title, "status": status, "detail": detail, "action": action, "optional": optional});
        let found = |holds: bool| if holds { "検出済み" } else { "未検出" };
        let gpu = format!("{}{}", info["gpu"].as_str().unwrap_or("CPU"), info["vram_gb"].as_f64().map_or(String::new(), |v| format!(" / {v:.1} GiB")));
        let (ffmpeg, font) = (media::ffmpeg().is_ok(), karaoke::font("gothic").is_some());
        let checks = [
            item("storage", "保存先の空き容量", ok(free >= 20.), format!("空き {free:.1} GiB。20 GiBは導入準備の目安です。"), "モデル・音源の保存先に空きを確保してください", false),
            item("engine", "採譜エンジン", ok(on("engine_ready")), "実行部品の検出です。実推論の成功は別途確認します。".into(), "処理PCで scripts/Install-Engine.ps1 を実行", false),
            item("separation", "音源分離", ok(on("demucs")), "標準のMIDI変換では、採譜前のstem分離に使用します。".into(), "処理PCで scripts/Install-Engine.ps1 を実行", false),
            item("lyrics", "歌詞エンジン", ok(on("lyrics")), "歌詞の抽出・同期に使用します。".into(), "scripts/Install-Engine.ps1 -WithLyrics を実行", false),
            item("login", "モデル取得のログイン情報", ok(on("hf_login")), "トークンの存在のみ。モデルへのアクセス権は未確認です。".into(), "Hugging Faceのモデル利用条件を確認し、処理PCで stemline.exe login を実行", false),
            item("models", "採譜モデルのローカル保存", ok(cached.iter().any(|(_, found)| *found)), cached.map(|(size, found)| format!("{size}: {}", if found { "保存あり" } else { "未検出" })).join(" / "),
                "初回の短い音源でモデルを取得して解析。別のキャッシュ先を使う場合はそちらを確認", false),
            item("band_models", "ドラム・ベースの専門モデル", ok(!band.is_empty()), format!("導入済み: {}。未導入でも通常の採譜は使えます。", if band.is_empty() { "なし".into() } else { band.join(" / ") }),
                "ライセンスを確認し scripts/Install-Engine.ps1 -WithBandModels を実行", true),
            item("gpu", "GPUの検出", ok(info["device"] == "cuda"), gpu, "短い音源で推論を確認。外部GPUを使う場合はローカルGPU不要", true),
            item("tailscale", "Tailscaleログイン", network(tailscale.logged_in), "ログイン状態の読み取りのみ。外出先端末との疎通は未確認です。".into(), "処理PCと利用端末を同じTailscaleネットワークに接続", false),
            item("serve", "Tailscale Serve", network(tailscale.serving), format!("127.0.0.1:{port}へのプロキシ設定を確認します。"), &format!("scripts/Connect-Tailscale.ps1 -Port {port} を実行し、スマホのモバイル回線から接続確認"), false),
            item("pdf", "楽譜PDFの変換", ok(scores::musescore().is_some()), "MuseScoreの検出です。MusicXML・MIDIの出力には不要です。".into(), "PDFを使う場合はMuseScore 4を導入", true),
            item("sleep", "電源・スリープと自動起動", "manual", "Webからは自動確認していません。".into(), "処理PCのスリープ設定を確認。必要なら scripts/Register-Startup.ps1 を実行", false),
            item("inference", "実際の解析・外出先からの操作", "manual", "このチェックリストはGPU推論・歌唱精度・外部接続の成功を保証しません。".into(), "30秒音源の解析、MIDI取得、歌詞同期を端末から確認", false),
            item("karaoke_video", "カラオケ動画", ok(ffmpeg && font), format!("FFmpeg {} / 日本語フォント {}。使用したエンコーダーは書き出し結果に表示します。", found(ffmpeg), found(font)), "FFmpegと日本語フォントの設定は docs/karaoke.md を参照", true),
            item("remote", "外部GPU API", ok(remote::providers().iter().any(|p| p["configured"] == true)), "設定の存在のみ。APIへの送信・課金を伴う接続試験は行いません。".into(), "docs/cloud-and-lyrics.md に従い処理PCで環境変数を設定", true),
        ];
        answer(json!({"checks": checks, "read_only": true, "inference_verified": false}))
    })
}
