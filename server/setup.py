"""Read-only setup checks. No login, model download or network configuration changes."""
import json
import os
import shutil
import subprocess
from pathlib import Path

from fastapi import APIRouter

router = APIRouter(prefix="/api")


def context():
    from server import app
    return app


def server_port():
    value = int(os.environ.get("STEMLINE_PORT", "8765"))
    if not 1 <= value <= 65535:
        raise ValueError("STEMLINE_PORT must be between 1 and 65535")
    return value


def tailscale_checks():
    executable = shutil.which("tailscale")
    if not executable and os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", "C:/Program Files"))/"Tailscale"/"tailscale.exe"
        if candidate.is_file():
            executable = str(candidate)
    if not executable:
        return {"installed": False, "logged_in": False, "serving": False, "checked": True}
    def read(args):
        completed = subprocess.run([executable, *args], capture_output=True, timeout=8, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        if completed.returncode:
            raise ValueError("status unavailable")
        return json.loads(completed.stdout)
    try:
        state = read(["status", "--json"])
        serving = read(["serve", "status", "--json"])
        # Only report a configured proxy to our loopback port, not arbitrary tailnet services.
        def targets(value):
            if isinstance(value, dict):
                proxy = value.get("Proxy", "")
                port = server_port()
                if isinstance(proxy, str) and proxy.rstrip("/") in {f"http://127.0.0.1:{port}", f"http://localhost:{port}", f"http://[::1]:{port}"}:
                    return True
                return any(targets(child) for child in value.values())
            if isinstance(value, list):
                return any(targets(child) for child in value)
            return False
        return {"installed": True, "logged_in": state.get("BackendState") == "Running",
                "serving": targets(serving), "checked": True}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"installed": True, "logged_in": None, "serving": None, "checked": False}


def cached_models():
    from server.engine import model_source

    home = Path(os.environ.get("HF_HOME", str(Path.home()/".cache"/"huggingface")))
    root = Path(os.environ.get("HF_HUB_CACHE", str(home/"hub")))
    output = {}
    for size in ("small", "medium", "large"):
        snapshots = root/f"models--MuScriptor--muscriptor-{size}"/"snapshots"
        output[size] = any(path.is_file() for path in snapshots.glob("*/*.safetensors"))
    output["large"] = output["large"] or isinstance(model_source("large"), Path)
    return output


@router.get("/setup/checklist")
def checklist():
    from server.scores import find_musescore
    app = context()
    info = app.probe()
    tailscale = tailscale_checks()
    disk = shutil.disk_usage(app.DATA)
    free = round(disk.free/1024**3, 1)
    models = cached_models()
    def item(identifier, title, state, detail, action, optional=False):
        return dict(id=identifier, title=title, status=state, detail=detail, action=action, optional=optional)
    checks = [
        item("storage", "保存先の空き容量", "ok" if free >= 20 else "attention", f"空き {free} GiB。20 GiBは導入準備の目安です。", "モデル・音源の保存先に空きを確保してください"),
        item("engine", "採譜エンジン", "ok" if info.get("engine_ready") else "attention", "依存関係の検出です。実推論の成功は別途確認します。", "処理PCで scripts/Install-Engine.ps1 を実行"),
        item("separation", "音源分離", "ok" if info.get("demucs") else "attention", "標準のMIDI変換では、採譜前のstem分離に使用します。", "scripts/Install-Engine.ps1 -WithSeparation を実行"),
        item("lyrics", "歌詞エンジン", "ok" if info.get("lyrics") else "attention", "歌詞の抽出・同期に使用します。", "scripts/Install-Engine.ps1 -WithLyrics を実行"),
        item("login", "モデル取得のログイン情報", "ok" if info.get("hf_login") else "attention", "トークンの存在のみ。モデルへのアクセス権は未確認です。", "Hugging Faceのモデル利用条件を確認し、処理PCでログイン"),
        item("models", "採譜モデルのローカル保存", "ok" if any(models.values()) else "attention", " / ".join(f"{s}: {'保存あり' if found else '未検出'}" for s, found in models.items()), "初回の短い音源でモデルを取得して解析。別のキャッシュ先を使う場合はそちらを確認"),
        item("band_models", "ドラム・ベースの専門モデル", "ok" if info.get("band_models") else "attention",
             "導入済み: "+(" / ".join(info.get("band_models") or []) or "なし")+"。未導入でも通常の採譜は使えます。", "ライセンスを確認し scripts/Install-Engine.ps1 -WithBandModels を実行", True),
        item("gpu", "GPUの検出", "ok" if info.get("device") == "cuda" else "attention", (info.get("gpu") or "CPU")+(f" / {info['vram_gb']} GiB" if info.get("vram_gb") else ""), "scripts/Check-Gpu.py と短い音源で推論を確認。外部GPUを使う場合はローカルGPU不要", True),
        item("tailscale", "Tailscaleログイン", "ok" if tailscale["logged_in"] else "attention" if tailscale["checked"] else "unknown", "ログイン状態の読み取りのみ。外出先端末との疎通は未確認です。", "処理PCと利用端末を同じTailscaleネットワークに接続"),
        item("serve", "Tailscale Serve", "ok" if tailscale["serving"] else "attention" if tailscale["checked"] else "unknown", f"127.0.0.1:{server_port()}へのプロキシ設定を確認します。", f"scripts/Connect-Tailscale.ps1 -Port {server_port()} を実行し、スマホのモバイル回線から接続確認"),
        item("pdf", "楽譜PDFの変換", "ok" if find_musescore() else "attention", "MuseScoreの検出です。MusicXML・MIDIの出力には不要です。", "PDFを使う場合はMuseScore 4を導入", True),
        item("sleep", "電源・スリープと自動起動", "manual", "Webからは自動確認していません。", "処理PCのスリープ設定を確認。必要なら scripts/Register-Startup.ps1 を実行"),
        item("inference", "実際の解析・外出先からの操作", "manual", "このチェックリストはGPU推論・歌唱精度・外部接続の成功を保証しません。", "30秒音源の解析、MIDI取得、歌詞同期を端末から確認"),
    ]
    from server.karaoke_video import fftools, font_path
    try:
        ffmpeg = bool(fftools())
    except (OSError, RuntimeError):
        ffmpeg = False
    japanese_font = bool(font_path("gothic"))
    checks.append(item("karaoke_video", "カラオケ動画", "ok" if ffmpeg and japanese_font else "attention",
        f"FFmpeg {'検出済み' if ffmpeg else '未検出'} / 日本語フォント {'検出済み' if japanese_font else '未検出'}。使用したエンコーダーは書き出し結果に表示します。",
        "FFmpegと日本語フォントの設定は docs/karaoke.md を参照", True))
    providers = app.remote.available_providers()
    checks.append(item("remote", "外部GPU API", "ok" if any(p["configured"] for p in providers) else "attention",
        "設定の存在のみ。APIへの送信・課金を伴う接続試験は行いません。", "docs/cloud-and-lyrics.md に従い処理PCで環境変数を設定", True))
    return {"checks": checks, "read_only": True, "inference_verified": False}
