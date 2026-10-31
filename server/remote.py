"""Optional GPU provider adapter. No automatic fallback or charge-producing retries."""
import base64
import io
import json
import os
import re
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx


class RemoteError(RuntimeError):
    pass


class RemoteCancelled(RemoteError):
    pass


def configuration(provider):
    if provider == "runpod":
        endpoint = os.environ.get("STEMLINE_RUNPOD_ENDPOINT", "")
        key = os.environ.get("STEMLINE_RUNPOD_API_KEY", "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", endpoint) or not key:
            raise RemoteError("RunPodのエンドポイントIDとAPIキーを処理PCに設定してください")
        url = "https://api.runpod.ai/v2/" + endpoint
    elif provider == "http":
        url = os.environ.get("STEMLINE_GPU_URL", "").rstrip("/")
        key = os.environ.get("STEMLINE_GPU_API_KEY", "")
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or not key:
            raise RemoteError("GPU APIは認証付きHTTPSのURLとAPIキーを設定してください")
    else:
        raise RemoteError("未対応のGPUサービスです")
    if os.environ.get("STEMLINE_ENABLE_REMOTE") != "1":
        raise RemoteError("外部GPUは無効です。処理PCでSTEMLINE_ENABLE_REMOTE=1を設定してください")
    return url, key


def available_providers():
    results = []
    for provider, name in [("runpod", "RunPod Serverless"), ("http", "自前GPU API")]:
        try:
            url, _ = configuration(provider)
            results.append(dict(id=provider, name=name, configured=True, destination=urlsplit(url).hostname))
        except RemoteError:
            results.append(dict(id=provider, name=name, configured=False, destination=None))
    return results


def read_state(directory):
    path = directory / "remote.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_state(directory, data):
    path = directory / "remote.json"
    temporary = path.with_name(".remote-"+uuid.uuid4().hex+".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def request(client, method, url, **kwargs):
    try:
        with client.stream(method, url, **kwargs) as response:
            if response.status_code >= 300:
                raise RemoteError(f"外部GPU APIがHTTP {response.status_code}を返しました。サービス側を確認してください。")
            body = bytearray()
            for block in response.iter_bytes():
                body.extend(block)
                if len(body) > 20_000_000:
                    raise RemoteError("外部GPUの結果が上限を超えました")
            return json.loads(body)
    except (httpx.HTTPError, ValueError) as error:
        raise RemoteError("外部GPU APIとの通信に失敗しました。課金を伴う自動再送は行いません。") from None


def cancel(directory: Path, provider: str):
    state = read_state(directory)
    if not state or not state.get("id"):
        return False
    url, key = configuration(provider)
    if state.get("url") != url:
        raise RemoteError("送信時と接続先が違うため中止できません。サービス側で確認してください。")
    with httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=10, follow_redirects=False) as client:
        response = request(client, "POST", f"{url}/cancel/{state['id']}")
        if response.get("status") != "CANCELLED":
            raise RemoteError("外部GPUの中止を確認できません。サービス側で確認してください。")
    state["status"] = "CANCELLED"
    write_state(directory, state)
    return True


def run(directory: Path, options: dict, emit, cancelled=lambda: False, client=None, sleep=time.sleep, before_submit=lambda: None):
    url, key = configuration(options["backend"])
    if not options.get("remote_consent"):
        raise RemoteError("音声・入力歌詞の外部送信と課金を許可していません")
    own_client = client is None
    client = client or httpx.Client(headers={"Authorization": f"Bearer {key}"},
                                   timeout=httpx.Timeout(60, connect=10), follow_redirects=False)
    try:
        state = read_state(directory)
        if state and state.get("url") != url:
            raise RemoteError("送信時と接続先が変わっています。元の設定に戻してください。")
        if state and not state.get("id"):
            raise RemoteError("前回の送信が受理されたか不明です。サービス側で確認してください。二重送信は行いません。")
        if not state:
            import soundfile as sf
            audio, rate = sf.read(directory / "audio.wav", dtype="int16", always_2d=True)
            buffer = io.BytesIO()
            sf.write(buffer, audio, rate, format="FLAC", subtype="PCM_16")
            remote_options = {k: v for k, v in options.items() if k not in {"remote_consent", "backend", "realign", "retranscribe", "restored"}}
            remote_options["device"] = "auto"
            payload = json.dumps({"input": {"protocol": "stemline-v1", "audio_flac_base64": base64.b64encode(buffer.getvalue()).decode(),
                                             "options": remote_options}}, ensure_ascii=False).encode("utf-8")
            if len(payload) > 9_000_000:
                raise RemoteError("外部GPU用の音源が大きすぎます。区間を短くしてください（送信は行っていません）。")
            if cancelled():
                raise RemoteCancelled("外部GPUへの送信前に中止しました")
            before_submit()
            # Persist before POST: an ambiguous timeout must never result in an automatic second charge.
            submitted_at = time.time()
            write_state(directory, {"url": url, "provider": options["backend"], "submission_started": True, "submitted_at": submitted_at})
            submitted = request(client, "POST", f"{url}/run", content=payload, headers={"Content-Type": "application/json"})
            job_id = submitted.get("id", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,200}", job_id):
                raise RemoteError("外部GPUのジョブIDを取得できません。サービス側で確認してください。")
            state = {"url": url, "provider": options["backend"], "id": job_id, "status": submitted.get("status", "IN_QUEUE"), "submitted_at": submitted_at}
            write_state(directory, state)
        emit(progress=.05, stage="外部GPUに接続しています（再実行時は同じジョブを確認）")
        while True:
            if cancelled():
                response = request(client, "POST", f"{url}/cancel/{state['id']}")
                if response.get("status") != "CANCELLED":
                    raise RemoteError("外部GPUの中止を確認できません。サービス側で確認してください。")
                state["status"] = "CANCELLED"
                write_state(directory, state)
                raise RemoteCancelled("外部GPUで中止を確認しました")
            status = request(client, "GET", f"{url}/status/{state['id']}")
            phase = status.get("status")
            state["status"] = phase
            state["execution_ms"] = status.get("executionTime")
            state["delay_ms"] = status.get("delayTime")
            rate = options.get("remote_hourly_usd", 0)
            seconds = (state["execution_ms"]/1000) if isinstance(state.get("execution_ms"), (int, float)) else max(0, time.time()-state.get("submitted_at", time.time()))
            state["estimate_usd"] = seconds*rate/3600 if rate else None
            write_state(directory, state)
            if phase == "COMPLETED":
                output = status.get("output")
                if not isinstance(output, dict) or output.get("protocol") != "stemline-v1" or not isinstance(output.get("result"), dict):
                    raise RemoteError("STEMLINE対応ワーカーではない、または結果形式が不正です。")
                result = output["result"]
                result["remote"] = {"provider": options["backend"], "job_id": state["id"], "destination": urlsplit(url).hostname}
                result["stems"] = []
                return result
            if phase in {"FAILED", "CANCELLED", "TIMED_OUT"}:
                raise RemoteError(f"外部GPUジョブが{phase}で終了しました。新規課金を伴う再送は自動で行いません。")
            if phase not in {"IN_QUEUE", "IN_PROGRESS"}:
                raise RemoteError("外部GPUの状態を確認できません。サービス側を確認してください。")
            if time.time()-state.get("submitted_at", time.time()) >= options.get("remote_max_seconds", 3600):
                response = request(client, "POST", f"{url}/cancel/{state['id']}")
                if response.get("status") != "CANCELLED":
                    raise RemoteError("待機上限に達しましたが中止を確認できません。サービス側で停止してください。")
                state["status"] = "CANCELLED"
                write_state(directory, state)
                raise RemoteError("設定した待機上限に達したため外部GPUで中止しました")
            emit(progress=.1, stage="外部GPUの起動待ち" if phase == "IN_QUEUE" else "外部GPUで解析中")
            sleep(2)
    finally:
        if own_client:
            client.close()
