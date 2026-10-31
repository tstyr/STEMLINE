import json

import httpx
import numpy as np
import pytest
import soundfile as sf

from server import remote


@pytest.fixture
def remote_job(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMLINE_ENABLE_REMOTE", "1")
    monkeypatch.setenv("STEMLINE_RUNPOD_ENDPOINT", "test-endpoint")
    monkeypatch.setenv("STEMLINE_RUNPOD_API_KEY", "secret-never-returned-to-browser")
    sf.write(tmp_path / "audio.wav", np.zeros((4410, 2)), 44100, subtype="PCM_16")
    options = {"backend": "runpod", "remote_consent": True, "task": "both", "device": "cpu", "lyrics_text": "user supplied"}
    return tmp_path, options


def test_submit_poll_and_compact_result(remote_job):
    directory, options = remote_job
    calls = []
    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/run"):
            payload = json.loads(request.content)["input"]
            assert payload["protocol"] == "stemline-v1"
            assert payload["options"]["device"] == "auto"
            assert "remote_consent" not in payload["options"]
            assert "secret-never-returned-to-browser" not in request.content.decode()
            return httpx.Response(200, json={"id": "remote-123", "status": "IN_QUEUE"})
        return httpx.Response(200, json={"status": "COMPLETED", "output": {"protocol": "stemline-v1", "result": {"candidates": {"direct": {"notes": []}}}}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = remote.run(directory, options, lambda **kwargs: None, client=client, sleep=lambda _: None)
    assert len(calls) == 2 and result["remote"]["job_id"] == "remote-123"
    assert result["stems"] == []
    assert "secret" not in json.dumps(remote.available_providers())


def test_restart_resumes_existing_remote_job_without_new_post(remote_job):
    directory, options = remote_job
    remote.write_state(directory, {"id": "already-submitted", "url": "https://api.runpod.ai/v2/test-endpoint"})
    def handler(request):
        assert request.method == "GET"
        return httpx.Response(200, json={"status": "COMPLETED", "output": {"protocol": "stemline-v1", "result": {}}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        remote.run(directory, options, lambda **kwargs: None, client=client)


def test_uncertain_submit_is_not_retried_and_error_hides_api_key(remote_job):
    directory, options = remote_job
    calls = []
    def handler(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("secret-never-returned-to-browser", request=request)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(remote.RemoteError) as first:
            remote.run(directory, options, lambda **kwargs: None, client=client)
        with pytest.raises(remote.RemoteError):
            remote.run(directory, options, lambda **kwargs: None, client=client)
    assert calls == ["POST"]
    assert "secret-never-returned-to-browser" not in str(first.value)
    assert not remote.read_state(directory).get("id")


def test_external_job_requires_explicit_consent(remote_job, connected):
    directory, options = remote_job
    options["remote_consent"] = False
    with pytest.raises(remote.RemoteError):
        remote.run(directory, options, lambda **kwargs: None)
    response = connected.post("/api/jobs", files={"file": ("a.wav", b"invalid")}, data={"options": json.dumps(options)})
    assert response.status_code == 422
    assert not (directory / "remote.json").exists()


def test_plain_http_or_url_credentials_are_not_accepted(monkeypatch):
    monkeypatch.setenv("STEMLINE_ENABLE_REMOTE", "1")
    monkeypatch.setenv("STEMLINE_GPU_API_KEY", "secret")
    for url in ["http://gpu.example", "https://key@gpu.example", "https://gpu.example?token=secret"]:
        monkeypatch.setenv("STEMLINE_GPU_URL", url)
        with pytest.raises(remote.RemoteError):
            remote.configuration("http")


def test_cancel_of_resumed_remote_job_reaches_provider(remote_job):
    directory, options = remote_job
    remote.write_state(directory, {"id": "running-job", "url": "https://api.runpod.ai/v2/test-endpoint"})
    calls = []
    stopped = [False]
    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "GET":
            return httpx.Response(200, json={"status": "IN_PROGRESS"})
        assert request.url.path.endswith("/cancel/running-job")
        return httpx.Response(200, json={"status": "CANCELLED"})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(remote.RemoteCancelled):
            remote.run(directory, options, lambda **kwargs: None, cancelled=lambda: stopped[0],
                       client=client, sleep=lambda _: stopped.__setitem__(0, True))
    assert [method for method, path in calls] == ["GET", "POST"]


def test_oversized_inline_audio_is_rejected_before_api_submission(remote_job, monkeypatch):
    directory, options = remote_job
    monkeypatch.setattr(sf, "write", lambda buffer, *args, **kwargs: buffer.write(b"x" * 6_800_000))
    def handler(request):
        pytest.fail("Oversized input must never be sent or charged")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(remote.RemoteError, match="大きすぎ"):
            remote.run(directory, options, lambda **kwargs: None, client=client)
    assert not (directory / "remote.json").exists()


def test_remote_disabled_by_default(connected, monkeypatch):
    monkeypatch.delenv("STEMLINE_ENABLE_REMOTE", raising=False)
    monkeypatch.setenv("STEMLINE_RUNPOD_ENDPOINT", "test-endpoint")
    monkeypatch.setenv("STEMLINE_RUNPOD_API_KEY", "never-send-this-key-to-browser")
    assert not any(item["configured"] for item in remote.available_providers())
    response = connected.post("/api/jobs", files={"file": ("a.wav", b"invalid")},
                              data={"options": '{"backend":"runpod","remote_consent":true}'})
    assert response.status_code == 503
    assert "never-send-this-key-to-browser" not in response.text


def test_generic_gpu_worker_authenticates_and_bounds_requests(monkeypatch):
    from fastapi.testclient import TestClient
    from cloud.http_worker import app
    monkeypatch.setenv("STEMLINE_WORKER_API_KEY", "k" * 32)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 401
        response = client.get("/health", headers={"Authorization": "Bearer " + "k" * 32})
        assert response.status_code == 200 and response.json()["protocol"] == "stemline-v1"
        response = client.post("/run", json={}, headers={"Authorization": "Bearer " + "k" * 32})
        assert response.status_code == 200
