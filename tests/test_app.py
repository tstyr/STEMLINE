import io
import wave
import zipfile

import mido
import pytest
from fastapi.testclient import TestClient


def test_private_data_requires_login_and_health_discloses_no_credentials(client):
    assert client.get("/api/health").json() == {"status": "ok", "name": "STEMLINE", "version": "0.4.0"}
    for path in ["/api/jobs", "/api/system", "/api/jobs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/audio", "/api/providers/budget", "/api/setup/checklist", "/api/jobs/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/project"]:
        assert client.get(path).status_code == 401
    assert client.post("/api/session", json={"key": "invalid"}).status_code == 401
    assert client.post("/api/session", json={"key": "間違ったキー"}).status_code == 401


@pytest.mark.parametrize('host,peer', [('127.0.0.1','127.0.0.1'),('localhost','127.0.0.1'),('[::1]','::1')])
def test_direct_local_access_needs_no_key(server, monkeypatch, host, peer):
    monkeypatch.setattr(server,'probe',lambda:{'engine_ready':True})
    with TestClient(server.app,base_url='http://'+host,client=(peer,12345)) as local:
        assert local.get('/api/jobs').status_code==200
        assert local.get('/api/system').json()['local_access'] is True
        assert local.post('/api/demo',headers={'origin':'http://'+host}).status_code==201
        assert local.post('/api/demo',headers={'origin':'https://untrusted.example'}).status_code==403
        assert local.get('/api/jobs',headers={'sec-fetch-site':'cross-site'}).status_code==401


@pytest.mark.parametrize('header,value', [('x-forwarded-for','127.0.0.1'),('forwarded','for=127.0.0.1'),
    ('x-forwarded-host','localhost'),('x-forwarded-proto','http'),('x-real-ip','127.0.0.1')])
def test_proxy_headers_cannot_enable_local_keyless_access(server,header,value):
    with TestClient(server.app,base_url='http://127.0.0.1',client=('127.0.0.1',12345)) as proxy:
        assert proxy.get('/api/jobs',headers={header:value}).status_code==401


@pytest.mark.parametrize('host,peer', [('127.0.0.1','192.168.1.20'),('127.0.0.1','100.64.0.2'),
    ('stemline.example','127.0.0.1'),('127.0.0.1.evil.example','127.0.0.1')])
def test_remote_clients_and_nonlocal_hosts_still_need_key(server,host,peer):
    with TestClient(server.app,base_url='http://'+host,client=(peer,12345)) as remote:
        assert remote.get('/api/jobs').status_code==401


def test_cookie_and_cross_origin_protection(connected, server):
    response = connected.post("/api/demo", headers={"Origin": "https://untrusted.example"})
    assert response.status_code == 403
    response = connected.post("/api/demo", headers={"Origin": "http://testserver"})
    assert response.status_code == 201
    cookie = connected.post("/api/session", json={"key": server.ACCESS_KEY}).headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie


def test_demo_edit_persists_and_bundle_contains_instrument_midis(connected):
    job_id = connected.post("/api/demo").json()["id"]
    job = connected.get("/api/jobs/" + job_id).json()
    assert job["demo"] == 1 and job["result"]["model"] == "none"
    notes = job["result"]["candidates"]["direct"]["notes"]
    notes[0]["pitch"] = 61
    response = connected.put(f"/api/jobs/{job_id}/notes", json={"notes": notes, "bpm": 93})
    assert response.status_code == 200
    assert connected.get(f"/api/jobs/{job_id}").json()["edited"]["notes"][0]["pitch"] == 61
    bundle = connected.get(f"/api/jobs/{job_id}/download?bundle=true")
    with zipfile.ZipFile(io.BytesIO(bundle.content)) as archive:
        assert {"all.mid", "acoustic_piano.mid", "electric_bass.mid", "notes.json", "provenance.json"} <= set(archive.namelist())
        midi = mido.MidiFile(file=io.BytesIO(archive.read("all.mid")))
        assert sum(message.type == "note_on" and message.velocity > 0 for track in midi.tracks for message in track) == len(notes)
        assert any(message.type == "set_tempo" and message.tempo == mido.bpm2tempo(93) for track in midi.tracks for message in track)
    audio = connected.get(f"/api/jobs/{job_id}/audio", headers={"Range": "bytes=0-43"})
    assert audio.status_code == 206 and audio.content.startswith(b"RIFF")


def test_edit_validation_rejects_bad_notes(connected):
    job_id = connected.post("/api/demo").json()["id"]
    base = {"instrument": "acoustic_piano", "pitch": 60, "start": 0.5, "end": 1}
    for patch in [{"pitch": 128}, {"end": 0.1}, {"instrument": "../../outside"}, {"end": 100}]:
        response = connected.put(f"/api/jobs/{job_id}/notes", json={"notes": [{**base, **patch}]})
        assert response.status_code == 422


def test_running_job_exposes_recent_roll_at_chunk_offset(connected, server):
    from server.live_roll import write_live_roll

    job_id = connected.post("/api/demo").json()["id"]
    directory = server.DATA/"jobs"/job_id
    source = [{"instrument": "acoustic_piano", "pitch": 60, "start": 1, "end": 4}]*650
    write_live_roll(directory, "採譜 · 区間 2/2", 55, 58, source)
    server.update(job_id, status="running", duration=58)
    record = connected.get(f"/api/jobs/{job_id}").json()
    assert len(record["live_roll"]["notes"]) == 640
    assert record["live_roll"]["notes"][0] == {"instrument": "acoustic_piano", "pitch": 60, "start": 56, "end": 58}
    assert source[0]["start"] == 1
    server.update(job_id, status="done")
    assert "live_roll" not in connected.get(f"/api/jobs/{job_id}").json()


def test_missing_engine_reports_unavailable_instead_of_fake_success(connected, server, monkeypatch):
    monkeypatch.setattr(server, "probe", lambda: {"engine_ready": False})
    response = connected.post("/api/jobs", files={"file": ("song.wav", b"RIFF", "audio/wav")},
                              data={"options": '{"model":"small"}'})
    assert response.status_code == 503
    assert "未導入" in response.json()["detail"]


def test_done_job_cannot_be_retried_and_logout_revokes_session(connected):
    job_id = connected.post("/api/demo").json()["id"]
    assert connected.post(f"/api/jobs/{job_id}/retry").status_code == 409
    assert connected.get("/api/jobs/invalid").status_code == 404
    assert connected.delete("/api/session").status_code == 200
    assert connected.get(f"/api/jobs/{job_id}").status_code == 401


def test_queue_survives_client_disconnect_but_restart_is_explicit(connected, server):
    job_id = connected.post("/api/demo").json()["id"]
    server.update(job_id, status="interrupted", stage="サーバー再起動で中断")
    response = connected.post(f"/api/jobs/{job_id}/retry")
    assert response.status_code == 200
    assert server.get_job(job_id)["status"] == "queued"
    connected.post(f"/api/jobs/{job_id}/cancel")
    assert server.get_job(job_id)["status"] == "cancelled"


def test_restart_preserves_waiting_jobs(server, monkeypatch):
    monkeypatch.setattr(server, 'worker', lambda: None)
    with TestClient(server.app) as client:
        client.post('/api/session', json={'key': server.ACCESS_KEY}).raise_for_status()
        waiting = client.post('/api/demo').json()['id']
        running = client.post('/api/demo').json()['id']
        server.update(waiting, status='queued')
        server.update(running, status='running')
    with TestClient(server.app) as restarted:
        assert restarted.get('/api/health').is_success
    assert server.get_job(waiting)['status'] == 'queued'
    assert server.get_job(running)['status'] == 'interrupted'
    server.update(waiting, status='cancelled')


def test_local_checkpoint_reads_from_file_without_mapping(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace

    import numpy as np
    from server.engine import local_checkpoint

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        float32=np.float32, float16=np.float16, bfloat16=np.uint16, frombuffer=np.frombuffer))
    path = tmp_path/'large.safetensors'
    header = json.dumps({'layer': {'dtype': 'F32', 'shape': [2, 1], 'data_offsets': [0, 8]}}).encode()
    path.write_bytes(len(header).to_bytes(8, 'little')+header+np.array([3, 5], dtype='<f4').tobytes())
    with local_checkpoint(path) as (entries, read_tensor):
        assert list(entries) == ['layer']
        assert read_tensor('layer', (2, 1)).tolist() == [[3.0], [5.0]]
        with pytest.raises(ValueError):
            read_tensor('layer', (1, 2))


def test_real_audio_upload_clips_and_removes_original(connected, server, monkeypatch):
    monkeypatch.setattr(server, "probe", lambda: {"engine_ready": True, "device": "cpu", "demucs": True})
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1); handle.setsampwidth(2); handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 32000)
    response = connected.post("/api/jobs", files={"file": ("../song.wav", buffer.getvalue(), "audio/wav")},
                              data={"options": '{"start":0.5,"duration":1,"model":"small","device":"cpu"}'})
    assert response.status_code == 201
    job_id = response.json()["id"]
    connected.post(f"/api/jobs/{job_id}/cancel")
    job = server.get_job(job_id)
    assert job["name"] == "song.wav" and job["options"]["start"] == .5
    assert abs(job["duration"] - 1) < .01
    assert not list((server.DATA / "jobs" / job_id).glob("upload*"))


def test_metadata_full_song_and_preview_use_actual_audio_duration(connected, server, monkeypatch):
    monkeypatch.setattr(server, "probe", lambda: {"engine_ready": True, "device": "cpu", "demucs": True})
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(2 * 8000 * 61))
    file = ("song.wav", buffer.getvalue(), "audio/wav")
    response = connected.post("/api/audio/metadata", files={"file": file})
    assert response.status_code == 200 and response.json()["duration"] == 61

    for scope, start, duration in [("full", 0, 61), ("preview", 59, 2)]:
        response = connected.post("/api/jobs", files={"file": file}, data={
            "analysis_range": scope, "options": '{"start":59,"duration":30}'})
        assert response.status_code == 201
        job_id = response.json()["id"]
        connected.post(f"/api/jobs/{job_id}/cancel")
        job = server.get_job(job_id)
        assert job["duration"] == duration
        assert (job["options"]["start"], job["options"]["duration"]) == (start, duration)


def test_old_large_failure_offers_medium_retry_without_changing_clip(connected, server):
    import json

    job_id = connected.post("/api/demo").json()["id"]
    options = {"model": "large", "chunk_seconds": 0, "start": 12, "duration": 8}
    server.update(job_id, status="failed", options=json.dumps(options), error="ModelDownloadError: gated")
    job = connected.get(f"/api/jobs/{job_id}").json()
    assert job["model_access_error"] and "medium" in job["error"]
    response = connected.post(f"/api/jobs/{job_id}/retry", json={"model": "medium", "chunk_seconds": None})
    assert response.status_code == 200
    connected.post(f"/api/jobs/{job_id}/cancel")
    options = server.get_job(job_id)["options"]
    assert (options["model"], options["chunk_seconds"], options["start"], options["duration"]) == ("medium", 0, 12, 8)


def test_local_large_uses_downloaded_weights_without_hub_lookup(monkeypatch, tmp_path):
    from server.engine import check_large_model_access, model_source
    from server.setup import cached_models

    monkeypatch.setenv("STEMLINE_DATA", str(tmp_path))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert model_source("large") == "large"
    assert not cached_models()["large"]
    weights = tmp_path / "models" / "muscriptor-large.safetensors"
    weights.parent.mkdir()
    weights.touch()
    assert model_source("large") == weights
    assert cached_models()["large"]
    check_large_model_access({"model": "large", "task": "midi"})


def test_invalid_audio_is_rejected_and_partial_directory_cleaned(connected, server, monkeypatch):
    monkeypatch.setattr(server, "probe", lambda: {"engine_ready": True, "device": "cpu", "demucs": True})
    before = set((server.DATA / "jobs").iterdir())
    response = connected.post("/api/jobs", files={"file": ("broken.wav", b"not audio", "audio/wav")},
                              data={"options": '{"duration":1}'})
    assert response.status_code == 422
    assert set((server.DATA / "jobs").iterdir()) == before
