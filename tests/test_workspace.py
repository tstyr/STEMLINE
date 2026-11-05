import io
import json
import stat
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from server import budget, remote


@pytest.fixture
def workspace(server, tmp_path, monkeypatch):
    with server.db() as conn:
        schema = conn.execute("SELECT sql FROM sqlite_master WHERE name='jobs'").fetchone()[0]
    monkeypatch.setattr(server, "DATA", tmp_path)
    (tmp_path/"jobs").mkdir()
    with server.db() as conn:
        conn.execute(schema)
        budget.initialize(conn)
    # These tests exercise API/data integration, not model inference or charge-producing work.
    monkeypatch.setattr(server, "worker", lambda: None)
    monkeypatch.setattr(server, "probe", lambda **kw: {"engine_ready": True, "lyrics": True, "device": "cpu", "demucs": True})
    monkeypatch.setenv("STEMLINE_ENABLE_REMOTE", "1")
    monkeypatch.setenv("STEMLINE_RUNPOD_ENDPOINT", "test-endpoint")
    monkeypatch.setenv("STEMLINE_RUNPOD_API_KEY", "never-export-provider-key")
    with TestClient(server.app) as client:
        assert client.post("/api/session", json={"key": server.ACCESS_KEY}).status_code == 200
        yield client


def demo(client):
    return client.post("/api/demo").json()["id"]


def test_project_roundtrip_preserves_edits_words_timeline_and_never_submits(workspace, server):
    client = workspace
    identifier = demo(client)
    job = client.get(f"/api/jobs/{identifier}").json()
    notes = job["result"]["candidates"]["direct"]["notes"]
    notes[0]["pitch"] = 73
    assert client.put(f"/api/jobs/{identifier}/notes", json={"notes": notes, "bpm": 97}).status_code == 200
    lyrics = job["result"]["lyrics"]
    lyrics["segments"][0].update(text="手動歌詞", words=[{"start": .5, "end": 2.5, "text": "手動歌詞"}], word_timing="manual")
    assert client.put(f"/api/jobs/{identifier}/lyrics", json=lyrics).status_code == 200
    assert client.put(f"/api/jobs/{identifier}/timeline", json={"bpm": 97, "changes": [{"time": 3, "bpm": 110}]}).status_code == 200
    folder = server.DATA/"jobs"/identifier
    (folder/"remote.json").write_text(json.dumps({"id": "private-remote-id", "api_key": "never-export-provider-key"}), encoding="utf-8")
    response = client.get(f"/api/jobs/{identifier}/project")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist()) == {"audio.wav", "project.json"}
        metadata = archive.read("project.json").decode()
        assert server.ACCESS_KEY not in metadata and "never-export-provider-key" not in metadata and "private-remote-id" not in metadata
        assert json.loads(metadata)["options"]["remote_consent"] is False
    result = client.post("/api/projects/import", files={"file": ("backup.zip", response.content)})
    assert result.status_code == 201 and result.json()["submitted"] is False
    restored = client.get('/api/jobs/'+result.json()['id']).json()
    assert restored["id"] != identifier and restored["status"] == "done" and restored["demo"] == 1
    assert restored["edited"]["notes"][0]["pitch"] == 73 and restored["edited"]["bpm"] == 97
    assert restored["lyrics_edited"]["segments"][0]["words"][0]["text"] == "手動歌詞"
    assert restored["options"]["backend"] == "local" and restored["options"]["remote_consent"] is False
    assert client.get('/api/jobs/'+restored['id']+'/timeline').json()["changes"][0]["bpm"] == 110
    assert not (server.DATA/"jobs"/restored["id"]/"remote.json").exists()
    assert not list((server.DATA/"project-exports").glob("*.zip"))


@pytest.mark.parametrize("damage", ["traversal", "duplicate", "symlink", "hash", "bad_note", "bad_timeline", "bad_root", "bad_result", "bad_options"])
def test_import_rejects_dangerous_or_corrupt_projects_without_partial_jobs(workspace, server, damage):
    identifier = demo(workspace)
    source = workspace.get(f"/api/jobs/{identifier}/project").content
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    metadata = json.loads(files["project.json"])
    if damage == "hash":
        metadata["sha256"]["audio.wav"] = "0"*64
    if damage == "bad_note":
        metadata["result"]["candidates"]["direct"]["notes"][0]["pitch"] = 999
    if damage == "bad_timeline":
        metadata["timeline"] = {"bpm": 120, "first_downbeat": 1000}
    if damage == "bad_result":
        metadata["result"] = []
    if damage == "bad_options":
        metadata["options"] = []
    if damage == "bad_root":
        metadata = []
    files["project.json"] = json.dumps(metadata).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            info = zipfile.ZipInfo(name)
            if damage == "symlink" and name == "audio.wav":
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, content)
        if damage == "traversal":
            archive.writestr("../escaped.txt", "not allowed")
        if damage == "duplicate":
            with pytest.warns(UserWarning):
                archive.writestr("audio.wav", files["audio.wav"])
    before = {p.name for p in (server.DATA/"jobs").iterdir()}
    response = workspace.post("/api/projects/import", files={"file": ("bad.zip", buffer.getvalue())})
    assert response.status_code == 422
    assert {p.name for p in (server.DATA/"jobs").iterdir()} == before
    assert not (server.DATA/"escaped.txt").exists()


def make_partial(client, server):
    parent = demo(client)
    source = [dict(instrument="acoustic_piano", pitch=60, start=0, end=5, velocity=80),
              dict(instrument="electric_bass", pitch=40, start=1, end=4, velocity=80),
              dict(instrument="acoustic_piano", pitch=67, start=6, end=7, velocity=80)]
    assert client.put(f"/api/jobs/{parent}/notes", json={"notes": source, "bpm": 90}).status_code == 200
    response = client.post(f"/api/jobs/{parent}/notes/retranscribe", json={"start": 1, "end": 3, "instruments": ["acoustic_piano"]})
    assert response.status_code == 201
    child = response.json()["id"]
    opts = server.get_job(child)["options"]
    assert opts["task"] == "midi" and opts["duration"] == 2
    assert opts["instruments"] == ["acoustic_piano"] and opts["retranscribe"]["parent"] == parent
    server.atomic_json(server.DATA/"jobs"/child/"result.json", {"candidates": {"direct": {"notes": [
        dict(instrument="acoustic_piano", pitch=62, start=.2, end=1.8, velocity=81),
        dict(instrument="electric_bass", pitch=43, start=.2, end=1.8, velocity=81)]}}})
    server.update(child, status="done", progress=1)
    return parent, child, source


def test_partial_merge_preserves_other_parts_and_boundary_notes_and_can_undo(workspace, server):
    parent, child, source = make_partial(workspace, server)
    before = workspace.get(f"/api/jobs/{parent}").json()
    preview = workspace.post(f"/api/jobs/{parent}/notes/preview-merge", json={"child_id": child})
    assert preview.status_code == 200 and preview.json()["replaced_notes"] == preview.json()["new_notes"] == 1
    assert workspace.post(f"/api/jobs/{parent}/notes/merge", json={"child_id": child}).status_code == 200
    job = workspace.get(f"/api/jobs/{parent}").json()
    notes = job["edited"]["notes"]
    assert source[1] in notes and source[2] in notes
    assert [n for n in notes if n["pitch"] == 60] == [{**source[0], "start": 0., "end": 1.}, {**source[0], "start": 3., "end": 5.}]
    assert next(n for n in notes if n["pitch"] == 62)["start"] == pytest.approx(1.2)
    assert job["result"]["lyrics"] == before["result"]["lyrics"] and job["edited"]["bpm"] == 90
    assert workspace.post(f"/api/jobs/{parent}/notes/merge", json={"child_id": child}).status_code == 409
    assert workspace.post(f"/api/jobs/{parent}/notes/undo-merge").status_code == 200
    assert workspace.get(f"/api/jobs/{parent}").json()["edited"]["notes"] == source


def test_partial_merge_and_undo_refuse_to_overwrite_later_edits(workspace, server):
    parent, child, source = make_partial(workspace, server)
    changed = [dict(n) for n in source]
    changed[0]["pitch"] = 70
    workspace.put(f"/api/jobs/{parent}/notes", json={"notes": changed})
    assert workspace.post(f"/api/jobs/{parent}/notes/merge", json={"child_id": child}).status_code == 409
    workspace.put(f"/api/jobs/{parent}/notes", json={"notes": source})
    assert workspace.post(f"/api/jobs/{parent}/notes/merge", json={"child_id": child}).status_code == 200
    workspace.put(f"/api/jobs/{parent}/notes", json={"notes": changed})
    assert workspace.post(f"/api/jobs/{parent}/notes/undo-merge").status_code == 409
    assert workspace.get(f"/api/jobs/{parent}").json()["edited"]["notes"] == changed


def test_partial_rejects_invalid_ranges_instruments_and_unrelated_child(workspace, server):
    parent, child, _ = make_partial(workspace, server)
    for body in [{"start": 3, "end": 1, "instruments": ["acoustic_piano"]}, {"start": 0, "end": 20, "instruments": ["acoustic_piano"]}, {"start": 0, "end": 2, "instruments": ["unknown"]}]:
        assert workspace.post(f"/api/jobs/{parent}/notes/retranscribe", json=body).status_code == 422
    unrelated = demo(workspace)
    assert workspace.post(f"/api/jobs/{unrelated}/notes/merge", json={"child_id": child}).status_code == 422


def test_budget_requires_rate_and_reserves_time_limit_not_optimistic_estimate(workspace, server):
    client = workspace
    identifier = demo(client)
    audio = (server.DATA/"jobs"/identifier/"audio.wav").read_bytes()
    client.put("/api/providers/budget", json={"enabled": True, "monthly_usd": .7, "per_job_usd": .6, "max_remote_jobs": 3})
    def submit(**opts):
        return client.post("/api/jobs", files={"file": ("a.wav", audio)}, data={"options": json.dumps({"backend": "runpod", "remote_consent": True, "duration": 8, **opts})})
    assert submit().status_code == 422
    assert submit(remote_hourly_usd=1, remote_max_seconds=3600, remote_estimated_seconds=1).status_code == 422
    first = submit(remote_hourly_usd=.6, remote_max_seconds=3600)
    assert first.status_code == 201
    assert client.get("/api/providers/budget").json()["reserved_usd"] == pytest.approx(.6)
    assert submit(remote_hourly_usd=.6).status_code == 422
    # Queued cancellation with no provider POST releases the reservation.
    assert client.post('/api/jobs/'+first.json()['id']+'/cancel').status_code == 200
    assert client.get("/api/providers/budget").json()["reserved_usd"] == 0


def test_budget_atomic_reservations_do_not_allow_concurrent_overspend(workspace, server):
    budget.save_settings(server, budget.BudgetSettings(enabled=True, monthly_usd=1, per_job_usd=1, max_remote_jobs=3))
    def submit(_):
        identifier = uuid.uuid4().hex
        try:
            budget.enqueue(server, identifier, "synthetic", {"backend": "runpod", "remote_hourly_usd": .6, "remote_max_seconds": 3600}, 1)
            return True
        except HTTPException:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(submit, range(2))).count(True) == 1
    assert budget.snapshot(server)["reserved_usd"] == pytest.approx(.6)


def test_budget_is_rechecked_before_post_and_ambiguous_submission_stays_reserved(workspace, server):
    identifier = demo(workspace)
    directory = server.DATA/"jobs"/identifier
    options = {"backend": "runpod", "remote_consent": True, "remote_hourly_usd": .5, "remote_max_seconds": 3600}
    with server.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        budget.reserve(server, conn, identifier, options)
        conn.execute("UPDATE jobs SET options=?,status='queued' WHERE id=?", (json.dumps(options), identifier))
    budget.save_settings(server, budget.BudgetSettings(enabled=True, monthly_usd=.1, per_job_usd=.1))
    calls = []
    def handler(request):
        calls.append(request.method)
        raise httpx.ReadTimeout("secret", request=request)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(HTTPException):
            remote.run(directory, options, lambda **kw: None, client=client,
                       before_submit=lambda: budget.authorize_submission(server, identifier, options))
        assert calls == [] and not (directory/"remote.json").exists()
        budget.save_settings(server, budget.BudgetSettings(enabled=True, monthly_usd=1, per_job_usd=1))
        with pytest.raises(remote.RemoteError):
            remote.run(directory, options, lambda **kw: None, client=client,
                       before_submit=lambda: budget.authorize_submission(server, identifier, options))
    server.update(identifier, status="failed")
    snapshot = budget.snapshot(server)
    assert calls == ["POST"] and snapshot["reserved_usd"] == pytest.approx(.5) and snapshot["active_remote_jobs"] == 1


def test_budget_applies_to_partial_transcription_and_lyric_realignment(workspace, server):
    parent = demo(workspace)
    workspace.put("/api/providers/budget", json={"enabled": True, "monthly_usd": 10})
    before = {p.name for p in (server.DATA/"jobs").iterdir()}
    body = {"start": 0, "end": 2, "backend": "runpod", "remote_consent": True, "instruments": ["acoustic_piano"]}
    assert workspace.post(f"/api/jobs/{parent}/notes/retranscribe", json=body).status_code == 422
    assert workspace.post(f"/api/jobs/{parent}/lyrics/realign", json={"start": 0, "end": 2, "backend": "runpod", "remote_consent": True, "text": "test"}).status_code == 422
    assert {p.name for p in (server.DATA/"jobs").iterdir()} == before


def test_setup_checklist_is_read_only_and_does_not_expose_credentials(workspace, server, monkeypatch):
    from server import setup
    monkeypatch.setattr(setup, "tailscale_checks", lambda: {"installed": True, "logged_in": True, "serving": False, "checked": True})
    monkeypatch.setattr(setup, "cached_models", lambda: {"small": True, "medium": False, "large": False})
    result = workspace.get("/api/setup/checklist")
    assert result.status_code == 200
    data = result.json()
    assert data["read_only"] and data["inference_verified"] is False
    items = {i["id"]: i for i in data["checks"]}
    assert items["tailscale"]["status"] == "ok" and items["serve"]["status"] == "attention"
    assert items["sleep"]["status"] == "manual" and items["inference"]["status"] == "manual"
    assert server.ACCESS_KEY not in result.text and "never-export-provider-key" not in result.text


def test_manual_budget_reconciliation_requires_explicit_provider_check(workspace, server):
    identifier = demo(workspace)
    options = {"backend": "runpod", "remote_hourly_usd": .5, "remote_max_seconds": 3600}
    with server.db() as conn:
        conn.execute("BEGIN IMMEDIATE")
        budget.reserve(server, conn, identifier, options)
        conn.execute("UPDATE jobs SET options=?,status='failed' WHERE id=?", (json.dumps(options), identifier))
    remote.write_state(server.DATA/"jobs"/identifier, {"submission_started": True})
    assert budget.snapshot(server)["active_remote_jobs"] == 1
    path = f"/api/providers/budget/{identifier}/reconcile"
    assert workspace.post(path, json={"amount_usd": .12}).status_code == 422
    assert workspace.post(path, json={"amount_usd": -1, "provider_stopped_confirmed": True}).status_code == 422
    response = workspace.post(path, json={"amount_usd": .12, "provider_stopped_confirmed": True})
    assert response.status_code == 200
    assert response.json()["reserved_usd"] == pytest.approx(.12) and response.json()["active_remote_jobs"] == 0
    assert response.json()["billing_verified"] is False
    assert workspace.get('/api/providers/history').json()[0]["manual_usd"] == pytest.approx(.12)
    server.update(identifier, status="running")
    assert workspace.post(path, json={"amount_usd": 0, "provider_stopped_confirmed": True}).status_code == 409


def test_budget_month_rollover_rechecks_queued_submission(workspace, server, monkeypatch):
    identifier = uuid.uuid4().hex
    options = {"backend": "runpod", "remote_hourly_usd": .5, "remote_max_seconds": 3600}
    monkeypatch.setattr(budget, "month", lambda: "2026-10")
    budget.enqueue(server, identifier, "test only", options, 1)
    monkeypatch.setattr(budget, "month", lambda: "2026-11")
    assert budget.snapshot(server)["reserved_usd"] == 0
    budget.authorize_submission(server, identifier, options)
    assert budget.snapshot(server)["reserved_usd"] == pytest.approx(.5)
    with server.db() as conn:
        assert conn.execute("SELECT month FROM gpu_reservations WHERE job_id=?", (identifier,)).fetchone()[0] == "2026-11"


def test_budget_limits_cannot_block_polling_an_already_paid_job(workspace, server):
    identifier = demo(workspace)
    directory = server.DATA/"jobs"/identifier
    remote.write_state(directory, {"id": "already-paid", "url": "https://api.runpod.ai/v2/test-endpoint"})
    def no_submission():
        pytest.fail("A resumed job must not reserve or submit a new job")
    def handler(request):
        assert request.method == "GET"
        return httpx.Response(200, json={"status": "COMPLETED", "output": {"protocol": "stemline-v1", "result": {}}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        remote.run(directory, {"backend": "runpod", "remote_consent": True}, lambda **kw: None, client=client, before_submit=no_submission)


def test_setup_does_not_claim_a_non_app_proxy_is_serving_stemline(monkeypatch):
    from server import setup
    monkeypatch.setattr(setup.shutil, "which", lambda _: "/test/tailscale")
    class Output:
        returncode = 0
        stdout = ""
    def run(args, **kwargs):
        output = Output()
        output.stdout = json.dumps({"BackendState": "Running"} if args[1] == "status" else {"Web": {"handlers": {"/": {"Proxy": "http://127.0.0.1:9999"}}}})
        return output
    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup.tailscale_checks() == {"installed": True, "logged_in": True, "serving": False, "checked": True}


def test_oversize_backup_is_not_offered_as_an_unrestorable_project(workspace, server, monkeypatch):
    from server import projects
    identifier = demo(workspace)
    monkeypatch.setattr(projects, "MAX_UPLOAD", 100)
    assert workspace.get(f"/api/jobs/{identifier}/project").status_code == 413
    assert not list((server.DATA/"project-exports").glob("*.zip"))


def test_legacy_demo_audio_is_normalized_for_partial_gpu_jobs(tmp_path):
    import numpy as np
    import soundfile as sf
    from server.patches import crop_audio
    sf.write(tmp_path/"legacy.wav", np.zeros(22050), 22050, subtype="PCM_16")
    assert crop_audio(tmp_path/"legacy.wav", tmp_path/"clip.wav", .1, .9) == pytest.approx(.8)
    audio, rate = sf.read(tmp_path/"clip.wav", always_2d=True)
    assert rate == 44100 and audio.shape == (35280, 2)


def test_custom_port_is_used_by_system_and_tailscale_diagnostics(workspace, monkeypatch):
    from server import setup
    monkeypatch.setenv('STEMLINE_PORT', '8876')
    monkeypatch.setattr(setup.shutil, 'which', lambda _: '/test/tailscale')
    proxy = ['http://127.0.0.1:8876']
    class Output:
        returncode = 0
        stdout = ''
    def run(args, **kwargs):
        result = Output()
        result.stdout = json.dumps({'BackendState':'Running'} if args[1]=='status' else {'Web':{'/':{'Proxy':proxy[0]}}})
        return result
    monkeypatch.setattr(setup.subprocess, 'run', run)
    assert setup.tailscale_checks()['serving'] is True
    assert workspace.get('/api/system').json()['connection']['port'] == 8876
    checks = workspace.get('/api/setup/checklist').json()['checks']
    assert '8876' in next(c for c in checks if c['id']=='serve')['detail']
    proxy[0] = 'http://127.0.0.1:8765'
    assert setup.tailscale_checks()['serving'] is False


def test_refined_stems_and_optimization_options_survive_project_roundtrip(workspace, server):
    import numpy as np
    import soundfile as sf
    client=workspace
    identifier=demo(client)
    job=client.get(f'/api/jobs/{identifier}').json()
    directory=server.DATA/'jobs'/identifier
    source=np.zeros((round(job['duration']*44100),2),dtype='float32')
    sf.write(directory/'audio.wav',source,44100,subtype='PCM_16')
    for stem in ('piano','guitar','accompaniment'):
        sf.write(directory/f'stem_{stem}.wav',source,44100,subtype='FLOAT')
    with server.db() as conn:
        conn.execute('UPDATE jobs SET demo=0,options=? WHERE id=?',(json.dumps({
            'mode':'separated','separation_quality':'quality','refine_other':True,
            'skip_silence':False,'silence_db':-100,'accompaniment_auto':False}),identifier))
    response=client.get(f'/api/jobs/{identifier}/project?include_stems=true')
    assert response.status_code==200
    restored=client.post('/api/projects/import',files={'file':('project.zip',response.content)})
    assert restored.status_code==201
    job=client.get('/api/jobs/'+restored.json()['id']).json()
    assert set(job['result']['stems'])=={'piano','guitar','accompaniment'}
    assert job['options']['separation_quality']=='quality' and job['options']['refine_other']
    assert job['options']['skip_silence'] is False and job['options']['silence_db']==-100
    assert job['options']['accompaniment_auto'] is False
    for stem in job['result']['stems']:
        assert client.get(f'/api/jobs/{job["id"]}/audio?stem={stem}').status_code==200


def test_legacy_project_without_accompaniment_setting_preserves_legacy_policy(workspace):
    import io
    import zipfile
    identifier=demo(workspace)
    exported=workspace.get(f'/api/jobs/{identifier}/project')
    buffer=io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(exported.content)) as source, zipfile.ZipFile(buffer,'w') as target:
        metadata=json.loads(source.read('project.json'))
        metadata['options'].pop('accompaniment_auto',None)
        target.writestr('project.json',json.dumps(metadata))
        target.writestr('audio.wav',source.read('audio.wav'))
    response=workspace.post('/api/projects/import',files={'file':('legacy.zip',buffer.getvalue())})
    assert response.status_code==201
    restored=workspace.get('/api/jobs/'+response.json()['id']).json()
    assert restored['options']['accompaniment_auto'] is False


def test_priority_review_accepts_unsaved_notes_and_keeps_job_files(workspace,server):
    identifier=demo(workspace)
    directory=server.DATA/'jobs'/identifier
    before=(directory/'result.json').read_bytes()
    notes=[dict(instrument='voice',pitch=69,start=.1,end=.12,velocity=80),
           dict(instrument='voice',pitch=69,start=.11,end=.13,velocity=80)]
    response=workspace.post(f'/api/jobs/{identifier}/review',json={'notes':notes,'audio_budget':0})
    assert response.status_code==200
    result=response.json()
    assert result['flagged_count']==2 and not result['modified_notes']
    assert any(reason['code']=='duplicate' for item in result['items'] for reason in item['reasons'])
    assert (directory/'result.json').read_bytes()==before and not (directory/'edited.json').exists()
    notes[0]['end']=10000
    assert workspace.post(f'/api/jobs/{identifier}/review',json={'notes':notes}).status_code==422


def test_resource_preview_is_local_and_memory_retry_preserves_checkpoints(workspace,server):
    response=workspace.post('/api/system/resources/plan',json={'duration':1200})
    assert response.status_code==200 and response.json()['effective_chunk_seconds']==60
    external=workspace.post('/api/system/resources/plan',json={'backend':'runpod'})
    assert external.status_code==200 and external.json()['local'] is False
    identifier=demo(workspace)
    directory=server.DATA/'jobs'/identifier
    options={'mode':'separated','model':'medium','backend':'local','device':'cpu'}
    with server.db() as conn:
        conn.execute('UPDATE jobs SET status=?,options=? WHERE id=?',('failed',json.dumps(options),identifier))
    (directory/'checkpoints').mkdir()
    saved=directory/'checkpoints'/'kept.json'
    saved.write_text('[]', encoding="utf-8")
    server.atomic_json(directory/'recovery.json',{'kind':'out_of_memory','message':'test recovery'})
    job=workspace.get(f'/api/jobs/{identifier}').json()
    assert job['recovery']['kind']=='out_of_memory'
    result=workspace.post(f'/api/jobs/{identifier}/retry',json={'model':'small','chunk_seconds':30,'memory_safe':True})
    assert result.status_code==200
    updated=server.get_job(identifier)['options']
    assert updated['model']=='small' and updated['chunk_seconds']==30 and updated['memory_safe']
    assert json.loads((directory/'options.json').read_text(encoding="utf-8"))==updated
    assert saved.read_text(encoding="utf-8")=='[]'


def test_memory_retry_never_resubmits_external_job_with_changed_options(workspace,server):
    identifier=demo(workspace)
    with server.db() as conn:
        conn.execute('UPDATE jobs SET status=?,options=? WHERE id=?',('failed',json.dumps({
            'model':'medium','backend':'runpod','remote_consent':True}),identifier))
    response=workspace.post(f'/api/jobs/{identifier}/retry',json={'model':'small','chunk_seconds':30})
    assert response.status_code==422
    assert server.get_job(identifier)['options']['model']=='medium'
