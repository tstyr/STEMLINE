import io
import json
import subprocess
import zipfile

import numpy as np
import pytest
import soundfile as sf
import mido
from pydantic import ValidationError

from server.tone import (MatchRequest, Profile, clip_notes, distance, features, load_profiles,
                         phrase_midi, drum_features, drum_distance)
from server.tone_worker import match, VSTChain


def profile(tmp_path):
    plugin, state = tmp_path/"instrument.vst3", tmp_path/"baseline.state"
    plugin.touch(); state.write_bytes(b"initial")
    return {"id": "bass", "name": "Test bass", "instruments": ["electric_bass"],
            "chain": [{"plugin": str(plugin), "state": str(state),
                       "search": [{"name": "Tone", "values": [0, .5, 1]}]}]}


def note(start=0, end=1):
    return dict(instrument="electric_bass", pitch=45, start=start, end=end, velocity=80)


def request(**changes):
    return MatchRequest.model_validate({"instrument": "electric_bass", "source": "bass", "profile_id": "bass", "start": 0, "end": 1, **changes})


def test_audio_metric_ignores_level_but_distinguishes_harmonics():
    sr = 44100; t = np.arange(sr)/sr
    pure = np.sin(2*np.pi*110*t)
    target = features(pure, sr)
    assert distance(target, features(pure*.02, sr)) < 1e-12
    assert distance(target, features(pure+.8*np.sin(2*np.pi*330*t), sr)) > .02
    for invalid in [np.zeros(sr), np.full(sr, np.nan), np.ones(12)]:
        with pytest.raises(ValueError): features(invalid, sr)


@pytest.mark.parametrize("changes", [{"start": float("nan")}, {"end": float("inf")}, {"end": .1},
                                       {"end": 13}, {"trials": 97}, {"source": "original"},
                                       {"instrument": "drums"}, {"profile_id": "../x"}, {"plugin": "/arbitrary"}])
def test_request_rejects_invalid_ranges_sources_and_plugin_injection(changes):
    with pytest.raises(ValidationError): request(**changes)


def test_profile_rejects_relative_paths_invalid_values_and_duplicate_ids(tmp_path):
    p = profile(tmp_path)
    p["chain"][0]["search"][0]["values"] = [float("nan")]
    with pytest.raises(ValidationError): Profile.model_validate(p)
    p = profile(tmp_path); p["chain"][0]["plugin"] = "relative.vst3"
    with pytest.raises(ValidationError): Profile.model_validate(p)
    path = tmp_path/"profiles.json"; path.write_text(json.dumps([profile(tmp_path)]*2), encoding="utf-8")
    with pytest.raises(ValueError): load_profiles(path)


def test_clip_does_not_retrigger_a_sustaining_note():
    with pytest.raises(ValueError, match="途中"):
        clip_notes([note(0, 2)], request(start=1, end=2))
    assert clip_notes([note(1, 3)], request(start=1, end=2)) == [note(0, 1)]
    with pytest.raises(ValueError): clip_notes([], request())


def test_search_improves_on_baseline_and_writes_reusable_candidates(tmp_path):
    """Exercise matching against a known harmonic change, not a mocked score."""
    sr = 44100; t = np.arange(sr)/sr
    pure = np.sin(2*np.pi*110*t).astype("float32")*.1
    sf.write(tmp_path/"reference.wav", pure, sr, subtype="FLOAT")
    (tmp_path/"request.json").write_text(json.dumps({"profile": profile(tmp_path), "notes": [note()], "trials": 12}), encoding="utf-8")

    class Instrument:
        def __init__(self, _): pass
        def render(self, choice, notes, seconds):
            assert notes == [note()] and seconds == 1
            harmonic = .9 if choice[0] == -1 else [0, .5, 1][choice[0]]
            return (pure+.1*harmonic*np.sin(2*np.pi*330*t))[None, :]
        def save(self, folder):
            (folder/"processor-0.state").write_bytes(b"state")
            (folder/"settings.json").write_text("[]", encoding="utf-8")

    result = match(tmp_path, Instrument)
    assert result["accuracy_verified"] is False
    assert result["candidates"][0]["choice"] == [0]
    assert result["candidates"][0]["loss"] < result["baseline_loss"]
    assert len(result["candidates"]) == 3 and result["evaluated"] <= 12
    for item in result["candidates"]:
        audio, sr = sf.read(tmp_path/item["id"]/"preview.wav")
        assert sr == 44100 and np.max(np.abs(audio)) <= .951
        assert (tmp_path/item["id"]/"processor-0.state").is_file()


def prepared(connected, server, tmp_path, monkeypatch, instrument="electric_bass"):
    from server import tones
    identifier = connected.post("/api/demo").json()["id"]
    config = profile(tmp_path)
    config["instruments"] = [instrument]
    if instrument == "drums":
        config["note_map"] = {36: 60, 38: 62}
    path = tmp_path/"profiles.json"; path.write_text(json.dumps([config]), encoding="utf-8")
    monkeypatch.setenv("STEMLINE_TONE_PROFILES", str(path))
    monkeypatch.setattr(tones, "probe", lambda: True)
    folder = server.DATA/"jobs"/identifier
    if instrument == "drums":
        result = json.loads((folder/"result.json").read_text(encoding="utf-8"))
        result["candidates"]["direct"]["notes"] += [
            {**note(.5, .65), "instrument": "drums", "pitch": pitch} for pitch in (36, 38, 42)]
        server.atomic_json(folder/"result.json", result)
    return identifier, folder


def test_routes_require_authentication(client):
    assert client.get("/api/tones/capabilities").status_code == 401
    assert client.get("/api/jobs/"+"a"*32+"/tones").status_code == 401


def test_capabilities_do_not_expose_local_plugin_or_state_paths(connected, server, tmp_path, monkeypatch):
    prepared(connected, server, tmp_path, monkeypatch)
    response = connected.get("/api/tones/capabilities")
    assert response.json()["ready"] is True
    assert str(tmp_path) not in response.text
    monkeypatch.setenv("STEMLINE_TONE_PROFILES", str(tmp_path/"absent.json"))
    assert connected.get("/api/tones/capabilities").json()["ready"] is False


def test_matching_never_silently_uses_full_mix(connected, server, tmp_path, monkeypatch):
    identifier, folder = prepared(connected, server, tmp_path, monkeypatch)
    body = request(end=4).model_dump()
    response = connected.post(f"/api/jobs/{identifier}/tones", json=body)
    assert response.status_code == 422 and "分離音" in response.text
    sf.write(folder/"stem_bass.wav", np.zeros(44100*4), 44100)
    response = connected.post(f"/api/jobs/{identifier}/tones", json=body)
    assert response.status_code == 422 and "無音" in response.text


@pytest.mark.parametrize("instrument", ["electric_bass", "drums"])
def test_api_lifecycle_export_and_note_changes(connected, server, tmp_path, monkeypatch, instrument):
    from server import tones
    identifier, folder = prepared(connected, server, tmp_path, monkeypatch, instrument)
    t = np.arange(44100*4)/44100
    source = "drums" if instrument == "drums" else "bass"
    sf.write(folder/f"stem_{source}.wav", .1*np.sin(2*np.pi*110*t), 44100)

    class Process:
        returncode = 0
        def poll(self): return 0
        def communicate(self, timeout): return None, ""

    def start(args, **kwargs):
        run = __import__('pathlib').Path(args[-1])
        candidate = run/"candidate-0"; candidate.mkdir()
        sf.write(candidate/"preview.wav", np.zeros(44100), 44100)
        (candidate/"processor-0.state").write_bytes(b"test-state")
        (candidate/"settings.json").write_text("[]", encoding="utf-8")
        server.atomic_json(run/"result.json", {"candidates": [{"id": "candidate-0", "loss": .2}], "accuracy_verified": False})
        return Process()

    monkeypatch.setattr(server, "command", start)
    response = connected.post(f"/api/jobs/{identifier}/tones", json=request(end=4, instrument=instrument, source=source).model_dump())
    assert response.status_code == 201
    run = response.json()["id"]
    base = f"/api/jobs/{identifier}/tones/{run}"
    # Synchronize on the monitor, without adding timed sleeps to the test.
    process = tones.ACTIVE.get(str(folder/"tones"/run))
    if process:
        tones.monitor(folder/"tones"/run, process)
    result = connected.get(base).json()
    assert result["status"] == "done" and result["stale"] is False
    assert connected.get(base+"/audio?candidate=candidate-0").status_code == 200
    assert connected.get(base+"/audio?candidate=..%2Frequest.json").status_code == 404
    assert connected.get(base.replace(run, "not-an-id")).status_code == 404
    response = connected.get(base+"/download")
    assert response.status_code == 200
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert {"manifest.json", "phrase.mid", "playback.mid", "playback.json", "candidate-0/processor-0.state"} <= set(archive.namelist())
        assert "request.json" not in archive.namelist()
        assert str(tmp_path).encode() not in archive.read("manifest.json")
        if instrument == "drums":
            midi = mido.MidiFile(file=io.BytesIO(archive.read("playback.mid")))
            hits = [m for track in midi.tracks for m in track if m.type == "note_on"]
            assert {m.note for m in hits} == {60, 62, 42}
            assert {m.channel for m in hits} == {9}
            original = mido.MidiFile(file=io.BytesIO(archive.read("phrase.mid")))
            assert {m.note for track in original.tracks for m in track if m.type == "note_on"} == {36, 38, 42}
    job = connected.get(f"/api/jobs/{identifier}").json()
    notes = job["result"]["candidates"]["direct"]["notes"]
    changed = [{**n, "pitch": n["pitch"]+1} if n["instrument"] == instrument else n for n in notes]
    assert connected.put(f"/api/jobs/{identifier}/notes", json={"notes": changed, "bpm": 120}).status_code == 200
    assert connected.get(base).json()["stale"] is True


def test_restart_marks_orphaned_runs_interrupted(connected, server, tmp_path, monkeypatch):
    identifier, folder = prepared(connected, server, tmp_path, monkeypatch)
    run = "c"*32; path = folder/"tones"/run; path.mkdir(parents=True)
    server.atomic_json(path/"status.json", {"id": run, "status": "running"})
    response = connected.get(f"/api/jobs/{identifier}/tones")
    assert response.status_code == 200 and response.json()[0]["status"] == "interrupted"


def test_cancel_and_timeout_do_not_mark_completed(connected, server, tmp_path, monkeypatch):
    from server import tones
    identifier, folder = prepared(connected, server, tmp_path, monkeypatch)
    run = "d"*32; path = folder/"tones"/run; path.mkdir(parents=True)
    server.atomic_json(path/"status.json", {"id": run, "status": "running"})

    class Process:
        killed = False
        def poll(self): return None
        def kill(self): self.killed = True
        def communicate(self, timeout=None):
            if timeout: raise subprocess.TimeoutExpired("test", timeout)
            return None, ""

    process = Process(); tones.ACTIVE[str(path)] = process
    assert connected.post(f"/api/jobs/{identifier}/tones/{run}/cancel").json()["status"] == "cancelled"
    assert process.killed
    tones.monitor(path, process)
    assert json.loads((path/"status.json").read_text(encoding="utf-8"))["status"] == "cancelled"
    server.atomic_json(path/"status.json", {"id": run, "status": "running"})
    process = Process(); tones.ACTIVE[str(path)] = process
    tones.monitor(path, process)
    assert json.loads((path/"status.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert process.killed and str(path) not in tones.ACTIVE


def drum_profile(tmp_path, **changes):
    config = profile(tmp_path)
    config.update(instruments=["drums"], note_map={36: 60, 38: 62}, **changes)
    return Profile.model_validate(config)


@pytest.mark.parametrize("channel", [None, 1])
def test_vst_drum_playback_preserves_simultaneous_hits_velocities_and_channel(tmp_path, channel):
    class Synth:
        events = []
        def load_state(self, _): pass
        def clear_midi(self): self.events = []
        def load_midi(self, path, **kwargs):
            assert kwargs == {"clear_previous": True, "beats": False, "all_events": True}
            midi = mido.MidiFile(path)
            self.events = [m for track in midi.tracks for m in track if m.type == "note_on"]
        def add_midi_note(self, *args): pytest.fail("Drums must not use the channel-1 helper")
    class Engine:
        def render(self, seconds): assert seconds == 1
        def get_audio(self): return np.zeros((2, 44100), dtype="float32")
    synth = Synth()
    chain = VSTChain.__new__(VSTChain)
    chain.profile = drum_profile(tmp_path, midi_channel=channel)
    chain.processors, chain.controls, chain.engine = [synth], [], Engine()
    notes = [{**note(.1, .2), "instrument": "drums", "pitch": p, "velocity": v}
             for p, v in [(36, 110), (38, 80), (42, 55)]]
    chain.render([], notes, 1)
    assert {(m.note, m.velocity) for m in synth.events} == {(60, 110), (62, 80), (42, 55)}
    assert {m.channel for m in synth.events} == {9 if channel is None else 0}
    assert [m.time for m in synth.events] == [96, 0, 0]
    assert [n["pitch"] for n in notes] == [36, 38, 42]


@pytest.mark.parametrize("changes", [{"note_map": {36: 128}}, {"note_map": {-1: 40}},
                                       {"midi_channel": 0}, {"midi_channel": 17},
                                       {"instruments": ["drums", "electric_bass"]}])
def test_drum_profile_validates_kit_map_and_channel(tmp_path, changes):
    config = profile(tmp_path); config["instruments"] = ["drums"]; config.update(changes)
    with pytest.raises(ValidationError): Profile.model_validate(config)


def test_playback_midi_does_not_replace_configured_patch_with_gm_program(tmp_path):
    config = Profile.model_validate({**profile(tmp_path), "midi_channel": 2})
    midi = mido.MidiFile(file=io.BytesIO(phrase_midi([note()], config)))
    events = [m for track in midi.tracks for m in track if not m.is_meta]
    assert all(m.type != "program_change" for m in events)
    assert {m.channel for m in events} == {1}


def test_drum_requires_drum_stem_and_does_not_retrigger_prior_hit():
    with pytest.raises(ValidationError): request(instrument="drums", source="other")
    with pytest.raises(ValidationError): request(source="drums")
    notes = [{**note(0, 2), "instrument": "drums", "pitch": 49},
             {**note(1.2, 1.3), "instrument": "drums", "pitch": 36}]
    result = clip_notes(notes, request(instrument="drums", source="drums", start=1, end=2))
    assert len(result) == 1 and result[0]["pitch"] == 36
    assert result[0]["start"] == pytest.approx(.2)


def test_drum_search_finds_known_transient_and_exports_metric(tmp_path):
    sr = 44100; t = np.arange(sr)/sr
    def hit(delay, frequency):
        age = np.maximum(t-delay, 0)
        return (t >= delay)*np.exp(-age*40)*np.sin(2*np.pi*frequency*age)
    target = .2*hit(.1, 80)+.1*hit(.5, 6500)
    different = .2*hit(.15, 200)+.1*hit(.55, 3000)
    a, b = drum_features(target, sr), drum_features(different, sr)
    assert drum_distance(a, drum_features(target*.02, sr)) < 1e-12
    assert drum_distance(a, b) > .01
    sf.write(tmp_path/"reference.wav", target, sr, subtype="FLOAT")
    config = drum_profile(tmp_path)
    notes = [{**note(.1, .2), "instrument": "drums", "pitch": 36}]
    (tmp_path/"request.json").write_text(json.dumps({"profile": config.model_dump(), "notes": notes, "trials": 12}), encoding="utf-8")
    class Instrument:
        def __init__(self, _): pass
        def render(self, choice, notes, seconds):
            return (target if choice[0] == 0 else different)[None, :].astype("float32")
        def save(self, folder): (folder/"processor-0.state").write_bytes(b"test")
    result = match(tmp_path, Instrument)
    assert result["candidates"][0]["choice"] == [0]
    assert result["candidates"][0]["loss"] < result["baseline_loss"]
    assert result["metric"] == "multires-spectrum-drum-attacks-v1"
