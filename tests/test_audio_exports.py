import io
import json
import zipfile

import numpy as np
import soundfile as sf

from server.audio_export_worker import SR, render, render_track
from server.performance_mix import blend_gain, expressive_notes, reference_levels


def test_audio_export_writes_stereo_formats_with_aligned_tail(tmp_path):
    tracks = [{"instrument": name} for name in ("acoustic_piano", "drums")]
    (tmp_path/"request.json").write_text(json.dumps({
        "duration": 1, "tracks": tracks, "formats": ["wav", "flac", "mp3"],
    }))

    def renderer(track, duration):
        phase = np.arange(round(SR*duration))*2*np.pi*440/SR
        return np.stack((.2*np.sin(phase), .2*np.sin(phase))).astype(np.float32)

    render(tmp_path, renderer)
    with zipfile.ZipFile(tmp_path/"audio.zip") as archive:
        assert len(archive.namelist()) == 6
        for filename in archive.namelist():
            with sf.SoundFile(io.BytesIO(archive.read(filename))) as audio:
                assert audio.samplerate == SR and audio.channels == 2
                assert abs(audio.frames/SR-2.5) < .05
                assert np.max(np.abs(audio.read(2205))) > .1


def test_audio_export_resolves_only_saved_parts_and_trusted_chains(connected, server, monkeypatch):
    from server import audio_exports, tones

    job = connected.post("/api/demo").json()["id"]
    base = f"/api/jobs/{job}/audio-exports"
    monkeypatch.setattr(audio_exports, "routes", lambda parts: iter([]))
    monkeypatch.setattr(tones, "probe", lambda: False)
    assert connected.post(base, json={"formats":["mp3"], "part":"unavailable"}).status_code == 422
    assert connected.post(base, json={"formats":["opposite"]}).status_code == 422
    assert connected.post(base, json={"formats":["wav"], "plugin":"arbitrary.vst3"}).status_code == 422
    assert connected.post(base, json={"formats":["wav"]}).status_code == 409
    assert connected.post(base, json={"formats":["wav"], "part":"acoustic_piano", "include_vocals":True}).status_code == 422


def test_vocal_mix_adds_original_vocal_once_and_keeps_part_tracks(tmp_path):
    voice = np.zeros((SR, 2), dtype=np.float32)
    voice[SR//2:, 0] = .2
    stem = tmp_path/"vocals.wav"
    sf.write(stem, voice, SR, subtype="FLOAT")
    (tmp_path/"request.json").write_text(json.dumps({
        "duration": 1, "tracks": [{"instrument": "acoustic_piano"}], "formats": ["wav"],
        "vocals": str(stem),
    }))

    def accompaniment(track, duration):
        return np.full((1, round(duration*SR)), .1, dtype=np.float32)

    render(tmp_path, accompaniment)
    with zipfile.ZipFile(tmp_path/"audio.zip") as archive:
        assert set(archive.namelist()) == {"vocals.wav", "acoustic_piano.wav", "mix.wav"}
        samples = {name: sf.read(io.BytesIO(archive.read(name+".wav")), always_2d=True)[0]
                   for name in ("vocals", "acoustic_piano", "mix")}
    assert np.allclose(samples["mix"], samples["vocals"]+samples["acoustic_piano"], atol=1e-6)
    assert np.allclose(samples["vocals"][:SR], voice, atol=1e-6)
    assert not samples["vocals"][SR:].any()


def test_reference_adds_performance_dynamics_without_editing_notes(tmp_path):
    path = tmp_path/"drums.wav"
    source = np.zeros(4*SR, dtype=np.float32)
    notes = []
    for i in range(10):
        start = .1+.3*i
        index = round(start*SR)
        samples = np.arange(SR//20)/SR
        source[index:index+len(samples)] = .006*(i+1)*np.sin(2*np.pi*80*samples)
        notes.append({"pitch":36,"start":start,"end":start+.1,"velocity":80})
    notes[2]["velocity"] = 92
    sf.write(path, source, SR, subtype="FLOAT")
    track = {"instrument":"drums","reference":str(path),"notes":notes}
    adapted = expressive_notes(track, SR)
    assert adapted[0]["velocity"] < 80 < adapted[-1]["velocity"]
    assert adapted[2] == notes[2] and notes[-1]["velocity"] == 80
    assert [n["start"] for n in adapted] == [n["start"] for n in notes]
    sparse = {**track, "instrument": "acoustic_guitar", "notes": notes[:1]}
    levels = reference_levels([track, sparse], SR)
    assert np.isclose(levels["drums"], np.sqrt(np.mean(source**2)*10/11))
    assert np.isclose(levels["acoustic_guitar"], np.sqrt(np.mean(source**2)/11))
    provisional = np.full((2,SR), .2, dtype=np.float32)
    assert np.isclose(blend_gain(provisional, .06, .2, SR), .3)


def test_export_uses_installed_drum_kit_mapping_without_editing_notes(monkeypatch):
    import sys
    from types import SimpleNamespace

    played = []
    plugin = SimpleNamespace(add_midi_note=lambda *note: played.append(note))
    engine = SimpleNamespace(make_plugin_processor=lambda *args: plugin,
                             load_graph=lambda graph: True, render=lambda duration: True,
                             get_audio=lambda: np.zeros((2, SR), dtype=np.float32))
    monkeypatch.setitem(sys.modules, "dawdreamer", SimpleNamespace(RenderEngine=lambda *args: engine))
    note = {"pitch": 44, "velocity": 89, "start": .25, "end": .5}
    track = {"instrument": "drums", "plugin": "test.vst3", "general_midi": False,
             "notes": [note], "note_map": {"44": 42}}
    render_track(track, 1.)
    render_track({**track, "instrument": "acoustic_piano"}, 1.)
    assert played == [(42, 89, .25, .25), (44, 89, .25, .25)]
    assert note["pitch"] == 44
