import io
import json
import zipfile

import numpy as np
import soundfile as sf

from server.audio_export_worker import SR, render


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
