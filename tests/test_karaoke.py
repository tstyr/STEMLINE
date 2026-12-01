import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import mido
import numpy as np
import pytest
import soundfile as sf

from server import karaoke_audio
from server.karaoke import Settings, audio_key
from server.karaoke_video import Scene, encode, scene_data, units

RATE = 44100
SETTINGS = Settings().model_dump()


def voice(pitch, start, end):
    return {"instrument": "voice", "pitch": pitch, "start": start, "end": end, "velocity": 80}


def sine(length=1):
    phase = 2*np.pi*440*np.arange(round(RATE*length))/RATE
    return np.sin(phase)*.2


def test_pitch_and_midi_keep_clip_relative_time(tmp_path):
    (tmp_path/"karaoke").mkdir()
    audio = np.r_[np.zeros(RATE//4), sine(.5), np.zeros(RATE//4)]
    sf.write(tmp_path/"stem_vocals.wav", np.column_stack([audio, audio]), RATE)
    assert karaoke_audio.melody(tmp_path, lambda *_: None)["backend"] == "yin-cpu"
    take = json.loads((tmp_path/"karaoke/melody.json").read_bytes())
    assert len(take["notes"]) == 1
    note = take["notes"][0]
    assert note["pitch"] == 69 and .20 < note["start"] < .29 and .71 < note["end"] < .81
    midi = mido.MidiFile(tmp_path/"karaoke/melody.mid")
    assert any(event.type == "note_on" and event.note == 69 for event in midi)
    with np.load(tmp_path/"karaoke/f0.npz") as raw:
        assert 438 < np.median(raw["values"][32:67, 0]) < 442


def test_progress_json_retries_a_transient_sharing_violation(tmp_path, monkeypatch):
    attempts = []
    replace = Path.replace

    def retry(path, target):
        attempts.append(target)
        if len(attempts) == 1:
            raise PermissionError("temporary sharing violation")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", retry)
    path = tmp_path/"progress.json"
    karaoke_audio.write_json(path, {"stage": "進行中"})
    assert len(attempts) == 2
    assert json.loads(path.read_bytes()) == {"stage": "進行中"}


def test_pitch_suppresses_only_short_excursions_between_stable_notes():
    pitches = np.repeat([69, 69.58, 69, 0, 71, 69], [30, 10, 24, 13, 30, 20])
    values = np.column_stack((np.where(pitches > 0, 440*2**((pitches-69)/12), 0), np.ones(len(pitches))))
    notes = karaoke_audio.f0_notes(values, len(pitches)*.01)
    assert [note["pitch"] for note in notes] == [69, 71, 69]
    assert notes[0]["end"] == pytest.approx(.64)
    assert notes[1]["start"] == pytest.approx(.77)


def test_preparation_reuses_aligned_sources_and_retries_on_cpu(tmp_path, monkeypatch):
    audio = sine(.2)
    stereo = np.column_stack([audio, audio])
    sf.write(tmp_path/"audio.wav", stereo, RATE)
    for name in karaoke_audio.STEMS:
        sf.write(tmp_path/f"stem_{name}.wav", stereo, RATE)
    calls = []
    def separation(folder, device, options, **kwargs):
        calls.append((device, options["window_seconds"]))
        if device == "cuda":
            raise RuntimeError("HIP out of memory")
        for name in karaoke_audio.STEMS:
            sf.write(folder/f"stem_{name}.wav", stereo/4, RATE)
    torch = SimpleNamespace(__version__="test", cuda=SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(karaoke_audio, "separate", separation)
    assert karaoke_audio.prepare(tmp_path, {"device": "cuda"}, lambda *_: None)["reused"]
    assert not calls
    (tmp_path/"stem_vocals.wav").unlink()
    result = karaoke_audio.prepare(tmp_path, {"device": "cuda", "use_cache": False}, lambda *_: None)
    assert result["device"] == "cpu" and result["fallback"]
    assert [call[0] for call in calls] == ["cuda", "cpu"] and calls[-1][1] == 30
    assert karaoke_audio.aligned(tmp_path/"stem_vocals.wav", tmp_path/"audio.wav")


def test_both_backings_have_identical_sample_alignment_and_guide_update(tmp_path):
    for name, peak in {"audio": .4, "stem_vocals": .15, "stem_drums": .15, "stem_bass": .06, "stem_other": .04}.items():
        a = np.zeros((RATE, 2), dtype="float32")
        a[8700] = peak
        sf.write(tmp_path/f"{name}.wav", a, RATE, subtype="FLOAT")
    notes = [voice(69, .31, .68)]
    outputs = []
    for method in ("sum", "subtract"):
        work = tmp_path/method
        work.mkdir()
        settings = {**SETTINGS, "backing": method}
        karaoke_audio.build_audio(tmp_path, work, {"settings": settings, "notes": notes}, lambda *_: None)
        wave = sf.read(work/"mix.wav")[0]
        assert np.where(wave[:, 0] > .20)[0].tolist() == [8700]
        outputs.append(wave)
    assert np.allclose(*outputs, atol=1/32768)
    key = audio_key(tmp_path, SETTINGS, notes)
    assert key == audio_key(tmp_path, {**SETTINGS, "accent": "#123456"}, notes)
    new = [voice(72, .48, .77)]
    assert key != audio_key(tmp_path, SETTINGS, new)
    old_guide = sf.read(tmp_path/"sum/guide.wav")[0]
    karaoke_audio.build_audio(tmp_path, tmp_path/"sum", {"settings": SETTINGS, "notes": new}, lambda *_: None)
    changed = sf.read(tmp_path/"sum/guide.wav")[0]
    assert abs(old_guide[round(.4*RATE)]) > .00001 or np.any(old_guide[15500:17500])
    assert not changed[:round(.48*RATE)].any()


def test_lyric_units_and_scene_obey_word_timing():
    lyric = {"text": "歌声", "start": .3, "end": 1.1, "words": [{"text": "歌声", "start": .4, "end": .8}]}
    assert [unit[0] for unit in units(lyric)] == ["歌", "声"]
    assert units(lyric)[1][1] == pytest.approx(.6)
    manual = {**lyric, "word_timing": "manual"}
    assert units(manual) == [["歌声", .4, .8]]
    assert units({**lyric, "text": "新しい"})[0][1] == .3
    scene = Scene(scene_data([voice(73, .5, 1)], {"segments": [lyric]}), SETTINGS)
    assert scene.state(.2)[-2] is None
    assert scene.state(.5)[-2]["text"] == lyric["text"]
    frame = np.asarray(scene.frame(.65, 1280, 720))
    assert np.any(np.all(frame == (229, 186, 115), axis=2))


def test_lyric_phrases_preserve_ruby_and_use_phrase_pages():
    lyric = {"text": "夜明けの風が静かに吹く。遠くの街の明かりを数えて帰ろう",
             "start": 1.0, "end": 8.0}
    lyrics = {"language": "ja", "segments": [lyric, {"text": "また明日", "start": 8.3, "end": 9.3}]}
    data = scene_data([voice(65, 1.1, 1.7), voice(67, 6.03, 6.7)], lyrics, SETTINGS, 15)
    assert len(data["lines"]) == 3
    assert "".join(line["text"] for line in data["lines"][:2]) == lyric["text"]
    assert any(data["lines"][0]["text"][a:b] == "風" and word == "かぜ"
               for a, b, word in data["lines"][0]["readings"])
    assert len(data["pages"]) > 1
    scene = Scene(data, SETTINGS)
    assert scene.state(1.2)[0] == scene.state(4.0)[0] == 0
    assert scene.state(7.0)[0] > 0


def test_retry_uses_prior_separation_pitch_and_audio_when_lyrics_fail(tmp_path, monkeypatch):
    from server import karaoke_worker

    stereo = np.column_stack([sine(.3)]*2)
    sf.write(tmp_path/"audio.wav", stereo, RATE)
    for name in karaoke_audio.STEMS:
        sf.write(tmp_path/f"stem_{name}.wav", stereo/4, RATE)
    monkeypatch.setattr(karaoke_worker.importlib.util, "find_spec", lambda _: True)
    work = tmp_path/"run"
    work.mkdir()
    valid = {"segments": [{"start": .02, "end": .27, "text": "風"}]}
    attempts = []

    def recognize(_, opts, report, *, persist):
        attempts.append(opts["lyrics_mode"])
        if len(attempts) == 1:
            raise RuntimeError("test lyrics failure")
        return valid

    monkeypatch.setattr(karaoke_worker, "lyrics", recognize)
    result = karaoke_worker.produce(tmp_path, work, {"settings": SETTINGS, "options": {}}, lambda *_: None)
    assert [item["stage"] for item in result["issues"]] == ["歌詞認識・同期"]
    files = [tmp_path/"karaoke/melody.json", *tmp_path.glob("karaoke/audio/*/*.wav")]
    assert len(files) == 4
    mtime = [path.stat().st_mtime_ns for path in files]
    result = karaoke_worker.produce(tmp_path, work, {"settings": SETTINGS, "options": {}}, lambda *_: None)
    assert result["issues"] == []
    assert [path.stat().st_mtime_ns for path in files] == mtime
    assert json.loads((tmp_path/"karaoke/lyrics.json").read_bytes()) == valid


def test_catalog_checks_duration_and_title_before_lyrics(monkeypatch):
    import httpx
    from server.karaoke_catalog import lookup

    metadata = {"title": "日暮れ", "artist": "作曲家", "duration": 183.1}
    item = {"trackName": "日暮れ", "artistName": "作曲家", "duration": 183,
            "syncedLyrics": "[00:17.00]夜の風が吹く", "plainLyrics": "夜の風が吹く"}

    def get(url, **kwargs):
        assert kwargs["params"]["duration"] == 183
        return httpx.Response(200, json=item, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", get)
    assert lookup(metadata) == item["syncedLyrics"]
    item["duration"] = 189
    assert lookup(metadata) is None


def test_partial_lyrics_keep_other_lines_and_add_sample_offset(tmp_path, monkeypatch):
    from server import karaoke_worker

    sf.write(tmp_path/"stem_vocals.wav", np.column_stack([sine(2)]*2), RATE)
    work = tmp_path/"run"
    work.mkdir()
    original = {"mode": "align", "language": "ja", "model": "test", "source": "vocals",
                "segments": [{"start": .1, "end": .4, "text": "前"}, {"start": .8, "end": 1, "text": "古い"}]}

    def sync(directory, options, report, persist):
        assert sf.info(directory/"stem_vocals.wav").frames == round(.5*RATE)
        assert not persist
        return {**original, "segments": [{"start": .1, "end": .35, "text": "次",
                                          "words": [{"start": .12, "end": .34, "text": "次"}]}]}

    monkeypatch.setattr(karaoke_worker, "lyrics", sync)
    result = karaoke_worker.sync_lyrics(tmp_path, work, {"options": {}, "lyrics": original,
                                                         "lyrics_range": [.75, 1.25]}, lambda *_: None)
    assert [line["text"] for line in result["segments"]] == ["前", "次"]
    assert result["segments"][1]["start"] == pytest.approx(.85)
    assert result["segments"][1]["words"][0]["start"] == pytest.approx(.87)


def test_karaoke_video_is_real_1080p_aac_mp4(tmp_path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        pytest.skip("ffprobe is not installed")
    sf.write(tmp_path/"test.wav", np.column_stack([sine(.3)]*2), RATE)
    render = {"duration": .3, "settings": {**SETTINGS, "width": 1920, "fps": 60, "encoder": "cpu"},
              "scene": scene_data([voice(67, .04, .22)], None)}
    assert encode(tmp_path, render, tmp_path/"test.wav", lambda *_: None) == "libx264"
    info = json.loads(subprocess.check_output([ffprobe, "-v", "error", "-show_streams", "-of", "json",
                                               str(tmp_path/"video.mp4")]))
    video, audio = info["streams"]
    assert (video["codec_name"], video["width"], video["height"], video["r_frame_rate"]) == ("h264", 1920, 1080, "60/1")
    assert (audio["codec_name"], audio["sample_rate"], audio["channels"]) == ("aac", "48000", 2)
    assert abs(float(video["duration"])-float(audio["duration"])) <= 1/60


def test_project_round_trip_and_access(connected, server):
    from fastapi.testclient import TestClient

    job = connected.post("/api/demo").json()["id"]
    api = f"/api/jobs/{job}/karaoke"
    original = connected.get(api)
    assert original.status_code == 200
    with TestClient(server.app, base_url="http://remote.stemline.test") as remote:
        assert remote.get(api).status_code == 401
    assert connected.post(api+"/background", files={"file": ("a.svg", b"<svg/>", "image/svg+xml")}).status_code == 422
    assert connected.post(api+"/background", files={"file": ("a.png", b"not a png", "image/png")}).status_code == 422
    lyrics = {"mode": "align", "language": "ja", "model": "manual", "source": "vocals",
              "segments": [{"start": .2, "end": .5, "text": "歌う", "ruby": "うたう"}]}
    settings = {**SETTINGS, "guide": .35}
    notes = [voice(69, .2, .5)]
    update = connected.put(api, json={"settings": settings, "notes": notes, "lyrics": lyrics})
    assert update.status_code == 200
    assert connected.get(api+"/melody.mid").content.startswith(b"MThd")
    archive = connected.get(f"/api/jobs/{job}/project").content
    restored = connected.post("/api/projects/import", files={"file": ("karaoke.zip", archive, "application/zip")})
    assert restored.status_code == 201, restored.text
    after = connected.get(f"/api/jobs/{restored.json()['id']}/karaoke").json()
    assert after["melody"]["notes"] == notes
    assert after["lyrics"]["segments"][0]["ruby"] == "うたう"
    assert after["settings"]["guide"] == .35


def test_cancel_uses_existing_process_monitor(connected, monkeypatch):
    from server import karaoke

    def slow_start(_):
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    monkeypatch.setattr(karaoke.audio_exports, "start", slow_start)
    job = connected.post("/api/demo").json()["id"]
    api = f"/api/jobs/{job}/karaoke/runs"
    created = connected.post(api, json={"kind": "guide"})
    assert created.status_code == 201, created.text
    path = api+"/"+created.json()["id"]
    assert connected.post(path+"/cancel").json()["status"] == "cancelled"
    assert connected.get(path+"/download").status_code == 404
    deadline = time.monotonic()+3
    while any(server_path.endswith(created.json()["id"]) for server_path in list(karaoke.tones.ACTIVE)) and time.monotonic() < deadline:
        time.sleep(.05)
    assert connected.get(path).json()["status"] == "cancelled"


def test_lrclib_search_sends_metadata_only_and_honors_retry_after(connected, monkeypatch):
    import httpx
    from server import karaoke

    calls = []
    monkeypatch.setattr(karaoke, "SEARCH_AFTER", 0.)

    def search(url, **kwargs):
        calls.append(kwargs)
        return httpx.Response(429, headers={"Retry-After": "4"}, request=httpx.Request("GET", url))

    monkeypatch.setattr(karaoke.httpx, "get", search)
    job = connected.post("/api/demo").json()["id"]
    route = f"/api/jobs/{job}/karaoke/lyrics/search"
    payload = {"track": "Sample title", "artist": "Sample artist", "duration": 3}
    first = connected.post(route, json=payload)
    assert first.status_code == 429 and first.headers["Retry-After"] == "4"
    assert connected.post(route, json=payload).status_code == 429
    assert len(calls) == 1
    assert calls[0]["params"] == {"track_name": payload["track"], "artist_name": payload["artist"]}
