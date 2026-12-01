import io
import json
import time
from types import SimpleNamespace

import mido
import pytest

from server.lyrics import Lyrics, decode, export, lrc_windows, suppress_empty_vocal_lines, timestamp
from server.music import midi_bytes


@pytest.fixture
def lyrics():
    return {"mode": "extract", "language": "ja", "source": "original", "model": "test-fixture",
            "segments": [{"start": .5, "end": 1.5, "text": "歌詞の例", "words": [{"start": .5, "end": 1.5, "text": "歌詞の例"}]}],
            "warnings": []}


def test_subtitle_rounding_offsets_and_word_json(lyrics):
    assert timestamp(59.9996) == "00:01:00.000"
    assert export(lyrics, "srt", 60).startswith("1\n00:01:00,500 --> 00:01:01,500")
    assert export(lyrics, "lrc", 60).startswith("[01:00.50]歌詞の例")
    assert export(lyrics, "vtt").startswith("WEBVTT\n")
    result = json.loads(export(lyrics, "json", 60))
    assert result["segments"][0]["words"][0]["start"] == 60.5
    assert lyrics["segments"][0]["start"] == .5  # exports must not change saved timing


def test_invalid_lyric_timing_is_rejected(lyrics):
    lyrics["segments"][0]["end"] = .1
    with pytest.raises(ValueError):
        Lyrics.model_validate(lyrics)


def test_japanese_lyrics_are_embedded_in_midi(lyrics):
    output = midi_bytes([], 87, lyrics["segments"])
    mid = mido.MidiFile(file=io.BytesIO(output), charset="utf8")
    events = [m for track in mid.tracks for m in track if m.type == "lyrics"]
    assert len(events) == 1 and events[0].text == "歌詞の例"
    assert mido.tick2second(events[0].time, 480, mido.bpm2tempo(87)) == pytest.approx(.5, abs=.002)


def test_editing_line_clears_old_word_alignment_and_download_uses_new_text(connected, server, lyrics):
    job_id = connected.post("/api/demo").json()["id"]
    path = server.DATA / "jobs" / job_id / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"));result["lyrics"] = lyrics
    server.atomic_json(path, result)
    lyrics["segments"][0]["text"] = "修正した歌詞"
    response = connected.put(f"/api/jobs/{job_id}/lyrics", json=lyrics)
    assert response.status_code == 200
    detail = connected.get(f"/api/jobs/{job_id}").json()
    assert detail["lyrics_edited"]["segments"][0]["words"] == []
    assert "修正した歌詞" in connected.get(f"/api/jobs/{job_id}/lyrics/download?format=lrc").text
    lyrics["segments"][0]["end"] = 20
    assert connected.put(f"/api/jobs/{job_id}/lyrics", json=lyrics).status_code == 422


def test_lyrics_only_does_not_require_midi_model(connected, server, monkeypatch):
    monkeypatch.setattr(server, "probe", lambda: {"engine_ready": False, "lyrics": False, "device": "cpu"})
    result = connected.post("/api/jobs", files={"file": ("a.wav", b"invalid")}, data={"options": '{"task":"lyrics"}'})
    assert result.status_code == 503 and "歌詞エンジン" in result.json()["detail"]


def test_alignment_requires_text_and_language_before_upload(connected):
    result = connected.post("/api/jobs", files={"file": ("a.wav", b"invalid")},
                            data={"options": '{"task":"lyrics","lyrics_mode":"align","lyrics_text":"example"}'})
    assert result.status_code == 422


def test_lyrics_engine_failure_keeps_completed_midi_downloadable(connected, server, monkeypatch):
    from server.midi_checkpoint import save_midi_checkpoint

    job_id = connected.post("/api/demo").json()["id"]
    directory = server.DATA/"jobs"/job_id
    job = server.detail(job_id)
    candidate = job["result"]["candidates"]["direct"]
    options = {**job["options"], "task": "both"}
    save_midi_checkpoint(directory, options, {"default_candidate": "direct", "candidates": {"direct": candidate}})
    monkeypatch.setattr(server, "command", lambda *a, **kw: SimpleNamespace(
        stdout=["RuntimeError: DefaultCPUAllocator: not enough memory\n"], wait=lambda: 1, poll=lambda: 1))
    server.update(job_id, options=json.dumps(options), status="queued", demo=0)
    deadline = time.monotonic()+5
    while time.monotonic()<deadline:
        current = connected.get(f"/api/jobs/{job_id}").json()
        if current["status"] not in {"running", "queued"}:
            break
        time.sleep(.05)
    assert current["status"] == "done"
    assert current["result"]["lyrics_error"]
    assert connected.get(f"/api/jobs/{job_id}/download").content.startswith(b"MThd")


def test_lrc_windows_keep_repeats_and_project_offset():
    text = "[ar:自作]\n[offset:200]\n[00:00.100]区間外\n[00:11.40][00:16.50]繰り返し\n[00:18.800]\n"
    windows = lrc_windows(text, 11.0, origin=9.5)
    assert [window["text"] for window in windows] == ["繰り返し", "繰り返し"]
    assert [window["cue"] for window in windows] == pytest.approx([1.7, 6.8])
    assert windows[0]["end"] <= windows[1]["start"]
    assert windows[1]["end"] < 9.1
    assert lrc_windows("改行付きの普通の歌詞", 11) is None


def test_lrc_aligns_each_line_locally_and_keeps_unreliable_lyrics():
    def align_words(signal, lines, **kwargs):
        assert kwargs["language"] == "ja" and not kwargs["normalize_text"]
        assert lines[0]["end"] <= lines[1]["start"]
        return SimpleNamespace(to_dict=lambda: {"segments": [
            {"words": [{"word": "空を歌う", "start": 1.1, "end": 2.1, "probability": .9}]},
            {"words": [{"word": "夜", "start": 7.3, "end": 7.7, "probability": .2}]},
        ]})

    model = SimpleNamespace(align_words=align_words)
    options = {"lyrics_mode":"align", "lyrics_language":"ja", "lyrics_text":"[00:01.00]空を歌う\n[00:07.00]夜が明ける"}
    lines, language, anchored = decode(model, None, options, 10, lambda *_: None)
    assert anchored and language == "ja"
    assert lines[0]["start"] == 1.1 and lines[0]["word_timing"] == "estimated"
    assert not lines[0]["needs_review"]
    assert lines[1]["text"] == "夜が明ける" and lines[1]["start"] == 7
    assert lines[1]["words"] == [] and lines[1]["needs_review"]


def test_quality_transcription_requests_beam_search_and_marks_weak_result():
    calls = []

    def transcribe(signal, **options):
        calls.append(options)
        return SimpleNamespace(to_dict=lambda: {"language":"ja", "segments":[{
            "start": .1, "end": .3, "text": "歌詞", "words":[
                {"word":"歌詞", "start":.1, "end":.3, "probability":.2}]}]})

    lines, _, anchored = decode(SimpleNamespace(transcribe=transcribe), None,
                                {"lyrics_quality": "quality", "lyrics_language": "ja"}, 1, lambda *_: None)
    assert not anchored and lines[0]["needs_review"]
    assert calls[0]["beam_size"] == 5 and calls[0]["nonspeech_skip"] > 2


def test_quality_silence_filter_uses_audio_even_for_high_confidence_words():
    import numpy as np

    time = np.arange(16000*6)/16000
    backing = np.sin(2*np.pi*110*time)*.002
    vocals = np.sin(2*np.pi*210*time)*.07*((time > 1)&(time < 2.5))
    supported = {"start": 1., "end": 2.5, "text": "夜明け"}
    unsupported = {"start": 4., "end": 5.5, "text": "ご視聴ありがとうございました"}
    assert suppress_empty_vocal_lines(backing+vocals, [supported, unsupported]) == [supported]
