"""Instrument experts, GPU backend choice and onset timing, without model downloads."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from server import band_models, drum_model, experts, note_model, runner
from server.combine import combine
from server.cache import STAGE_FILES, stage_family
from server.options import Options, needs_stems
from test_pipeline import execute, pipeline  # noqa: F401  (shared fixture)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import gpu_backend  # noqa: E402


# --- GPU backends -----------------------------------------------------------------------

@pytest.mark.parametrize("name,target", [
    ("AMD Radeon RX 7600", "gfx1102"), ("AMD Radeon(TM) RX 7600", "gfx1102"), ("AMD Radeon RX 7900 XTX", "gfx1100"),
    ("AMD Radeon RX 9070 XT", "gfx1201"), ("AMD Radeon RX 7700 XT", "gfx1101"),
    ("AMD Radeon RX 7600 XT", None), ("AMD Radeon RX 7600S", None), ("AMD Radeon(TM) Graphics", None),
    ("AMD Radeon RX 580", None), ("Microsoft Remote Display Adapter", None), ("NVIDIA GeForce RTX 4070", None)])
def test_only_listed_radeon_cards_are_matched(name, target):
    assert gpu_backend.amd_target(name) == target


def test_radeon_and_nvidia_receive_matching_builds():
    amd = gpu_backend.choose("Auto", [], ["AMD Radeon RX 7600"])
    assert amd["backend"] == "AMD" and amd["packages"][0] == f"torch[device-gfx1102]=={gpu_backend.TORCH}+rocm{gpu_backend.ROCM}"
    pascal = gpu_backend.choose("Auto", [("NVIDIA GeForce GTX 1070", 6.1)], ["NVIDIA GeForce GTX 1070"])
    assert pascal["index"].endswith("/cu126") and pascal["packages"][0].endswith("+cu126")
    blackwell = gpu_backend.choose("NVIDIA", [("NVIDIA GeForce RTX 5070", 12.0)], [])
    assert blackwell["packages"][0].endswith("+cu128")


def test_both_vendors_can_be_selected_on_a_mixed_pc():
    nvidia, adapters = [("NVIDIA GeForce RTX 3060", 8.6)], ["AMD Radeon RX 7600", "NVIDIA GeForce RTX 3060"]
    assert gpu_backend.choose("Auto", nvidia, adapters)["backend"] == "NVIDIA"
    assert gpu_backend.choose("AMD", nvidia, adapters)["backend"] == "AMD"


def test_unsupported_gpu_uses_cpu_only_when_automatic():
    assert gpu_backend.choose("Auto", [("Old", 3.5)], ["AMD Radeon RX 580"])["backend"] == "CPU"
    assert gpu_backend.choose("CPU", [("NVIDIA", 8.6)], [])["backend"] == "CPU"
    for backend in ("AMD", "NVIDIA"):
        with pytest.raises(ValueError, match="Backend CPU"):
            gpu_backend.choose(backend, [], ["AMD Radeon RX 580"])


# --- Model files ------------------------------------------------------------------------

def test_band_models_require_the_published_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMLINE_DATA", str(tmp_path))
    content = b"weights"
    monkeypatch.setitem(band_models.MODELS, "drums", {**band_models.MODELS["drums"], "size": len(content), "sha256": "0"*64})
    assert "drums" not in band_models.installed()
    band_models.folder().mkdir(parents=True)
    path = band_models.folder()/band_models.MODELS["drums"]["file"]
    path.write_bytes(content)
    with pytest.raises(RuntimeError, match="WithBandModels"):
        band_models.verified("drums")
    band_models.MODELS["drums"]["sha256"] = band_models.digest(path)
    assert band_models.verified("drums") == path


def test_failed_download_never_leaves_a_usable_file(tmp_path, monkeypatch):
    import io
    monkeypatch.setenv("STEMLINE_DATA", str(tmp_path))
    monkeypatch.setattr(band_models.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"error page"))
    with pytest.raises(RuntimeError, match="ハッシュ"):
        band_models.install(["drums"], report=lambda text: None)
    assert list(band_models.folder().iterdir()) == []


# --- Decoding ---------------------------------------------------------------------------

def curve(frames, *centres):
    x = np.zeros((frames, note_model.KEYS), "float32")
    for frame, key, height in centres:
        for step, scale in ((0, 1), (1, .7), (2, .4), (3, .2)):
            x[frame-step, key] = x[frame+step, key] = height*scale
    return x


def test_decoder_keeps_repeated_notes_and_ends_them_at_the_next_attack():
    frame = np.zeros((300, 88), "float32")
    frame[50:200, 19] = .9
    output = dict(onset=curve(300, (50, 19, .9), (100, 19, .8)), offset=np.zeros((300, 88), "float32"),
                  frame=frame, velocity=np.full((300, 88), .5, "float32"))
    first, second = note_model.decode(output)
    assert (first["pitch"], second["pitch"]) == (40, 40)
    assert first["start"] == pytest.approx(.5) and first["end"] <= second["start"] == pytest.approx(1.0)
    assert second["end"] == pytest.approx(2.0)
    assert first["velocity"] == 64
    assert note_model.decode(output, onset=.95) == []


def test_transposed_passes_return_to_true_pitch_and_time(monkeypatch):
    audio, steps, reports = np.zeros(16000*3, "float32"), iter((4, 7)), []
    audio[16000] = 1

    def fake(model, samples, device, report=None):
        """The attack appears where the sped-up audio has it, at the raised key."""
        frames, key, attack = len(samples)//160, 20+next(steps), int(np.argmax(np.abs(samples)))//160
        output = {name: np.zeros((frames, 88), "float32") for name in note_model.OUTPUTS}
        output["onset"][attack-1:attack+2, key] = 1
        report(1, 1)
        return output
    monkeypatch.setattr(note_model, "activations", fake)
    onset = note_model.transposed(None, audio, report=lambda done, total: reports.append((done, total)))["onset"]
    frame, key = np.unravel_index(np.argmax(onset), onset.shape)
    assert onset.shape == (300, 88) and key == 20 and abs(frame-100) <= 2 and onset.max() == pytest.approx(1)
    assert np.delete(onset, 20, axis=1).max() == 0
    assert reports == [(1, 2), (2, 2)]


def test_bass_is_monophonic_and_prefers_the_confident_pitch():
    raw = [dict(start=0., end=1., pitch=28, velocity=80, confidence=.2), dict(start=.01, end=.5, pitch=40, velocity=80, confidence=.9),
           dict(start=.4, end=.9, pitch=31, velocity=80, confidence=.5)]
    notes = experts.monophonic(raw, "electric_bass")
    assert [n["pitch"] for n in notes] == [40, 31]
    assert notes[0]["end"] == notes[1]["start"]
    assert raw[0]["end"] == 1.


def test_drum_peaks_merge_double_triggers_and_keep_fast_hits():
    x = np.zeros(200, "float32")
    x[[20, 21, 60, 66]] = [.8, .9, .7, .6]
    frames, _ = drum_model.pick(x, .3)
    assert list(frames) == [21, 60, 66]
    assert len(drum_model.pick(np.zeros(0), .3)[0]) == 0


def test_louder_drum_hits_get_higher_velocity():
    audio = np.zeros(44100, "float32")
    t = np.arange(2000)/44100
    for start, gain in ((8820, .1), (22050, .8)):
        audio[start:start+2000] = gain*np.sin(2*np.pi*60*t)*np.exp(-t*60)
    quiet, loud = drum_model.velocities(drum_model.loudness(audio)[0], [20, 50], 0)
    assert 1 <= quiet < loud <= 127


def test_drum_filterbank_matches_the_published_input_size():
    assert drum_model.filterbank().shape == (84, 1024)


# --- Pipeline ---------------------------------------------------------------------------

@pytest.fixture
def fake_experts(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(experts, "installed", lambda: {"drums": tmp_path/"d", "bass": tmp_path/"b"})
    monkeypatch.setattr(experts, "verified", lambda name: tmp_path/name)
    def drums(path, weights, device):
        calls.append("drums")
        return [dict(instrument="drums", pitch=36, start=.02, end=.08, velocity=99, confidence=.9)]
    def bass(path, weights, device, instrument, report=None):
        calls.append(("bass", instrument))
        return [dict(instrument=instrument, pitch=33, start=.01, end=.05, velocity=80, confidence=.9)]
    monkeypatch.setattr(experts, "drums", drums)
    monkeypatch.setattr(experts, "bass", bass)
    return calls


def test_experts_replace_only_their_instruments_and_become_default(pipeline, fake_experts):  # noqa: F811
    result = execute(pipeline[0])
    assert result["default_candidate"] == "band"
    band, general = result["candidates"]["band"]["notes"], result["candidates"]["separated"]["notes"]
    group = {"drums", "electric_bass", "acoustic_bass"}
    assert [n for n in band if n["instrument"] not in group] == [n for n in general if n["instrument"] not in group]
    assert sorted((n["instrument"] in ("electric_bass", "acoustic_bass"), n["pitch"]) for n in band if n["instrument"] in group) == [(False, 36), (True, 33)]
    assert all("confidence" not in n for n in band)


def test_missing_weights_leave_the_existing_result_unchanged(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(experts, "installed", dict)
    result = execute(pipeline[0])
    assert set(result["candidates"]) == {"separated"} and result["default_candidate"] == "separated"


def test_experts_can_be_disabled(pipeline, fake_experts):  # noqa: F811
    result = execute(pipeline[0], experts="off")
    assert "band" not in result["candidates"] and fake_experts == []


def test_direct_mode_without_stems_never_runs_experts(pipeline, fake_experts):  # noqa: F811
    result = execute(pipeline[0], mode="direct")
    assert set(result["candidates"]) == {"direct"} and fake_experts == []


def test_combined_mode_starts_from_the_original_mix(pipeline, fake_experts):  # noqa: F811
    result = execute(pipeline[0], mode="compare")
    assert {"separated", "direct", "band"} <= set(result["candidates"]) and result["default_candidate"] == "band"
    band, direct = result["candidates"]["band"]["notes"], result["candidates"]["direct"]["notes"]
    others = {n["instrument"] for n in direct} - {"drums", "electric_bass", "acoustic_bass"}
    assert others and all(n in band for n in direct if n["instrument"] in others)
    assert [n["pitch"] for n in band if n["instrument"] == "drums"] == [36]


def test_combined_mode_works_without_experts(pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(experts, "installed", dict)
    result = execute(pipeline[0], mode="compare")
    assert result["default_candidate"] == "band" and result["candidates"]["band"]["experts"] == []


def test_stems_fill_only_families_the_mix_missed():
    note = lambda instrument, start, pitch=60: dict(instrument=instrument, pitch=pitch, start=start, end=start+1, velocity=80)  # noqa: E731
    guitar, keys = ("clean_electric_guitar", "distorted_electric_guitar"), ("acoustic_piano",)
    direct = [note("distorted_electric_guitar", 1), note("voice", 2)]
    stems = [note("clean_electric_guitar", 1.5), note("clean_electric_guitar", 31), note("acoustic_piano", 3),
             note("voice", 4), note("string_ensemble", 5)]
    result = combine(direct, stems, (guitar, keys))
    assert [(n["instrument"], n["start"]) for n in result] == [
        ("distorted_electric_guitar", 1), ("voice", 2), ("acoustic_piano", 3), ("clean_electric_guitar", 31)]
    assert combine([], [], (guitar, keys)) == []


def test_experts_only_needs_no_general_model(pipeline, fake_experts):  # noqa: F811
    job, calls = pipeline
    result = execute(job, experts="only", model="large", device="cpu")
    assert calls == ["separate"]
    assert set(result["candidates"]) == {"band"} and len(result["candidates"]["band"]["notes"]) == 2


def test_experts_only_reports_an_unsupported_instrument(pipeline, fake_experts):  # noqa: F811
    with pytest.raises(ValueError, match="ドラムかベース"):
        execute(pipeline[0], experts="only", instruments=["acoustic_piano"])
    with pytest.raises(ValueError, match="ローカル処理"):
        Options(experts="only", backend="runpod")
    assert Options(experts="only", backend="runpod", task="lyrics").experts == "only"


def test_experts_only_problems_are_explained_before_upload(connected):
    options = dict(experts="only", backend="runpod", remote_consent=True)
    response = connected.post("/api/jobs", files={"file": ("a.wav", b"x")}, data={"options": json.dumps(options)})
    assert response.status_code == 422 and "ローカル処理" in response.json()["detail"]


def test_section_outside_the_experts_uses_the_general_model(connected, server, monkeypatch):
    parent = connected.post("/api/demo").json()["id"]
    with server.db() as conn:
        conn.execute("UPDATE jobs SET options=? WHERE id=?", (json.dumps(Options(experts="only").model_dump()), parent))
    from server import patches
    seen = []
    def stop(app, options):
        seen.append(options.experts)
        raise patches.HTTPException(503, "stop")
    monkeypatch.setattr(patches, "preflight", stop)
    for instrument in ("clean_electric_guitar", "electric_bass"):
        connected.post(f"/api/jobs/{parent}/notes/retranscribe", json={"start": 0, "end": 1, "instruments": [instrument]})
    assert seen == ["auto", "only"]


def test_failed_expert_keeps_the_general_notes(pipeline, fake_experts, monkeypatch):  # noqa: F811
    def broken(name):
        raise RuntimeError("ハッシュ不一致")
    monkeypatch.setattr(experts, "_release", lambda device: None)
    monkeypatch.setattr(experts, "verified", broken)
    result = execute(pipeline[0])
    assert result["default_candidate"] == "separated" and {"drums", "electric_bass"} <= {n["instrument"] for n in result["candidates"]["separated"]["notes"]}
    assert len(result["warnings"]) == 2 and "ハッシュ不一致" in result["warnings"][0]
    with pytest.raises(RuntimeError, match="ハッシュ不一致"):
        execute(pipeline[0], experts="only")


def test_expert_that_hears_nothing_does_not_erase_the_part(pipeline, fake_experts, monkeypatch):  # noqa: F811
    monkeypatch.setattr(experts, "bass", lambda *args, **kwargs: [])
    result = execute(pipeline[0])
    band = result["candidates"]["band"]
    assert band["experts"] == ["drums"] and any(n["instrument"] == "electric_bass" for n in band["notes"])


def test_copied_notes_are_not_a_second_opinion(tmp_path):
    from server.review import review
    from server.selection import select
    audio = np.sin(2*np.pi*440*np.arange(32000)/16000).astype("float32")
    sf.write(tmp_path/"a.wav", audio, 16000)
    copied = dict(instrument="clean_electric_guitar", pitch=69, start=.5, end=1., velocity=80)
    other = dict(copied, pitch=57)
    chosen = select({"direct": {"notes": [copied]}, "separated": {"notes": [other]}, "band": {"notes": [copied]}},
                    tmp_path/"a.wav", baseline="band")
    scores = chosen["decisions"]["clean_electric_guitar"]["scores"]
    assert scores["direct"] == scores["band"] < .6
    flags = lambda band: json.dumps(review([dict(copied)], {"direct": {"notes": [dict(copied)]},  # noqa: E731
        "separated": {"notes": [other]}, "band": {"notes": [band]}}, tmp_path), ensure_ascii=False)
    assert "disagreement" in flags(dict(copied)) and "disagreement" not in flags(dict(copied, start=.51))


def test_cpu_plan_replaces_an_installed_gpu_build():
    assert gpu_backend.choose("CPU", [], [])["packages"] == ["torch==2.11.0+cpu", "torchaudio==2.11.0+cpu"]


def test_instrument_choice_limits_experts(pipeline, fake_experts):  # noqa: F811
    result = execute(pipeline[0], instruments=["acoustic_bass"])
    assert fake_experts == [("bass", "acoustic_bass")]
    assert {n["instrument"] for n in result["candidates"]["band"]["notes"]} == {"acoustic_bass"}


def test_expert_results_are_cached(pipeline, fake_experts):  # noqa: F811
    execute(pipeline[0])
    execute(pipeline[0])
    assert fake_experts == ["drums", ("bass", "electric_bass")]
    assert stage_family("expert-drums") == "expert"
    assert {"experts.py", "drum_model.py", "note_model.py"} <= set(STAGE_FILES["expert"])


def test_out_of_memory_moves_an_expert_to_the_cpu(monkeypatch):
    devices = []
    def run(device):
        devices.append(device)
        if device == "cuda":
            raise RuntimeError("HIP out of memory")
        return ["note"]
    monkeypatch.setattr(experts, "_release", lambda device: None)
    class Cache:
        pass
    cache = Cache()
    assert experts._with_cpu_fallback(run, "cuda", cache) == ["note"] and devices == ["cuda", "cpu"]
    assert cache.resource_events[0]["recovered"]
    with pytest.raises(RuntimeError, match="shape"):
        experts._with_cpu_fallback(lambda device: (_ for _ in ()).throw(RuntimeError("shape mismatch")), "cuda", cache)


def test_merge_keeps_the_bass_type_found_by_the_general_model():
    base = [dict(instrument="acoustic_bass", pitch=40, start=0, end=1, velocity=80), dict(instrument="voice", pitch=60, start=0, end=1, velocity=80)]
    expert = [dict(instrument="electric_bass", pitch=28, start=0., end=1., velocity=80, confidence=.8)]
    assert [(n["instrument"], n["pitch"]) for n in experts.merge(base, {"bass": expert})] == [("acoustic_bass", 28), ("voice", 60)]


def test_options_accept_older_saved_jobs():
    assert Options.model_validate({"model": "small"}).experts == "auto"
    assert needs_stems({"mode": "direct", "experts": "only"}) and not needs_stems({"mode": "direct", "experts": "auto"})


def test_dsp_bass_starts_with_the_attack(tmp_path):
    from server.specialists import monophonic
    sr, times, audio = 16000, (.5, 1.2, 1.9), np.zeros(16000*3)
    for start, pitch in zip(times, (33, 36, 40)):
        t = np.arange(round(.5*sr))/sr
        frequency = 440*2**((pitch-69)/12)
        audio[round(start*sr):round(start*sr)+len(t)] = .3*np.exp(-2*t)*sum(np.sin(2*np.pi*frequency*k*t)/k for k in (1, 2, 3))
    sf.write(tmp_path/"bass.wav", audio, sr)
    notes = monophonic(tmp_path/"bass.wav", "electric_bass")
    assert [n["pitch"] for n in notes] == [33, 36, 40]
    assert all(abs(n["start"]-start) < .08 for n, start in zip(notes, times)), [n["start"] for n in notes]
    assert all(a["end"] <= b["start"] for a, b in zip(notes, notes[1:]))


def test_rwc_reference_finds_bass_and_drum_tracks(tmp_path):
    import mido
    from evaluation import rwc_band
    midi = mido.MidiFile(ticks_per_beat=480)
    midi.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=1000000), mido.MetaMessage("set_tempo", tempo=500000, time=480*30)]))

    def track(name, program, pitch, channel, start):
        midi.tracks.append(mido.MidiTrack([
            mido.MetaMessage("track_name", name=name), mido.Message("program_change", program=program, channel=channel),
            mido.Message("note_on", note=pitch, velocity=90, channel=channel, time=start),
            mido.Message("note_off", note=pitch, channel=channel, time=480)]))
    after = 480*30+960                     # one second after the window opens, at the new tempo
    track("BASS", 33, 40, 0, after)
    track("BASS", 33, 40, 1, after+10)     # doubled part: one audible note
    track("LEAD", 38, 72, 2, after)        # bass program, melody range
    track("DRUM LOOP", 48, 36, 3, after)   # drums outside channel 10
    track("VOCAL", 33, 45, 4, after)
    track("BASS", 33, 41, 5, 480)          # before the window
    midi.save(tmp_path/"a.mid")
    notes = rwc_band.reference(tmp_path/"a.mid", vocal_tracks={5})
    assert [(n["instrument"], n["pitch"]) for n in notes] == [("bass", 40), ("kick", 60)]
    assert all(n["start"] == pytest.approx(1) for n in notes) and notes[0]["end"] == pytest.approx(1.51, abs=.01)
    predicted = [dict(instrument="acoustic_bass", pitch=40, start=1.03, end=1.5, velocity=80), dict(instrument="drums", pitch=35, start=1.2, end=1.3, velocity=80)]
    counted = rwc_band.counts(notes, rwc_band.prepare(predicted))
    assert counted["bass"] == counted["bass_offset"] == (1, 1, 1) and counted["drums"] == (0, 1, 1)
