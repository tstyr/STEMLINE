import io

import mido
import pytest

from evaluation.compare import count_matches, evaluate, read_midi
from server.music import PROGRAMS, midi_bytes


def note(instrument="acoustic_piano", pitch=60, start=0.5, end=1.5):
    return dict(instrument=instrument, pitch=pitch, start=start, end=end, velocity=80)


def test_midi_preserves_seconds_across_tempo_and_percussion(tmp_path):
    notes = [note(), note("drums", 36, .7, .8), note("electric_bass", 40, 3, 4)]
    path = tmp_path / "roundtrip.mid"
    path.write_bytes(midi_bytes(notes, 73))
    result = read_midi(path)
    assert len(result) == 3
    for original in notes:
        found = next(n for n in result if n["instrument"] == original["instrument"])
        assert found["pitch"] == original["pitch"]
        assert found["start"] == pytest.approx(original["start"], abs=.002)
        assert found["end"] == pytest.approx(original["end"], abs=.002)


def test_midi_more_than_15_pitched_instruments_uses_ports():
    notes = [note(name) for name in PROGRAMS if name != "drums"]
    midi = mido.MidiFile(file=io.BytesIO(midi_bytes(notes)))
    addresses = []
    for track in midi.tracks[1:]:
        port = next(m.port for m in track if m.type == "midi_port")
        channel = next(m.channel for m in track if m.type == "program_change")
        assert channel != 9
        addresses.append((port, channel))
    assert len(set(addresses)) == len(notes)


def test_overlap_is_trimmed_without_stuck_notes(tmp_path):
    path = tmp_path / "overlap.mid"
    path.write_bytes(midi_bytes([note(start=0, end=2), note(start=1, end=3)]))
    result = read_midi(path)
    assert len(result) == 2 and result[0]["end"] == pytest.approx(1)


def test_model_fallback_program_names_are_preserved(tmp_path):
    path = tmp_path / "fallback.mid"
    path.write_bytes(midi_bytes([note("program_100")]))
    mid = mido.MidiFile(path)
    assert any(m.type == "program_change" and m.program == 100 for track in mid.tracks for m in track)


def test_instrument_mistakes_and_duplicates_are_penalized():
    reference = [note()]
    wrong_instrument = [note("electric_bass")]
    assert count_matches(reference, wrong_instrument) == (0, 1, 1)
    assert count_matches(reference, wrong_instrument, instrument_aware=False) == (1, 1, 1)
    assert count_matches(reference, reference * 2) == (1, 1, 2)
    assert count_matches(reference, []) == (0, 1, 0)


def test_onset_and_offset_constraints_are_independent():
    assert count_matches([note()], [note(start=.56)]) == (0, 1, 1)
    assert count_matches([note()], [note(end=2)]) == (1, 1, 1)
    assert count_matches([note()], [note(end=2)], offsets=True) == (0, 1, 1)
    assert count_matches([note("drums")], [], offsets=True) == (0, 0, 0)


def test_midi_parser_reads_global_tempo_changes(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000),
                           mido.MetaMessage("set_tempo", tempo=1000000, time=480)])
    events = mido.MidiTrack([mido.Message("note_on", note=60, velocity=90, time=480),
                            mido.Message("note_off", note=60, time=480)])
    mid.tracks.extend([tempo, events]);path = tmp_path / "tempo.mid";mid.save(path)
    result = read_midi(path)
    assert result[0]["start"] == pytest.approx(.5)
    assert result[0]["end"] == pytest.approx(1.5)


def test_positive_synthetic_result_does_not_claim_goal_achieved(tmp_path):
    import json
    (tmp_path / "truth.mid").write_bytes(midi_bytes([note()]))
    (tmp_path / "bad.mid").write_bytes(midi_bytes([note(pitch=70)]))
    manifest = {"baseline": {"source": "https://muscriptor.kyutai.org/"}, "candidate": {"kind": "automatic"},
                "songs": [{"id": f"synthetic-{i}", "reference": "truth.mid", "baseline": "bad.mid", "candidate": "truth.mid"} for i in range(3)]}
    path = tmp_path / "manifest.json";path.write_text(json.dumps(manifest), encoding="utf-8")
    result = evaluate(path, bootstrap_samples=100)
    assert result["onset_micro_f1_gain"] == 1
    assert not result["automatic_metric_gate_pass"]  # fewer than 20 test recordings
    assert not result["final_goal_achieved"]
