"""Instrument-aware, one-to-one note evaluation against captured public-Web MIDI."""
import argparse
import bisect
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import mido
import numpy as np

from server.music import PROGRAMS

GM_GROUPS = [
    ("acoustic_piano", [0, 1, 3, 6, 7]), ("electric_piano", [2, 4, 5]),
    ("chromatic_percussion", list(range(8, 16))), ("organ", list(range(16, 24))),
    ("acoustic_guitar", [24, 25]), ("clean_electric_guitar", [26, 27, 28]),
    ("distorted_electric_guitar", [29, 30, 31]), ("acoustic_bass", [32, 35]),
    ("electric_bass", [33, 34, 36, 37, 38, 39]), ("violin", [40]), ("viola", [41]),
    ("cello", [42]), ("contrabass", [43]), ("string_ensemble", [48, 49, 44, 45]),
    ("synth_strings", [50, 51]), ("voice", [52, 53, 54]), ("orchestra_hit", [55]),
    ("trumpet", [56, 59]), ("trombone", [57]), ("tuba", [58]), ("french_horn", [60]),
    ("brass_section", [61, 62, 63]), ("soprano_and_alto_sax", [64, 65]),
    ("flutes", list(range(72, 80))), ("synth_lead", list(range(80, 88))),
    ("synth_pad", list(range(88, 96)))
]
GM_MAP = {program: name for name, programs in GM_GROUPS for program in programs}
GM_MAP.update({program: name for name, program in PROGRAMS.items() if program not in GM_MAP})


def read_midi(path):
    mid = mido.MidiFile(path)
    if mid.ticks_per_beat <= 0 or mid.type == 2:
        raise ValueError(f"SMPTEまたは非同期MIDIは未対応です: {path}")
    tempo_events = [(0, 500000)]
    for track in mid.tracks:
        tick = 0
        for event in track:
            tick += event.time
            if event.type == "set_tempo":
                tempo_events.append((tick, event.tempo))
    tempos = dict(tempo_events)
    ticks = sorted(tempos)
    seconds = [0.0]
    for i in range(1, len(ticks)):
        seconds.append(seconds[-1] + mido.tick2second(ticks[i] - ticks[i-1], mid.ticks_per_beat, tempos[ticks[i-1]]))

    def to_seconds(tick):
        i = bisect.bisect_right(ticks, tick) - 1
        return seconds[i] + mido.tick2second(tick - ticks[i], mid.ticks_per_beat, tempos[ticks[i]])

    notes = []
    for track in mid.tracks:
        tick, port = 0, 0
        programs = defaultdict(int)
        active = defaultdict(deque)
        for event in track:
            tick += event.time
            if event.type == "midi_port":
                port = event.port
            elif event.type == "program_change":
                programs[(port, event.channel)] = event.program
            elif event.type == "note_on" and event.velocity:
                instrument = "drums" if event.channel == 9 else GM_MAP.get(programs[(port, event.channel)], f"gm_{programs[(port, event.channel)]}")
                active[(port, event.channel, event.note)].append((tick, instrument))
            elif event.type in {"note_off", "note_on"}:
                key = (port, event.channel, event.note)
                if active[key]:
                    start, instrument = active[key].popleft()
                    notes.append(dict(instrument=instrument, pitch=event.note, start=to_seconds(start),
                                      end=max(to_seconds(start) + 0.0001, to_seconds(tick))))
        if any(active.values()):
            raise ValueError(f"note_offのないノートが残っています: {path}")
    return notes


def metrics(counts):
    tp, ref, pred = map(int, counts)
    precision = tp / pred if pred else 0.0
    recall = tp / ref if ref else 0.0
    return {"tp": tp, "reference": ref, "predicted": pred, "precision": precision,
            "recall": recall, "f1": 2 * tp / (ref + pred) if ref + pred else 0.0}


def count_matches(reference, predicted, instrument_aware=True, offsets=False):
    from mir_eval.transcription import match_notes
    if offsets:
        reference = [n for n in reference if n["instrument"] != "drums"]
        predicted = [n for n in predicted if n["instrument"] != "drums"]
    keys = {n["instrument"] for n in reference + predicted} if instrument_aware else {"all"}
    matched = 0
    for key in keys:
        ref = [n for n in reference if not instrument_aware or n["instrument"] == key]
        pred = [n for n in predicted if not instrument_aware or n["instrument"] == key]
        if not ref or not pred:
            continue
        intervals = lambda notes: np.array([[n["start"], n["end"]] for n in notes], dtype=float)
        pitches = lambda notes: np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in notes])
        matched += len(match_notes(intervals(ref), pitches(ref), intervals(pred), pitches(pred),
                                  onset_tolerance=0.05, pitch_tolerance=50, offset_ratio=0.2 if offsets else None,
                                  offset_min_tolerance=0.05, strict=False))
    return (matched, len(reference), len(predicted))


def evaluate(manifest_path, bootstrap_samples=10000):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    songs = manifest["songs"]
    if not songs or len({s["id"] for s in songs}) != len(songs):
        raise ValueError("音源IDを重複のないリストで指定してください")
    global_counts = defaultdict(lambda: np.zeros(3, dtype=int))
    by_instrument = defaultdict(lambda: defaultdict(lambda: np.zeros(3, dtype=int)))
    appearances = Counter()
    rows = []
    definitions = {"onset_instrument": (True, False), "onset_agnostic": (False, False), "onset_offset_pitched": (True, True)}
    for song in songs:
        root = manifest_path.parent
        reference = read_midi(root / song["reference"])
        if not reference:
            raise ValueError(f"正解MIDIが空です: {song['id']}")
        instruments = {n["instrument"] for n in reference}
        appearances.update(instruments)
        row = {"id": song["id"], "audio_sha256": song.get("audio_sha256"), "baseline": {}, "candidate": {}}
        for source in ["baseline", "candidate"]:
            predicted = read_midi(root / song[source])
            for metric, (aware, offset) in definitions.items():
                counts = count_matches(reference, predicted, aware, offset)
                global_counts[(source, metric)] += counts
                row[source][metric] = metrics(counts)
            for instrument in instruments | {n["instrument"] for n in predicted}:
                counts = count_matches([n for n in reference if n["instrument"] == instrument],
                                       [n for n in predicted if n["instrument"] == instrument])
                by_instrument[instrument][source] += counts
        rows.append(row)
    aggregate = {source: {metric: metrics(global_counts[(source, metric)]) for metric in definitions}
                 for source in ["baseline", "candidate"]}
    parts = {name: {source: metrics(counts[source]) for source in ["baseline", "candidate"]}
             for name, counts in sorted(by_instrument.items())}
    deltas = np.array([r["candidate"]["onset_instrument"]["f1"] - r["baseline"]["onset_instrument"]["f1"] for r in rows])
    rng = np.random.default_rng(20261031)
    bootstrap = np.empty(bootstrap_samples)
    for i in range(bootstrap_samples):
        bootstrap[i] = np.mean(rng.choice(deltas, size=len(deltas), replace=True))
    interval = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    regressions = [name for name, part in parts.items()
                   if part["baseline"]["reference"] >= 100 and appearances[name] >= 3
                   and part["candidate"]["f1"] < part["baseline"]["f1"] - 0.02 - 1e-12]
    gain = aggregate["candidate"]["onset_instrument"]["f1"] - aggregate["baseline"]["onset_instrument"]["f1"]
    offset_ok = aggregate["candidate"]["onset_offset_pitched"]["f1"] >= aggregate["baseline"]["onset_offset_pitched"]["f1"]
    declared_web = manifest.get("baseline", {}).get("source", "").rstrip("/") == "https://muscriptor.kyutai.org"
    automatic = manifest.get("candidate", {}).get("kind") == "automatic"
    enough_songs = len(songs) >= 20
    metric_pass = bool(gain >= 0.03 - 1e-12 and interval[0] > 0 and offset_ok and not regressions and automatic and declared_web and enough_songs)
    return {"goal": "MuScriptor公開Webサービスの採譜精度を超える", "song_count": len(rows),
            "baseline_metadata": manifest.get("baseline"), "candidate_metadata": manifest.get("candidate"),
            "aggregate": aggregate, "by_instrument": parts, "songs": rows,
            "onset_micro_f1_gain": gain, "paired_song_f1_delta_mean": float(np.mean(deltas)),
            "paired_song_f1_delta_95ci": interval, "bootstrap_seed": 20261031,
            "large_regressions": regressions, "offset_non_regression": offset_ok,
            "minimum_20_test_songs": enough_songs,
            "automatic_output_declared": automatic, "public_web_baseline_declared": declared_web,
            "automatic_metric_gate_pass": metric_pass,
            "final_goal_achieved": False,
            "limitations": ["公開Webサービス出力の出所と音源分割は利用者の記録に依存します",
                            "編集時間と処理PCの実機試験は別途必要です", "CC64のペダル効果は展開しません"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report.json"))
    args = parser.parse_args()
    result = evaluate(args.manifest)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"onset micro F1差: {result['onset_micro_f1_gain']:+.4f}")
    print(f"自動指標ゲート: {'合格' if result['automatic_metric_gate_pass'] else '未達'}")
    print(f"レポート: {args.output.resolve()}")
