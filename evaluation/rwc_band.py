"""Score the drum and bass experts on the held-out RWC songs of docs/band-experts.md.

Needs the RWC 2.0 audio (CC BY-NC 4.0) and https://github.com/rwc-music/rwc-annotations,
both obtained by the user; nothing is downloaded here.  MuScriptor is not used.

python -m evaluation.rwc_band --audio AUDIO_DIR --annotations ANNOTATIONS_DIR --output NEW_DIR
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import mido
import numpy as np

from evaluation.compare import count_matches, metrics
from evaluation.pipeline import run_engine
from server.options import Options

# Fixed before any inference on these songs.
WINDOW = (30., 75.)
SONGS = {"P": [n for n in range(1, 101) if n % 4 == 0],
         "G": [*range(1, 13), *range(22, 28), 34, 35, 36, 43, 44, 45]}
DRUMS = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 39: "snare", 40: "snare", 42: "hihat", 44: "hihat", 46: "hihat",
         41: "tom", 43: "tom", 45: "tom", 47: "tom", 48: "tom", 50: "tom",
         49: "cymbal", 51: "cymbal", 52: "cymbal", 53: "cymbal", 55: "cymbal", 57: "cymbal", 59: "cymbal"}
CLASSES = ("kick", "snare", "hihat", "tom", "cymbal")
DRUM_TRACK = re.compile(r"DRUM|\bDR\b|HIHAT|KICK|SNARE|PERC|TAMB")


def reference(path, vocal_tracks=(), window=WINDOW):
    """Bass and drum notes whose onset lies in the window, in seconds from its start."""
    midi = mido.MidiFile(path)
    tempo, rows = {0: 500000}, []
    for index, track in enumerate(midi.tracks):
        tick, programs, active = 0, defaultdict(int), defaultdict(list)
        for event in track:
            tick += event.time
            if event.type == "set_tempo":
                tempo[tick] = event.tempo
            elif event.type == "program_change":
                programs[event.channel] = event.program
            elif event.type == "note_on" and event.velocity:
                active[event.channel, event.note].append((tick, programs[event.channel], event.velocity))
            elif event.type in {"note_off", "note_on"} and active[event.channel, event.note]:
                start, program, velocity = active[event.channel, event.note].pop(0)
                rows.append((start, tick, event.note, program, velocity, event.channel == 9, index, track.name.strip().upper()))
    ticks = sorted(tempo)
    elapsed = np.cumsum([0]+[(b-a)*tempo[a] for a, b in zip(ticks, ticks[1:])])

    def seconds(tick):
        i = int(np.searchsorted(ticks, tick, side="right"))-1
        return float(elapsed[i]+(tick-ticks[i])*tempo[ticks[i]])/1e6/midi.ticks_per_beat

    pitches = defaultdict(list)
    for row in rows:
        pitches[row[6], row[3]].append(row[2])
    notes = []
    for start, end, pitch, program, velocity, drum, index, name in rows:
        # RWC keeps some drum loops outside channel 10; track names identify them.
        drum = drum or bool(DRUM_TRACK.search(name)) and "STEEL" not in name
        # Tracks with a bass program but a melody range are synthesizer leads.
        bass = not drum and index not in vocal_tracks and 32 <= program < 40 and np.median(pitches[index, program]) < 60
        begin, finish = seconds(start), min(seconds(end), window[1])
        if (drum or bass) and window[0] <= begin < window[1] and (drum or finish-begin >= .01):
            notes.append(dict(instrument="drums" if drum else "bass", pitch=pitch, start=begin-window[0], end=finish-window[0],
                              velocity=velocity))
    return prepare(notes)


def prepare(notes):
    """Name drum classes and count MIDI doubles within 30 ms once."""
    kept, last = [], {}
    for note in sorted(notes, key=lambda n: n["start"]):
        drum = note["instrument"] == "drums"
        key = DRUMS.get(note["pitch"], note["pitch"]) if drum else note["pitch"]
        note = dict(note, instrument=key if drum else "bass", pitch=60 if drum else note["pitch"], end=max(note["end"], note["start"]+1e-4))
        previous = last.get((drum, key))
        if previous and note["start"]-previous["start"] < .03:
            previous["end"] = max(previous["end"], note["end"])
            continue
        last[drum, key] = note
        kept.append(note)
    return [n for n in kept if n["instrument"] == "bass" or n["instrument"] in CLASSES]


def counts(truth, predicted):
    """{measure: (matched, reference, predicted)} for bass, bass with note ends, and drum classes."""
    pick = lambda notes, name: [n for n in notes if n["instrument"] == name]  # noqa: E731
    result = {name: count_matches(pick(truth, name), pick(predicted, name)) for name in ("bass", *CLASSES)}
    result["bass_offset"] = count_matches(pick(truth, "bass"), pick(predicted, "bass"), offsets=True)
    result["drums"] = tuple(int(v) for v in np.sum([result[name] for name in CLASSES], axis=0))
    return result


def specialist_notes(path, directory):
    """DSP of another revision on the same stems (git show REVISION:server/specialists.py > file)."""
    spec = importlib.util.spec_from_file_location("baseline_specialists", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.monophonic(directory/"stem_bass.wav", "electric_bass")+module.drums(directory/"stem_drums.wav")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--audio", type=Path, required=True, help="folder with RWC_P004.wav (or .flac) etc., whole songs")
    parser.add_argument("--annotations", type=Path, required=True, help="checkout of rwc-annotations")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collections", nargs="+", choices=list(SONGS), default=list(SONGS))
    parser.add_argument("--songs", type=int, nargs="+", help="only these numbers (for a quick check)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--engine-python", default=os.environ.get("STEMLINE_ENGINE_PYTHON", sys.executable))
    parser.add_argument("--baseline-specialists", type=Path, help="also score this specialists.py on the same stems")
    args = parser.parse_args()
    import imageio_ffmpeg
    midi = args.annotations/"01_annotations_preprocessed"/"MIDI_aligned"
    vocals = defaultdict(set)
    with (midi/"metadata_mapping_vocals.csv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source, delimiter=";"):
            if (row["MIDITrackNo"] or "").strip().isdigit():
                vocals[row["RWCID"]].add(int(row["MIDITrackNo"]))
    report = {}
    for collection in args.collections:
        totals, songs = defaultdict(lambda: np.zeros(3, dtype=int)), {}
        for number in SONGS[collection]:
            if args.songs and number not in args.songs:
                continue
            name = f"RWC_{collection}{number:03d}"
            audio = next((p for p in (args.audio/f"{name}{suffix}" for suffix in (".wav", ".flac")) if p.is_file()), None)
            if audio is None:
                raise SystemExit(f"{name}: audio not found")
            directory = args.output/name
            if not (directory/"result.json").is_file():       # finished songs are reused
                directory.mkdir(parents=True, exist_ok=True)
                subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-y", "-i", str(audio), "-ss", str(WINDOW[0]),
                                "-t", str(WINDOW[1]-WINDOW[0]), "-vn", "-ac", "2", "-ar", "44100", str(directory/"audio.wav")], check=True)
                run_engine(directory, Options(experts="only", device=args.device, use_cache=False).model_dump(), args.engine_python)
            result = json.loads((directory/"result.json").read_text(encoding="utf-8"))
            predictions = {"experts": result["candidates"]["band"]["notes"]}
            if args.baseline_specialists:
                predictions["baseline"] = specialist_notes(args.baseline_specialists, directory)
            truth = reference(midi/f"RWC-{collection}"/f"{name}.mid", vocals[name])
            songs[name] = {}
            for system, notes in predictions.items():
                songs[name][system] = counts(truth, prepare(notes))
                for measure, value in songs[name][system].items():
                    totals[system, measure] += value
            print(name, {k: round(metrics(v[m])["f1"], 3) for k, v in songs[name].items() for m in ("bass",)}, flush=True)
        report[collection] = {"scores": {f"{system}/{measure}": metrics(value) for (system, measure), value in totals.items()}, "songs": songs}
        for key, value in report[collection]["scores"].items():
            print(f"RWC-{collection} {key}: F1 {value['f1']:.4f}")
    (args.output/"rwc-band.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
