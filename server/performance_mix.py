"""Extract performance dynamics and mix levels from aligned reference stems."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

HOP_SECONDS = .01
DRUM_BANDS = {"kick": (38, 135), "snare": (150, 3500), "cymbal": (4500, 13500), "tom": (75, 700)}


def drum_group(pitch):
    if pitch in (35, 36):
        return "kick"
    if pitch in (37, 38, 39, 40):
        return "snare"
    if pitch in (41, 43, 45, 47, 48, 50):
        return "tom"
    return "cymbal"


def active_seconds(notes):
    duration = end = 0.
    for note in sorted(notes, key=lambda note: note["start"]):
        duration += max(0., note["end"] - max(end, note["start"]))
        end = max(end, note["end"])
    return duration


def reference_levels(tracks, rate):
    sources = defaultdict(list)
    for track in tracks:
        if path := track.get("reference"):
            sources[path].append(track)
    levels = {}
    for path, group in sources.items():
        with sf.SoundFile(path) as audio:
            if audio.samplerate != rate:
                raise ValueError("比較する分離音声のサンプルレートが一致しません")
            power, samples = 0., 0
            for block in audio.blocks(blocksize=rate, dtype="float32"):
                power += np.square(block, dtype=np.float64).sum()
                samples += block.size
        weights = [active_seconds(track["notes"]) for track in group]
        total = sum(weights)
        source_power = power / max(1, samples)
        for track, weight in zip(group, weights):
            share = weight / total if total else 1 / len(group)
            levels[track["instrument"]] = float(np.sqrt(source_power * share))
    return levels


def expressive_notes(track, rate):
    """Use audio dynamics only for the common, unedited default velocity of 80."""
    reference = track.get("reference")
    if not reference or not Path(reference).is_file():
        return track["notes"]
    indexed = defaultdict(list)
    for i, note in enumerate(track["notes"]):
        if note["velocity"] == 80:
            group = drum_group(note["pitch"]) if track["instrument"] == "drums" else "pitched"
            indexed[group].append((i, note))
    if not any(len(group) >= 8 for group in indexed.values()):
        return track["notes"]
    hop = round(rate*HOP_SECONDS)
    filters = {name: butter(2, DRUM_BANDS[name], fs=rate, btype="bandpass", output="sos")
               for name in indexed if name in DRUM_BANDS}
    envelopes = {name: [] for name in indexed}
    memory = {name: np.zeros((len(coeff), 2)) for name, coeff in filters.items()}
    with sf.SoundFile(reference) as source:
        if source.samplerate != rate:
            return track["notes"]
        for block in source.blocks(blocksize=100*hop, dtype="float32", always_2d=True):
            # Use stereo energy for pitched tracks, and filtered onset energy for drums.
            for name in envelopes:
                if name in filters:
                    filtered, memory[name] = sosfilt(filters[name], block.mean(axis=1), zi=memory[name])
                    power = np.square(filtered, dtype=np.float64)
                else:
                    power = np.square(block, dtype=np.float64).mean(axis=1)
                power = np.pad(power, (0, (-len(power)) % hop))
                envelopes[name].extend(np.sqrt(power.reshape(-1, hop).mean(axis=1)))
    notes = list(track["notes"])
    for name, group in indexed.items():
        if len(group) < 8 or not envelopes[name]:
            continue
        envelope = np.asarray(envelopes[name])
        strength = []
        for _, note in group:
            frame = round(note["start"]*rate/hop)
            window = envelope[max(0, frame-2):frame+5]
            strength.append(float(window.max()) if window.size else 0.)
        loudness = 20*np.log10(np.maximum(strength, 1e-5))
        low, high = np.percentile(loudness, [10, 90])
        if high-low < 3 or high < -65:
            continue
        limits = [51, 109] if name != "pitched" else [66, 95]
        values = np.interp(loudness, [low, high], limits).round().astype(int)
        for (i, note), velocity in zip(group, values):
            notes[i] = {**note, "velocity": int(velocity)}
    return notes


def blend_gain(audio, target, peak, rate):
    if target is None or target < 1e-5:
        return min(1, .93/peak)
    power = sum(np.square(audio[:, start:start+rate], dtype=np.float64).sum()
                for start in range(0, audio.shape[1], rate))
    level = np.sqrt(power/audio.size)
    return min(.93/peak, 4., target/max(level, 1e-7))
