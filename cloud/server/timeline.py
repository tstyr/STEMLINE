"""Quarter-note beat maps; quantization is explicit and never alters raw candidates."""
from bisect import bisect_right

import numpy as np
from pydantic import BaseModel, Field, model_validator


class TempoPoint(BaseModel):
    time: float = Field(ge=0, le=1200, allow_inf_nan=False)
    bpm: float = Field(ge=20, le=400, allow_inf_nan=False)


class Timeline(BaseModel):
    bpm: float = Field(default=120, ge=20, le=400, allow_inf_nan=False)
    numerator: int = Field(default=4, ge=1, le=12)
    denominator: int = Field(default=4)
    first_downbeat: float = Field(default=0, ge=0, le=1200, allow_inf_nan=False)
    changes: list[TempoPoint] = Field(default_factory=list, max_length=5000)
    beats: list[float] = Field(default_factory=list, max_length=10000)
    method: str = Field(default="manual", max_length=80)
    warnings: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def valid(self):
        if self.denominator not in {2, 4, 8, 16}:
            raise ValueError("拍子の分母を確認してください")
        times = [p.time for p in self.changes]
        if times != sorted(set(times)):
            raise ValueError("テンポ変更は時刻順・重複なしで指定してください")
        if any(not np.isfinite(t) or t < 0 or t > 1200 for t in self.beats):
            raise ValueError("拍位置を確認してください")
        return self


class BeatMap:
    def __init__(self, timeline=None):
        self.timeline = timeline if isinstance(timeline, Timeline) else Timeline.model_validate(timeline or {})
        points = {0.0: self.timeline.bpm}
        points.update({p.time: p.bpm for p in self.timeline.changes})
        self.times = sorted(points)
        self.bpms = [points[t] for t in self.times]
        self.beats = [0.0]
        for i in range(1, len(self.times)):
            self.beats.append(self.beats[-1] + (self.times[i] - self.times[i-1]) * self.bpms[i-1] / 60)

    def to_beats(self, seconds):
        i = max(0, bisect_right(self.times, seconds) - 1)
        return self.beats[i] + (seconds - self.times[i]) * self.bpms[i] / 60

    def to_seconds(self, beats):
        i = max(0, bisect_right(self.beats, beats) - 1)
        return self.times[i] + (beats - self.beats[i]) * 60 / self.bpms[i]


def quantize(notes, timeline, subdivisions=4, strength=1.0):
    if subdivisions not in {1, 2, 3, 4, 6, 8} or not 0 <= strength <= 1:
        raise ValueError("クオンタイズの設定を確認してください")
    mapping = BeatMap(timeline)
    origin = mapping.to_beats(mapping.timeline.first_downbeat)
    result = []
    for note in notes:
        changed = dict(note)
        for name in ("start", "end"):
            beat = mapping.to_beats(note[name]) - origin
            target = round(beat * subdivisions) / subdivisions + origin
            snapped = mapping.to_seconds(target)
            changed[name] = max(0, note[name] + strength * (snapped - note[name]))
        changed["end"] = max(changed["start"] + .01, changed["end"])
        result.append(changed)
    return result


def analyze(path):
    import librosa
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    if len(y) < sr or float(np.max(np.abs(y))) < 1e-5:
        raise ValueError("テンポを推定できる音声がありません。手動で指定してください")
    hop = 512
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo_curve = librosa.feature.tempo(onset_envelope=onset, sr=sr, hop_length=hop, aggregate=None)
    tempo_curve = np.clip(tempo_curve, 40, 240)
    tempo, frames = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop,
                                           bpm=tempo_curve, trim=False)
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=hop)
    if len(beats) < 4:
        raise ValueError("拍位置を十分に推定できません。手動で指定してください")
    bpm = float(np.median(60 / np.diff(beats)))
    strength = onset[np.clip(frames, 0, len(onset)-1)]
    choices = []
    for meter in (3, 4):
        for phase in range(meter):
            accented = strength[phase::meter]
            if len(accented) >= 2:
                choices.append((float(np.mean(accented)) / max(float(np.mean(strength)), 1e-8), meter, phase))
    _, numerator, phase = max(choices) if choices else (0, 4, 0)
    changes = []
    previous = bpm
    # Local BPM changes must persist through at least 4 beat intervals; suppress frame jitter.
    intervals = 60 / np.diff(beats)
    for i in range(0, len(intervals), 4):
        local = float(np.median(intervals[i:i+4]))
        if 20 <= local <= 400 and abs(local - previous) / previous >= .08:
            changes.append(TempoPoint(time=float(beats[i]), bpm=local))
            previous = local
    return Timeline(bpm=bpm, numerator=numerator, first_downbeat=float(beats[phase]),
                    changes=changes, beats=beats.tolist(), method="librosa-beat",
                    warnings=["拍子と小節頭はアクセントからの仮推定です。3拍子/4拍子の候補を手動で確認してください。",
                              "BPMの倍・半分や、歌唱/ルバートでの拍のずれが生じる場合があります。"])
