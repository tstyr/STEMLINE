"""Local, bounded sound matching. No trained-model accuracy claim is made."""
import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.signal import stft
from server.articulations import ArticulationMap, STRINGS, KINDS, clipped_note, uses_articulations, articulated_midi

PARTS = {"acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar",
         "acoustic_bass", "electric_bass", "synth_lead", "synth_pad", "synth_strings", "drums"}
SOURCES = {"bass", "guitar", "other", "accompaniment", "drums"}


class Setting(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=160)
    # Explicit finite choices handle switches as well as continuous controls.
    values: list[float] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def valid(self):
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.values):
            raise ValueError("VSTパラメータは0〜1の有限値で指定してください")
        if len(set(self.values)) != len(self.values):
            raise ValueError("パラメータ候補が重複しています")
        return self


class ParameterValue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=160)
    normalized_value: float = Field(ge=0, le=1, allow_inf_nan=False)


class Processor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plugin: str = Field(min_length=1, max_length=1000)
    state: str = Field(min_length=1, max_length=1000)
    search: list[Setting] = Field(default_factory=list, max_length=16)
    # Apply these after every state reload (some VSTs omit host automation).
    parameters: list["ParameterValue"] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def valid(self):
        if not Path(self.plugin).is_absolute() or not Path(self.state).is_absolute():
            raise ValueError("プラグインと初期stateは絶対パスで指定してください")
        names = [s.name for s in self.search]
        if len(names) != len(set(names)):
            raise ValueError("探索するパラメータ名が重複しています")
        names = [s.name for s in self.parameters]
        if len(names) != len(set(names)):
            raise ValueError("固定パラメータ名が重複しています")
        return self


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9_-]{1,50}$")
    name: str = Field(min_length=1, max_length=100)
    instruments: list[str] = Field(min_length=1, max_length=9)
    chain: list[Processor] = Field(min_length=1, max_length=5)
    note_map: dict[int, int] = Field(default_factory=dict, max_length=128)
    midi_channel: int | None = Field(default=None, ge=1, le=16)
    articulations: dict[str, ArticulationMap] = Field(default_factory=dict, max_length=12)
    pitch_bend_range: int = Field(default=2, ge=1, le=24)
    send_bend_range: bool = False

    @model_validator(mode="after")
    def valid(self):
        if set(self.instruments) - PARTS:
            raise ValueError("対応するギター・ベース・シンセ・ドラムの楽器名を指定してください")
        if "drums" in self.instruments and set(self.instruments) != {"drums"}:
            raise ValueError("ドラムは専用のプロファイルに分けてください")
        if self.note_map and set(self.instruments) != {"drums"}:
            raise ValueError("ノート番号の変換はドラム専用です")
        if any(not 0 <= key <= 127 or not 0 <= value <= 127 for key, value in self.note_map.items()):
            raise ValueError("ドラムのノート番号は0〜127で指定してください")
        if not any(p.search for p in self.chain):
            raise ValueError("少なくとも1つの探索パラメータが必要です")
        if self.articulations:
            if set(self.instruments)-STRINGS or set(self.articulations)-KINDS-{"normal"}:
                raise ValueError("奏法マップは対応するギター・ベースの奏法名で指定してください")
            normal = self.articulations.get("normal")
            switches = any(p.keyswitch is not None for p in self.articulations.values())
            controllers = set().union(*(set(p.cc) for p in self.articulations.values()))
            if (switches or controllers) and (not normal or switches and normal.keyswitch is None or not controllers <= set(normal.cc)):
                raise ValueError("normalにキースイッチと、使用する全CCの戻し値を指定してください")
            if self.send_bend_range and controllers & {6,38,100,101}:
                raise ValueError("ベンド範囲のRPNと奏法CCが重複しています")
        return self


class MatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instrument: str
    source: Literal["bass", "guitar", "other", "accompaniment", "drums"]
    profile_id: str = Field(pattern=r"^[a-z0-9_-]{1,50}$")
    start: float = Field(default=0, ge=0, le=1200, allow_inf_nan=False)
    end: float = Field(gt=0, le=1200, allow_inf_nan=False)
    trials: int = Field(default=24, ge=3, le=96)

    @model_validator(mode="after")
    def valid(self):
        if self.instrument not in PARTS or not .25 <= self.end-self.start <= 12:
            raise ValueError("対象楽器と0.25〜12秒の区間を指定してください")
        if (self.instrument == "drums") != (self.source == "drums"):
            raise ValueError("ドラムの音色合わせには分離したdrumsを選択してください")
        return self


def load_profiles(path):
    if not Path(path).exists():
        return []
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) > 32:
        raise ValueError("音色プロファイルは32件以内の配列で指定してください")
    profiles = [Profile.model_validate(p) for p in raw]
    if len({p.id for p in profiles}) != len(profiles):
        raise ValueError("音色プロファイルIDが重複しています")
    return profiles


def clip_notes(notes, body):
    # Do not fabricate attacks for notes already sounding at the left boundary.
    crossing = any(n["instrument"] == body.instrument and n["start"] < body.start < n["end"] for n in notes)
    if crossing and body.instrument != "drums":
        raise ValueError("音の途中から始まっています。開始位置をノートの開始より前にしてください")
    seq = [clipped_note(n, body.start, body.end, body.start)
           for n in notes if n["instrument"] == body.instrument and body.start <= n["start"] < body.end]
    if not seq or len(seq) > 256:
        raise ValueError("区間内の対象ノートを1〜256音にしてください")
    return seq


class DemoLayer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    candidate: str = Field(pattern=r"^candidate-\d{1,3}$")


class DemoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: float = Field(default=0, ge=0, le=1200, allow_inf_nan=False)
    end: float = Field(gt=0, le=1200, allow_inf_nan=False)
    layers: list[DemoLayer] = Field(min_length=1, max_length=9)
    include_vocals: bool = True
    vocal_gain_db: float = Field(default=0, ge=-12, le=12, allow_inf_nan=False)
    strength: float = Field(default=.65, ge=0, le=.85, allow_inf_nan=False)
    stereo: bool = True

    @model_validator(mode="after")
    def valid(self):
        if not .25 <= self.end-self.start <= 30:
            raise ValueError("デモは0.25〜30秒の区間を指定してください")
        if len({(p.run_id, p.candidate) for p in self.layers}) != len(self.layers):
            raise ValueError("同じ音色候補が重複しています")
        return self


def demo_notes(notes, instrument, start, end):
    """Two seconds of pre-roll for held notes, without editing project notes."""
    origin = max(0, start-2)
    seq = [clipped_note(n, origin, end, origin)
           for n in notes if n["instrument"] == instrument and n["end"] > origin and n["start"] < end]
    if not seq or len(seq) > 1024:
        raise ValueError("各パートのデモ区間を1〜1024音にしてください")
    return seq, start-origin


def playback_notes(notes, profile):
    """Keep project notes unchanged; remap only drum-kit playback/export."""
    return [{**n, "pitch": profile.note_map.get(n["pitch"], n["pitch"])}
            if n["instrument"] == "drums" else dict(n) for n in notes]


def phrase_midi(notes, profile):
    import io
    import mido
    from server.music import midi_bytes
    if uses_articulations(notes, profile):
        from server.music import Note
        return articulated_midi([Note.model_validate(n).model_dump() for n in notes], profile)
    data = midi_bytes(playback_notes(notes, profile))
    midi = mido.MidiFile(file=io.BytesIO(data))
    for track in midi.tracks:
        # The configured state selects the sound; a GM program change must not
        # replace it when a custom-channel phrase is loaded into the plugin.
        track[:] = [message for message in track if message.type != "program_change"]
        for message in track:
            if profile.midi_channel is not None and not message.is_meta and hasattr(message, "channel"):
                message.channel = profile.midi_channel-1
    output = io.BytesIO()
    midi.save(file=output)
    return output.getvalue()


def fingerprint(notes, body):
    return hashlib.sha256(json.dumps(clip_notes(notes, body), sort_keys=True).encode()).hexdigest()


def features(audio, sr):
    """Level-invariant multiresolution log spectra and relative RMS envelope."""
    y = np.asarray(audio, dtype=np.float64)
    if y.ndim == 2:
        y = np.mean(y, axis=0)
    if y.ndim != 1 or len(y) < 2048 or not np.all(np.isfinite(y)):
        raise ValueError("比較できる有限の音声がありません")
    rms = float(np.sqrt(np.mean(y*y)))
    if rms < 1e-7:
        raise ValueError("音声が無音です。区間・音域・音源設定を確認してください")
    y = y/rms
    spectra = []
    for size in (512, 2048):
        _, _, z = stft(y, fs=sr, nperseg=size, noverlap=size-size//4, boundary="zeros")
        spectra.append(np.log1p(20*np.abs(z)))
    frames = y[:len(y)//512*512].reshape(-1, 512)
    envelope = np.log1p(np.sqrt(np.mean(frames*frames, axis=1)))
    return spectra, envelope


def distance(reference, candidate):
    spectra, envelope = candidate
    if any(a.shape != b.shape for a, b in zip(reference[0], spectra)) or envelope.shape != reference[1].shape:
        raise ValueError("比較音声の長さが一致しません")
    return float(sum(np.mean(np.abs(a-b)) for a, b in zip(reference[0], spectra))/2
                 + .25*np.mean(np.abs(reference[1]-envelope)))


def drum_features(audio, sr):
    base = features(audio, sr)
    y = np.asarray(audio, dtype=np.float64)
    if y.ndim == 2:
        y = np.mean(y, axis=0)
    y = y/float(np.sqrt(np.mean(y*y)))
    frequency, _, z = stft(y, fs=sr, nperseg=512, noverlap=384, boundary="zeros")
    power = np.abs(z)**2
    # Preserve kick/body/cymbal balance and rapid attacks, irrespective of level.
    bands = np.array([power[frequency < 180].sum(axis=0),
                      power[(frequency >= 180) & (frequency < 4000)].sum(axis=0),
                      power[frequency >= 4000].sum(axis=0)])
    envelopes = np.log1p(20*np.sqrt(bands))
    attacks = np.maximum(0, np.diff(envelopes, axis=1, prepend=0))
    return base, np.concatenate([envelopes, attacks], axis=0)


def drum_distance(reference, candidate):
    if reference[1].shape != candidate[1].shape:
        raise ValueError("比較音声の長さが一致しません")
    return distance(reference[0], candidate[0]) + .25*float(np.mean(np.abs(reference[1]-candidate[1])))


def proposals(best, dimensions, trial, rng):
    if trial == 0:
        return tuple(-1 for _ in dimensions)  # Preserve the complete configured baseline.
    if trial < 8:
        return tuple(int(rng.integers(len(d))) for d in dimensions)
    choice = list(best)
    index = int(rng.integers(len(dimensions)))
    choice[index] = int(rng.integers(len(dimensions[index])))
    return tuple(choice)
