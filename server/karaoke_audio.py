"""Aligned accompaniment, CPU vocal F0 and an offline guide synthesizer."""
from contextlib import ExitStack
import gc
import json
import math
import shutil
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

from server.cache import Cache
from server.karaoke_settings import STEMS
from server.music import midi_bytes
from server.resources import available_ram, is_oom
from server.separation import separate, settings as separation_settings

RATE = 44100
HOP = .01


def write_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # Windows may briefly deny replacing the progress file during a UI poll.
            if attempt == 4:
                raise
            time.sleep(.02*(attempt+1))


def aligned(path, original):
    if not path.is_file():
        return False
    try:
        info, reference = sf.info(path), sf.info(original)
        return (info.samplerate, info.channels, info.frames) == (reference.samplerate, reference.channels, reference.frames)
    except (OSError, RuntimeError):
        return False


def configure_device(requested, torch):
    return "cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu"


def prepare(directory, options, report, all_stems=True, replace=False):
    """Publish only complete aligned stems from the existing Demucs implementation."""
    original = directory/"audio.wav"
    required = STEMS if all_stems else ("vocals",)
    names = [name for name in STEMS if aligned(directory/f"stem_{name}.wav", original)]
    if set(required) <= set(names) and not replace:
        return {"stems": names, "device": None, "reused": True}
    import torch

    info = sf.info(original)
    if (info.samplerate, info.channels) != (RATE, 2):
        raise ValueError("分離には44.1kHzステレオのプロジェクト音声が必要です")
    if shutil.disk_usage(directory).free < info.frames * 2 * 4 * (len(required) * 2 + 2):
        raise ValueError("分離用の空き容量が不足しています")
    memory = available_ram()
    if memory is not None and memory < 512 * 1024**2:
        raise ValueError("音源分離に使えるメモリが不足しています")
    requested = options.get("device", "auto")
    device = configure_device(requested, torch)
    model = options.get("karaoke_separation_model", "htdemucs")
    config = separation_settings(options.get("separation_quality", "standard"), model)
    config["window_seconds"] = 30 if memory is not None and memory < 4 * 1024**3 else 60
    cache = Cache(directory, options.get("use_cache", True))
    fallback = requested == "cuda" and device == "cpu"
    (directory/"karaoke").mkdir(exist_ok=True)

    def run(target, window):
        config["window_seconds"] = window
        with tempfile.TemporaryDirectory(prefix="separation-", dir=directory/"karaoke") as work:
            from pathlib import Path
            work = Path(work)
            key = {"device": target, "torch": torch.__version__, **config}
            cache.job_dir = work
            restored = cache.restore_stems(key) if all_stems else None
            if restored is None:
                # With only vocals requested, keep existing backing stems untouched.
                separate(work, target, config, source=original, vocals_only=not all_stems,
                         on_window=lambda start, stop, duration, index, total:
                         report(start/max(duration, .1), f"音源分離 · {index}/{total} · {target.upper()}"))
                if all_stems:
                    cache.save_stems(key, list(STEMS))
            for name in required:
                output = work/f"stem_{name}.wav"
                if not aligned(output, original):
                    raise ValueError("分離音源と原曲のサンプル位置が一致しません")
            for name in required:
                # If four stems were generated together they replace the set together.
                (work/f"stem_{name}.wav").replace(directory/f"stem_{name}.wav")

    try:
        run(device, config["window_seconds"])
    except (RuntimeError, OSError, MemoryError) as error:
        if device == "cpu" and (not is_oom(error) or config["window_seconds"] == 30):
            raise
        fallback = fallback or device == "cuda"
    else:
        return {"stems": list(required), "device": device, "fallback": fallback, "reused": False, "model": model}
    gc.collect()
    if device == "cuda":
        try:
            torch.cuda.empty_cache()
        except RuntimeError:
            pass
    report(0, "CPU・30秒区間で再試行しています")
    run("cpu", 30)
    return {"stems": list(required), "device": "cpu", "fallback": fallback, "reused": False, "model": model}


def yin_frames(frames, rate):
    """YIN difference function via FFT; take the first reliable periodic minimum."""
    n = frames.shape[1]
    low, high = rate//1050, rate//65
    base = n-high-1
    spectrum = np.fft.rfft(frames, n=2*n)
    fixed = np.fft.rfft(frames[:, :base], n=2*n)
    correlation = np.fft.irfft(spectrum*fixed.conjugate(), n=2*n)[:, :high+2]
    power = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    delays = np.arange(high+2)
    difference = np.maximum(0, power[:, base, None] + power[:, base+delays] - power[:, delays] - 2*correlation)
    norm = difference[:, 1:] * delays[1:] / np.maximum(1e-12, np.cumsum(difference[:, 1:], axis=1))
    middle = norm[:, low-1:high-1]
    minima = (middle <= norm[:, low-2:high-2]) & (middle < norm[:, low:high]) & (middle < .18)
    has_minimum = minima.any(axis=1)
    pitch_lag = np.where(has_minimum, minima.argmax(axis=1), middle.argmin(axis=1)) + low
    rows = np.arange(len(frames))
    left, center, right = (norm[rows, pitch_lag+i] for i in (-2, -1, 0))
    fine = np.clip(.5*(left-right)/np.maximum(1e-9, left-2*center+right), -.5, .5)
    confidence = np.clip(1-center, 0, 1)
    voiced = (confidence >= .76) & (np.sqrt(power[:, -1]/n) >= .001)
    return np.where(voiced, rate/(pitch_lag+fine), 0), np.where(voiced, confidence, 0)


def extract_f0(path, report):
    rate, width = 16000, 1024
    with sf.SoundFile(path) as source:
        hop = round(source.samplerate*HOP)
        count = math.ceil(source.frames/hop)
        factor = math.gcd(rate, source.samplerate)
        up, down = rate//factor, source.samplerate//factor
        pad = down * math.ceil(.050*source.samplerate/down)
        values = []
        for start in range(0, count, 300):
            end = min(count, start+300)
            left, right = start*hop-pad, (end-1)*hop+pad
            source.seek(max(0, left))
            audio = source.read(min(source.frames, right)-max(0, left), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            mono = np.pad(mono, (max(0, -left), max(0, right-source.frames)))
            samples = resample_poly(mono, up, down)
            offset = round(pad*rate/source.samplerate)-width//2
            frames = np.lib.stride_tricks.sliding_window_view(samples[offset:], width)[::round(rate*HOP)][:end-start]
            hz, confidence = yin_frames(frames, rate)
            values.append(np.column_stack((hz, confidence)).astype("float32"))
            report(end/max(1, count), "歌唱メロディ · CPU")
    return np.concatenate(values) if values else np.empty((0, 2), dtype="float32")


def f0_notes(values, duration, corrected=True, min_confidence=.78):
    hz, confidence = values.T
    voiced = hz > 0
    if not voiced.any():
        return []
    pitch = 69+12*np.log2(np.maximum(hz, 1)/440)
    if corrected:
        # Correct short octave excursions only when nearby voiced frames agree.
        known = np.flatnonzero(voiced)
        baseline = median_filter(np.interp(np.arange(len(pitch)), known, pitch[known]), size=17, mode="nearest")
        delta = pitch-baseline
        octave = np.abs(np.abs(delta)-12) < .7
        pitch[octave & voiced] -= np.sign(delta[octave & voiced])*12
        pitch[voiced] = median_filter(np.interp(np.arange(len(pitch)), known, pitch[known]), size=7, mode="nearest")[voiced]
    rounded = np.where(voiced, np.rint(pitch), -1).astype(int)
    if corrected:
        edges = np.r_[0, np.flatnonzero(rounded[1:] != rounded[:-1])+1, len(rounded)]
        smoothed = rounded.copy()
        for left, start, end, right in zip(edges[:-3], edges[1:-2], edges[2:-1], edges[3:]):
            before, current, after = rounded[left], rounded[start], rounded[end]
            if min(before, current, after) < 0 or end-start > 16 or min(start-left, right-end) < 6:
                continue
            plateau = np.mean(np.abs(pitch[start:end]-current) <= .28)
            a, b = np.median(pitch[left:start]), np.median(pitch[end:right])
            # A settled pitch stays a distinct note, even when the syllable is short.
            excursion = before == after and (abs(current-before) <= 2 or abs(current-before) == 12)
            if excursion and abs(a-b) < .8 and (abs(current-before) == 12 or plateau < .70):
                smoothed[start:end] = before
            if (end-start <= 13 and plateau < .58 and 0 < abs(after-before) <= 5
                    and min(before, after) < current < max(before, after)):
                # Split a brief glissando between its two neighboring notes.
                middle = (start+end)//2
                smoothed[start:middle] = before
                smoothed[middle:end] = after
        rounded = smoothed
    edges = np.r_[0, np.flatnonzero(rounded[1:] != rounded[:-1])+1, len(rounded)]
    notes = []
    for start, end in zip(edges[:-1], edges[1:]):
        note = int(rounded[start])
        if note < 0 or (corrected and (end-start < 8 or np.mean(confidence[start:end]) < min_confidence)):
            continue
        a, b = float(start*HOP), min(duration, float(end*HOP))
        if notes and corrected and notes[-1]["pitch"] == note and a-notes[-1]["end"] <= .065:
            notes[-1]["end"] = b
        elif a < b:
            notes.append(dict(instrument="voice", pitch=note, start=a, end=b, velocity=80))
    return notes


def save_melody(directory, notes, source):
    write_json(directory/"melody.json", {"notes": notes, "source": source})
    temporary = directory/"melody.mid.tmp"
    temporary.write_bytes(midi_bytes(notes))
    temporary.replace(directory/"melody.mid")


def melody(directory, report, options=None):
    target = directory/"karaoke"
    target.mkdir(exist_ok=True)
    source = directory/"stem_vocals.wav"
    backend = "yin-cpu"
    if (options or {}).get("pitch_backend") == "rmvpe":
        from server.karaoke_pitch import directml

        values = directml(source, report)
        backend = "rmvpe-directml"
    else:
        values = extract_f0(source, report)
    with (target/"f0.npz.tmp").open("wb") as handle:
        np.savez_compressed(handle, values=values)
    (target/"f0.npz.tmp").replace(target/"f0.npz")
    duration = sf.info(source).duration
    notes = f0_notes(values, duration, min_confidence=.35 if backend == "rmvpe-directml" else .78)
    save_melody(target, notes, "f0" if backend == "yin-cpu" else backend)
    return {"notes": len(notes), "backend": backend}


def lyrics(directory, options, report, *, persist=True):
    import torch
    from server.lyrics import extract

    device = configure_device(options.get("device", "auto"), torch)
    settings = {**options, "lyrics_source": "vocals"}

    def notify(**event):
        report(max(0, min(1, (event["progress"]-.76)/.22)), event["stage"])

    try:
        data = extract(directory, settings, device, notify)
    except (RuntimeError, OSError, MemoryError):
        if device == "cpu":
            raise
    else:
        if persist:
            write_json(directory/"karaoke"/"lyrics.json", data)
        return data
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except RuntimeError:
        pass
    fallback = {**settings, "lyrics_model": "small" if settings["lyrics_model"] == "large-v3" else settings["lyrics_model"]}
    report(0, f"歌詞処理をCPU・{fallback['lyrics_model']}で再試行しています")
    data = extract(directory, fallback, "cpu", notify)
    if persist:
        write_json(directory/"karaoke"/"lyrics.json", data)
    return data


def initial(directory, options, emit):
    """New projects go through the normal queue without loading a band model."""
    from server.karaoke_settings import Settings
    from server.karaoke_worker import produce
    from pathlib import Path

    destination = directory/"karaoke"
    destination.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="production-", dir=destination) as work:
        result_data = produce(directory, Path(work), {"options": options, "settings": Settings().model_dump(),
            "duration": sf.info(directory/"audio.wav").duration}, lambda p, stage: emit(progress=p, stage=stage))
    result = {"candidates": {"direct": {"label": "カラオケ制作", "notes": []}},
              "default_candidate": "direct", "stems": result_data["stems"], "accuracy_verified": False}
    if (destination/"lyrics.json").is_file():
        result["lyrics"] = json.loads((destination/"lyrics.json").read_bytes())
    if result_data["issues"]:
        result["lyrics_error"] = "一部の処理を完了できませんでした。カラオケ制作から再開できます。"
    write_json(directory/"result.json", result)
    emit(progress=1, stage="カラオケ素材の準備完了")


def guide_blocks(notes, frames, rate, tone, octave):
    ordered = sorted(notes, key=lambda n: n["start"])
    active, index = [], 0
    for start in range(0, frames, rate):
        length = min(rate, frames-start)
        stop = start+length
        block = np.zeros(length, dtype="float32")
        while index < len(ordered) and round(ordered[index]["start"]*rate) < stop:
            active.append(ordered[index])
            index += 1
        active = [note for note in active if round(note["end"]*rate) > start]
        for note in active:
            onset, end = round(note["start"]*rate), round(note["end"]*rate)
            left, right = max(start, onset), min(stop, end)
            if left >= right:
                continue
            seconds = (np.arange(left, right)-onset)/rate
            phase = seconds*2*np.pi*440*2**((note["pitch"]+12*octave-69)/12)
            wave = np.sin(phase)
            if tone == "triangle":
                wave = np.arcsin(wave)*(2/np.pi)
            elif tone == "soft":
                wave = .82*wave+.13*np.sin(2*phase)+.05*np.sin(3*phase)
            envelope = np.minimum(1, np.minimum(seconds/.009, ((end-onset)/rate-seconds)/.028))
            block[left-start:right-start] += wave*envelope*.27*(.5+note["velocity"]/254)
        yield np.clip(block, -.88, .88)


def build_audio(directory, work, request, report):
    """Stream both preview/export mix and guide with the same absolute sample clock."""
    settings = request["settings"]
    paths = {name: directory/f"stem_{name}.wav" for name in STEMS}
    original = directory/"audio.wav"
    info = sf.info(original)
    backing = settings["backing"]
    method = backing if backing != "auto" else ("sum" if all(aligned(paths[n], original) for n in STEMS[1:]) else "subtract")
    used = list(STEMS[1:]) if method == "sum" else ([] if method == "vst" else ["vocals"])
    if settings["vocals"] and "vocals" not in used:
        used.append("vocals")
    for name in used:
        if not aligned(paths[name], original):
            raise ValueError("選択した方式に必要な分離音源がありません。音源分離を実行してください")
    with ExitStack() as stack:
        audio = stack.enter_context(sf.SoundFile(original))
        stems = {name: stack.enter_context(sf.SoundFile(paths[name])) for name in used}
        if method == "vst":
            import zipfile
            archive = stack.enter_context(zipfile.ZipFile(request["vst_zip"]))
            available = {}
            for name in sorted(archive.namelist(), key=lambda name: (not name.endswith(".wav"), not name.endswith(".flac"))):
                part, suffix = name.rsplit(".", 1)
                if part not in {"voice", "vocals", "mix"} and suffix in {"wav", "flac", "mp3"}:
                    available.setdefault(part, name)
            if not available:
                raise ValueError("VST書き出しに伴奏パートがありません")
            vst = [stack.enter_context(sf.SoundFile(stack.enter_context(archive.open(name)))) for name in available.values()]
            if any(part.samplerate != info.samplerate or part.frames < info.frames for part in vst):
                raise ValueError("VST伴奏の音声形式が原曲と一致しません")
        channels = 2
        guide = stack.enter_context(sf.SoundFile(work/"guide.tmp.wav", "w", info.samplerate, 1, subtype="PCM_16"))
        backing_out = stack.enter_context(sf.SoundFile(work/"backing.tmp.wav", "w", info.samplerate, channels, subtype="PCM_16"))
        mix = stack.enter_context(sf.SoundFile(work/"mix.tmp.wav", "w", info.samplerate, channels, subtype="PCM_16"))
        external_guide = stack.enter_context(sf.SoundFile(work/"vst-guide.wav")) if (work/"vst-guide.wav").is_file() else None
        for index, signal in enumerate(guide_blocks(request["notes"], info.frames, info.samplerate, settings["tone"], settings["octave"])):
            length = len(signal)
            read = lambda stream: stream.read(length, dtype="float32", always_2d=True)
            vocal = read(stems["vocals"]) if "vocals" in stems else 0.
            if method == "sum":
                accompaniment = sum(read(stems[name]) for name in STEMS[1:])
            elif method == "vst":
                accompaniment = sum(read(part) for part in vst)
            else:
                accompaniment = read(audio)-vocal
            if external_guide:
                signal = read(external_guide).mean(axis=1)*request.get("vst_guide_gain", 1)
            guide.write(signal)
            accompaniment = accompaniment*settings["backing_volume"]
            backing_out.write(np.clip(np.broadcast_to(accompaniment, (length, 2)), -.999, .999))
            block = accompaniment+vocal*settings["vocals"]
            block = np.broadcast_to(block, (length, 2)).copy()
            block += signal[:, None]*settings["guide"]
            if not np.isfinite(block).all():
                raise ValueError("ミックスに不正なサンプルがあります")
            # Preserve headroom in normal use, soft limit only above -1.4 dBFS.
            magnitude = np.abs(block)
            over = magnitude > .85
            block[over] = np.sign(block[over])*(.85+.149*np.tanh((magnitude[over]-.85)/.149))
            mix.write(block)
            if index % 5 == 0:
                report(index/info.duration, "伴奏・ガイドをミックスしています")
    for name in ("guide", "mix", "backing"):
        (work/f"{name}.tmp.wav").replace(work/f"{name}.wav")
