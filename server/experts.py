"""Instrument-specific neural transcription of separated stems ("band" candidate).

Each expert only sees the stem of its own instrument.  Results replace that instrument in
the general transcription; every other instrument is kept as the general model wrote it.
"""
import gc

from server.band_models import MODELS, installed, verified
from server.cache import digest_file

GROUPS = {"drums": ("drums",), "bass": ("electric_bass", "acoustic_bass")}
LABELS = {"drums": "ドラム", "bass": "ベース"}
# Median lateness of detected bass attacks: 15 ms on RWC-P, 15-19 ms on MulTTiPop (docs/band-experts.md).
BASS_LAG = .015


def resample(path, rate):
    """Mono float32 at an integer-ratio rate, without librosa's optional backends."""
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly
    audio, source = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if source == rate:
        return audio
    common = gcd(source, rate)
    return resample_poly(audio, rate//common, source//common).astype("float32")


def monophonic(notes, instrument):
    """One note at a time: keep the more certain of two simultaneous attacks, trim overlaps."""
    kept = []
    for note in sorted(notes, key=lambda n: (n["start"], -n["confidence"])):
        if kept and note["start"]-kept[-1]["start"] < .04:
            if note["confidence"] > kept[-1]["confidence"]:
                kept[-1] = dict(note)
            continue
        if kept and kept[-1]["end"] > note["start"]:
            kept[-1]["end"] = note["start"]
        kept.append(dict(note))
    return [dict(n, instrument=instrument) for n in kept]


def drums(path, weights, device):
    import numpy as np
    from server import drum_model
    model = drum_model.load(weights, device)
    audio = resample(path, drum_model.SAMPLE_RATE)
    curves = drum_model.activations(model, audio, device)
    duration = len(audio)/drum_model.SAMPLE_RATE
    envelope = drum_model.loudness(audio)
    notes = []
    for column, (_, pitch, threshold) in enumerate(drum_model.CLASSES):
        frames, _ = drum_model.pick(curves[:, column], threshold)
        for frame, velocity in zip(frames, drum_model.velocities(envelope[column], frames, column)):
            start = frame/drum_model.FPS
            if start < duration:
                notes.append(dict(instrument="drums", pitch=pitch, start=float(start), end=float(min(duration, start+.06)),
                                  velocity=int(velocity), confidence=float(np.clip(curves[frame, column], 0, 1))))
    return [n for n in notes if n["end"] > n["start"]]


def bass(path, weights, device, instrument, report=None):
    from server import note_model
    model = note_model.load(weights, device)
    output = note_model.transposed(model, resample(path, note_model.SAMPLE_RATE), device, report=report)
    # A bass line is monophonic, so weak attacks can be admitted without stacking wrong notes.
    notes = note_model.decode(output, onset=.12, offset=.3, frame=.05)
    return monophonic([dict(n, start=max(0., n["start"]-BASS_LAG)) for n in notes], instrument)


def transcribe(job_dir, options, stems, cache, device, activity, emit, begin, end, required=False):
    """{instrument group: notes} for every installed expert whose stem is present and wanted.

    Unless the experts are required, a failed expert, or one that hears nothing in an audible
    stem, is left out so that the general model's notes for that instrument stay.
    """
    chosen = options.get("instruments") or []
    available = installed()
    jobs = [(name, wanted) for name in GROUPS if name in available and name in stems
            for wanted in [[i for i in GROUPS[name] if not chosen or i in chosen]] if wanted]
    results = {}
    for index, (name, wanted) in enumerate(jobs):
        left = begin+(end-begin)*index/len(jobs)
        right = begin+(end-begin)*(index+1)/len(jobs)
        path = job_dir/f"stem_{name}.wav"
        if activity.get(name, {}).get("silent"):
            results[name] = []
            continue
        settings = {"instrument": wanted[0], "weights": MODELS[name]["sha256"], "source_sha256": digest_file(path)}
        notes = cache.get("expert-"+name, settings)
        if notes is None:
            emit(progress=left, stage=f"{LABELS[name]}を専門モデルで採譜しています")
            def run(target):
                weights = verified(name)
                if name == "drums":
                    return drums(path, weights, target)
                return bass(path, weights, target, wanted[0], report=lambda done, total: emit(
                    progress=left+(right-left)*done/total, stage=f"{LABELS[name]}の専門採譜 · {done}/{total}"))
            try:
                notes = _with_cpu_fallback(run, device, cache)
            except Exception as error:
                if required:
                    raise
                _release(device)
                cache.resource_events = getattr(cache, "resource_events", []) + [
                    {"kind": "expert_failed", "stage": "expert-"+name, "automatic_retry": False, "recovered": True,
                     "message": f"{LABELS[name]}の専門モデルを使えなかったため、通常の採譜結果を使いました（{str(error)[:200]}）"}]
                continue
            cache.put("expert-"+name, settings, notes)
        if notes or required:
            results[name] = notes
        emit(progress=right, stage=f"{LABELS[name]}の専門採譜が完了しました")
    return results


def _with_cpu_fallback(run, device, cache):
    """Experts are small enough for the CPU, so a full GPU never fails the job."""
    from server.resources import is_oom
    try:
        return run(device)
    except (RuntimeError, MemoryError) as error:
        if device == "cpu" or not is_oom(error):
            raise
    _release(device)
    cache.resource_events = getattr(cache, "resource_events", []) + [
        {"kind": "out_of_memory", "stage": "expert", "automatic_retry": True, "recovered": True,
         "message": "GPUメモリが不足したため、専門モデルをCPUで実行しました。"}]
    return run("cpu")


def _release(device):
    import torch
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()


def merge(base, results):
    """Replace only the instruments an expert transcribed; keep all other notes untouched."""
    replaced = {instrument for name in results for instrument in GROUPS[name]}
    notes = [n for n in base if n["instrument"] not in replaced]
    for name, group in results.items():
        # The expert knows the pitches, the general model the kind of bass: keep its label.
        labels = [n["instrument"] for n in base if n["instrument"] in GROUPS[name]]
        label = max(GROUPS[name], key=labels.count) if labels else None
        notes += [{**{k: v for k, v in n.items() if k != "confidence"}, "instrument": label or n["instrument"]} for n in group]
    return sorted(notes, key=lambda n: (n["start"], n["instrument"], n["pitch"]))
