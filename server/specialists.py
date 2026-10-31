"""Experimental part-specific DSP candidates; no claim of superiority without evaluation."""
import numpy as np


def monophonic(path, instrument):
    import librosa
    from scipy.ndimage import median_filter
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    low, high = (23, 67) if "bass" in instrument else (40, 88)
    f0, voiced, probability = librosa.pyin(y, sr=sr, fmin=float(librosa.midi_to_hz(low)),
        fmax=float(librosa.midi_to_hz(high)), frame_length=2048, hop_length=256)
    pitch = np.where(voiced & (probability >= .15) & np.isfinite(f0),
                     np.round(librosa.hz_to_midi(np.maximum(np.nan_to_num(f0), 1))), -1).astype(int)
    pitch = median_filter(pitch, size=3)
    times = librosa.frames_to_time(np.arange(len(pitch)+1), sr=sr, hop_length=256)
    notes = []
    begin = 0
    for index in range(1, len(pitch)+1):
        if index == len(pitch) or pitch[index] != pitch[begin]:
            start, end = float(times[begin]), min(len(y)/sr, float(times[index]))
            if pitch[begin] >= 0 and end-start >= .06:
                notes.append(dict(instrument=instrument, pitch=int(pitch[begin]), start=start, end=end, velocity=80))
            begin = index
    return notes


def drums(path):
    import librosa
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=256, backtrack=False)
    spectrum = np.abs(librosa.stft(y, n_fft=2048, hop_length=256))**2
    frequency = librosa.fft_frequencies(sr=sr, n_fft=2048)
    notes = []
    for frame in frames:
        column = spectrum[:, min(int(frame), spectrum.shape[1]-1)]
        low = float(column[frequency < 180].sum())
        mid = float(column[(frequency >= 180) & (frequency < 5000)].sum())
        high = float(column[frequency >= 5000].sum())
        pitch = 36 if low > mid*.7 else 42 if high > mid*.5 else 38
        start = float(librosa.frames_to_time(frame, sr=sr, hop_length=256))
        notes.append(dict(instrument="drums", pitch=pitch, start=start, end=min(len(y)/sr, start+.06), velocity=80))
    return [n for n in notes if n["end"] > n["start"]]


def generate(job_dir, instruments, cache, device):
    output = []
    for stem, instrument in (("vocals", "voice"), ("bass", "electric_bass"), ("drums", "drums")):
        if instruments and instrument not in instruments and not (stem == "bass" and "acoustic_bass" in instruments):
            continue
        if stem == "bass" and instruments and "electric_bass" not in instruments:
            instrument = "acoustic_bass"
        settings = {"instrument": instrument, "method": "dsp-v1", "device": "cpu"}
        notes = cache.get("specialist-"+stem, settings)
        if notes is None:
            notes = drums(job_dir / f"stem_{stem}.wav") if stem == "drums" else monophonic(job_dir / f"stem_{stem}.wav", instrument)
            cache.put("specialist-"+stem, settings, notes)
        output.extend(notes)
    return output
