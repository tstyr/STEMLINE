"""Experimental, instrument-specific DSP with conservative voicing and independent drum bands."""
import numpy as np

from server.cache import digest_file


def monophonic(path, instrument):
    import librosa
    from scipy.ndimage import median_filter
    y, sr = librosa.load(str(path), sr=16000, mono=True)
    if not np.any(y):
        return []
    low, high = (23, 67) if 'bass' in instrument else (40, 88)
    # The voicing threshold below opens late.  Median lag against aligned RWC-P references.
    lag = .10 if 'bass' in instrument else .04
    hop = 256
    f0, voiced, probability = librosa.pyin(y, sr=sr, fmin=float(librosa.midi_to_hz(low)),
        fmax=float(librosa.midi_to_hz(high)), frame_length=2048, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0][:len(f0)]
    valid = voiced & (np.nan_to_num(probability) >= .5) & np.isfinite(f0) & (rms >= 1e-5)
    midi = librosa.hz_to_midi(np.maximum(np.nan_to_num(f0), 1))
    # Smooth continuous pitch before quantizing; keep unvoiced frames as rests.
    pitch = np.where(valid, np.round(median_filter(midi, size=3)), -1).astype(int)
    # Close only two-frame voicing holes bounded by the exact same pitch.
    for index in range(1, len(pitch)-1):
        if pitch[index] == -1 and pitch[index-1] >= 0:
            for gap in (1, 2):
                right = index+gap
                if right < len(pitch) and np.all(pitch[index:right] == -1) and pitch[right] == pitch[index-1]:
                    pitch[index:right] = pitch[right]
                    break
    onsets = set(librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, backtrack=False))
    notes, begin = [], 0
    peak_rms = max(float(rms.max(initial=0)), 1e-8)
    for index in range(1, len(pitch)+1):
        repeated = index in onsets and (index-begin)*hop/sr >= .08
        if index == len(pitch) or pitch[index] != pitch[begin] or repeated:
            start, end = begin*hop/sr, min(len(y)/sr, index*hop/sr)
            if pitch[begin] >= 0 and end-start >= .06:
                start = max(0, start-lag, notes[-1]['start']+.06 if notes else 0)
                if notes and notes[-1]['end'] > start:
                    notes[-1]['end'] = start
                strength = float(np.max(rms[begin:index], initial=0))/peak_rms
                notes.append(dict(instrument=instrument, pitch=int(pitch[begin]), start=start, end=end,
                    velocity=int(np.clip(45+65*np.sqrt(strength), 1, 127))))
            begin = index
    return notes


def drums(path):
    import librosa
    from scipy.signal import find_peaks
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    if not np.any(y):
        return []
    hop = 256
    spectrum = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop))**2
    frequency = librosa.fft_frequencies(sr=sr, n_fft=1024)
    bands = [(36, frequency < 180), (38, (frequency >= 180) & (frequency < 5000)), (42, frequency >= 5000)]
    envelopes = [(pitch, spectrum[mask].sum(axis=0)) for pitch, mask in bands]
    maximum = max(float(envelope.max(initial=0)) for _, envelope in envelopes)
    notes = []
    for pitch, envelope in envelopes:
        if envelope.max(initial=0) < max(maximum*.03, 1e-10):
            continue
        # Independent positive flux permits simultaneous kick, snare and hi-hat.
        flux = np.maximum(0, np.diff(envelope, prepend=0))
        scale = max(float(flux.max(initial=0)), 1e-10)
        padded = np.pad(flux/scale, (1, 1))
        peaks, _ = find_peaks(padded, height=.15, prominence=.12, distance=max(1, round(.045*sr/hop)))
        for frame in peaks-1:
            if not 0 <= frame < len(flux):
                continue
            start = max(0, frame*hop/sr)
            end = min(len(y)/sr, start+.06)
            if end > start:
                notes.append(dict(instrument='drums', pitch=pitch, start=start, end=end,
                    velocity=int(np.clip(45+65*np.sqrt(flux[frame]/scale), 1, 127))))
    return sorted(notes, key=lambda n: (n['start'], n['pitch']))


def generate(job_dir, instruments, cache, device, activity=None):
    output = []
    for stem, instrument in (('vocals', 'voice'), ('bass', 'electric_bass'), ('drums', 'drums')):
        if instruments and instrument not in instruments and not (stem == 'bass' and 'acoustic_bass' in instruments):
            continue
        if activity and activity.get(stem, {}).get('silent'):
            continue
        if stem == 'bass' and instruments and 'electric_bass' not in instruments:
            instrument = 'acoustic_bass'
        path = job_dir/f'stem_{stem}.wav'
        settings = {'instrument': instrument, 'method': 'dsp-v3', 'device': 'cpu', 'source_sha256': digest_file(path)}
        notes = cache.get('specialist-'+stem, settings)
        if notes is None:
            notes = drums(path) if stem == 'drums' else monophonic(path, instrument)
            cache.put('specialist-'+stem, settings, notes)
        output.extend(notes)
    return output
