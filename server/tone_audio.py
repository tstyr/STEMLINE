"""Bounded reference-guided processing of VST audio, never reference phase.

Channels-first float32. Sparse triangular bands avoid the demo prototype's
dense (FFT bins x bands x frames) products. Process one channel/layer at a time.
"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft, istft, hilbert, resample_poly
from scipy.sparse import csr_matrix

SR, FFT, HOP = 44100, 2048, 256


def audio_array(audio):
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] not in (1, 2) or a.shape[1] < 2048 or not np.isfinite(a).all():
        raise ValueError("有限のモノラル／ステレオ音声を指定してください")
    return np.repeat(a, 2, axis=0) if a.shape[0] == 1 else a


def rms(a):
    return float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))


@lru_cache(maxsize=4)
def bank(sr=SR):
    frequency = np.fft.rfftfreq(FFT, 1/sr)
    centers = np.geomspace(35, min(20000, sr/2), 32)
    spacing = np.mean(np.diff(np.log(centers)))
    weights = np.maximum(0, 1-np.abs(np.log(centers)[:, None]-np.log(np.maximum(frequency, 35)))/spacing)
    weights[:, 0] = 0
    weights[0, frequency < 35] = 1
    weights[-1, frequency > centers[-1]] = 1
    weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
    return csr_matrix(weights.astype(np.float32))


def spectrum(y):
    return stft(y, nperseg=FFT, noverlap=FFT-HOP, boundary="zeros")[2]


def inverse(z, length):
    a = istft(z, nperseg=FFT, noverlap=FFT-HOP, boundary=True)[1]
    return np.pad(a, (0, max(0, length-len(a))))[:length].astype(np.float32)


def band_features(audio):
    """Small linear-energy representation for mixing layers sharing one stem."""
    a = audio_array(audio)
    power = sum(bank() @ np.abs(spectrum(ch))**2 for ch in a)/2
    return np.sqrt(np.maximum(power, 0))[:, ::4].ravel()


class ReferenceMatcher:
    def __init__(self, reference):
        self.reference = audio_array(reference)
        self.length = self.reference.shape[1]
        self.target = [self._power(spectrum(ch)) for ch in self.reference]

    @staticmethod
    def _power(z):
        return gaussian_filter1d(bank() @ np.abs(z)**2, 1.4, axis=1)

    def apply(self, carrier, strength=.65, stereo=True):
        a = audio_array(carrier)
        if a.shape != self.reference.shape or not np.isfinite(strength) or not 0 <= strength <= .85:
            raise ValueError("比較音声の長さまたは調整強度が不正です")
        target_level, level = rms(self.reference), rms(a)
        if target_level < 1e-8:
            return np.zeros_like(a)
        if level < 1e-8:
            raise ValueError("VST出力が無音です")
        a = a * (target_level/level)
        if strength:
            result = np.empty_like(a)
            for ch in range(2):
                z = spectrum(a[ch])
                xp, tp = self._power(z), self.target[ch]
                floor = max(float(tp.max())*1e-7, 1e-12)
                ratio = .5*np.log((tp+floor)/(xp+floor))
                ratio = gaussian_filter1d(ratio, .65, axis=0)
                np.clip(ratio, np.log(.05), np.log(6), out=ratio)
                gain = np.exp(bank().T @ (ratio*strength))
                result[ch] = inverse(z*gain, self.length)
            a = result
        if stereo:
            mid = a.mean(axis=0)
            side = (a[0]-a[1])*.5
            target_mid = self.reference.mean(axis=0)
            target_side = (self.reference[0]-self.reference[1])*.5
            width = min(.75, rms(target_side)/max(rms(target_mid), 1e-8))
            if width > .02 and rms(side) < rms(mid)*width*.7:
                # Source controls stereo energy only; side phase is VST-derived.
                delay = round(.009*SR)
                derived = np.roll(hilbert(mid).imag, delay)
                derived[:delay] = 0
                derived *= rms(mid)*width/max(rms(derived), 1e-8)
                a = np.stack([mid+derived, mid-derived])
        a *= target_level/max(rms(a), 1e-8)
        if not np.isfinite(a).all():
            raise ValueError("音色調整の出力が不正です")
        return a.astype(np.float32)


def master(instrumental, vocals=None):
    """One linked gain for voice and instruments, including intersample peaks."""
    a = audio_array(instrumental)
    voice = np.zeros_like(a) if vocals is None else audio_array(vocals)
    if voice.shape != a.shape:
        raise ValueError("ボーカルと伴奏の長さが一致しません")
    mix = a+voice
    level = rms(mix)
    if level < 1e-8:
        raise ValueError("デモ音声が無音です")
    gain = min(.93/max(float(np.max(np.abs(mix))), 1e-8), .2/level)
    peak = float(np.max(np.abs(resample_poly(mix*gain, 4, 1, axis=1))))
    if peak > .97:
        gain *= .97/peak
    fade = np.ones(a.shape[1], dtype=np.float32)
    ni, no = min(round(.025*SR), len(fade)), min(round(.15*SR), len(fade))
    fade[:ni] *= np.linspace(0, 1, ni)
    fade[-no:] *= np.linspace(1, 0, no)
    return mix*gain*fade, a*gain*fade, gain
