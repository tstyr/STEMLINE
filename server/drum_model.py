"""Frame-wise drum transcription with the published ADTOF Frame-RNN weights.

Network of Zehren et al., "High-Quality and Reproducible Automatic Drum Transcription
from Crowdsourced Data" (Signals 2023).  The architecture, thresholds and peak picking
follow the paper and the authors' repository (github.com/MZehren/ADTOF, CC BY-NC-SA 4.0);
the PyTorch port github.com/xavriley/ADTOF-pytorch was consulted and used to check the
output.  The code here was written for STEMLINE.  The weights are not part of STEMLINE:
they are downloaded from the authors' repository under CC BY-NC-SA 4.0 (non-commercial).
"""
import numpy as np

SAMPLE_RATE = 44100
FPS = 100
WINDOW = 2048
# General MIDI key and activation threshold published with the model.
CLASSES = (("kick", 36, .22), ("snare", 38, .24), ("tom", 47, .32), ("hihat", 42, .22), ("cymbal", 49, .30))

# Byte offsets of the float32 tensors inside the authors' TensorFlow checkpoint.  The file
# is only accepted with its exact SHA-256, so a fixed table replaces a TensorFlow install.
_CONV = ((2444, 3596, 1, 32), (4236, 41100, 32, 32), (41740, 115468, 32, 64), (116748, 264204, 64, 64))
_NORM = (3724, 41228, 115724, 264460)                     # gamma, beta, mean, variance follow each other
_GRU = (((265484, 726284, 769484), (770924, 1231724, 1274924), 640),
        ((1276364, 1362764, 1405964), (1407404, 1493804, 1537004), 120),
        ((1538444, 1624844, 1668044), (1669484, 1755884, 1799084), 120))
_UNITS = 60


def filterbank():
    """Logarithmic triangular filters, 12 per octave from 20 Hz to 20 kHz, tuned to A4=440 Hz."""
    bins = np.arange(WINDOW//2)*SAMPLE_RATE/WINDOW
    steps = np.arange(np.floor(12*np.log2(20/440)), np.ceil(12*np.log2(20000/440)))
    centres = 440*2**(steps/12)
    centres = centres[(centres >= 20) & (centres <= 20000)]
    nearest = np.unique(np.abs(bins[None]-centres[:, None]).argmin(1))
    filters = np.zeros((len(nearest)-2, len(bins)), dtype="float32")
    for row, (start, centre, stop) in zip(filters, zip(nearest, nearest[1:], nearest[2:])):
        if stop-start < 2:
            row[start] = 1
            continue
        row[start:centre] = np.linspace(0, 1, centre-start, endpoint=False)
        row[centre:stop] = np.linspace(1, 0, stop-centre, endpoint=False)
        row /= row.sum()
    return filters


def build():
    import torch
    from torch import nn

    class DrumNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1) for _, _, a, b in _CONV)
            self.norm = nn.ModuleList(nn.BatchNorm2d(b, eps=1e-3) for _, _, _, b in _CONV)
            self.gru = nn.ModuleList(nn.GRU(size, _UNITS, bidirectional=True, batch_first=True) for _, _, size in _GRU)
            self.head = nn.Linear(2*_UNITS, len(CLASSES))
            self.register_buffer("filters", torch.from_numpy(filterbank()), persistent=False)
            self.register_buffer("window", torch.hann_window(WINDOW, periodic=False), persistent=False)

        def features(self, audio):
            spectrum = torch.stft(audio, WINDOW, SAMPLE_RATE//FPS, window=self.window, center=True,
                                  pad_mode="constant", return_complex=True).abs()[:, :WINDOW//2]
            return torch.log10(1+self.filters @ spectrum).transpose(1, 2)

        def forward(self, audio):
            x = self.features(audio)[:, None]
            for i, (conv, norm) in enumerate(zip(self.conv, self.norm)):
                x = norm(torch.relu(conv(x)))
                if i % 2:
                    width = x.shape[-1]
                    missing = -width % 3
                    x = nn.functional.max_pool2d(nn.functional.pad(x, (missing//2, missing-missing//2)), (1, 3))
            x = x.permute(0, 2, 3, 1).flatten(2)
            for layer in self.gru:
                x, _ = layer(x)
            return torch.sigmoid(self.head(x))

    return DrumNet()


def load(path, device="cpu"):
    """Load the authors' checkpoint.  The caller verifies its SHA-256 (band_models.verified)."""
    import torch
    raw = np.memmap(path, dtype="uint8", mode="r")

    def read(offset, *shape):
        return torch.from_numpy(np.frombuffer(raw[offset:offset+4*int(np.prod(shape))].tobytes(), "<f4").reshape(shape).copy())

    model = build()
    with torch.no_grad():
        for layer, (kernel, bias, inputs, outputs) in zip(model.conv, _CONV):
            layer.weight.copy_(read(kernel, 3, 3, inputs, outputs).permute(3, 2, 0, 1))
            layer.bias.copy_(read(bias, outputs))
        for layer, start, (_, _, _, size) in zip(model.norm, _NORM, _CONV):
            for i, tensor in enumerate((layer.weight, layer.bias, layer.running_mean, layer.running_var)):
                tensor.copy_(read(start+4*size*i, size))
        # Keras stores update/reset/candidate gates, PyTorch reset/update/candidate.
        order = torch.cat([torch.arange(_UNITS, 2*_UNITS), torch.arange(_UNITS), torch.arange(2*_UNITS, 3*_UNITS)])
        for layer, (*directions, inputs) in zip(model.gru, _GRU):
            for suffix, (kernel, recurrent, bias) in zip(("", "_reverse"), directions):
                getattr(layer, "weight_ih_l0"+suffix).copy_(read(kernel, inputs, 3*_UNITS).T[order])
                getattr(layer, "weight_hh_l0"+suffix).copy_(read(recurrent, _UNITS, 3*_UNITS).T[order])
                biases = read(bias, 2, 3*_UNITS)[:, order]
                getattr(layer, "bias_ih_l0"+suffix).copy_(biases[0])
                getattr(layer, "bias_hh_l0"+suffix).copy_(biases[1])
        model.head.weight.copy_(read(0, 2*_UNITS, len(CLASSES)).T)
        model.head.bias.copy_(read(2400, len(CLASSES)))
    return model.eval().to(device)


def activations(model, audio, device="cpu", seconds=60, context=4):
    """Return (frames, classes) probabilities; long songs run in overlapping windows."""
    import torch
    audio = np.asarray(audio, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    hop = SAMPLE_RATE//FPS
    total = 1+len(audio)//hop
    step, extra = seconds*FPS, context*FPS
    parts = []
    with torch.inference_mode():
        for start in range(0, total, step):
            first = max(0, start-extra)
            # One extra analysis window on the right keeps the STFT of kept frames identical.
            last = min(len(audio), (start+step+extra)*hop)
            out = model(torch.from_numpy(audio[first*hop:last].copy())[None].to(device))[0]
            parts.append(out[start-first:start-first+step].float().cpu().numpy())
    return np.concatenate(parts)[:total]


def pick(curve, threshold):
    """Peaks above a short moving average, merged within 20 ms (the published post-processing)."""
    x = np.asarray(curve, dtype="float32")
    if not len(x):
        return np.empty(0, int), x
    padded = np.concatenate(([0.], np.cumsum(np.pad(x, (10, 1), mode="edge"), dtype="float64")))
    strength = np.maximum(0, x-(padded[12:]-padded[:-12])/12).astype("float32")
    around = np.pad(strength, (2, 1), mode="edge")
    highest = np.max([around[i:i+len(x)] for i in range(4)], axis=0)
    kept = []
    for i in np.flatnonzero((strength >= highest) & (strength >= threshold)):
        if kept and i-kept[-1][-1] <= 2:
            kept[-1].append(i)
        else:
            kept.append([i])
    return np.array([max(group, key=lambda i: strength[i]) for group in kept], dtype=int), strength


# Frequency range that carries each drum's attack, and the velocity of its louder hits.
# Level and slope were fitted on RWC-P development songs (see docs/band-experts.md).
_ATTACK = ((30, 150, 110), (150, 6000, 110), (70, 500, 95), (6000, 16000, 95), (3000, 16000, 95))


def loudness(audio):
    """Band energy per model frame and class, used only for relative hit strength."""
    hop = SAMPLE_RATE//FPS
    size = 1024
    padded = np.pad(np.asarray(audio, dtype="float32"), size//2)
    rows, block = [], 6000
    frames = 1+(len(padded)-size)//hop
    frequency = np.fft.rfftfreq(size, 1/SAMPLE_RATE)
    window = np.hanning(size).astype("float32")
    for first in range(0, frames, block):
        count = min(block, frames-first)
        view = np.lib.stride_tricks.sliding_window_view(padded[first*hop:(first+count-1)*hop+size], size)[::hop]
        power = np.abs(np.fft.rfft(view*window, axis=1))**2
        rows.append(np.stack([power[:, (frequency >= low) & (frequency < high)].sum(axis=1) for low, high, _ in _ATTACK]))
    return np.concatenate(rows, axis=1) if rows else np.zeros((len(_ATTACK), 0))


def velocities(envelope, frames, column):
    """MIDI velocity from the attack level relative to this song's own louder hits."""
    if not len(frames):
        return np.empty(0, int)
    attack = np.array([envelope[max(0, i-1):i+4].max(initial=0) for i in frames])
    before = np.array([envelope[max(0, i-5):max(1, i-1)].min(initial=np.inf) for i in frames])
    level = 10*np.log10(np.maximum(attack-np.where(np.isfinite(before), before, 0), 1e-9))
    relative = np.clip(level-np.quantile(level, .8), -25, 6)
    return np.clip(np.round(_ATTACK[column][2]+1.5*relative), 1, 127).astype(int)
