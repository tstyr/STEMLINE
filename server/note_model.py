"""High-resolution CRNN note transcription (bass, guitar, piano) for separated stems.

Network after Kong et al., "High-resolution Piano Transcription with Pedals by
Regressing Onset and Offset Times" (2021), reference code MIT.  Instrument weights by
X. Riley and S. Dixon (hf_midi_transcription, MIT).  Written with torch.stft and plain
layers only, so CPU, CUDA and ROCm builds of PyTorch run the same code.
"""
import numpy as np

SAMPLE_RATE = 16000
FPS = 100
HOP = SAMPLE_RATE//FPS
WINDOW = 2048
LOWEST = 21
KEYS = 88
SEGMENT = 1000          # frames; only the middle half of every window is kept
OUTPUTS = ("onset", "offset", "frame", "velocity")


def build():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConvBlock(nn.Module):
        def __init__(self, inputs, outputs):
            super().__init__()
            self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
            self.bn1, self.bn2 = nn.BatchNorm2d(outputs, .01), nn.BatchNorm2d(outputs, .01)

        def forward(self, x):
            x = torch.relu(self.bn1(self.conv1(x)))
            return F.avg_pool2d(torch.relu(self.bn2(self.conv2(x))), (1, 2))

    class Acoustic(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_block1, self.conv_block2 = ConvBlock(1, 48), ConvBlock(48, 64)
            self.conv_block3, self.conv_block4 = ConvBlock(64, 96), ConvBlock(96, 128)
            self.fc5, self.bn5 = nn.Linear(1792, 768, bias=False), nn.BatchNorm1d(768)
            self.gru = nn.GRU(768, 256, num_layers=2, batch_first=True, bidirectional=True)
            self.fc = nn.Linear(512, KEYS)

        def forward(self, x):
            x = self.conv_block4(self.conv_block3(self.conv_block2(self.conv_block1(x))))
            x = self.fc5(x.transpose(1, 2).flatten(2))
            x = torch.relu(self.bn5(x.transpose(1, 2)).transpose(1, 2))
            return torch.sigmoid(self.fc(self.gru(x)[0]))

    class NoteNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn0 = nn.BatchNorm2d(229, .01)
            self.frame_model, self.reg_onset_model = Acoustic(), Acoustic()
            self.reg_offset_model, self.velocity_model = Acoustic(), Acoustic()
            self.reg_onset_gru = nn.GRU(2*KEYS, 256, batch_first=True, bidirectional=True)
            self.reg_onset_fc = nn.Linear(512, KEYS)
            self.frame_gru = nn.GRU(3*KEYS, 256, batch_first=True, bidirectional=True)
            self.frame_fc = nn.Linear(512, KEYS)
            self.register_buffer("mel", torch.zeros(WINDOW//2+1, 229))
            self.register_buffer("window", torch.hann_window(WINDOW), persistent=False)

        def forward(self, audio):
            power = torch.stft(audio, WINDOW, HOP, window=self.window, center=True, pad_mode="reflect",
                               return_complex=True).abs().square().transpose(1, 2)
            x = 10*torch.log10((power @ self.mel).clamp_min(1e-10))[:, None]
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            frame, onset = self.frame_model(x), self.reg_onset_model(x)
            offset, velocity = self.reg_offset_model(x), self.velocity_model(x)
            onset = torch.sigmoid(self.reg_onset_fc(self.reg_onset_gru(torch.cat((onset, onset.sqrt()*velocity), 2))[0]))
            frame = torch.sigmoid(self.frame_fc(self.frame_gru(torch.cat((frame, onset, offset), 2))[0]))
            return dict(zip(OUTPUTS, (onset, offset, frame, velocity)))

    return NoteNet()


def load(path, device="cpu"):
    """Read a published checkpoint with restricted unpickling (tensors and NumPy arrays only)."""
    import torch
    core = getattr(np, "_core", None) or np.core
    allowed = [np.ndarray, np.dtype, *{type(np.dtype(kind)) for kind in ("f4", "f8", "i4", "i8", "?")}]
    for name in ("_reconstruct", "scalar"):
        allowed += [(getattr(core.multiarray, name), f"{package}.multiarray.{name}") for package in ("numpy.core", "numpy._core")]
    with torch.serialization.safe_globals(allowed):
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    state = {name.removeprefix("note_model."): value for name, value in state.items()}
    model = build()
    wanted = set(model.state_dict())
    state["mel"] = state.pop("logmel_extractor.melW")
    model.load_state_dict({name: value for name, value in state.items() if name in wanted}, strict=True)
    return model.eval().to(device)


def activations(model, audio, device="cpu", batch=4, report=None):
    """16 kHz mono samples -> {output: (frames, 88)}; memory does not grow with song length."""
    import torch
    audio = np.asarray(audio, dtype="float32")
    total = max(1, len(audio)//HOP)
    length, step = SEGMENT*HOP, SEGMENT//2
    padded = np.pad(audio, (step//2*HOP, length))
    starts = list(range(0, total, step))
    parts = {name: [] for name in OUTPUTS}
    with torch.inference_mode():
        for i in range(0, len(starts), batch):
            chunk = np.stack([padded[s*HOP:s*HOP+length] for s in starts[i:i+batch]])
            output = model(torch.from_numpy(chunk).to(device))
            for name, value in output.items():
                parts[name].append(value[:, step//2:step//2+step].float().cpu().numpy().reshape(-1, KEYS))
            if report:
                report(min(i+batch, len(starts)), len(starts))
    return {name: np.concatenate(values)[:total] for name, values in parts.items()}


def transposed(model, audio, device="cpu", semitones=(4, 7), report=None):
    """Mean activations over sped-up copies of the audio, mapped back to true pitch and time.

    Low bass notes are too close together for the 16 kHz mel filters, which causes semitone and
    octave errors.  Playing the stem faster moves them to where the model separates them well.
    """
    from fractions import Fraction
    from scipy.signal import resample_poly
    audio = np.asarray(audio, dtype="float32")
    total = max(1, len(audio)//HOP)
    mean = {name: np.zeros((total, KEYS), "float32") for name in OUTPUTS}
    for index, semitone in enumerate(semitones):
        speed = Fraction(2**(semitone/12)).limit_denominator(200)
        output = activations(model, resample_poly(audio, speed.denominator, speed.numerator), device,
                             report=report and (lambda done, count: report(index+done/count, len(semitones))))
        position = np.arange(total, dtype="float64")/float(speed)
        for name, values in output.items():
            before = np.minimum(position.astype(int), len(values)-1)
            after = np.minimum(before+1, len(values)-1)
            weight = np.clip(position-before, 0, 1).astype("float32")[:, None]
            keys = slice(semitone, KEYS)
            mean[name][:, :KEYS-semitone] += (values[before, keys]*(1-weight)+values[after, keys]*weight)/len(semitones)
    return mean


def peaks(values, threshold, neighbour):
    """Frames where a regression curve rises to and falls from a peak, with sub-frame shift."""
    x = np.asarray(values, dtype="float32")
    found = x > threshold
    found[:neighbour] = found[-neighbour:] = False
    for i in range(neighbour):
        found[neighbour:-neighbour] &= x[neighbour-i:len(x)-neighbour-i] >= x[neighbour-i-1:len(x)-neighbour-i-1]
        found[neighbour:-neighbour] &= x[neighbour+i:len(x)-neighbour+i] >= x[neighbour+i+1:len(x)-neighbour+i+1]
    frames, keys = np.nonzero(found)
    left, centre, right = x[frames-1, keys], x[frames, keys], x[frames+1, keys]
    slope = np.maximum(centre-np.minimum(left, right), 1e-9)
    return frames, keys, (right-left)/slope/2


def decode(output, onset=.3, offset=.3, frame=.1, longest=600):
    """Turn activations into notes with start, end, pitch, velocity and onset probability."""
    if len(output["onset"]) < 10:
        return []
    frames, keys, shifts = peaks(output["onset"], onset, 2)
    off_frames, off_keys, _ = peaks(output["offset"], offset, 4)
    total = len(output["onset"])
    silent = output["frame"] <= frame
    notes = []
    for key in np.unique(keys):
        chosen = keys == key
        starts, moves = frames[chosen], shifts[chosen]
        releases = off_frames[off_keys == key]
        quiet = np.flatnonzero(silent[:, key])
        for i, (begin, shift) in enumerate(zip(starts, moves)):
            limit = min(begin+longest, total-1)
            end = limit
            j = np.searchsorted(quiet, begin+1)
            if j < len(quiet) and quiet[j] <= limit:
                end = quiet[j]
                k = np.searchsorted(releases, begin+1)
                # Prefer the regressed release when it is closer to the end than to the start.
                if k < len(releases) and releases[k] <= end and releases[k]-begin > end-releases[k]:
                    end = releases[k]
            if i+1 < len(starts) and starts[i+1] <= end:
                end = max(starts[i+1]-1, begin)
            start = max(0., (begin+shift)/FPS)
            notes.append(dict(start=float(start), end=float(max(end/FPS, start+.01)), pitch=int(key)+LOWEST,
                              velocity=int(np.clip(round(float(output["velocity"][begin, key])*128), 1, 127)),
                              confidence=float(output["onset"][begin, key])))
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))
