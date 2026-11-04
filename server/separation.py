"""Bounded, repeatable Demucs separation and optional accompaniment refinement."""
import random
from contextlib import contextmanager

PRESETS = {
    'fast': {'model': 'htdemucs', 'segment': 7, 'shifts': 0, 'overlap': .25},
    'standard': {'model': 'htdemucs', 'segment': 7, 'shifts': 1, 'overlap': .5},
    'quality': {'model': 'htdemucs', 'segment': 7, 'shifts': 4, 'overlap': .75},
}


def settings(quality='standard', model=None):
    return {**PRESETS[quality], **({'model': model} if model else {}), 'seed': 0}


@contextmanager
def shift_seed(seed):
    # Demucs uses Python random for shift offsets. Do not alter subsequent stages.
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def separate(job_dir, device, config=None, refine=False):
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    config = config or settings()
    model = get_model(config['model'])
    model.eval()
    source = job_dir / ('stem_other.wav' if refine else 'audio.wav')
    waveform, rate = sf.read(source, dtype='float32', always_2d=True)
    if rate != model.samplerate or waveform.shape[1] != model.audio_channels:
        raise RuntimeError('分離には44.1kHzステレオの音声が必要です')
    # Mono cancellation must not amplify anti-phase stereo by 1e8.
    reference = waveform.mean(axis=1)
    mean = float(reference.mean())
    mono_scale, stereo_scale = float(reference.std()), float(waveform.std())
    scale = max(mono_scale if mono_scale >= stereo_scale*.1 else stereo_scale, 1e-8)
    waveform = torch.from_numpy(waveform.T.copy())
    with torch.inference_mode(), shift_seed(config.get('seed', 0)):
        output = apply_model(model, ((waveform-mean)/scale)[None], device=device,
            segment=config['segment'], shifts=config['shifts'], split=True,
            overlap=config['overlap'], progress=False)[0].cpu()*scale+mean
    tensors = {name: tensor.numpy().T for name, tensor in zip(model.sources, output)}
    required = {'guitar', 'piano', 'other'} if refine else {'vocals', 'bass', 'drums', 'other'}
    if not required <= tensors.keys():
        raise RuntimeError('分離モデルが必要なパートを返しませんでした')
    if refine:
        # Preserve everything not assigned to guitar/piano, including leakage.
        tensors = {'guitar': tensors['guitar'], 'piano': tensors['piano'],
            'accompaniment': np.sum([value for name, value in tensors.items()
                                    if name not in {'guitar', 'piano'}], axis=0)}
    for name, samples in tensors.items():
        if len(samples) != len(reference) or not np.isfinite(samples).all():
            raise RuntimeError('分離音声の長さ・値が不正です')
        sf.write(job_dir/f'stem_{name}.wav', samples, rate, subtype='FLOAT')
    return list(tensors)
