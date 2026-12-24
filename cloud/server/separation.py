"""Bounded, repeatable Demucs separation and optional accompaniment refinement."""
import random
from contextlib import ExitStack
from contextlib import contextmanager

PRESETS = {
    'fast': {'model': 'htdemucs', 'segment': 7, 'shifts': 0, 'overlap': .25},
    'standard': {'model': 'htdemucs', 'segment': 7, 'shifts': 1, 'overlap': .5},
    'quality': {'model': 'htdemucs', 'segment': 7, 'shifts': 4, 'overlap': .75},
}


def settings(quality='standard', model=None):
    return {**PRESETS[quality], **({'model': model} if model else {}), 'seed': 0, 'window_seconds': 60}


@contextmanager
def shift_seed(seed):
    # Demucs uses Python random for shift offsets. Do not alter subsequent stages.
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


def separate(job_dir, device, config=None, refine=False, on_window=None, *, source=None, vocals_only=False):
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    config = config or settings()
    model = get_model(config['model'])
    model.eval()
    source = source if source is not None else job_dir / ('stem_other.wav' if refine else 'audio.wav')
    info = sf.info(source)
    rate = info.samplerate
    if rate != model.samplerate or info.channels != model.audio_channels:
        raise RuntimeError('分離には44.1kHzステレオの音声が必要です')
    count, mono_sum, mono_square, stereo_sum, stereo_square = 0, 0., 0., 0., 0.
    for block in sf.blocks(source, blocksize=rate*2, dtype='float64', always_2d=True):
        if not np.isfinite(block).all():
            raise ValueError('分離音声に不正な値があります')
        reference = block.mean(axis=1)
        count += len(block)
        mono_sum += float(reference.sum())
        mono_square += float(np.sum(reference**2))
        stereo_sum += float(block.sum())
        stereo_square += float(np.sum(block**2))
    if not count:
        raise ValueError('分離音声が空です')
    mean = mono_sum/count
    mono_scale = max(0, mono_square/count-mean**2)**.5
    stereo_scale = max(0, stereo_square/(count*info.channels)-(stereo_sum/(count*info.channels))**2)**.5
    scale = max(mono_scale if mono_scale >= stereo_scale*.1 else stereo_scale, 1e-8)
    required = {'guitar', 'piano', 'other'} if refine else {'vocals', 'bass', 'drums', 'other'}
    if not required <= set(model.sources):
        raise RuntimeError('分離モデルが必要なパートを返しませんでした')
    names = ['vocals'] if vocals_only else ['guitar', 'piano', 'accompaniment'] if refine else list(model.sources)
    window = round(config.get('window_seconds',60)*rate) or count
    context = rate*7 if window < count else 0
    # Each model invocation and its output tensors are bounded by window+14s.
    # Context is discarded when writing the core, preserving timeline and length.
    with ExitStack() as stack, sf.SoundFile(source) as audio:
        destinations = {name: stack.enter_context(sf.SoundFile(job_dir/f'stem_{name}.wav',
            mode='w', samplerate=rate, channels=info.channels, subtype='FLOAT')) for name in names}
        with torch.inference_mode(), shift_seed(config.get('seed',0)):
            for start in range(0,count,window):
                stop = min(count,start+window)
                if on_window:
                    on_window(start/rate, stop/rate, count/rate, start//window+1, len(range(0,count,window)))
                left,right = max(0,start-context),min(count,stop+context)
                audio.seek(left)
                samples = audio.read(right-left,dtype='float32',always_2d=True)
                waveform = torch.from_numpy(samples.T.copy())
                output = apply_model(model, ((waveform-mean)/scale)[None], device=device,
                    segment=config['segment'], shifts=config['shifts'], split=True,
                    overlap=config['overlap'], progress=False)[0].cpu()*scale+mean
                tensors = {name:tensor.numpy().T for name,tensor in zip(model.sources,output)}
                if refine:
                    tensors = {'guitar':tensors['guitar'], 'piano':tensors['piano'],
                        'accompaniment':np.sum([value for name,value in tensors.items()
                                              if name not in {'guitar','piano'}],axis=0)}
                for name in names:
                    values = tensors[name]
                    if len(values)!=right-left or not np.isfinite(values).all():
                        raise RuntimeError('分離音声の長さ・値が不正です')
                    destinations[name].write(values[start-left:stop-left])
                del output,tensors,waveform,samples
    return names
