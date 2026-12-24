"""Conservative activity detection: preserve quiet attacks and stereo phase."""
import numpy as np
import soundfile as sf


def analyze(path, threshold_db=-80):
    peak, square, count, active = 0.0, 0.0, 0, []
    info = sf.info(path)
    threshold = 10 ** (threshold_db/20)
    blocksize = max(1, round(info.samplerate*.02))
    for index, block in enumerate(sf.blocks(path, blocksize=blocksize, dtype='float32', always_2d=True)):
        if not np.isfinite(block).all():
            raise ValueError('音声に有限値でないサンプルが含まれています')
        block_peak = float(np.max(np.abs(block), initial=0))
        peak = max(peak, block_peak)
        square += float(np.sum(block.astype('float64')**2))
        count += block.size
        if block_peak >= threshold:
            start, end = index*blocksize/info.samplerate, min(info.duration, (index+1)*blocksize/info.samplerate)
            if active and start-active[-1][1] <= .25:
                active[-1][1] = end
            else:
                active.append([start, end])
    return {'peak_db': float(20*np.log10(max(peak, 1e-15))),
            'rms_db': float(10*np.log10(max(square/max(1,count), 1e-30))),
            'active_regions': active, 'duration': info.duration, 'threshold_db': threshold_db,
            'silent': not active}


def intersects(activity, start, end):
    return any(left < end and right > start for left, right in activity['active_regions'])
