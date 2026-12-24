"""Content-bound checkpoints and conservative matching of notes across chunk seams."""
from bisect import bisect_left
from functools import partial
from math import ceil

from server.activity import analyze, intersects
from server.cache import digest_file
from server.live_roll import write_live_roll


def merge_chunks(chunks):
    """Keep core onsets; extend clipped tails only with matching overlap evidence.

    A later same-pitch attack in the core always wins over the previous chunk's
    extrapolated tail. Never merge drum hits or two owned/core onsets.
    """
    owned, context = [], {}
    for start, stop, left, right, notes in chunks:
        for note in notes:
            n = {**note, 'start': note['start']+left, 'end': min(right, note['end']+left)}
            if n['end'] <= n['start']:
                continue
            if start <= n['start'] < stop:
                owned.append(n)
            elif n['start'] < start and n['end'] > start:
                context.setdefault((n['instrument'], n['pitch']), []).append((start, left, n))
    owned.sort(key=lambda n: (n['start'], n['instrument'], n['pitch']))
    indexed = {}
    for n in owned:
        indexed.setdefault((n['instrument'], n['pitch']), []).append(n)
    for key, notes in indexed.items():
        if key[0] == 'drums':
            continue
        extensions = sorted(context.get(key, []), key=lambda pair: pair[0])
        seams = [pair[0] for pair in extensions]
        for i, n in enumerate(notes):
            next_start = notes[i+1]['start'] if i+1 < len(notes) else float('inf')
            # Each continuation must overlap an owned note and agree on its onset.
            for seam, chunk_left, continuation in extensions[bisect_left(seams, n['start']):]:
                if seam > n['end']+.08:
                    break
                if ((abs(continuation['start']-n['start']) <= .08 or
                     (n['start'] < chunk_left and abs(continuation['start']-chunk_left) <= .08))
                        and continuation['end'] > n['end']
                        and continuation['start'] < n['end']):
                    n['end'] = min(next_start, continuation['end'])
    return owned


def _transcribe_once(load_model, path, instruments, stage, cache, settings, emit, begin, end, activity=None):
    import soundfile as sf
    from server.engine import transcribe
    parameters = {**settings, 'instruments': instruments, 'audio': path.name,
                  'source_sha256': digest_file(path)}
    saved = cache.get(stage, parameters)
    if saved is not None:
        emit(progress=end, stage=stage+'：保存済み結果を再利用')
        return saved
    if activity is None and settings.get('skip_silence', True):
        activity = analyze(path, settings.get('silence_db', -80))
    if activity and activity['silent']:
        emit(progress=end, stage=stage+'：無音のため省略')
        return cache.put(stage, parameters, [])
    size = settings.get('chunk_seconds', 0)
    info = sf.info(path)
    duration, rate = info.duration, info.samplerate
    if not size:
        result = transcribe(load_model(), path, instruments, stage, begin, end,
                            partial(write_live_roll, cache.job_dir, stage, 0, duration))
    else:
        chunks = []
        bounds = range(0, ceil(duration), size)
        for index, start in enumerate(bounds):
            stop = min(duration, start+size)
            left, right = max(0, start-5), min(duration, stop+5)
            section = f'{stage} · 区間 {index+1}/{len(bounds)}（{start}〜{stop:.1f}秒）'
            chunk_settings = {**parameters, 'left': left, 'right': right}
            notes = cache.get(stage+'-chunk', chunk_settings)
            if notes is None:
                if activity and not intersects(activity, left, right):
                    notes = []
                else:
                    folder = cache.job_dir/'checkpoints'
                    folder.mkdir(exist_ok=True)
                    filename = folder/'working-chunk.wav'
                    with sf.SoundFile(path) as source:
                        source.seek(round(left*rate))
                        waveform = source.read(round(right*rate)-round(left*rate), dtype='float32', always_2d=True)
                    sf.write(filename, waveform, rate, subtype='FLOAT')
                    try:
                        notes = transcribe(load_model(), filename, instruments, section,
                            begin+(end-begin)*start/duration, begin+(end-begin)*stop/duration,
                            partial(write_live_roll, cache.job_dir, section, left, duration))
                    finally:
                        filename.unlink(missing_ok=True)
                cache.put(stage+'-chunk', chunk_settings, notes)
            chunks.append((start, stop, left, right, notes))
            emit(progress=begin+(end-begin)*stop/duration, stage=section+' · 区間完了')
        result = merge_chunks(chunks)
    cache.put(stage, parameters, result)
    return result


def transcribe_cached(load_model, path, instruments, stage, cache, settings, emit, begin, end,
                      activity=None, reset_model=None):
    from server.resources import is_oom, write_recovery, ResourceLimit
    import soundfile as sf
    parameters = {**settings, 'stage':stage, 'instruments':instruments, 'source_sha256':digest_file(path)}
    recovery = cache.get('transcription-recovery',parameters) if settings.get('oom_retry',True) else None
    effective = {**settings, 'chunk_seconds':30} if recovery else settings
    if recovery:
        cache.resource_events = getattr(cache,'resource_events',[]) + [{**recovery,'resumed':True}]
    try:
        return _transcribe_once(load_model,path,instruments,stage,cache,effective,emit,begin,end,activity)
    except (RuntimeError,MemoryError) as error:
        if not is_oom(error):
            raise
        retry = (settings.get('oom_retry',True) and not recovery and settings.get('chunk_seconds',0)!=30
                 and sf.info(path).duration>30)
        notice = {'kind':'out_of_memory','stage':stage,'retry_chunk_seconds':30,
                  'cache_enabled':cache.enabled,'automatic_retry':bool(retry),
                  'message':'メモリ不足です。保存済み工程は保持しています。区間を短くするか、より小さいモデルで再実行してください。'}
    # Release traceback references before freeing model tensors and retrying once.
    write_recovery(cache.job_dir,notice)
    cache.resource_events = getattr(cache,'resource_events',[]) + [notice]
    if reset_model:
        reset_model()
    if not retry:
        raise ResourceLimit(notice['message'])
    emit(progress=begin,stage=stage+'：メモリ不足のため30秒区間で再開しています')
    cache.put('transcription-recovery',parameters,notice)
    try:
        notes = _transcribe_once(load_model,path,instruments,stage,cache,{**settings,'chunk_seconds':30},emit,begin,end,activity)
        notice['recovered'] = True
        notice['message'] = 'メモリ不足から30秒区間の採譜で復帰しました。'
        cache.put('transcription-recovery',parameters,notice)
        write_recovery(cache.job_dir,notice)
        return notes
    except (RuntimeError,MemoryError) as error:
        if not is_oom(error):
            raise
        notice['automatic_retry'] = False
        write_recovery(cache.job_dir,notice)
        raise ResourceLimit(notice['message']) from None
