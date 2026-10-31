"""Stage reuse plus optional overlap chunks for bounded restart work."""


def transcribe_cached(load_model, path, instruments, stage, cache, settings, emit, begin, end):
    from server.engine import transcribe
    parameters = {**settings, "instruments": instruments, "audio": path.name}
    saved = cache.get(stage, parameters)
    if saved is not None:
        emit(progress=end, stage=stage+"：保存済み結果を再利用")
        return saved
    size = settings.get("chunk_seconds", 0)
    if not size:
        result = transcribe(load_model(), path, instruments, stage, begin, end)
    else:
        import soundfile as sf
        waveform, rate = sf.read(path, dtype="float32", always_2d=True)
        duration = len(waveform)/rate
        result = []
        bounds = list(range(0, int(duration)+1, size))
        for index, start in enumerate(bounds):
            if start >= duration:
                continue
            stop = min(duration, start+size)
            left, right = max(0, start-5), min(duration, stop+5)
            chunk_settings = {**parameters, "left": left, "right": right}
            notes = cache.get(stage+"-chunk", chunk_settings)
            if notes is None:
                folder = cache.job_dir / "checkpoints"
                folder.mkdir(exist_ok=True)
                filename = folder / "working-chunk.wav"
                sf.write(filename, waveform[round(left*rate):round(right*rate)], rate)
                notes = transcribe(load_model(), filename, instruments, stage+f" {index+1}/{len(bounds)}",
                    begin+(end-begin)*start/duration, begin+(end-begin)*stop/duration)
                cache.put(stage+"-chunk", chunk_settings, notes)
                filename.unlink(missing_ok=True)
            for note in notes:
                shifted = {**note, "start": note["start"]+left, "end": min(duration, note["end"]+left)}
                if start <= shifted["start"] < stop:
                    result.append(shifted)
            emit(progress=begin+(end-begin)*stop/duration, stage=stage+"：区間チェックポイント保存")
    cache.put(stage, parameters, result)
    return result
