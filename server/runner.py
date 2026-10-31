"""Cached processing stages and independent experimental transcription candidates."""
import gc
import json

from server.cache import Cache
from server.checkpoint import transcribe_cached
from server.music import PROGRAMS


def separate(job_dir, device):
    import torch
    import soundfile as sf
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    model = get_model("htdemucs")
    model.eval()
    waveform, rate = sf.read(job_dir/"audio.wav", dtype="float32", always_2d=True)
    if rate != model.samplerate or waveform.shape[1] != model.audio_channels:
        raise RuntimeError("分離には44.1kHzステレオの音声が必要です")
    waveform = torch.from_numpy(waveform.T.copy())
    reference = waveform.mean(0)
    mean, scale = reference.mean(), reference.std()+1e-8
    with torch.inference_mode():
        output = apply_model(model, ((waveform-mean)/scale)[None], device=device,
                             segment=7, shifts=0, split=True, overlap=.25, progress=False)[0].cpu()*scale+mean
    for name, tensor in zip(model.sources, output):
        sf.write(job_dir/f"stem_{name}.wav", tensor.numpy().T, rate)
    return list(model.sources)


def run(job_dir, options, emit):
    import torch
    task = options.get("task", "midi")
    do_midi, do_lyrics = task in {"midi", "both"}, task in {"lyrics", "both"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if options["device"] != "auto":
        device = options["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPUを利用できません。診断を確認してください")
    if do_midi and device == "cpu" and options["model"] == "large":
        raise RuntimeError("largeのCPU実行は無効です")
    cache = Cache(job_dir, options.get("use_cache", True))
    need_stems = (do_midi and (options["mode"] == "compare" or options.get("specialists") or options.get("auto_select"))) or (do_lyrics and options.get("lyrics_source") == "vocals")
    runtime = {"device": device, "torch": torch.__version__}
    stems = []
    if need_stems:
        emit(progress=.03, stage="音源分離・キャッシュを確認しています")
        stems = cache.restore_stems(runtime)
        if stems is None:
            stems = separate(job_dir, device)
            cache.save_stems(runtime, stems)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    candidates = {"direct": {"label": "歌詞のみ", "notes": []}}
    model = None
    def load_model():
        nonlocal model
        if model is None:
            from muscriptor import TranscriptionModel
            emit(progress=.20, stage="採譜モデルを読み込んでいます")
            model = TranscriptionModel.load_model(options["model"], device=device,
                      dtype="float16" if device == "cuda" else "float32")
        return model
    settings = {**runtime, "model": options["model"], "chunk_seconds": options.get("chunk_seconds", 0)}
    chosen = options["instruments"]
    if do_midi:
        direct = transcribe_cached(load_model, job_dir/"audio.wav", chosen, "原曲の採譜", cache, settings, emit, .21, .4)
        candidates["direct"] = {"label": "原曲から直接採譜", "notes": direct}
        if need_stems:
            groups = {"vocals": ["voice"], "drums": ["drums"], "bass": ["acoustic_bass", "electric_bass"],
                      "other": [n for n in PROGRAMS if n not in {"voice", "drums", "acoustic_bass", "electric_bass"}]}
            separated = []
            for i, stem in enumerate(stems):
                instruments = [n for n in groups[stem] if not chosen or n in chosen]
                if instruments:
                    separated.extend(transcribe_cached(load_model, job_dir/f"stem_{stem}.wav", instruments,
                        stem+"の採譜", cache, settings, emit, .4+i*.06, .4+(i+1)*.06))
            candidates["separated"] = {"label": "音源分離後に採譜", "notes": separated}
            if options.get("specialists"):
                piano = [n for n in ("acoustic_piano", "electric_piano") if not chosen or n in chosen]
                if piano:
                    focused = transcribe_cached(load_model, job_dir/"stem_other.wav", piano,
                        "鍵盤の楽器指定採譜", cache, settings, emit, .64, .67)
                    candidates["piano_focused"] = {"label": "鍵盤指定（実験的）", "notes": focused}
        model = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        if options.get("specialists"):
            from server.specialists import generate
            emit(progress=.68, stage="ボーカル・ベース・ドラムの専門処理を比較しています")
            candidates["specialist"] = {"label": "専門DSP（実験的）", "notes": generate(job_dir, chosen, cache, device)}
        if options.get("auto_select"):
            from server.selection import select
            emit(progress=.72, stage="採譜候補の一致と音源支持を確認しています")
            candidates["auto"] = select(candidates, job_dir/"audio.wav")
    result = {"candidates": candidates, "default_candidate": "auto" if "auto" in candidates else "direct",
              "device": device, "model": options["model"] if do_midi else "none", "stems": stems or [],
              "note": "自動選択・専門処理は実験的です。精度は実曲で比較してください。"}
    if do_lyrics:
        from server.lyrics import extract
        lyric_settings = {k: v for k, v in options.items() if k.startswith("lyrics_")}
        lyric_settings.update(runtime)
        lyrics = cache.get("lyrics", lyric_settings)
        if lyrics is None:
            lyrics = extract(job_dir, options, device, emit)
            cache.put("lyrics", lyric_settings, lyrics)
        result["lyrics"] = lyrics
    result["cache"] = {"hits": cache.hits, "audio_sha256": cache.audio_hash, "revision": cache.revision,
                       "chunk_seconds": options.get("chunk_seconds", 0)}
    result["warnings"] = (["区間再開モードは5秒の重複を設けますが、境界をまたぐ長い音の精度は別途確認が必要です。"]
                          if options.get("chunk_seconds") else [])
    temporary = job_dir/"result.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temporary.replace(job_dir/"result.json")
    emit(progress=1, stage="完了")
