"""Cached processing stages and independent experimental transcription candidates."""
import gc
import json
import shutil
import time
from functools import partial

from server.cache import Cache
from server.checkpoint import transcribe_cached
from server.midi_checkpoint import read_midi_checkpoint, save_midi_checkpoint
from server.music import PROGRAMS
from server.options import needs_stems


from server.activity import analyze
from server.cache import digest_file
from server.separation import separate, settings as separation_settings

SEPARATION = separation_settings()
STEM_GROUPS = {"vocals": ["voice"], "drums": ["drums"], "bass": ["acoustic_bass", "electric_bass"],
               "other": [n for n in PROGRAMS if n not in {"voice", "drums", "acoustic_bass", "electric_bass"}]}
PIANO = ["acoustic_piano", "electric_piano"]
GUITAR = ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"]
REFINED_GROUPS = {"piano": PIANO, "guitar": GUITAR,
                  "accompaniment": [n for n in STEM_GROUPS["other"] if n not in PIANO+GUITAR]}


def run(job_dir, options, emit):
    if options.get("task") == "karaoke":
        from server.karaoke_audio import initial
        return initial(job_dir, options, emit)
    import torch
    import soundfile as sf
    from server.resources import plan, ensure, snapshot
    resource_plan = plan(sf.info(job_dir/"audio.wav").duration, options, snapshot(torch), shutil.disk_usage(job_dir).free)
    resource_report = {"plan":resource_plan, "observations":[]}
    def record_resources(stage):
        resource_report["observations"].append({"stage":stage,"time":time.time(),**snapshot(torch)})
        temporary = job_dir/"resources.tmp"
        temporary.write_text(json.dumps(resource_report,ensure_ascii=False),encoding="utf-8")
        temporary.replace(job_dir/"resources.json")
    record_resources("開始前")
    ensure(resource_plan)
    task = options.get("task", "midi")
    do_midi, do_lyrics = task in {"midi", "both"}, task in {"lyrics", "both"}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if options["device"] != "auto":
        device = options["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPUを利用できません。診断を確認してください")
    if do_midi and device == "cpu" and options["model"] == "large" and options.get("experts") != "only":
        raise RuntimeError("largeのCPU実行は無効です")
    cache = Cache(job_dir, options.get("use_cache", True))
    result = read_midi_checkpoint(job_dir, options)
    if result is None:
        result = process_audio(job_dir, options, device, cache, resource_plan, record_resources, emit)
        if do_midi and do_lyrics:
            save_midi_checkpoint(job_dir, options, result)
    else:
        emit(progress=.75, stage="保存済みの採譜を復元しました")

    if do_lyrics:
        from server.lyrics import extract
        lyric_settings = {k: v for k, v in options.items() if k.startswith("lyrics_")}
        lyric_settings["clip_start"] = options.get("start", 0)
        lyric_settings.update(device=device, torch=torch.__version__)
        lyrics = cache.get("lyrics", lyric_settings)
        if lyrics is None:
            lyrics = extract(job_dir, options, device, emit)
            cache.put("lyrics", lyric_settings, lyrics)
        result["lyrics"] = lyrics
    emit(progress=.98, stage="解析結果を保存しています")
    result["cache"] = {"hits": cache.hits, "audio_sha256": cache.audio_hash, "revision": cache.revision,
                       "chunk_seconds": resource_plan["effective_chunk_seconds"],
                       "requested_chunk_seconds": options.get("chunk_seconds", 0)}
    result["warnings"] = (["区間再開モードは5秒の重複を設けますが、境界をまたぐ長い音の精度は別途確認が必要です。"]
                          if resource_plan["effective_chunk_seconds"] else [])
    result["warnings"] += [e["message"] for e in result.get("recovery_events", []) if e.get("kind") == "expert_failed"]
    record_resources("完了")
    result["resources"] = resource_report
    temporary = job_dir/"result.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temporary.replace(job_dir/"result.json")
    emit(progress=1, stage="完了")


def process_audio(job_dir, options, device, cache, resource_plan, record_resources, emit):
    import torch

    do_midi = options.get("task", "midi") in {"midi", "both"}
    mode = options.get("mode", "separated")
    need_stems = needs_stems(options)
    runtime = {"device": device, "torch": torch.__version__}
    separation_config = separation_settings(options.get("separation_quality", "standard"))
    separation_config["window_seconds"] = resource_plan["separation_window_seconds"]
    stem_settings = {**runtime, **separation_config}
    stems = []

    def report_window(label, begin, end, start, stop, duration, index, total):
        emit(progress=begin+(end-begin)*start/duration,
             stage=f"{label} · 区間 {index}/{total}（{start:.0f}〜{stop:.1f}秒）")

    if need_stems:
        emit(progress=.03, stage="音源分離・キャッシュを確認しています")
        stems = cache.restore_stems(stem_settings)
        if stems is None:
            stems = separate(job_dir, device, separation_config,
                             on_window=partial(report_window, "4パート分離", .03, .12))
            cache.save_stems(stem_settings, stems)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    record_resources("4パート分離後")
    groups = dict(STEM_GROUPS)
    if do_midi and options.get("refine_other") and (not options["instruments"] or
            set(options["instruments"]) & set(STEM_GROUPS["other"])) and not (
            options.get("skip_silence", True) and analyze(job_dir/"stem_other.wav", options.get("silence_db", -80))["silent"]):
        emit(progress=.12, stage="伴奏をピアノ・ギター・残りの伴奏に追加分離しています")
        refined_config = separation_settings(options.get("separation_quality", "standard"), "htdemucs_6s")
        refined_config["window_seconds"] = resource_plan["separation_window_seconds"]
        refined_settings = {**runtime, **refined_config, "input_sha256": digest_file(job_dir/"stem_other.wav")}
        refined_names = list(REFINED_GROUPS)
        refined = cache.restore_stems(refined_settings, refined_names, stage="refined-stems")
        if refined is None:
            refined = separate(job_dir, device, refined_config, refine=True,
                               on_window=partial(report_window, "伴奏の追加分離", .12, .20))
            cache.save_stems(refined_settings, refined, stage="refined-stems")
        stems += refined
        groups.pop("other")
        groups.update(REFINED_GROUPS)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    activity = {}
    if options.get("skip_silence", True):
        for stem in stems:
            activity[stem] = analyze(job_dir/f"stem_{stem}.wav", options.get("silence_db", -80))
    candidates = {"direct": {"label": "歌詞のみ", "notes": []}}
    from server.engine import load_local_large, model_source
    weights = model_source(options["model"])
    model = None
    def load_model():
        nonlocal model
        if model is None:
            from muscriptor import TranscriptionModel
            emit(progress=.20, stage="採譜モデルを読み込んでいます")
            if device == "cuda" and not isinstance(weights, str):
                def report_weights(loaded, total):
                    emit(progress=.20, stage=f"large を読み込み中 · 重み {loaded}/{total}")
                model = load_local_large(weights, device, report=report_weights)
            else:
                model = TranscriptionModel.load_model(weights, device=device,
                          dtype="float16" if device == "cuda" else "float32")
        return model
    def reset_model():
        nonlocal model
        model = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    settings = {**runtime, "model": options["model"], "chunk_seconds": resource_plan["effective_chunk_seconds"], "oom_retry": options.get("memory_safe", True),
                "skip_silence": options.get("skip_silence", True), "silence_db": options.get("silence_db", -80)}
    if not isinstance(weights, str):
        model_file = weights.stat()
        settings["local_weights"] = {"size": model_file.st_size, "modified_ns": model_file.st_mtime_ns}
    chosen = options["instruments"]
    expert_mode = options.get("experts", "auto")
    experts_only = expert_mode == "only"
    if do_midi:
        candidates = {}
        if need_stems:
            separated = []
            targets = [(stem, [n for n in groups[stem] if not chosen or n in chosen]) for stem in stems
                       if stem in groups and not experts_only]
            targets = [(stem, instruments) for stem, instruments in targets
                       if instruments and not activity.get(stem, {}).get("silent", False)]
            for i, (stem, instruments) in enumerate(targets):
                # A broad accompaniment list is a conditioning prompt, not just
                # an output filter. It can suppress guitars or hallucinate parts.
                # Discover instruments first, then enforce the routing boundary.
                automatic = (options.get("accompaniment_auto", True) and
                             stem in {"other", "accompaniment"} and not chosen)
                conditioning = [] if automatic else instruments
                notes = transcribe_cached(load_model, job_dir/f"stem_{stem}.wav", conditioning,
                    stem+"の採譜", cache, settings, emit, .21+i*.29/len(targets), .21+(i+1)*.29/len(targets), activity=activity.get(stem), reset_model=reset_model)
                separated.extend(n for n in notes if n["instrument"] in instruments)
                record_resources(stem+"採譜後")
            separated.sort(key=lambda n: (n["start"], n["instrument"], n["pitch"]))
            if not experts_only:
                candidates["separated"] = {"label": "音源分離後に採譜", "notes": separated}
            if options.get("specialists") and not experts_only:
                piano = [n for n in ("acoustic_piano", "electric_piano") if not chosen or n in chosen]
                if piano and not activity.get("piano" if "piano" in stems else "other", {}).get("silent", False):
                    focused = transcribe_cached(load_model, job_dir/("stem_piano.wav" if "piano" in stems else "stem_other.wav"), piano,
                        "鍵盤の楽器指定採譜", cache, settings, emit, .50, .54, reset_model=reset_model)
                    candidates["piano_focused"] = {"label": "鍵盤指定（実験的）", "notes": focused}
        if mode in {"direct", "compare"} and not experts_only:
            direct = transcribe_cached(load_model, job_dir/"audio.wav", chosen, "原曲の採譜", cache, settings, emit, .54, .67, reset_model=reset_model)
            candidates["direct"] = {"label": "原曲から直接採譜（比較用）", "notes": direct}
        model = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        both = mode == "compare" and not experts_only
        results = {}
        if need_stems and expert_mode != "off":
            from server import experts
            results = experts.transcribe(job_dir, options, stems, cache, device, activity, emit, .67, .68, required=experts_only)
            if experts_only and not results:
                raise RuntimeError("指定した楽器に対応する専門モデルがありません。ベース・ドラムを含めるか、通常の採譜を選んでください")
        if results or both:
            from server.combine import combine
            from server.experts import merge
            base = candidates.get("separated", {"notes": []})["notes"]
            if both:
                base = combine(candidates["direct"]["notes"], base, (GUITAR, PIANO))
            candidates["band"] = {"label": "楽器専門モデルのみ" if experts_only else
                    "分離・原曲・専門モデルを統合" if both and results else "分離と原曲を統合" if both else "楽器専門モデルを統合",
                "notes": merge(base, results), "experts": sorted(results)}
            record_resources("専門モデル採譜後")
        if options.get("specialists"):
            from server.specialists import generate
            emit(progress=.68, stage="ボーカル・ベース・ドラムの専門処理を比較しています")
            candidates["specialist"] = {"label": "専門DSP（実験的）", "notes": generate(job_dir, chosen, cache, device, activity=activity)}
        if options.get("auto_select"):
            from server.selection import select
            emit(progress=.72, stage="採譜候補の一致と音源支持を確認しています")
            candidates["auto"] = select(candidates, job_dir/"audio.wav",
                                        baseline=next((n for n in ("band", "separated") if n in candidates), "direct"),
                                        stem_paths={instrument: job_dir/f"stem_{stem}.wav"
                                            for stem, instruments in groups.items() if stem in stems for instrument in instruments},
                                        cache=cache)
    default = ("auto" if "auto" in candidates else "band" if "band" in candidates and mode != "direct"
               else "separated" if do_midi and mode != "direct" else "direct")
    return {"candidates": candidates, "default_candidate": default,
            "device": device, "model": options["model"] if do_midi else "none", "stems": stems or [],
            "separation": {**separation_config, "refine_other": bool(options.get("refine_other"))} if need_stems else None,
            "activity": activity, "runtime": runtime,
            "recovery_events":getattr(cache,"resource_events",[]),
            "note": "伴奏の楽器を自動判別してから振り分けます。分離候補と原曲候補の優劣は音源で変わるため、比較モードも確認してください。"}
