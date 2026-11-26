"""Isolated ML subprocess. No model credentials are accepted over the Web API."""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


def emit(**data):
    print("@@" + json.dumps(data, ensure_ascii=False), flush=True)


class ModelAccessError(RuntimeError):
    pass


def check_large_model_access(options):
    if options.get("model") != "large" or options.get("task") == "lyrics":
        return

    from huggingface_hub import get_hf_file_metadata, hf_hub_url, try_to_load_from_cache
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, OfflineModeIsEnabled, RepositoryNotFoundError

    repo, filename = "MuScriptor/muscriptor-large", "model.safetensors"
    cached = try_to_load_from_cache(repo, filename)
    if isinstance(cached, str) and Path(cached).is_file():
        return
    emit(progress=0.01, stage="large の利用権限を確認しています")
    try:
        get_hf_file_metadata(hf_hub_url(repo, filename), timeout=10)
    except (GatedRepoError, RepositoryNotFoundError):
        raise ModelAccessError("large の取得権限がありません。mediumで再実行できます。") from None
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code in {401, 403}:
            raise ModelAccessError("large の取得権限がありません。mediumで再実行できます。") from None
        raise
    except OfflineModeIsEnabled:
        raise ModelAccessError("large が保存されていません。オンラインで取得するか、mediumを選んでください。") from None


def probe():
    result = {"muscriptor": bool(importlib.util.find_spec("muscriptor")),
              "lyrics": bool(importlib.util.find_spec("stable_whisper")),
              "specialists": bool(importlib.util.find_spec("librosa")),
              "demucs": bool(importlib.util.find_spec("demucs")), "device": "cpu", "gpu": None,
              "hf_login": False}
    if importlib.util.find_spec("torch"):
        import torch
        if torch.cuda.is_available():
            result.update(device="cuda", gpu=torch.cuda.get_device_name(0),
                          vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
                          runtime="ROCm" if torch.version.hip else "CUDA")
    if importlib.util.find_spec("huggingface_hub"):
        from huggingface_hub import get_token
        result["hf_login"] = bool(get_token())
    emit(**result)


def transcribe(model, audio, instruments, label, progress_start, progress_end):
    from muscriptor.events import NoteEndEvent, ProgressEvent
    notes = []
    for event in model.transcribe(str(audio), instruments=instruments or None, batch_size=1,
                                  prelude_forcing=True):
        if isinstance(event, NoteEndEvent):
            start = event.start_event
            notes.append({"instrument": start.instrument, "pitch": start.pitch,
                          "start": max(0, start.start_time),
                          "end": max(start.start_time + 0.01, event.end_time), "velocity": 80})
        elif isinstance(event, ProgressEvent):
            emit(progress=progress_start + (progress_end - progress_start) * event.completed / max(1, event.total),
                 stage=label)
    return notes


def run(job_dir, options):
    from server.runner import run as execute
    (job_dir/"recovery.json").unlink(missing_ok=True)
    try:
        check_large_model_access(options)
        return execute(job_dir, options, emit)
    except (RuntimeError,MemoryError) as error:
        from server.resources import ResourceLimit, is_oom, write_recovery
        if isinstance(error,ResourceLimit) or is_oom(error):
            if not (job_dir/"recovery.json").exists():
                write_recovery(job_dir,{'kind':'resource_limit','automatic_retry':False,
                    'cache_enabled':options.get('use_cache',True),
                    'message':'メモリ・作業容量が不足しています。保存済み工程は保持しています。区間を短くするかモデルを小さくして再実行してください。'})
            raise ResourceLimit('メモリ・作業容量が不足しています。保存済み工程を保持しています。メモリ節約を有効にし、短い区間または小さいモデルで再実行してください。') from None
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--job-dir")
    args = parser.parse_args()
    if args.probe:
        probe()
    else:
        directory = Path(args.job_dir).resolve()
        try:
            run(directory, json.loads((directory / "options.json").read_text(encoding="utf-8")))
        except ModelAccessError as error:
            emit(error=str(error))
            sys.exit(1)
