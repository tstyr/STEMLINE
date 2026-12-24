"""Isolated ML subprocess. No model credentials are accepted over the Web API."""
import argparse
import importlib.util
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def emit(**data):
    print("@@" + json.dumps(data, ensure_ascii=False), flush=True)


class ModelAccessError(RuntimeError):
    pass


def model_source(model):
    if model != "large":
        return model
    data_dir = Path(os.environ.get("STEMLINE_DATA", Path(__file__).resolve().parents[1] / ".data"))
    local_weights = data_dir / "models" / "muscriptor-large.safetensors"
    return local_weights if local_weights.is_file() else model


def check_large_model_access(options):
    if options.get("model") != "large" or options.get("task") in ("lyrics", "karaoke") or options.get("experts") == "only":
        return
    if model_source("large") != "large":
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


@contextmanager
def local_checkpoint(weights_path):
    """Read one tensor without reserving commit for the full checkpoint mapping."""
    import torch

    types = {"F32": (torch.float32, 4), "F16": (torch.float16, 2), "BF16": (torch.bfloat16, 2)}
    with weights_path.open("rb") as handle:
        file_size = os.fstat(handle.fileno()).st_size
        length = int.from_bytes(handle.read(8), "little")
        if not 2 <= length <= min(file_size - 8, 100_000_000):
            raise ValueError("large のモデルファイルのヘッダーが不正です")
        entries = json.loads(handle.read(length))
        entries.pop("__metadata__", None)
        start = 8 + length

        def tensor(name, expected_shape):
            entry = entries[name]
            left, right = entry["data_offsets"]
            shape = entry["shape"]
            dtype, item_size = types[entry["dtype"]]
            if (tuple(shape) != tuple(expected_shape) or not 0 <= left <= right <= file_size-start
                    or right-left != math.prod(shape)*item_size):
                raise ValueError(f"large のテンソル情報が不正です: {name}")
            handle.seek(start+left)
            buffer = bytearray(right-left)
            if handle.readinto(buffer) != len(buffer):
                raise ValueError(f"large のテンソルが途中で切れています: {name}")
            return torch.frombuffer(buffer, dtype=dtype).reshape(shape)

        yield entries, tensor


def load_local_large(weights_path, device, report=None):
    """Copy the checkpoint one tensor at a time so the GPU holds just one model."""
    import torch
    from muscriptor import transcription_model as upstream

    target = torch.device(device)
    config = upstream._resolve_config(weights_path, weights_path)
    # Avoid allocating an entire FP32 transformer before loading FP16 weights.
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        model = upstream._build_model(target, config).eval().to(device=target)
    finally:
        torch.set_default_dtype(original_dtype)
    # These weights and mel buffers are all overwritten from the checkpoint.
    model.condition_provider.float()
    destination = model.state_dict()
    with torch.no_grad(), local_checkpoint(weights_path) as (entries, read_tensor):
        names = upstream._remap_single_codebook_keys({name: name for name in entries})
        if names.keys() != destination.keys():
            raise RuntimeError("large のモデルファイルと採譜エンジンの構成が一致しません")
        total = len(names)
        for index, (name, original_name) in enumerate(names.items(), 1):
            tensor = destination[name]
            tensor.copy_(read_tensor(original_name, tensor.shape))
            if report and (index % 32 == 0 or index == total):
                report(index, total)

    tokenizer = upstream.MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
    return upstream.TranscriptionModel(model=model, tokenizer=tokenizer, device=target)


def probe():
    from server import band_models
    result = {"muscriptor": bool(importlib.util.find_spec("muscriptor")),
              "lyrics": bool(importlib.util.find_spec("stable_whisper")),
              "specialists": bool(importlib.util.find_spec("librosa")),
              "demucs": bool(importlib.util.find_spec("demucs")), "device": "cpu", "gpu": None,
              "band_models": sorted(band_models.installed()),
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


def transcribe(model, audio, instruments, label, progress_start, progress_end, on_notes=None):
    from muscriptor.events import NoteEndEvent, ProgressEvent

    notes = []
    completed, total = 0, 0
    last_update = time.monotonic()

    def report():
        progress = progress_start + (progress_end - progress_start) * completed / max(1, total)
        emit(progress=progress, stage=f"{label} · 処理ブロック {completed}/{total} 完了 · ノート {len(notes)} 件")
        if on_notes is not None:
            on_notes(notes)

    for event in model.transcribe(str(audio), instruments=instruments or None, batch_size=1,
                                  prelude_forcing=True):
        if isinstance(event, NoteEndEvent):
            start = event.start_event
            notes.append({"instrument": start.instrument, "pitch": start.pitch,
                          "start": max(0, start.start_time),
                          "end": max(start.start_time + 0.01, event.end_time), "velocity": 80})
            now = time.monotonic()
            if total and now - last_update >= 2:
                report()
                last_update = now
        elif isinstance(event, ProgressEvent):
            completed, total = event.completed, event.total
            report()
            last_update = time.monotonic()
    if on_notes is not None:
        on_notes(notes)
    return notes


def run(job_dir, options):
    from server.runner import run as execute
    (job_dir/"recovery.json").unlink(missing_ok=True)
    (job_dir/"live-roll.json").unlink(missing_ok=True)
    try:
        check_large_model_access(options)
        return execute(job_dir, options, emit)
    except (RuntimeError,MemoryError,OSError) as error:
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
