"""Worker for the stemline-v1 protocol. Deploy privately; no service is provisioned here."""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

from server.options import Options


def handle(job, on_process=lambda process: None, cancelled=lambda: False):
    payload = job["input"]
    if payload.get("protocol") != "stemline-v1":
        raise ValueError("Unsupported worker protocol")
    encoded = payload.get("audio_flac_base64", "")
    if not isinstance(encoded, str) or len(encoded) > 9_000_000:
        raise ValueError("Audio payload exceeds worker limits")
    decoded = base64.b64decode(encoded, validate=True)
    info = sf.info(io.BytesIO(decoded))
    if info.samplerate != 44100 or info.channels != 2 or not 0 < info.frames <= 44100 * 300:
        raise ValueError("Expected a stereo 44.1kHz clip of at most 300 seconds")
    # Worker-side credentials/consent are never accepted from the untrusted payload.
    options = Options.model_validate({**payload.get("options", {}), "backend": "local", "device": "auto", "remote_consent": False}).model_dump()
    with tempfile.TemporaryDirectory(prefix="stemline-") as folder:
        directory = Path(folder)
        waveform, rate = sf.read(io.BytesIO(decoded), dtype="int16", always_2d=True)
        sf.write(directory / "audio.wav", waveform, rate, subtype="PCM_16")
        (directory / "options.json").write_text(json.dumps(options, ensure_ascii=False), encoding="utf-8")
        if cancelled():
            raise RuntimeError("Cancelled before execution")
        with (directory / "engine.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-u", "-m", "server.engine", "--job-dir", str(directory)],
                                       stdout=log, stderr=subprocess.STDOUT, shell=False,
                                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            on_process(process)
            try:
                if cancelled():
                    process.terminate()
                code = process.wait(timeout=min(3500, options.get("remote_max_seconds", 3500)))
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("Worker execution timed out") from None
        if code or cancelled():
            raise RuntimeError("Inference failed or was cancelled; inspect private worker logs/configuration")
        result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        result["stems"] = []  # Return compact notes/lyrics, not four large audio files.
        return {"protocol": "stemline-v1", "result": result}


if __name__ == "__main__":
    import runpod
    runpod.serverless.start({"handler": handle})
