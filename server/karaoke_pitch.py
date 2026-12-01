"""Optional RMVPE running in a separate Windows DirectML environment."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def installation():
    default = Path(__file__).resolve().parents[1]/".data"/"rmvpe"
    root = Path(os.environ.get("STEMLINE_RMVPE_HOME", default))
    python, model = root/"Scripts"/"python.exe", root/"rmvpe.onnx"
    config = root/"directml.json"
    if os.name != "nt" or not all(path.is_file() for path in (python, model, config)):
        return None
    try:
        device = int(json.loads(config.read_bytes())["device"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return (str(python), str(model), str(device)) if device >= 0 else None


def directml(source, report):
    import numpy as np

    runtime = installation()
    if runtime is None:
        raise RuntimeError("RMVPE DirectMLが未導入です")
    python, model, device = runtime
    with tempfile.TemporaryDirectory(prefix="pitch-", dir=source.parent/"karaoke") as temporary:
        output = Path(temporary)/"pitch.npy"
        args = [python, "-u", "-m", "server.karaoke_pitch", model, device, str(source), str(output)]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8") as worker:
            for line in worker.stdout:
                line = line.strip()
                if line and line.replace(".", "", 1).isdigit():
                    report(float(line), "メロディ解析 · RMVPE DirectML")
            if worker.wait() or not output.is_file():
                raise RuntimeError("RMVPE DirectMLで音程を抽出できませんでした")
        return np.load(output, allow_pickle=False)


def session(model, device, probe=False):
    import onnxruntime as ort

    if "DmlExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime DirectML is required")
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False
    options.intra_op_num_threads = 4
    options.enable_profiling = probe
    if probe:
        options.profile_file_prefix = str(Path(model).with_name("pitch-probe"))
    runtime = ort.InferenceSession(model, sess_options=options,
                                   providers=[("DmlExecutionProvider", {"device_id": device}), "CPUExecutionProvider"])
    runtime.disable_fallback()
    if runtime.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError("DirectML device initialization failed")
    return runtime


def decode(salience):
    import numpy as np

    if salience.ndim != 3 or salience.shape[-1] != 360:
        raise ValueError("Unexpected RMVPE model output")
    scores = salience[0]
    peaks = scores.argmax(axis=1)
    slots = peaks[:, None]+np.arange(-4, 5)
    valid = (slots >= 0) & (slots < 360)
    powers = np.take_along_axis(scores, np.clip(slots, 0, 359), axis=1)*valid
    cents = np.sum((1997.3794+20*slots)*powers, axis=1)/np.maximum(powers.sum(axis=1), 1e-10)
    confidence = scores.max(axis=1)
    return np.column_stack((np.where(confidence >= .35, 10*2**(cents/1200), 0), confidence)).astype("float32")


def extract(runtime, path, report):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    rate = 16000
    with sf.SoundFile(path) as source:
        factor = math.gcd(rate, source.samplerate)
        hop = round(source.samplerate*.01)
        count = math.ceil(source.frames/hop)
        if not count:
            return np.empty((0, 2), dtype="float32")
        frames = np.empty((count, 2), dtype="float32")
        input_name = runtime.get_inputs()[0].name
        for start in range(0, count, 800):
            end = min(count, start+800)
            left, right = start-160, end+160
            source.seek(max(0, left*hop))
            values = source.read(min(source.frames, right*hop)-max(0, left*hop),
                                 dtype="float32", always_2d=True).mean(axis=1)
            values = np.pad(values, (max(0, -left*hop), max(0, right*hop-source.frames)))
            samples = resample_poly(values, rate//factor, source.samplerate//factor)
            scores = runtime.run(None, {input_name: samples[None, :]})[0]
            frames[start:end] = decode(scores)[160:160+end-start]
            report(end/count)
        return frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("device")
    parser.add_argument("source", nargs="?")
    parser.add_argument("output", nargs="?")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    runtime = session(args.model, args.device, args.probe)
    import numpy as np

    if args.probe:
        runtime.run(None, {runtime.get_inputs()[0].name: np.zeros((1, 16000), dtype="float32")})
        profile = Path(runtime.end_profiling())
        try:
            count = sum(1 for event in json.loads(profile.read_bytes())
                        if event.get("args", {}).get("provider") == "DmlExecutionProvider")
        finally:
            profile.unlink(missing_ok=True)
        if not count:
            raise RuntimeError("The RMVPE graph did not dispatch DirectML kernels")
        print(f"DirectML kernels: {count}")
        return
    np.save(args.output, extract(runtime, args.source, lambda value: print(f"{value:.5f}", flush=True)))


if __name__ == "__main__":
    main()
