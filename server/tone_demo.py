"""Sequential local VST demo renderer. Only vocals may enter as source audio."""
import gc
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import nnls

from server.tone import Profile
from server.tone_audio import SR, ReferenceMatcher, audio_array, band_features, master, rms
from server.tone_worker import VSTChain, write_json


def read_audio(path, count):
    with sf.SoundFile(path) as f:
        if f.samplerate != SR or len(f) != count:
            raise ValueError("デモ用音声の長さ・サンプルレートが一致しません")
        return audio_array(f.read(dtype="float32", always_2d=True).T)


def render_demo(folder, renderer_factory=VSTChain):
    folder = Path(folder)
    request = json.loads((folder/"request.json").read_text(encoding="utf-8"))
    count = round((request["end"]-request["start"])*SR)
    groups, layers = {}, request["layers"]
    for i, layer in enumerate(layers):
        profile = Profile.model_validate(layer["profile"])
        renderer = renderer_factory(profile)
        dimensions = sum(len(p.search) for p in profile.chain)
        pre = round(layer["preroll"]*SR)
        raw = np.asarray(renderer.render([-1]*dimensions, layer["notes"],
                                        (count+pre)/SR, settings=layer["settings"]), dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] not in (1, 2) or raw.shape[1] < count+pre-2:
            raise ValueError("VST出力の長さが不足しています")
        raw = np.pad(raw, ((0, 0), (0, max(0, count+pre-raw.shape[1]))))[:, pre:pre+count]
        raw = audio_array(raw)
        level = rms(raw)
        if level < 1e-8:
            raise ValueError("デモのVST出力が無音です")
        raw *= .12/level
        sf.write(folder/f"dry-{i}.wav", raw.T, SR, subtype="FLOAT")
        groups.setdefault(layer["source"], []).append(i)
        del raw, renderer
        gc.collect()  # Release each native chain before opening the next one.
        write_json(folder/"progress.json", {"completed_layers": i+1, "total_layers": len(layers)})

    instrumental = np.zeros((2, count), dtype=np.float32)
    reference = np.zeros_like(instrumental)
    before = np.zeros_like(instrumental)
    details = []
    for source, indices in groups.items():
        target = read_audio(folder/f"reference-{source}.wav", count)
        reference += target
        target_features = band_features(target)
        matrix = np.stack([band_features(read_audio(folder/f"dry-{i}.wav", count)) for i in indices], axis=1)
        weight = 1/np.maximum(target_features, .0001)**.3
        coefficients = nnls(matrix*weight[:, None], target_features*weight)[0]
        # Fit shared guitar/synth sources jointly; never double their energy.
        combined = np.zeros_like(instrumental)
        for i, gain in zip(indices, coefficients):
            combined += read_audio(folder/f"dry-{i}.wav", count)*gain
        before += combined
        processed = ReferenceMatcher(target).apply(combined, request["strength"], request["stereo"])
        instrumental += processed
        details.append({"source": source, "layers": indices, "layer_gains": coefficients.tolist()})
        del target, matrix, combined, processed
    def metric(a, b):
        return float(np.mean(np.abs(np.log1p(20*band_features(a/max(rms(a), 1e-8)))-
                                     np.log1p(20*band_features(b/max(rms(b), 1e-8))))))
    comparison = {"before": metric(before, reference), "after": metric(instrumental, reference),
                  "metric": "32-band-spectrum-envelope-v1", "vocals_excluded": True,
                  "note": "原音の帯域別の強弱への適合指標です。知覚上の類似率・再現率ではありません。"}
    vocals = None
    if request["include_vocals"]:
        vocals = read_audio(folder/"vocals.wav", count)*10**(request["vocal_gain_db"]/20)
    mix, accompaniment, gain = master(instrumental, vocals)
    sf.write(folder/"mix.wav", mix.T, SR, subtype="PCM_24")
    sf.write(folder/"instrumental.wav", accompaniment.T, SR, subtype="PCM_24")
    source_mix, _, _ = master(reference, vocals)
    sf.write(folder/"reference.wav", source_mix.T, SR, subtype="PCM_24")
    for i in range(len(layers)):
        (folder/f"dry-{i}.wav").unlink()
    result = {"method": "local-vst-demo-v1", "duration_seconds": count/SR,
              "include_vocals": request["include_vocals"], "strength": request["strength"],
              "original_instrumental_audio_in_mix": False, "reference_phase_copied": False,
              "accuracy_verified": False, "comparison": comparison, "groups": details,
              "layers": [{"instrument": p["instrument"], "run_id": p["run_id"],
                          "candidate": p["candidate"], "source": p["source"]} for p in layers],
              "mix_gain": gain, "peak": float(np.max(np.abs(mix))),
              "processing": "VST再演奏・32帯域の音量追従・VST由来の左右差。元の楽器音声は混ぜません。"}
    # Publish only after all audio files are complete. Cancellation can't expose
    # partially written audio because the API also requires status=done.
    write_json(folder/"result.json", result)
    return result
