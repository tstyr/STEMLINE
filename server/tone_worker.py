"""Trusted local VST worker. Native plugin code never runs in the web process."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from server.tone import Profile, distance, features, drum_distance, drum_features, phrase_midi, proposals

SR = 44100


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class VSTChain:
    def __init__(self, profile):
        import dawdreamer as daw
        self.engine = daw.RenderEngine(SR, 256)
        self.processors = [self.engine.make_plugin_processor(f"tone_{i}", p.plugin) for i, p in enumerate(profile.chain)]
        self.profile = profile
        self.controls = []
        graph = []
        for i, (processor, config) in enumerate(zip(self.processors, profile.chain)):
            if processor.load_state(config.state) is False:
                raise ValueError("初期stateを読み込めませんでした")
            descriptions = processor.get_parameters_description()
            for setting in config.search:
                matching = [p for p in descriptions if p["name"] == setting.name]
                if len(matching) != 1:
                    raise ValueError(f"探索パラメータ名を一意に特定できません: {setting.name}")
                self.controls.append((i, matching[0]["index"], setting))
            graph.append((processor, [] if i == 0 else [self.processors[i-1].get_name()]))
        self.engine.load_graph(graph)

    def render(self, choice, notes, seconds):
        for processor, config in zip(self.processors, self.profile.chain):
            if processor.load_state(config.state) is False:
                raise ValueError("初期stateを読み込めませんでした")
        for value, (i, index, setting) in zip(choice, self.controls):
            if value >= 0:
                self.processors[i].set_parameter(index, setting.values[value])
        synth = self.processors[0]
        synth.clear_midi()
        if "drums" in self.profile.instruments or self.profile.midi_channel is not None:
            # add_midi_note uses channel 1; load a real MIDI for drum channel 10
            # and custom kit maps. Import the entire phrase to preserve chords.
            with tempfile.TemporaryDirectory(prefix="stemline-tone-midi-") as temporary:
                midi_path = Path(temporary)/"phrase.mid"
                midi_path.write_bytes(phrase_midi(notes, self.profile))
                synth.load_midi(str(midi_path), clear_previous=True, beats=False, all_events=True)
        else:
            for n in notes:
                synth.add_midi_note(n["pitch"], n["velocity"], n["start"], n["end"]-n["start"])
        self.engine.render(seconds)
        audio = self.engine.get_audio()
        return np.asarray(audio, dtype=np.float32)

    def save(self, folder):
        settings = []
        for i, (processor, config) in enumerate(zip(self.processors, self.profile.chain)):
            if processor.save_state(str(folder/f"processor-{i}.state")) is False:
                raise ValueError("音色stateを保存できませんでした")
            settings.append({"plugin": Path(config.plugin).name, "state": f"processor-{i}.state",
                             "parameters": [{"index": int(index), "name": processor.get_parameter_name(index),
                                             "normalized_value": float(value)} for index, value in processor.get_patch()]})
        write_json(folder/"settings.json", settings)


def match(folder, renderer_factory=VSTChain):
    folder = Path(folder)
    request = json.loads((folder/"request.json").read_text(encoding="utf-8"))
    profile = Profile.model_validate(request["profile"])
    reference, sr = sf.read(folder/"reference.wav", always_2d=True, dtype="float32")
    if sr != SR:
        raise ValueError("比較音声は44100Hzで用意してください")
    drums = all(n["instrument"] == "drums" for n in request["notes"])
    extract, compare = (drum_features, drum_distance) if drums else (features, distance)
    target = extract(reference.T, SR)
    renderer = renderer_factory(profile)
    dimensions = [s.values for p in profile.chain for s in p.search]
    seconds = len(reference)/SR
    rng = np.random.default_rng(0)
    seen, top = set(), []
    baseline_loss = None
    for trial in range(request["trials"]):
        best = top[0]["choice"] if top else tuple(-1 for _ in dimensions)
        choice = proposals(best, dimensions, trial, rng)
        # Small discrete spaces can have fewer than three distinct candidates.
        for _ in range(30):
            if choice not in seen:
                break
            choice = tuple(int(rng.integers(len(d))) for d in dimensions)
        if choice in seen:
            break
        seen.add(choice)
        audio = renderer.render(choice, request["notes"], seconds)
        if audio.ndim != 2 or audio.shape[0] not in (1, 2) or audio.shape[1] < len(reference):
            raise ValueError("プラグインが必要な長さのモノラル／ステレオ音声を返しませんでした")
        audio = audio[:, :len(reference)]
        if not np.all(np.isfinite(audio)):
            raise ValueError("プラグインの出力に有限でない値があります")
        try:
            loss = compare(target, extract(audio, SR))
        except ValueError:
            # Some valid settings mute an oscillator or filter completely.
            continue
        if trial == 0:
            baseline_loss = loss
        if len(top) < 3 or loss < top[-1]["loss"]:
            identifier = f"candidate-{trial}"
            destination = folder/identifier
            destination.mkdir()
            renderer.save(destination)
            # Preview normalization cannot create clipping; it is not part of the fit.
            rms = float(np.sqrt(np.mean(audio.astype(np.float64)**2)))
            gain = min(.12/max(rms, 1e-9), .95/max(float(np.max(np.abs(audio))), 1e-9))
            sf.write(destination/"preview.wav", (audio*gain).T, SR, subtype="PCM_16")
            top.append({"id": identifier, "loss": loss, "choice": list(choice)})
            top.sort(key=lambda item: item["loss"])
            for removed in top[3:]:
                shutil.rmtree(folder/removed["id"])
            top = top[:3]
        write_json(folder/"progress.json", {"completed_trials": trial+1, "total_trials": request["trials"]})
    if not top:
        raise ValueError("音の出る設定がありません。初期state・サンプル・音域を確認してください")
    result = {"method": "local-vst-search-v1", "accuracy_verified": False,
              "metric": "multires-spectrum-drum-attacks-v1" if drums else "multires-spectrum-envelope-v1",
              "evaluated": len(seen), "baseline_loss": baseline_loss, "candidates": top,
              "note": "lossは比較指標（小さいほど近い）です。類似率・精度の保証ではありません。"}
    write_json(folder/"result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--save-state", type=Path)
    parser.add_argument("--edit", action="store_true")
    args = parser.parse_args()
    if args.run_dir:
        match(args.run_dir)
    else:
        import dawdreamer as daw
        if args.probe:
            print("@@"+json.dumps({"dawdreamer": True}))
            return
        if not args.inspect or not args.inspect.is_absolute():
            parser.error("--inspectにはプラグインの絶対パスを指定してください")
        engine = daw.RenderEngine(SR, 256)
        plugin = engine.make_plugin_processor("inspect", str(args.inspect))
        if args.edit:
            plugin.open_editor()
        if args.save_state:
            plugin.save_state(str(args.save_state.resolve()))
        print(json.dumps(plugin.get_parameters_description(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
