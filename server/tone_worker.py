"""Trusted local VST worker. Native plugin code never runs in the web process."""
import argparse
import json
import shutil
import tempfile
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from server.tone import Profile, distance, features, drum_distance, drum_features, phrase_midi, proposals
from server.articulations import uses_articulations, LEAD

SR = 44100


@lru_cache(maxsize=32)
def _code_digest(files):
    digest = hashlib.sha256()
    for filename, relative, _, _ in files:
        digest.update(relative.encode())
        with open(filename, "rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def plugin_digest(path):
    """Hash native code, not sample libraries. Cache until size/mtime changes."""
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file() and
             (p.suffix.lower() in {".so", ".dll", ".vst3"} or "MacOS" in p.parts))
    if not files:
        return None
    return _code_digest(tuple((str(p.resolve()), p.name if p == path else p.relative_to(path).as_posix(),
                               p.stat().st_size, p.stat().st_mtime_ns) for p in files))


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
        self.bindings = []
        self.parameter_indices = []
        self.plugin_digests = [plugin_digest(p.plugin) for p in profile.chain]
        self.active_parameters = {}
        graph = []
        for i, (processor, config) in enumerate(zip(self.processors, profile.chain)):
            if processor.load_state(config.state) is False:
                raise ValueError("初期stateを読み込めませんでした")
            descriptions = processor.get_parameters_description()
            bindings = {}
            for item in descriptions:
                # Some VSTs expose a dynamic display label (e.g. "FX A1 -")
                # separately from the stable host name ("FX A1 Param 1").
                for name in {item["name"], processor.get_parameter_name(item["index"])}:
                    indices = bindings.setdefault(name, [])
                    if item["index"] not in indices:
                        indices.append(item["index"])
            self.bindings.append(bindings)
            self.parameter_indices.append({p["index"] for p in descriptions})
            for setting in config.parameters:
                if len(bindings.get(setting.name, [])) != 1:
                    raise ValueError(f"固定パラメータ名を一意に特定できません: {setting.name}")
            for setting in config.search:
                matching = bindings.get(setting.name, [])
                if len(matching) != 1:
                    raise ValueError(f"探索パラメータ名を一意に特定できません: {setting.name}")
                self.controls.append((i, matching[0], setting))
            graph.append((processor, [] if i == 0 else [self.processors[i-1].get_name()]))
        self.engine.load_graph(graph)

    def render(self, choice, notes, seconds, *, settings=None):
        self.active_parameters = {}
        for processor, config in zip(self.processors, self.profile.chain):
            if processor.load_state(config.state) is False:
                raise ValueError("初期stateを読み込めませんでした")
        for i, config in enumerate(self.profile.chain):
            for setting in config.parameters:
                self._set(i, self.bindings[i][setting.name][0], setting.normalized_value)
        if settings is not None:
            if not isinstance(settings, list) or len(settings) != len(self.processors):
                raise ValueError("保存した音色設定のチェーンが一致しません")
            for i, snapshot in enumerate(settings):
                if snapshot.get("plugin") != Path(self.profile.chain[i].plugin).name:
                    raise ValueError("保存した音源とプロファイルの音源が一致しません")
                values = snapshot.get("parameters")
                if not isinstance(values, list) or len(values) > 8192:
                    raise ValueError("保存したパラメータ値が不正です")
                for item in values:
                    from server.tone import ParameterValue
                    setting = ParameterValue.model_validate({k: item[k] for k in ("name", "normalized_value")})
                    if setting.name.startswith(("MIDI Ch.", "MIDI CC ")):
                        continue
                    indices = self.bindings[i].get(setting.name, [])
                    if len(indices) != 1:
                        # Dynamic VST display names can differ after loading a
                        # patch. An exact native-code identity makes its stored
                        # index safe; never guess across plugin versions.
                        index = item.get("index")
                        if (snapshot.get("plugin_sha256") and
                                snapshot["plugin_sha256"] == self.plugin_digests[i] and
                                isinstance(index, int) and index in self.parameter_indices[i]):
                            indices = [index]
                        else:
                            raise ValueError(f"保存パラメータ名を一意に特定できません。音色探索を再実行してください: {setting.name}")
                    self._set(i, indices[0], setting.normalized_value)
        for value, (i, index, setting) in zip(choice, self.controls):
            if value >= 0:
                self._set(i, index, setting.values[value])
        synth = self.processors[0]
        synth.clear_midi()
        expressive = uses_articulations(notes, self.profile)
        if expressive or "drums" in self.profile.instruments or self.profile.midi_channel is not None:
            # add_midi_note uses channel 1; load a real MIDI for drum channel 10
            # and custom kit maps. Import the entire phrase to preserve chords.
            with tempfile.TemporaryDirectory(prefix="stemline-tone-midi-") as temporary:
                midi_path = Path(temporary)/"phrase.mid"
                midi_path.write_bytes(phrase_midi(notes, self.profile))
                synth.load_midi(str(midi_path), clear_previous=True, beats=False, all_events=True)
        else:
            for n in notes:
                synth.add_midi_note(n["pitch"], n["velocity"], n["start"], n["end"]-n["start"])
        lead = LEAD if expressive else 0
        self.engine.render(seconds+lead)
        audio = np.asarray(self.engine.get_audio(), dtype=np.float32)[:, round(lead*SR):]
        count = round(seconds*SR)
        # DawDreamer may round non-integral durations down by one sample.
        if count-2 <= audio.shape[1] < count:
            audio = np.pad(audio, ((0,0),(0,count-audio.shape[1])))
        return audio[:, :count]

    def _set(self, processor, index, value):
        if self.processors[processor].set_parameter(index, value) is False:
            raise ValueError("音色パラメータを適用できませんでした")
        self.active_parameters[processor, index] = float(value)

    def save(self, folder):
        settings = []
        for i, (processor, config) in enumerate(zip(self.processors, self.profile.chain)):
            if processor.save_state(str(folder/f"processor-{i}.state")) is False:
                raise ValueError("音色stateを保存できませんでした")
            settings.append({"plugin": Path(config.plugin).name, "state": f"processor-{i}.state",
                             "plugin_sha256": plugin_digest(config.plugin),
                             "parameters": [{"index": int(index), "name": processor.get_parameter_name(index),
                                             "normalized_value": self.active_parameters.get((i, index), float(value))}
                                            for index, value in processor.get_patch()
                                            if not processor.get_parameter_name(index).startswith(("MIDI Ch.", "MIDI CC "))]})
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
    parser.add_argument("--demo-dir", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--inspect", type=Path)
    parser.add_argument("--save-state", type=Path)
    parser.add_argument("--edit", action="store_true")
    args = parser.parse_args()
    if args.demo_dir:
        from server.tone_demo import render_demo
        render_demo(args.demo_dir)
    elif args.run_dir:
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
