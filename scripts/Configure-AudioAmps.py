"""Register the installed TONE3000 factory chains for VST performance exports."""
import importlib.util
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

spec = importlib.util.spec_from_file_location("dedicated_vst", Path(__file__).with_name("Configure-DedicatedAudioVst.py"))
vst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vst)


def tree_end(data, offset, nodes=None):
    """Walk JUCE ValueTree's serialized properties and child nodes."""
    end = data.index(b"\0", offset)
    tag = data[offset:end]
    cursor = end + 1

    def integer():
        nonlocal cursor
        size = data[cursor]
        cursor += 1
        if size > 4 or cursor+size > len(data):
            raise ValueError("Unsupported preset data")
        value = int.from_bytes(data[cursor:cursor+size], "little")
        cursor += size
        return value

    for _ in range(integer()):
        cursor = data.index(b"\0", cursor) + 1
        size = integer()
        cursor += size
    for _ in range(integer()):
        cursor = tree_end(data, cursor, nodes)
    if nodes is not None:
        nodes[tag] = (offset, cursor)
    return cursor


def replace_chain(state, preset):
    if state[:4] != b"T3KB" or preset[:4] != b"T3KH":
        raise ValueError("Unsupported TONE3000 preset format")
    state_nodes, preset_nodes = {}, {}
    tree_end(state, 4, state_nodes)
    tree_end(preset, 8+struct.unpack_from("<I", preset, 4)[0], preset_nodes)
    start, end = state_nodes[b"ChainSnapshot"]
    left, right = preset_nodes[b"ChainSnapshot"]
    return state[:start]+preset[left:right]+state[end:]


def main():
    root = Path(__file__).resolve().parents[1]
    data = Path(os.getenv("STEMLINE_DATA", str(root/".data"))).resolve()/"audio-vst"
    library = Path(os.environ["ProgramData"])/"TONE3000/Presets/Factory"
    plugin = Path(os.environ["CommonProgramFiles"])/"VST3/TONE3000.vst3"
    config_file = data/"configuration.json"
    config = json.loads(config_file.read_bytes())
    template = data/"TONE3000-factory.state"
    subprocess.run([sys.executable, "-m", "server.tone_worker", "--inspect", str(plugin),
                    "--save-state", str(template)], cwd=root, check=True, timeout=30,
                   stdout=subprocess.DEVNULL)
    for part, name in {"clean_electric_guitar": "Matchless Crunch", "distorted_electric_guitar": "Bogner Fullstack",
                       "electric_bass": "Ampeg Bass Drive"}.items():
        preset = (library/f"{name}.t3kpreset").read_bytes()
        state = data/f"{name}.state"
        vst.save_state(template, state, lambda raw: replace_chain(raw, preset))
        config["parts"].setdefault(part, {}).update(amp=str(plugin), amp_state=str(state), amp_name=name)
        print(f"{part}: TONE3000 / {name}")
    temporary = config_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(config_file)


if __name__ == "__main__":
    main()
