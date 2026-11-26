"""Register Guitar Rig and Red Zeppelin for local VST exports on Windows."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib


spec = importlib.util.spec_from_file_location("dedicated_vst", Path(__file__).with_name("Configure-DedicatedAudioVst.py"))
vst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vst)


def guitar_rig_state(raw, preset):
    start = preset.index(b"<gr-instrument-chunk ")
    closing = b"</gr-instrument-chunk>"
    end = preset.index(closing, start) + len(closing)
    xml = b'<?xml version="1.0" encoding="UTF-8" standalone="no" ?>\n' + preset[start:end] + b"\n"
    chunk = b"atad\x02\0\0\0tsrpbilz"
    start = raw.index(chunk) + len(chunk)
    length, unpacked = struct.unpack_from("<II", raw, start)
    end = start + 8 + length
    previous = zlib.decompress(raw[start + 8:end])
    prefix = b" LMX\x01\0\0\0"
    if not previous.startswith(prefix) or len(previous) != unpacked:
        raise ValueError("Unsupported Guitar Rig state")
    payload = prefix + struct.pack("<I", len(xml)) + xml
    compressed = zlib.compress(payload)
    return raw[:start] + struct.pack("<II", len(compressed), len(payload)) + compressed + raw[end:]


def map_drums(kit):
    """Use the main kick for both GM bass drum notes. Note 35 is a click in the kit."""
    sfz = kit.read_text(encoding="utf-8-sig")
    groups = re.split(r"(?m)(?=^<group>)", sfz)
    by_note = {int(match.group(1)): index for index, group in enumerate(groups)
               if (match := re.match(r"<group>[^\n]*\bkey=(\d+)\b", group))}
    if 35 not in by_note or 36 not in by_note:
        raise ValueError("Red Zeppelin SFZ kick mapping is missing")
    groups[by_note[35]] = re.sub(r"\bkey=36\b", "key=35", groups[by_note[36]], count=1)
    mapped = kit.with_name("stemline-rock-drums.sfz")
    mapped.write_text("".join(groups), encoding="utf-8")
    return mapped


def configure(args, data, states):
    root = Path(__file__).resolve().parents[1]
    common = Path(os.environ["CommonProgramFiles"])
    rig = common/"VST3/Guitar Rig 7.vst3"
    library = common/"Native Instruments/Guitar Rig 7"
    name = "Heavy Fire Seeker"
    preset = next(library.rglob(f"{name}.ngrr"), None)
    if preset is None:
        raise FileNotFoundError(f"Guitar Rig factory preset is missing: {name}")
    template = states/"guitar-rig-factory.state"
    subprocess.run([sys.executable, "-c",
        "import ctypes,dawdreamer as d,sys; e=d.RenderEngine(44100,512);"
        "p=e.make_plugin_processor('amp',sys.argv[1]); p.save_state(sys.argv[2]);"
        "ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1),0)", str(rig), str(template)],
        cwd=root, check=True, timeout=30)
    amp_state = states/f"{name}.state"
    vst.save_state(template, amp_state, lambda raw: guitar_rig_state(raw, preset.read_bytes()))
    config_file = data/"configuration.json"
    config = json.loads(config_file.read_bytes())
    parts = config["parts"]
    guitar = parts["distorted_electric_guitar"]
    sfizz = parts["clean_electric_guitar"]["plugin"]
    empty = data/"dedicated/sfizz-empty.state"
    if args.guitar_sfz:
        if not args.guitar_sfz.is_file():
            raise FileNotFoundError(args.guitar_sfz)
        guitar_state = states/"rock-guitar.state"
        vst.save_state(empty, guitar_state, lambda raw: vst.sfizz_state(raw, args.guitar_sfz))
        guitar.update(plugin=sfizz, state=str(guitar_state), name=f"sfizz / {args.guitar_sfz.stem}")
    guitar.update(amp=str(rig), amp_state=str(amp_state), amp_name=f"Guitar Rig 7 / {name}")
    drum_state = states/"red-zeppelin-drums.state"
    mapped = map_drums(args.drum_kit)
    vst.save_state(empty, drum_state, lambda raw: vst.sfizz_state(raw, mapped))
    parts["drums"] = {"plugin": sfizz, "state": str(drum_state), "name": "sfizz / AVL Red Zeppelin"}
    vst.probe("distorted_electric_guitar", guitar, [40, 47, 52, 64, 76])
    vst.probe("drums", parts["drums"], [35, 36, 38, 41, 42, 44, 45, 46, 47, 49, 51, 57])
    temporary = states/"configuration.tmp"
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(config_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drum_kit", type=lambda path: Path(path).resolve())
    parser.add_argument("--guitar-sfz", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = Path(os.getenv("STEMLINE_DATA", str(root/".data"))).resolve()/"audio-vst"
    states = Path(tempfile.mkdtemp(prefix="rock-", dir=data))
    try:
        configure(args, data, states)
    except Exception:
        shutil.rmtree(states)
        raise


if __name__ == "__main__":
    main()
