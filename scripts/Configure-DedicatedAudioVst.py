"""Configure the prepared Windows VST3 instruments in STEMLINE's local data folder."""
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

from setup_audio_export import BASE64, xml_binary


def decode_component(value):
    length, text = value.split(".", 1)
    data = bytearray()
    for offset in range(0, len(text), 4):
        group = text[offset:offset+4]
        bits = sum(BASE64.index(char) << (6*index) for index, char in enumerate(group))
        data.extend(bits.to_bytes((len(group)*6)//8, "little"))
    if len(data) != int(length):
        raise ValueError("VST state length is invalid")
    return bytes(data)


def encode_component(data):
    text = []
    for offset in range(0, len(data), 3):
        group = data[offset:offset+3]
        bits = int.from_bytes(group, "little")
        text.extend(BASE64[(bits >> shift)&63] for shift in range(0, len(group)*8, 6))
    return f"{len(data)}."+"".join(text)


def save_state(template, output, change):
    host = ET.fromstring(template.read_bytes()[8:].rstrip(b"\0"))
    component = host.find("IComponent")
    component.text = encode_component(change(decode_component(component.text)))
    output.write_bytes(xml_binary(host))


def sfizz_state(raw, instrument):
    # Sfizz VST state v5 writes the UTF-8 SFZ path first, as an IBStreamer string.
    version, length = struct.unpack_from("<QI", raw)
    if version != 5 or not 1 <= length <= len(raw)-12 or raw[11+length] != 0:
        raise ValueError("Unsupported sfizz state")
    path = instrument.as_posix().encode("utf-8")+b"\0"
    return raw[:8]+struct.pack("<I", len(path))+path+raw[12+length:]


def drum_state(raw, kit):
    if raw[:4] != b"VC2!":
        raise ValueError("Unsupported Drumlabooh state")
    length = struct.unpack_from("<I", raw, 4)[0]
    preset = ET.fromstring(raw[8:8+length])
    settings = preset.find("addons")
    settings.set("drumkit_path", kit.as_posix())
    settings.set("base_note_number", "35")
    return xml_binary(preset)+raw[9+length:]


def prepare_drum_kit(kit):
    root = ET.parse(kit).getroot()
    samples = {int(sample.get("note")): sample for sample in root.findall("sample") if sample.get("note")}
    aliases = {35:36, 37:38, 39:40, 43:41, 45:47, 48:47, 50:47, 52:49, 53:51, 55:57, 59:51}
    for note, substitute in aliases.items():
        if note not in samples:
            sample = deepcopy(samples[substitute])
            sample.set("note", str(note))
            root.append(sample)
    folder = kit.parent/"stemline"
    folder.mkdir(exist_ok=True)
    for source in kit.parent.glob("*.wav"):
        target = folder/source.name
        if not target.exists():
            try:
                target.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, target)
    expanded = folder/"drumkit.labooh"
    ET.ElementTree(root).write(expanded, encoding="utf-8", xml_declaration=True)
    return expanded


def prepare_meta_instrument(path):
    output = path.with_name(f"{path.stem}-flac.sfz")
    text = path.read_text(encoding="utf-8")
    data = Path(os.getenv("STEMLINE_DATA", str(Path(__file__).resolve().parents[1]/".data")))
    for source in (path.parent/"ogg").glob("*.ogg"):
        target = source.with_suffix(".flac")
        if not target.is_file():
            partial = target.with_suffix(".partial")
            subprocess.run([str(data/"runtime/ffmpeg.exe"), "-v", "error", "-y", "-i", str(source), "-c:a", "flac",
                            "-sample_fmt", "s32", "-bits_per_raw_sample", "24", "-f", "flac", str(partial)], check=True)
            partial.replace(target)
    output.write_text(text.replace(".ogg", ".flac"), encoding="utf-8")
    return output


def main():
    project = Path(__file__).resolve().parents[1]
    data = Path(os.getenv("STEMLINE_DATA", str(project/".data"))).resolve()/"audio-vst"
    root = data/"dedicated"
    sfizz = root/"sfizz-vst/commoncf/VST3/sfizz.vst3"
    drum = root/"drumlabooh-vst/drumlabooh.vst3"
    kit = prepare_drum_kit(root/"sixties-kit/drumkit.labooh")
    instruments = {
        "acoustic_piano": ("Meta Piano", root/"meta-instruments/systems/instruments/meta-piano/meta-piano.sfz", [48, 60, 72]),
        "acoustic_guitar": ("Meta Nylon Guitar", root/"meta-instruments/systems/instruments/meta-nylon-guitar/meta-nylon-guitar.sfz", [43, 52, 60]),
        "clean_electric_guitar": ("Emilyguitar", next((root/"guitar").rglob("emily_clean.sfz")), [43, 52, 64]),
        "electric_bass": ("Swagbass", root/"bass/Swagbass/swagbass_clean.sfz", [33, 40, 48]),
    }
    template = {}
    for name, plugin in (("sfizz", sfizz), ("drum", drum)):
        template[name] = root/f"{name}-empty.state"
        if not template[name].is_file():
            subprocess.run([sys.executable, "-c",
                "import dawdreamer as d,ctypes,sys; e=d.RenderEngine(44100,512);"
                "p=e.make_plugin_processor('instrument',sys.argv[1]); p.save_state(sys.argv[2]);"
                "k=ctypes.windll.kernel32; k.TerminateProcess(ctypes.c_void_p(-1),0)",
                str(plugin), str(template[name])], check=True, timeout=30)
    config_file = data/"configuration.json"
    config = json.loads(config_file.read_bytes())
    parts = config.setdefault("parts", {})
    for part, (name, instrument, pitches) in instruments.items():
        if not instrument.is_file():
            raise ValueError(f"Instrument SFZ is missing: {instrument.name}")
        if instrument.parent.name.startswith("meta-"):
            instrument = prepare_meta_instrument(instrument)
        output = root/f"{part}.state"
        save_state(template["sfizz"], output, lambda raw: sfizz_state(raw, instrument))
        parts[part] = {**parts.get(part, {}), "plugin": str(sfizz), "state": str(output),
                       "name": f"sfizz / {name}"}
        probe(part, parts[part], pitches)
    guitar = parts["clean_electric_guitar"]
    parts["distorted_electric_guitar"] = {**parts.get("distorted_electric_guitar", {}),
                                         **{key: guitar[key] for key in ("plugin", "state", "name")}}
    output = root/"drums.state"
    save_state(template["drum"], output, lambda raw: drum_state(raw, kit))
    parts["drums"] = {"plugin": str(drum), "state": str(output), "name": "Drumlabooh / Sixties Basic"}
    probe("drums", parts["drums"], [35, 36, 38, 42, 46, 48, 49, 51, 52])
    temporary = config_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(config_file)


def probe(part, entry, pitches):
    """Play some notes with the prepared state, and check that every one can be heard."""
    chain = [(entry["plugin"], entry.get("state")), (entry.get("amp"), entry.get("amp_state"))]
    chain = [(plugin, state) for plugin, state in chain if plugin]
    starts = [1+index*.6 for index in range(len(pitches))]
    calls = [["engine_new", 512],
             *(["add", plugin] for plugin, _ in chain),
             *(["load", index, state] for index, (_, state) in enumerate(chain) if state),
             ["connect"],
             *(["note", pitch, 95, start, .3] for pitch, start in zip(pitches, starts)),
             ["render", 1.9+.6*len(pitches)], ["audio"]]
    host = Path(__file__).resolve().parents[1]/"vst/host.py"
    done = subprocess.run([sys.executable, str(host)], input="".join(json.dumps(call)+"\n" for call in calls).encode(),
                          stdout=subprocess.PIPE, timeout=90)
    answers = io.BytesIO(done.stdout)
    for call in calls:
        answer = json.loads(answers.readline() or b'{"error": "The plugin host ended"}')
        if "error" in answer or answer["value"] is False:
            raise RuntimeError(f"{part}: {call[0]}: {answer.get('error', 'refused')}")
    audio = np.frombuffer(answers.read(), "<f4").reshape(answer["value"])
    peaks = [float(np.abs(audio[:, round(start*44100):round((start+.3)*44100)]).max()) for start in starts]
    print(peaks, flush=True)
    if min(peaks) <= .001:
        raise RuntimeError(f"{part}: some notes are silent")
    print(f"{part}: {entry['name']}", flush=True)


if __name__ == "__main__":
    main()
