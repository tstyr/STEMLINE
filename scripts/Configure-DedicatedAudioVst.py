"""Configure the prepared Windows VST3 instruments in STEMLINE's local data folder."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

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
    import soundfile as sf

    output = path.with_name(f"{path.stem}-flac.sfz")
    text = path.read_text(encoding="utf-8")
    for source in (path.parent/"ogg").glob("*.ogg"):
        target = source.with_suffix(".flac")
        if not target.is_file():
            samples, rate = sf.read(source, dtype="float32")
            sf.write(target, samples, rate, subtype="PCM_24")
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
    track = {**entry, "instrument": part, "general_midi": False, "notes": [
        {"pitch": pitch, "velocity": 95, "start": 1+index*.6, "end": 1.3+index*.6}
        for index, pitch in enumerate(pitches)
    ]}
    subprocess.run([sys.executable, "-X", "utf8", "-c",
        "import ctypes,json,numpy as np,sys; from server.audio_export_worker import render_track;"
        "j=json.loads(sys.argv[1]); a=render_track(j,1.9+.6*len(j['notes']));"
        "p=[float(np.max(np.abs(a[:,round(n['start']*44100):round(n['end']*44100)]))) for n in j['notes']];"
        "print(p,flush=True); ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1),0 if min(p)>0.001 else 1)",
        json.dumps(track)], cwd=Path(__file__).resolve().parents[1],
        check=True, timeout=90)
    print(f"{part}: {entry['name']}", flush=True)


if __name__ == "__main__":
    main()
