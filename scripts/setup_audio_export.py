"""Install the Windows fallback instrument into STEMLINE's private data folder."""
import hashlib
import json
import os
from pathlib import Path
import struct
from urllib.request import urlretrieve
import xml.etree.ElementTree as ET
from zipfile import ZipFile

JUICY_RELEASE = "https://github.com/Birch-san/juicysfplugin/releases/download/3.1.0/juicysfplugin-3.1.0-win-x64.zip"
SOUNDFONT_RELEASE = "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/684543d5e5efaef08d02be50dcda8d552478fa60"
BASE64 = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
XML_MAGIC = b"VC2!"


def fetch(url, path, sha256):
    if not path.exists():
        temporary = path.with_suffix(".download")
        urlretrieve(url, temporary)
        with temporary.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError("The downloaded file did not match its checksum")
        temporary.replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError(f"Checksum mismatch: {path.name}")


def xml_binary(root):
    payload = ET.tostring(root, encoding="utf-8")
    return XML_MAGIC + struct.pack("<I", len(payload)) + payload + b"\0"


def install_state(plugin, soundfont, state):
    import dawdreamer as daw

    engine = daw.RenderEngine(44100, 512)
    processor = engine.make_plugin_processor("soundfont", str(plugin))
    processor.save_state(str(state))
    root = ET.fromstring(state.read_bytes()[8:].rstrip(b"\0"))
    component = root.find("IComponent")
    size, encoded = component.text.split(".", 1)
    value = sum(BASE64.index(char) << (i*6) for i, char in enumerate(encoded))
    raw = value.to_bytes(int(size), "little")
    offset = raw.index(XML_MAGIC)
    length = struct.unpack_from("<I", raw, offset+4)[0]
    payload = ET.fromstring(raw[offset+8:offset+8+length])
    payload.find("soundFont").set("path", str(soundfont))
    updated = bytearray(raw[:offset] + xml_binary(payload) + raw[offset+9+length:])
    # JUCE VST3 wraps the plugin XML in a VST2-compatible FXB chunk.
    delta = len(updated)-len(raw)
    for index in (20, offset-4):
        struct.pack_into(">I", updated, index, struct.unpack_from(">I", raw, index)[0]+delta)
    value = int.from_bytes(updated, "little")
    component.text = str(len(updated)) + "." + "".join(BASE64[(value >> i) & 63] for i in range(0, len(updated)*8, 6))
    state.write_bytes(xml_binary(root))


def main():
    root = Path(__file__).resolve().parents[1]
    data = Path(os.getenv("STEMLINE_DATA", str(root/".data"))).resolve()/"audio-vst"
    data.mkdir(parents=True, exist_ok=True)
    release = data/"juicysfplugin.zip"
    soundfont = data/"GeneralUser-GS.sf2"
    fetch(JUICY_RELEASE, release, "21a706090d0a72511756dfd65d6a3c0711257c94b707679346e04d182dc178a0")
    fetch(SOUNDFONT_RELEASE+"/GeneralUser-GS.sf2", soundfont, "9575028c7a1f589f5770fccc8cff2734566af40cd26ed836944e9a5152688cfe")
    with ZipFile(release) as archive:
        plugin = Path(archive.extract("win_x64/VST3/juicysfplugin.vst3", data))
    license_path = data/"GeneralUser-GS-LICENSE.txt"
    if not license_path.exists():
        urlretrieve(SOUNDFONT_RELEASE+"/documentation/LICENSE.txt", license_path)
    state = data/"general-midi.state"
    install_state(plugin, soundfont, state)

    vst = Path(os.environ["CommonProgramFiles"])/"VST3"
    parts = {"synth_lead": {"plugin": str(vst/"Vital.vst3")}}
    for instrument in ("clean_electric_guitar", "distorted_electric_guitar"):
        parts[instrument] = {"amp": str(vst/"Tonocracy.vst3")}
    setup = data/"configuration.json"
    existing = json.loads(setup.read_bytes()) if setup.is_file() else {}
    defaults = {"plugin": str(plugin), "state": str(state), "parts": {**parts, **existing.get("parts", {})}}
    setup.write_text(json.dumps(defaults, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VST audio export is ready.")


if __name__ == "__main__":
    main()
