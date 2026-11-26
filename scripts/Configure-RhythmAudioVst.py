"""Configure close-mic acoustic drums and clean neck-pickup bass for VST exports."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


spec = importlib.util.spec_from_file_location("dedicated_vst", Path(__file__).with_name("Configure-DedicatedAudioVst.py"))
vst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vst)


def close_drum_mix(kit):
    """Create a local stereo preset using the original close and overhead recordings."""
    controls = kit.parent.parent/"Data/control/stereo.txt"
    original = controls.read_text(encoding="utf-8-sig")
    # Keep enough overhead for cymbals; leave room low and mute the trigger layer.
    mic_levels = {"vol_oh": .42, "vol_am": .12, "vol_tg": 0}
    adjusted = re.sub(r"(?m)^set_hdcc\$(vol_oh|vol_am|vol_tg)=\S+",
                      lambda match: f"set_hdcc${match[1]}={mic_levels[match[1]]}", original)
    local_controls = controls.with_name("stemline-close-mics.txt")
    local_controls.write_text(adjusted, encoding="utf-8")
    sfz = kit.read_text(encoding="utf-8-sig")
    include = '"../Data/control/stereo.txt"'
    if include not in sfz or adjusted == original:
        raise ValueError("Unsupported DrumGizmo stereo preset")
    local_kit = kit.with_name("STEMLINE Close Mics.sfz")
    local_kit.write_text(sfz.replace(include, f'"../Data/control/{local_controls.name}"'), encoding="utf-8")
    return local_kit


def deep_bass(source):
    """Preserve the DI attack and keep string noise out of the upper mids."""
    preset = source.with_name("STEMLINE Deep Neck Bass.sfz")
    sfz = source.read_text(encoding="utf-8-sig")
    preset.write_text("<global> fil_type=lpf_2p cutoff=215 resonance=0 "
                      "eq1_freq=82 eq1_bw=1.6 eq1_gain=7\n" + sfz, encoding="utf-8")
    return preset


def candidates(data, states, drum, bass):
    config = json.loads((data/"configuration.json").read_bytes())
    sfizz = config["parts"]["clean_electric_guitar"]["plugin"]
    template = data/"dedicated/sfizz-empty.state"
    entries = {}
    for part, source, name in (
        ("drums", close_drum_mix(drum), f"sfizz / {drum.stem} Close Mics"),
        ("electric_bass", deep_bass(bass), "sfizz / Fashionbass Deep Neck DI"),
    ):
        state = states/f"{part}.state"
        vst.save_state(template, state, lambda raw: vst.sfizz_state(raw, source))
        entries[part] = {"plugin": sfizz, "state": str(state), "name": name}
    # GM pedal hi-hat 44 is a silent choke in Muldjord. Play its closed articulation.
    entries["drums"]["note_map"] = {"40": 37, "43": 41, "44": 42, "50": 48}
    return config, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drum_sfz", type=lambda path: Path(path).resolve())
    parser.add_argument("bass_sfz", type=lambda path: Path(path).resolve())
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = Path(os.getenv("STEMLINE_DATA", str(root/".data"))).resolve()/"audio-vst"
    states = Path(tempfile.mkdtemp(prefix="rhythm-", dir=data))
    try:
        config, entries = candidates(data, states, args.drum_sfz, args.bass_sfz)
        vst.probe("drums", entries["drums"], [35, 36, 38, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 57])
        vst.probe("electric_bass", entries["electric_bass"], [28, 33, 36, 40, 47, 52])
        config["parts"].update(entries)
        pending = states/"configuration.tmp"
        pending.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(data/"configuration.json")
    except Exception:
        shutil.rmtree(states)
        raise


if __name__ == "__main__":
    main()
