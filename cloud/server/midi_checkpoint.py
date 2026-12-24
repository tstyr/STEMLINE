"""Keep completed MIDI usable if the following lyrics stage fails."""
import json


def read_midi_checkpoint(directory, options):
    if options.get("task") != "both" or options.get("backend", "local") != "local":
        return None
    try:
        saved = json.loads((directory/"midi-result.json").read_bytes())
    except (OSError, ValueError):
        return None
    if isinstance(saved, dict) and saved.get("options") == options:
        result = saved.get("result")
        if isinstance(result, dict) and result.get("candidates"):
            return result
    return None


def save_midi_checkpoint(directory, options, result):
    temporary = directory/"midi-result.tmp"
    temporary.write_text(json.dumps({"options": options, "result": result}, ensure_ascii=False), encoding="utf-8")
    temporary.replace(directory/"midi-result.json")
