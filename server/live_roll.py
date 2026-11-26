"""Bounded, read-only piano roll snapshots for the active transcription pass."""
import json


def write_live_roll(directory, stage, offset, duration, notes):
    span = min(20, duration)
    recent = notes[-640:]
    last_end = min(duration, offset + max((note["end"] for note in recent), default=0))
    start = min(max(offset, last_end-span*.8), duration-span)
    snapshot = {"stage": stage, "start": start, "span": span, "notes": [
        {"instrument": note["instrument"], "pitch": note["pitch"],
         "start": note["start"]+offset, "end": min(duration, note["end"]+offset)}
        for note in recent if note["end"]+offset > start and note["start"]+offset < duration
    ]}
    temporary = directory/"live-roll.tmp"
    try:
        temporary.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        temporary.replace(directory/"live-roll.json")
    except OSError:
        # A missed display update must not interrupt transcription.
        pass
