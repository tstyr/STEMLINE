"""Bounded fingering search. Strings are numbered from the highest string (1)."""
from itertools import product

from pydantic import BaseModel, Field, model_validator


class TabSettings(BaseModel):
    tuning: list[int] = Field(default_factory=lambda: [40, 45, 50, 55, 59, 64], min_length=4, max_length=8)
    capo: int = Field(default=0, ge=0, le=12)
    frets: int = Field(default=24, ge=12, le=36)

    @model_validator(mode="after")
    def valid(self):
        if any(not 0 <= n <= 100 for n in self.tuning) or self.tuning != sorted(self.tuning):
            raise ValueError("チューニングは低い弦からMIDI番号を指定してください")
        return self


def fingerings(notes, settings=None):
    settings = settings if isinstance(settings, TabSettings) else TabSettings.model_validate(settings or {})
    groups = {}
    for index, note in enumerate(notes):
        groups.setdefault(round(note["start"] / .03), []).append((index, note))
    assigned, warnings = {}, []
    position = 0
    for _, group in sorted(groups.items()):
        choices = []
        for index, note in group:
            variants = [(len(settings.tuning)-i, note["pitch"]-opened-settings.capo)
                        for i, opened in enumerate(settings.tuning)
                        if 0 <= note["pitch"]-opened-settings.capo <= settings.frets]
            variants.sort(key=lambda item: abs(item[1]-position))
            choices.append(variants or [(0, -1)])
        # Beam search keeps chord assignment bounded even for dense, noisy transcription.
        beams = [(0.0, [], set())]
        for variants in choices:
            expanded = []
            for cost, path, used in beams:
                for string, fret in variants + ([(0, -1)] if variants != [(0, -1)] else []):
                    if string and string in used:
                        continue
                    fretted = [f for _, f in path if f > 0] + ([fret] if fret > 0 else [])
                    span = max(fretted)-min(fretted) if fretted else 0
                    penalty = 1000 if not string else abs(fret-position)*.15 + fret*.03 + span*2
                    expanded.append((cost+penalty, path+[(string, fret)], used | ({string} if string else set())))
            beams = sorted(expanded, key=lambda item: item[0])[:64]
        _, best, _ = min(beams, key=lambda item: item[0])
        for (index, note), (string, fret) in zip(group, best):
            assigned[index] = {"string": string or None, "fret": fret if string else None, "pitch": note["pitch"],
                               "start": note["start"], "end": note["end"]}
            if note.get("articulation"):
                from copy import deepcopy
                assigned[index]["articulation"] = deepcopy(note["articulation"])
            if not string:
                warnings.append(f"{note['start']:.2f}秒の音高{note['pitch']}を同時に運指できません")
        fretted = [f for s, f in best if s and f > 0]
        if fretted:
            position = sum(fretted) / len(fretted)
    return {"notes": [assigned[i] for i in range(len(notes))], "settings": settings.model_dump(),
            "warnings": warnings, "method": "bounded-fingering-heuristic",
            "note": "実際の奏者の運指を復元したものではありません。弦の持続や特殊奏法は要確認です。"}
