"""Combine the transcription of the original mix with that of the separated stems.

On real band recordings the general model hears guitars and keyboards better in the original
mix than in a separated accompaniment, but it sometimes misses such a part altogether.  Only
then is the stem transcription of that family used (measurements: docs/band-experts.md).
"""

WINDOW = 30.0  # seconds; the measured excerpts were 9 to 27 seconds long


def combine(direct, separated, families, window=WINDOW):
    """Notes of the original mix plus stem notes of a family the mix has none of, per window."""
    notes = list(direct)
    for members in families:
        heard = {int(n["start"]//window) for n in direct if n["instrument"] in members}
        notes += [n for n in separated if n["instrument"] in members and int(n["start"]//window) not in heard]
    return sorted(notes, key=lambda n: (n["start"], n["instrument"], n["pitch"]))
