"""Generate synthetic notation samples for visual QA; no AI inference or user audio."""
from pathlib import Path

from server.scores import xml_bytes, render_pdf

root = Path(__file__).resolve().parent.parent
folder = root/"output"/"pdf"
folder.mkdir(parents=True, exist_ok=True)
notes = []
for i, pitch in enumerate([60,64,67,72,67,64,62,65,69,74,69,65]):
    notes.append(dict(instrument="acoustic_piano", pitch=pitch, start=i*.5, end=i*.5+.45, velocity=80))
for i, pitch in enumerate([40,40,43,43,45,45]):
    notes.append(dict(instrument="electric_bass", pitch=pitch, start=i, end=i+.9, velocity=80))
settings = {"title": "STEMLINE - Synthetic verification sample", "tab": {"tuning": [28,33,38,43]}}
for name, sequence, tab in [("full_score", notes, False), ("piano_part", [n for n in notes if n["instrument"]=="acoustic_piano"],False),
                            ("bass_tab", [n for n in notes if n["instrument"]=="electric_bass"],True)]:
    xml = xml_bytes(sequence, settings=settings, tab=tab)
    (folder/(name+".musicxml")).write_bytes(xml)
    (folder/(name+".pdf")).write_bytes(render_pdf(xml, folder/"renderer"))
    print(name+".pdf")
