"""MusicXML/PDF export using music21 and a bounded MuseScore converter process."""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from pydantic import BaseModel, Field

from server.music import LABELS, program_for
from server.tablature import TabSettings, fingerings
from server.timeline import BeatMap, Timeline


class ScoreSettings(BaseModel):
    grid: int = Field(default=4)
    title: str = Field(default="STEMLINE Transcription", max_length=120)
    tab: TabSettings = Field(default_factory=TabSettings)


def find_musescore():
    configured = os.environ.get("STEMLINE_MUSESCORE")
    if configured:
        path = Path(configured)
        return str(path) if path.is_file() else None
    for name in ("MuseScore4", "mscore", "musescore"):
        if path := shutil.which(name):
            return path
    path = Path("C:/Program Files/MuseScore 4/bin/MuseScore4.exe")
    return str(path) if path.exists() else None


def xml_bytes(notes, timeline=None, lyrics=None, settings=None, tab=False):
    from music21 import chord, clef, instrument, metadata, meter, note, stream, tempo, expressions
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    settings = settings if isinstance(settings, ScoreSettings) else ScoreSettings.model_validate(settings or {})
    if settings.grid not in {1, 2, 3, 4, 6, 8}:
        raise ValueError("楽譜のグリッドを確認してください")
    mapping = BeatMap(timeline)
    score = stream.Score()
    score.metadata = metadata.Metadata(title=settings.title, composer="STEMLINE")
    parts = {}
    for item in notes:
        parts.setdefault(item["instrument"], []).append(item)
    if not parts:
        raise ValueError("楽譜にするノートがありません")
    if len(notes) > 50000:
        raise ValueError("楽譜出力は50000音以内で区間を指定してください")
    for name, sequence in sorted(parts.items()):
        part = stream.Part(id=name)
        part.partName = name.replace("_", " ")
        inst = instrument.Instrument()
        inst.instrumentName = part.partName
        inst.midiProgram = min(127, program_for(name))
        part.insert(0, inst)
        part.insert(0, meter.TimeSignature(f"{mapping.timeline.numerator}/{mapping.timeline.denominator}"))
        part.insert(0, tempo.MetronomeMark(number=mapping.bpms[0]))
        for time, bpm in zip(mapping.times[1:], mapping.bpms[1:]):
            part.insert(mapping.to_beats(time), tempo.MetronomeMark(number=bpm))
        part.insert(0, clef.PercussionClef() if name == "drums" else clef.BassClef() if "bass" in name or name in {"cello", "contrabass", "tuba"} else clef.TrebleClef())
        grouped = {}
        for item in sequence:
            start = max(0, round(mapping.to_beats(item["start"])*settings.grid)/settings.grid)
            end = max(start+1/settings.grid, round(mapping.to_beats(item["end"])*settings.grid)/settings.grid)
            grouped.setdefault((start, end), []).append(item)
        for (start, end), items in sorted(grouped.items()):
            if name == "drums":
                from music21.midi.percussion import PercussionMapper
                events = []
                for item in items:
                    unpitched = note.Unpitched()
                    try:
                        unpitched.storedInstrument = PercussionMapper().midiPitchToInstrument(item["pitch"])
                        unpitched.displayPitch()  # Validate mapping without claiming a pitched drum.
                    except Exception:
                        unpitched.storedInstrument = instrument.UnpitchedPercussion()
                    events.append(unpitched)
                element = events[0] if len(events) == 1 else chord.PercussionChord(events)
            else:
                pitches = sorted(set(item["pitch"] for item in items))
                element = note.Note(pitches[0]) if len(pitches) == 1 else chord.Chord(pitches)
            element.duration.quarterLength = end-start
            from server.articulations import LABELS as ART_LABELS
            for marking in sorted({ART_LABELS[i["articulation"]["kind"]] for i in items if i.get("articulation")}):
                part.insert(start, expressions.TextExpression(marking))
            if name == "voice" and lyrics:
                near = [line for line in lyrics if abs(line["start"]-min(i["start"] for i in items)) < .3]
                if near:
                    element.addLyric(near[0]["text"])
            part.insert(start, element)
        part.makeVoices(inPlace=True)
        part.makeNotation(inPlace=True)
        score.insert(0, part)
    data = GeneralObjectExporter(score).parse()
    if not tab:
        return data
    if len(parts) != 1:
        raise ValueError("TAB譜はギターまたはベースの1パートを選んでください")
    name, sequence = next(iter(parts.items()))
    assignments = fingerings(sequence, settings.tab)
    root = ET.fromstring(data)
    # Each tied continuation retains the same pitch fingering. Prefer the earliest matching event.
    pitch_positions = {}
    for item in assignments["notes"]:
        if item["string"]:
            pitch_positions.setdefault(item["pitch"], []).append(item)
    divisions = 10080
    for part in root.findall("part"):
        cursor = 0
        for measure in part.findall("measure"):
            attrs = measure.find("attributes")
            if attrs is not None:
                found = attrs.find("divisions")
                if found is not None:
                    divisions = int(found.text)
                for c in attrs.findall("clef"):
                    c.clear(); ET.SubElement(c, "sign").text = "TAB"; ET.SubElement(c, "line").text = "5"
                if attrs.find("staff-details") is None:
                    detail = ET.SubElement(attrs, "staff-details")
                    ET.SubElement(detail, "staff-lines").text = str(len(settings.tab.tuning))
                    for i, pitch in enumerate(settings.tab.tuning, 1):
                        tune = ET.SubElement(detail, "staff-tuning", line=str(i))
                        _write_pitch(tune, pitch, "tuning-")
                    ET.SubElement(detail, "capo").text = str(settings.tab.capo)
            measure_start, chord_start = cursor, cursor
            for element in measure:
                if element.tag in {"backup", "forward"}:
                    duration = int(element.findtext("duration", "0"))
                    cursor += (-1 if element.tag == "backup" else 1)*duration/divisions
                elif element.tag == "note":
                    when = chord_start if element.find("chord") is not None else cursor
                    if element.find("chord") is None:
                        chord_start = cursor
                    p = element.find("pitch")
                    if p is not None:
                        pitch = _read_pitch(p)
                        choices = pitch_positions.get(pitch, [])
                        if choices:
                            chosen = min(choices, key=lambda item: abs(mapping.to_beats(item["start"])-when))
                            notation = element.find("notations")
                            if notation is None:
                                notation = ET.SubElement(element, "notations")
                            tech = ET.SubElement(notation, "technical")
                            ET.SubElement(tech, "string").text = str(chosen["string"])
                            ET.SubElement(tech, "fret").text = str(chosen["fret"])
                    if element.find("chord") is None:
                        cursor += int(element.findtext("duration", "0"))/divisions
            cursor = max(cursor, measure_start)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _write_pitch(parent, pitch, prefix=""):
    steps = ["C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B"]
    ET.SubElement(parent, prefix+"step").text = steps[pitch % 12]
    if pitch % 12 in {1, 3, 6, 8, 10}:
        ET.SubElement(parent, prefix+"alter").text = "1"
    ET.SubElement(parent, prefix+"octave").text = str(pitch//12-1)


def _read_pitch(element):
    return (int(element.findtext("octave"))+1)*12 + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[element.findtext("step")] + int(element.findtext("alter", "0"))


def render_pdf(xml, folder):
    executable = find_musescore()
    if not executable:
        raise RuntimeError("PDF出力にはMuseScore 4を導入し、STEMLINE_MUSESCOREに実行ファイルを指定してください")
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(xml).hexdigest()[:24]
    source, output = folder / f"{digest}.musicxml", folder / f"{digest}.pdf"
    if output.exists() and output.read_bytes().startswith(b"%PDF"):
        return output.read_bytes()
    source.write_bytes(xml)
    # Windows installations commonly ship only qwindows.dll, not the offscreen plugin.
    platform = "windows" if os.name == "nt" else "offscreen"
    # Minimal converter flags work across installed MuseScore 4 builds; some reject -c/-s.
    process = subprocess.Popen([executable, "-o", str(output), str(source)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        env={**os.environ, "QT_QPA_PLATFORM": platform, "MU_QT_QPA_PLATFORM": platform,
             "QT_QUICK_BACKEND": "software", "QT_OPENGL": "software"})
    try:
        process.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        process.kill(); process.communicate()
        raise RuntimeError("楽譜PDFの作成がタイムアウトしました") from None
    if not output.exists() or not output.read_bytes().startswith(b"%PDF"):
        raise RuntimeError("MuseScoreで楽譜を出力できません。MusicXMLを取得して内容を確認してください")
    return output.read_bytes()
