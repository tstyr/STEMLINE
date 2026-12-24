"""Canonical note format and MIDI export. Times are seconds, programs are zero-based."""
import io
import re
import json
from collections import defaultdict

import mido
from pydantic import BaseModel, Field, model_validator, model_serializer
from server.articulations import Articulation, STRINGS, BASSES

# Representative GM programs match MuScriptor's MT3_FULL_PLUS groups.
PROGRAMS = dict(zip(
    ["acoustic_piano", "electric_piano", "chromatic_percussion", "organ",
     "acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar",
     "acoustic_bass", "electric_bass", "violin", "viola", "cello", "contrabass",
     "orchestral_harp", "timpani", "string_ensemble", "synth_strings", "voice",
     "orchestra_hit", "trumpet", "trombone", "tuba", "french_horn", "brass_section",
     "soprano_and_alto_sax", "tenor_sax", "baritone_sax", "oboe", "english_horn",
     "bassoon", "clarinet", "flutes", "synth_lead", "synth_pad", "drums"],
    [0, 2, 8, 16, 24, 26, 29, 32, 33, 40, 41, 42, 43, 46, 47, 48, 50, 52,
     55, 56, 57, 58, 60, 61, 64, 66, 67, 68, 69, 70, 71, 72, 80, 88, 128]
))
LABELS = {
    "voice": "ボーカル", "drums": "ドラム", "acoustic_piano": "ピアノ",
    "electric_piano": "エレピ", "acoustic_guitar": "アコースティックギター",
    "clean_electric_guitar": "クリーンギター", "distorted_electric_guitar": "歪みギター",
    "acoustic_bass": "ウッドベース", "electric_bass": "ベース",
    "string_ensemble": "ストリングス", "synth_lead": "シンセリード", "synth_pad": "パッド"
}


def program_for(instrument: str) -> int:
    if instrument in PROGRAMS:
        return PROGRAMS[instrument]
    if re.fullmatch(r"program_\d{1,3}", instrument):
        program = int(instrument.split("_")[1])
        if 0 <= program <= 127:
            return program
    raise ValueError("未対応の楽器です")


class Note(BaseModel):
    instrument: str
    pitch: int = Field(ge=0, le=127)
    start: float = Field(ge=0, le=1200, allow_inf_nan=False)
    end: float = Field(gt=0, le=1201, allow_inf_nan=False)
    velocity: int = Field(default=80, ge=1, le=127)
    articulation: Articulation | None = None

    @model_validator(mode="after")
    def valid(self):
        program_for(self.instrument)
        if self.end <= self.start:
            raise ValueError("終了時刻は開始時刻より後にしてください")
        if self.articulation:
            if self.instrument not in STRINGS:
                raise ValueError("奏法はギター・ベースのノートに指定してください")
            if self.articulation.kind in {"slap", "pop"} and self.instrument not in BASSES:
                raise ValueError("スラップ・ポップはベース専用です")
            if self.articulation.kind == "slide" and not 0 < abs(self.articulation.target_pitch-self.pitch) <= 24:
                raise ValueError("スライドの到達音高は元の音から1〜24半音にしてください")
        return self

    @model_serializer(mode="wrap")
    def compact(self, handler):
        value = handler(self)
        if self.articulation is None:
            value.pop("articulation", None)
        else:
            value["articulation"] = self.articulation.model_dump(exclude_defaults=True)
        return value


def midi_bytes(notes: list[dict], bpm: float = 120, lyrics: list[dict] | None = None, timeline=None) -> bytes:
    """Use a separate MIDI port per instrument to support >15 pitched tracks."""
    mid = mido.MidiFile(type=1, ticks_per_beat=480, charset="utf8")
    from server.timeline import BeatMap
    mapping = BeatMap(timeline or {"bpm": bpm})
    tempo = mido.bpm2tempo(mapping.bpms[0])
    meta = mido.MidiTrack()
    meta_events = [(0, mido.MetaMessage("time_signature", numerator=mapping.timeline.numerator, denominator=mapping.timeline.denominator))]
    for time, value in zip(mapping.times, mapping.bpms):
        meta_events.append((round(mapping.to_beats(time)*480), mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(value))))
    meta_events.append((round(mapping.to_beats(mapping.timeline.first_downbeat)*480), mido.MetaMessage("marker", text="first_downbeat")))
    previous = 0
    for tick, message in sorted(meta_events, key=lambda item: item[0]):
        message.time = tick-previous
        meta.append(message)
        previous = tick
    mid.tracks.append(meta)
    if lyrics:
        track = mido.MidiTrack([mido.MetaMessage("track_name", name="lyrics", time=0)])
        previous = 0
        for line in sorted(lyrics, key=lambda item: item["start"]):
            tick = round(mapping.to_beats(line["start"])*480)
            track.append(mido.MetaMessage("lyrics", text=line["text"], time=max(0, tick - previous)))
            previous = tick
        mid.tracks.append(track)
    groups = defaultdict(list)
    for item in notes:
        n = Note.model_validate(item)
        groups[n.instrument].append(n)
    melodic = 0
    for instrument, group in sorted(groups.items()):
        drum = instrument == "drums"
        port = 0 if drum else melodic // 15
        channel = 9 if drum else [c for c in range(16) if c != 9][melodic % 15]
        melodic += int(not drum)
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=instrument, time=0))
        track.append(mido.MetaMessage("midi_port", port=port, time=0))
        if not drum:
            track.append(mido.Message("program_change", channel=channel, program=program_for(instrument), time=0))
        # Merge overlaps of identical pitches; most MIDI players cannot represent these reliably.
        by_pitch = defaultdict(list)
        for n in group:
            by_pitch[n.pitch].append(n)
        events = []
        annotations = []
        for pitch, seq in by_pitch.items():
            seq.sort(key=lambda n: n.start)
            for i, n in enumerate(seq):
                end = min(n.end, seq[i + 1].start) if i + 1 < len(seq) else n.end
                if end <= n.start:
                    continue
                start_tick = round(mapping.to_beats(n.start)*480)
                end_tick = max(start_tick + 1, round(mapping.to_beats(end)*480))
                events += [(start_tick, 1, pitch, n.velocity), (end_tick, 0, pitch, 0)]
                if n.articulation:
                    annotations.append((start_tick, mido.MetaMessage("text", text="STEMLINE_ARTICULATION:"+json.dumps(
                        {"pitch": pitch, "articulation": n.articulation.model_dump(exclude_defaults=True)}, ensure_ascii=True))))
        previous = 0
        messages = [(tick, on, mido.Message("note_on" if on else "note_off", channel=channel,
                                           note=pitch, velocity=velocity)) for tick,on,pitch,velocity in sorted(events)]
        messages.extend((tick,-1,message) for tick,message in annotations)
        for tick, _, message in sorted(messages, key=lambda item:(item[0],item[1])):
            track.append(message.copy(time=tick-previous))
            previous = tick
        mid.tracks.append(track)
    output = io.BytesIO()
    mid.save(file=output)
    return output.getvalue()
