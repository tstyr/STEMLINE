"""Render MIDI on the processing PC, with one native plugin chain in memory."""
import argparse
import gc
import json
from pathlib import Path
import zipfile

import numpy as np
import soundfile as sf

from server.music import program_for
from server.tone_worker import SR, VSTChain, write_json

FORMATS = {"wav": ("WAV", "PCM_24"), "flac": ("FLAC", "PCM_24"), "mp3": ("MP3", None)}
TAIL = 1.5


def render_track(track, duration):
    if track.get("profile"):
        from server.tone import Profile
        chain = VSTChain(Profile.model_validate(track["profile"]))
        return chain.render([], track["notes"], duration)

    import dawdreamer as daw

    engine = daw.RenderEngine(SR, 512)
    instrument = engine.make_plugin_processor("instrument", track["plugin"])
    if track.get("state") and instrument.load_state(track["state"]) is False:
        raise ValueError("音源プリセットを読み込めませんでした")
    if track["general_midi"]:
        program = program_for(track["instrument"])
        instrument.set_parameter(0, 1.0 if program == 128 else 0.0)
        instrument.set_parameter(1, 0.0 if program == 128 else program/127)
    graph = [(instrument, [])]
    if track.get("amp"):
        amp = engine.make_plugin_processor("amp", track["amp"])
        if track.get("amp_state") and amp.load_state(track["amp_state"]) is False:
            raise ValueError("アンププリセットを読み込めませんでした")
        graph.append((amp, ["instrument"]))
    if engine.load_graph(graph) is False:
        raise ValueError("VSTの接続に失敗しました")
    for note in track["notes"]:
        instrument.add_midi_note(note["pitch"], note["velocity"], note["start"], note["end"]-note["start"])
    if engine.render(duration) is False:
        raise ValueError("VSTの書き出しに失敗しました")
    return np.asarray(engine.get_audio(), dtype=np.float32)


def render(folder, renderer=render_track):
    request = json.loads((folder/"request.json").read_bytes())
    frames = round((request["duration"]+TAIL)*SR)
    duration = frames/SR
    tracks = request["tracks"]
    names = []
    with zipfile.ZipFile(folder/"audio.tmp", "w", allowZip64=True) as archive:
        for index, track in enumerate(tracks, 1):
            part = track["instrument"]
            write_json(folder/"progress.json", {"completed_tracks": index-1, "total_tracks": len(tracks), "current_track": part})
            audio = renderer(track, duration)
            if audio.ndim != 2 or audio.shape[0] not in (1, 2):
                raise ValueError(f"{part} のVST出力チャンネル数が不正です")
            if not frames-2 <= audio.shape[1]:
                raise ValueError(f"{part} のVST出力が短すぎます")
            audio = audio[:, :frames]
            if audio.shape[1] < frames:
                audio = np.pad(audio, ((0, 0), (0, frames-audio.shape[1])))
            peak = max(float(np.max(audio)), -float(np.min(audio)))
            if not np.isfinite(peak) or peak < 1e-7:
                raise ValueError(f"{part} のVST出力が無音、または不正です")
            gain = min(1, .93/peak)
            for extension in request["formats"]:
                name = f"{part}.{extension}"
                audio_format, subtype = FORMATS[extension]
                temporary = folder/"track.tmp"
                with sf.SoundFile(temporary, mode="w", samplerate=SR, channels=audio.shape[0],
                                  format=audio_format, subtype=subtype) as output:
                    for start in range(0, frames, SR):
                        output.write(audio[:, start:start+SR].T*gain)
                archive.write(temporary, name)
                temporary.unlink()
                names.append(name)
            del audio
            gc.collect()
    (folder/"audio.tmp").replace(folder/"audio.zip")
    write_json(folder/"progress.json", {"completed_tracks": len(tracks), "total_tracks": len(tracks), "current_track": None})
    write_json(folder/"result.json", {"files": names, "sample_rate": SR, "duration": duration})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder)
