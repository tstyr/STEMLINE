"""Render MIDI on the processing PC, with one native plugin chain in memory."""
import argparse
from functools import partial
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import zipfile

import numpy as np
import soundfile as sf

from server.music import program_for
from server.performance_mix import blend_gain, expressive_notes, reference_levels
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
    note_map = track.get("note_map", {}) if track["instrument"] == "drums" else {}
    for note in track["notes"]:
        pitch = note_map.get(str(note["pitch"]), note["pitch"])
        instrument.add_midi_note(pitch, note["velocity"], note["start"], note["end"]-note["start"])
    if engine.render(duration) is False:
        raise ValueError("VSTの書き出しに失敗しました")
    return np.asarray(engine.get_audio(), dtype=np.float32)


def render_isolated(folder, track, duration):
    """Some VSTs fail during native teardown on Windows. Render in a fresh host."""
    request = folder/"isolated-track.json"
    output = folder/"isolated-track.wav"
    write_json(request, {"track": track, "duration": duration})
    process = subprocess.Popen([sys.executable, "-m", "server.audio_export_worker", "--track", str(folder)],
                               stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    try:
        if process.wait() != 0:
            raise RuntimeError(f"{track['instrument']} のVSTを実行できませんでした")
        return sf.read(output, dtype="float32", always_2d=True)[0].T
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdin.close()
        request.unlink(missing_ok=True)
        output.unlink(missing_ok=True)


def render_child(folder):
    def finish(code):
        if os.name == "nt":
            import ctypes
            # ExitProcess may re-enter the plugin through Windows DLL detach.
            ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), code)
        os._exit(code)

    def watch_parent():
        sys.stdin.buffer.read(1)
        finish(1)

    threading.Thread(target=watch_parent, daemon=True).start()
    request = json.loads((folder/"isolated-track.json").read_bytes())
    audio = render_track(request["track"], request["duration"])
    sf.write(folder/"isolated-track.wav", audio.T, SR, subtype="FLOAT")
    # Audio is closed and complete. Skip plugin DLL global destructors.
    finish(0)


def add_audio(archive, temporary, name, formats, blocks, channels, gain):
    files = []
    for extension in formats:
        filename = f"{name}.{extension}"
        audio_format, subtype = FORMATS[extension]
        with sf.SoundFile(temporary, mode="w", samplerate=SR, channels=channels,
                          format=audio_format, subtype=subtype) as output:
            for block in blocks():
                output.write(block*gain)
        archive.write(temporary, filename)
        temporary.unlink()
        files.append(filename)
    return files


def vocal_blocks(path, song_frames, frames):
    with sf.SoundFile(path) as source:
        if (source.samplerate != SR or source.channels not in (1, 2)
                or abs(source.frames-song_frames) > 2):
            raise ValueError("分離ボーカルと採譜結果の長さが一致しません")
        for start in range(0, frames, SR):
            length = min(SR, frames-start)
            audio = source.read(min(length, max(0, song_frames-start)), dtype="float32", always_2d=True)
            if not np.isfinite(audio).all():
                raise ValueError("分離ボーカルに不正なサンプルがあります")
            if source.channels == 1:
                audio = np.repeat(audio, 2, axis=1)
            yield np.pad(audio, ((0, length-len(audio)), (0, 0)))


def mix_blocks(file):
    return sf.blocks(file, blocksize=SR, dtype="float32", always_2d=True)


def add_to_mix(path, audio, gain):
    with sf.SoundFile(path, mode="r+") as mix:
        for start in range(0, audio.shape[1], SR):
            part = audio[:, start:start+SR].T
            mix.seek(start)
            combined = mix.read(len(part), dtype="float32", always_2d=True) + part*gain
            mix.seek(start)
            mix.write(combined)


def render(folder, renderer=render_track):
    request = json.loads((folder/"request.json").read_bytes())
    frames = round((request["duration"]+TAIL)*SR)
    duration = frames/SR
    tracks = request["tracks"]
    levels = reference_levels(tracks, SR)
    formats = request["formats"]
    vocals = request.get("vocals")
    temporary = folder/"track.tmp"
    mix = folder/"mix-work.wav"
    names = []
    with zipfile.ZipFile(folder/"audio.tmp", "w", allowZip64=True) as archive:
        if vocals:
            song_frames = round(request["duration"]*SR)
            blocks = partial(vocal_blocks, vocals, song_frames, frames)
            with sf.SoundFile(mix, mode="w", samplerate=SR, channels=2, subtype="FLOAT") as storage:
                for block in blocks():
                    storage.write(block)
            peak = max(float(np.max(np.abs(block))) for block in mix_blocks(mix))
            names.extend(add_audio(archive, temporary, "vocals", formats, blocks, 2, min(1, .93/max(peak, 1e-7))))
        for index, track in enumerate(tracks, 1):
            part = track["instrument"]
            write_json(folder/"progress.json", {"completed_tracks": index-1, "total_tracks": len(tracks), "current_track": part})
            track = {**track, "notes": expressive_notes(track, SR)} if track.get("reference") else track
            windows_sfizz = os.name == "nt" and Path(track.get("plugin", "")).name.lower() == "sfizz.vst3"
            audio = render_isolated(folder, track, duration) if windows_sfizz else renderer(track, duration)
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
            gain = blend_gain(audio, levels.get(part), peak, SR)
            def blocks():
                return (audio[:, start:start+SR].T for start in range(0, frames, SR))

            names.extend(add_audio(archive, temporary, part, formats, blocks, audio.shape[0], gain))
            if vocals:
                add_to_mix(mix, audio, gain)
            del audio
            gc.collect()
        if vocals:
            write_json(folder/"progress.json", {"phase": "mix", "completed_tracks": len(tracks), "current_track": None})
            peak = max(float(np.max(np.abs(block))) for block in mix_blocks(mix))
            names.extend(add_audio(archive, temporary, "mix", formats, partial(mix_blocks, mix), 2,
                                   min(1, .93/max(peak, 1e-7))))
            mix.unlink()
    (folder/"audio.tmp").replace(folder/"audio.zip")
    write_json(folder/"progress.json", {"completed_tracks": len(tracks), "total_tracks": len(tracks), "current_track": None})
    write_json(folder/"result.json", {"files": names, "sample_rate": SR, "duration": duration})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--track", action="store_true")
    args = parser.parse_args()
    (render_child if args.track else render)(args.folder)
