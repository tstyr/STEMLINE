"""Stands in for DawDreamer in tests: a synthesizer, and an effect for plugins called "amp"."""
import json
from pathlib import Path

import numpy as np

# Displayed names, and names for the host.  Real plugins have changing and repeated ones, too.
PARAMETERS = [("Tone", "Tone"), ("Width", "Width"), ("FX -", "FX Param 1"), ("Mix", "Mix"), ("Mix", "Mix"), ("MIDI CC 1", "MIDI CC 1")]


class Plugin:
    def __init__(self, name, path):
        self.name, self.effect = name, "amp" in Path(path).name
        self.values = [0.5, 0.0, 0.25, 0.5, 0.5, 0.0]
        self.clear_midi()

    def get_name(self):
        return self.name

    def load_state(self, path):
        content = Path(path).read_text()
        if content == "broken":
            return False
        self.values[:] = json.loads(content)

    def save_state(self, path):
        # Like some real plugins, this forgets a value that the host has set.
        Path(path).write_text(json.dumps([self.values[0], 0.0, *self.values[2:]]), newline="\n")

    def get_parameters_description(self):
        return [{"index": i, "name": shown, "isDiscrete": False} for i, (shown, _) in enumerate(PARAMETERS)]

    def get_parameter_name(self, index):
        return PARAMETERS[index][1]

    def get_patch(self):
        return list(enumerate(self.values))

    def set_parameter(self, index, value):
        self.values[index] = value

    def clear_midi(self):
        self.notes, self.bends, self.controls = [], [(0.0, 0.0)], [(0.0, 0.0)]

    def add_midi_note(self, pitch, velocity, start, length):
        assert isinstance(pitch, int) and isinstance(velocity, int) and length > 0
        self.notes.append((pitch, velocity, start, length, 0))

    def load_midi(self, path, clear_previous=True, beats=False, all_events=True):
        assert clear_previous and not beats and all_events
        self.clear_midi()
        data, at = Path(path).read_bytes(), 14
        while at < len(data):
            end, at, tick, status, sounding = at+8+int.from_bytes(data[at+4:at+8], "big"), at+8, 0, 0, {}

            def number():
                nonlocal at
                value = 0
                while True:
                    value, at = value << 7 | data[at] & 127, at+1
                    if data[at-1] < 128:
                        return value

            while at < end:
                tick += number()
                if data[at] >= 128:
                    status, at = data[at], at+1
                if status == 255:
                    kind, at = data[at], at+1
                    size = number()
                    assert kind != 81 or data[at:at+size] == b"\x07\xa1\x20", "120 beats per minute"
                    at += size
                    continue
                kind, channel, time = status >> 4, status & 15, tick/960
                assert kind != 12, "a program would replace the sound"
                first, second = data[at], data[at+1]
                at += 2
                if kind == 9:
                    sounding[first] = (second, time)
                elif kind == 8:
                    velocity, start = sounding.pop(first)
                    self.notes.append((first, velocity, start, time-start, channel))
                elif kind == 14:
                    self.bends.append((time, ((second << 7 | first)-8192)/8192))
                else:
                    self.controls.append((time, (first+second)/254))

    def play(self, sound, count, rate):
        tone, width, drive = self.values[:3]
        if self.effect:
            return np.tanh(sound*(1+8*drive))*(0.5+tone)
        curve = np.arange(count)/rate
        bend = np.interp(curve, *zip(*self.bends))
        control = np.interp(curve, *zip(*self.controls))
        out = np.zeros((2, count))
        for pitch, velocity, start, length, channel in self.notes:
            a, b = round(start*rate), min(count, round((start+length)*rate))
            t = np.arange(b-a)/rate
            phase = 2*np.pi*440/rate*np.cumsum(2**((pitch-69+2*bend[a:b])/12))
            wave = sum(np.sin(phase*k)*tone**(k-1) for k in range(1, 7))*np.exp(-3*t)*velocity/500
            wave *= (1-control[a:b]/2)*np.minimum(1, (len(t)-np.arange(len(t)))/200)
            out[:, a:b] += [wave, wave*(1-width)*(1-channel/40)]
        return out


class RenderEngine:
    def __init__(self, rate, block):
        self.rate, self.plugins = rate, {}

    def make_plugin_processor(self, name, path):
        assert Path(path).is_file()
        self.plugins[name] = Plugin(name, path)
        return self.plugins[name]

    def load_graph(self, graph):
        assert [name for _, inputs in graph for name in inputs] == [plugin.name for plugin, _ in graph][:-1]
        self.graph = [plugin for plugin, _ in graph]
        return True

    def render(self, seconds):
        self.sound = None
        for plugin in self.graph:
            self.sound = plugin.play(self.sound, int(seconds*self.rate), self.rate)
        return True

    def get_audio(self):
        return self.sound.astype("float32")
