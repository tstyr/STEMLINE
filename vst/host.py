"""Loads VST plugins for STEMLINE, which starts this file as a process of its own.

This is the only part of the program in Python, because DawDreamer is a Python module.  It
decides nothing: every line of standard input is one call, `[name, arguments...]`, and the
answer is one line, `{"value": ...}` or `{"error": ...}`.  Audio follows its line as 32 bit
floats, channel by channel.  Closing the input ends the process.

To prepare the sound of a plugin by hand:
    python vst/host.py --inspect <plugin> [--edit] [--save-state <file>]
"""
import argparse
import json
import os
import sys
import threading
from pathlib import Path

RATE = 44100


class Host:
    def __init__(self):
        import dawdreamer
        self.module = dawdreamer
        self.engine = None
        self.plugins = []

    def engine_new(self, block):
        self.engine = self.module.RenderEngine(RATE, block)

    def add(self, path):
        self.plugins.append(self.engine.make_plugin_processor(f"plugin_{len(self.plugins)}", path))

    def load(self, plugin, path):
        return self.plugins[plugin].load_state(path)

    def save(self, plugin, path):
        return self.plugins[plugin].save_state(path)

    def describe(self, plugin):
        """Index, displayed name and name for the host of every parameter."""
        plugin = self.plugins[plugin]
        return [[p["index"], p["name"], plugin.get_parameter_name(p["index"])] for p in plugin.get_parameters_description()]

    def values(self, plugin):
        plugin = self.plugins[plugin]
        return [[int(index), plugin.get_parameter_name(index), float(value)] for index, value in plugin.get_patch()]

    def set(self, plugin, index, value):
        return self.plugins[plugin].set_parameter(index, value)

    def connect(self):
        """Every plugin processes the output of the one before."""
        return self.engine.load_graph([(plugin, [before.get_name()] if before else [])
                                       for before, plugin in zip([None, *self.plugins], self.plugins)])

    def clear(self):
        self.plugins[0].clear_midi()

    def note(self, pitch, velocity, start, length):
        self.plugins[0].add_midi_note(pitch, velocity, start, length)

    def midi(self, path):
        self.plugins[0].load_midi(path, clear_previous=True, beats=False, all_events=True)

    def render(self, seconds):
        return self.engine.render(seconds)

    def audio(self):
        return self.engine.get_audio().astype("float32")


def end():
    # Plugins may crash while they are unloaded.  This skips that, on Windows as well.
    os.kill(os.getpid(), 9)


def serve():
    answers = os.fdopen(os.dup(1), "wb")
    # Plugins print to the standard output, too.
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    calls = []
    ready = threading.Condition()

    def read():
        for line in sys.stdin.buffer:
            with ready:
                calls.append(json.loads(line))
                ready.notify()
        end()

    host = Host()
    threading.Thread(target=read, daemon=True).start()
    while True:
        with ready:
            ready.wait_for(lambda: calls)
            name, *arguments = calls.pop(0)
        sound = b""
        try:
            value = getattr(host, name)(*arguments)
            if name == "audio":
                value, sound = value.shape, value.tobytes()
            answer = {"value": value}
        except Exception as error:
            answer = {"error": f"{type(error).__name__}: {error}"}
        answers.write(json.dumps(answer).encode()+b"\n"+sound)
        answers.flush()


def main():
    parser = argparse.ArgumentParser(description="VST host of STEMLINE")
    parser.add_argument("--probe", action="store_true", help="only check that DawDreamer works")
    parser.add_argument("--inspect", type=Path, metavar="PLUGIN", help="print the parameters of a plugin")
    parser.add_argument("--edit", action="store_true", help="open its window first")
    parser.add_argument("--save-state", type=Path, metavar="FILE", help="save its sound")
    args = parser.parse_args()
    if args.probe:
        import dawdreamer  # noqa: F401
        print(json.dumps({"dawdreamer": True}))
    elif args.inspect:
        if not args.inspect.is_absolute():
            parser.error("--inspectにはプラグインの絶対パスを指定してください")
        import dawdreamer
        engine = dawdreamer.RenderEngine(RATE, 256)
        plugin = engine.make_plugin_processor("inspect", str(args.inspect))
        if args.edit:
            plugin.open_editor()
        if args.save_state:
            plugin.save_state(str(args.save_state.resolve()))
        print(json.dumps(plugin.get_parameters_description(), ensure_ascii=False, indent=2))
    else:
        serve()


if __name__ == "__main__":
    main()
