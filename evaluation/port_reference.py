"""Reference output of the Python note engine in the format of `stemline check`.

    python evaluation/port_reference.py run --model X.safetensors --audio clip.wav --out DIR
    python evaluation/port_reference.py compare DIR_A DIR_B

Used while the engine moves to Rust; it needs the previous engine environment.
"""
import argparse
import json
import time
from pathlib import Path


def run(args):
    import torch
    from muscriptor import transcription_model as upstream
    from muscriptor.events import NoteEndEvent

    start = time.time()
    model = upstream.TranscriptionModel.load_model(args.model, device=args.device, dtype=args.dtype)
    print(json.dumps({"device": args.device, "dtype": args.dtype, "torch": torch.__version__, "load_seconds": time.time()-start}))
    lm, history = model._model, []
    generate = lm.generate

    def recorded(*positional, **named):
        if args.limit:
            named["max_gen_len"] = args.limit
        history.append([])
        for token in generate(*positional, **named):
            history[-1].append(int(token[0]))
            yield token
    lm.generate = recorded
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for case in args.cases.split(";"):
        name, _, names = case.partition(":")
        history.clear()
        start = time.time()
        notes = []
        for event in model.transcribe(args.audio, instruments=[n for n in names.split(",") if n] or None, batch_size=1):
            if isinstance(event, NoteEndEvent):
                first = event.start_event
                onset = max(0, first.start_time)
                notes.append([first.instrument, first.pitch, round(onset, 4), round(max(onset+.01, event.end_time), 4)])
        seconds = time.time()-start
        (Path(args.out)/f"{name}.json").write_text(json.dumps({"tokens": history, "notes": notes, "seconds": seconds}))
        print(json.dumps({"case": name, "chunks": len(history), "tokens": sum(map(len, history)), "notes": len(notes), "seconds": seconds}))


def compare(args):
    for path in sorted(Path(args.first).glob("*.json")):
        a, b = (json.loads((Path(folder)/path.name).read_text()) for folder in (args.first, args.second))
        same = sum(x == y for x, y in zip(a["tokens"], b["tokens"]))
        left, right = ([tuple(n) for n in side["notes"]] for side in (a, b))
        exact, rest = 0, list(right)
        for note in left:
            if note in rest:
                rest.remove(note)
                exact += 1
        # Notes with the same instrument and pitch whose onset differs by at most 50 ms.
        matched, free = 0, list(right)
        for note in left:
            close = [n for n in free if n[:2] == note[:2] and abs(n[2]-note[2]) <= .05]
            if close:
                free.remove(min(close, key=lambda n: abs(n[2]-note[2])))
                matched += 1
        print(json.dumps({"case": path.stem, "identical_chunks": f"{same}/{len(a['tokens'])}", "notes": [len(left), len(right)],
                          "exact": exact, "f1_50ms": round(2*matched/max(1, len(left)+len(right)), 4), "seconds": [round(a["seconds"], 1), round(b["seconds"], 1)]}))


parser = argparse.ArgumentParser(description=__doc__)
commands = parser.add_subparsers(dest="command", required=True)
sub = commands.add_parser("run")
for name in ("model", "audio", "out"):
    sub.add_argument("--"+name, required=True)
sub.add_argument("--device", default="cuda")
sub.add_argument("--dtype", default="float16")
sub.add_argument("--cases", default="all:")
sub.add_argument("--limit", type=int)
sub.set_defaults(call=run)
sub = commands.add_parser("compare")
sub.add_argument("first")
sub.add_argument("second")
sub.set_defaults(call=compare)
if __name__ == "__main__":
    arguments = parser.parse_args()
    arguments.call(arguments)
