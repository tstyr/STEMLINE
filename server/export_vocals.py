"""Prepare a time-aligned vocal stem for an audio export that needs one."""
import argparse
import json
from pathlib import Path

from server.separation import separate, settings


def prepare(source, folder, destination):
    import torch

    def update(start, end, duration, index, total):
        interim = folder/"progress.tmp"
        interim.write_text(json.dumps({"phase": "vocals", "vocal_window": index, "vocal_windows": total}),
                           encoding="utf-8")
        interim.replace(folder/"progress.json")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    separate(folder, device, settings("fast"), on_window=update, source=source, vocals_only=True)
    (folder/"stem_vocals.wav").replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.folder, args.destination)
