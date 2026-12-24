"""Content-addressed, versioned stage cache shared across local jobs."""
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


STAGE_FILES = {
    "stems": ("separation.py", "resources.py"),
    "transcription": ("engine.py", "checkpoint.py", "activity.py", "resources.py"),
    "specialist": ("specialists.py", "activity.py"),
    "expert": ("experts.py", "drum_model.py", "note_model.py", "resources.py"),
    "selection": ("selection.py",),
    "lyrics": ("lyrics.py",),
}


def revision(stage=None):
    root = Path(__file__).parent
    names = STAGE_FILES[stage] if stage else sorted({name for files in STAGE_FILES.values() for name in files})
    return hashlib.sha256(b"stage-cache-v2" + b"".join((root/name).read_bytes() for name in names)).hexdigest()[:20]


def stage_family(stage):
    if stage in {"stems", "refined-stems"}:
        return "stems"
    if stage.startswith("specialist-"):
        return "specialist"
    if stage.startswith("expert-"):
        return "expert"
    if stage.startswith("selection"):
        return "selection"
    if stage == "lyrics":
        return "lyrics"
    return "transcription"


class Cache:
    def __init__(self, job_dir, enabled=True):
        self.job_dir = Path(job_dir)
        self.enabled = enabled
        data = Path(os.environ.get("STEMLINE_DATA", str(Path(__file__).resolve().parent.parent / ".data")))
        self.root = Path(os.environ.get("STEMLINE_CACHE_ROOT", str(data / "cache")))
        self.audio_hash = digest_file(self.job_dir / "audio.wav")
        self.revision = revision()
        self.revisions = {name: revision(name) for name in STAGE_FILES}
        self.hits = 0

    def key(self, stage, settings):
        payload = {"audio": self.audio_hash, "revision": self.revisions[stage_family(stage)], "stage": stage, "settings": settings}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def get(self, stage, settings):
        key = self.key(stage, settings)
        for path in (self.job_dir / "checkpoints" / (key+".json"), self.root / (key+".json")):
            if self.enabled and path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    self.hits += 1
                    return data
                except (OSError, ValueError):
                    pass
        return None

    def put(self, stage, settings, value):
        key = self.key(stage, settings)
        if not self.enabled:
            return value
        for folder in (self.job_dir / "checkpoints", self.root):
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / (key+".json")
            temporary = folder / (key+f".{os.getpid()}.tmp")
            temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
        return value

    def get_array(self, stage, settings):
        import numpy as np
        key = self.key(stage, settings)
        if not self.enabled:
            return None
        for folder in (self.job_dir/"checkpoints", self.root):
            path = folder/(key+".npz")
            if path.exists():
                try:
                    with np.load(path, allow_pickle=False) as data:
                        value = data["values"]
                    self.hits += 1
                    return value
                except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
                    pass
        return None

    def put_array(self, stage, settings, value):
        import numpy as np
        if not self.enabled:
            return
        key = self.key(stage, settings)
        for folder in (self.job_dir/"checkpoints", self.root):
            folder.mkdir(parents=True, exist_ok=True)
            path = folder/(key+".npz")
            temporary = folder/(key+f".{os.getpid()}.tmp")
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, values=np.asarray(value, dtype="float32"))
            temporary.replace(path)

    def restore_stems(self, settings, names=None, stage="stems"):
        path = self.root / self.key(stage, settings)
        manifest = path / "complete.json"
        if self.enabled and manifest.exists():
            try:
                files = json.loads(manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            expected = {f"stem_{name}.wav" for name in (names or ("vocals", "bass", "drums", "other"))}
            if isinstance(files, dict) and set(files) == expected and all((path / name).exists() and digest_file(path / name) == digest for name, digest in files.items()):
                for name in files:
                    shutil.copy2(path / name, self.job_dir / name)
                self.hits += 1
                return list(names or ("vocals", "bass", "drums", "other"))
        return None

    def save_stems(self, settings, names, stage="stems"):
        if self.enabled:
            path = self.root / self.key(stage, settings)
            path.mkdir(parents=True, exist_ok=True)
            files = {}
            for name in names:
                source = self.job_dir / f"stem_{name}.wav"
                temporary = path / (source.name+".tmp")
                shutil.copy2(source, temporary)
                temporary.replace(path / source.name)
                files[source.name] = digest_file(source)
            (path / "complete.json").write_text(json.dumps(files), encoding="utf-8")
