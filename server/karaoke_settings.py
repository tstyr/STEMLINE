"""Settings and audio identity shared by the web and isolated engine."""
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


COLOR = r"^#[0-9a-fA-F]{6}$"
STEMS = ("vocals", "bass", "drums", "other")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backing: Literal["auto", "sum", "subtract", "vst"] = "auto"
    backing_volume: float = Field(default=1, ge=0, le=2)
    vst_run: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    guide: float = Field(default=.30, ge=0, le=2)
    tone: Literal["soft", "sine", "triangle", "piano", "vst"] = "soft"
    vst_instrument: str = Field(default="acoustic_piano", max_length=50)
    octave: int = Field(default=0, ge=-2, le=2)
    vocals: float = Field(default=0, ge=0, le=2)
    pitch_motion: Literal["phrase", "scroll"] = "phrase"
    background_brightness: float = Field(default=.76, ge=.15, le=1)
    lyric_sung: str = Field(default="#174dbb", pattern=COLOR)
    furigana: bool = True
    window: float = Field(default=6, ge=2, le=12)
    accent: str = Field(default="#e5ba73", pattern=COLOR)
    background: str = Field(default="#111419", pattern=COLOR)
    background_mode: Literal["solid", "image", "video"] = "solid"
    lyric_color: str = Field(default="#f0f2f5", pattern=COLOR)
    font: Literal["gothic", "rounded", "serif"] = "gothic"
    font_size: int = Field(default=64, ge=24, le=86)
    show_pitch: bool = True
    show_lyrics: bool = True
    grid: bool = True
    height: Literal[720, 1080, 1440, 2160] = 1080
    fps: Literal[30, 60] = 60
    bitrate: int = Field(default=12000, ge=1000, le=60000)
    encoder: Literal["auto", "cpu"] = "auto"


def audio_key(directory, settings, notes, guide_state=None, vst_zip=None):
    options = {key: settings[key] for key in ("backing", "backing_volume", "guide", "tone", "octave", "vocals", "vst_run", "vst_instrument")}
    paths = [directory/"audio.wav", *(directory/f"stem_{name}.wav" for name in STEMS)]
    paths += [Path(path) for path in [guide_state, vst_zip] if path]
    files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.is_file()]
    payload = json.dumps([3, options, notes, files], ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:32]
