from typing import Literal

from pydantic import BaseModel, Field, model_validator

from server.music import PROGRAMS


def experts_cover(instruments):
    """Whether an expert model exists for the chosen instruments (none chosen means all)."""
    from server.experts import GROUPS
    return not instruments or any(set(instruments) & set(group) for group in GROUPS.values())


def needs_stems(options):
    task = options.get("task", "midi")
    return (task == "karaoke" or (task in {"midi", "both"} and
             (options.get("mode", "separated") != "direct" or options.get("experts") == "only" or options.get("specialists") or options.get("auto_select") or options.get("refine_other")))
            or (task in {"lyrics", "both"} and options.get("lyrics_source") == "vocals"))


class Options(BaseModel):
    model: Literal["small", "medium", "large"] = "small"
    device: Literal["auto", "cpu", "cuda"] = "auto"
    mode: Literal["separated", "direct", "compare"] = "separated"
    instruments: list[str] = Field(default_factory=list, max_length=35)
    start: float = Field(default=0, ge=0, le=86400, allow_inf_nan=False)
    duration: float = Field(default=60, ge=.1, le=1200, allow_inf_nan=False)
    backend: Literal["local", "runpod", "http"] = "local"
    remote_consent: bool = False
    task: Literal["midi", "lyrics", "both", "karaoke"] = "midi"
    lyrics_mode: Literal["extract", "align"] = "extract"
    lyrics_text: str = Field(default="", max_length=20000)
    lyrics_language: Literal["auto", "ja", "en", "ko", "zh", "fr", "de", "es", "it", "pt"] = "auto"
    lyrics_model: Literal["tiny", "base", "small", "medium", "large-v3"] = "small"
    lyrics_source: Literal["original", "vocals"] = "original"
    lyrics_quality: Literal["standard", "quality"] = "standard"
    karaoke_lookup: bool = False
    pitch_backend: Literal["yin", "rmvpe"] = "yin"
    karaoke_separation_model: Literal["htdemucs", "htdemucs_ft"] = "htdemucs"
    separation_quality: Literal["fast", "standard", "quality"] = "standard"
    refine_other: bool = False
    accompaniment_auto: bool = True
    skip_silence: bool = True
    silence_db: float = Field(default=-80, ge=-120, le=-40, allow_inf_nan=False)
    specialists: bool = False
    auto_select: bool = False
    experts: Literal["auto", "off", "only"] = "auto"
    memory_safe: bool = True
    use_cache: bool = True
    chunk_seconds: Literal[0, 30, 60] = 0
    remote_hourly_usd: float = Field(default=0, ge=0, le=100, allow_inf_nan=False)
    remote_estimated_seconds: int = Field(default=300, ge=1, le=3600)
    remote_max_seconds: int = Field(default=3600, ge=60, le=3600)

    @model_validator(mode="after")
    def valid(self):
        if self.task == "karaoke" and self.backend != "local":
            raise ValueError("カラオケ制作はローカル処理を選択してください")
        if set(self.instruments) - set(PROGRAMS):
            raise ValueError("楽器を確認してください")
        if self.experts == "only" and self.task in {"midi", "both"}:
            if self.backend != "local":
                raise ValueError("「専門モデルだけで採譜」はローカル処理でのみ使えます")
            if not experts_cover(self.instruments):
                raise ValueError("「専門モデルだけで採譜」ではドラムかベースを選択してください")
        if self.task in {"lyrics", "both", "karaoke"} and self.lyrics_mode == "align":
            if not self.lyrics_text.strip() or self.lyrics_language == "auto":
                raise ValueError("歌詞の同期には入力歌詞と言語指定が必要です")
        else:
            self.lyrics_text = ""
        return self
