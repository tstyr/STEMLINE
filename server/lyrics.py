"""Timed lyric data, local extraction/alignment, and portable subtitle exports."""
import html
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class LyricWord(BaseModel):
    start: float = Field(ge=0, le=1201, allow_inf_nan=False)
    end: float = Field(ge=0, le=1201, allow_inf_nan=False)
    text: str = Field(max_length=1000)

    @model_validator(mode="after")
    def ordered(self):
        if self.end < self.start:
            raise ValueError("単語の終了時刻が開始より前です")
        return self


class LyricLine(BaseModel):
    start: float = Field(ge=0, le=1200, allow_inf_nan=False)
    end: float = Field(gt=0, le=1201, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=2000)
    ruby: str = Field(default="", max_length=500)
    words: list[LyricWord] = Field(default_factory=list, max_length=1000)
    word_timing: Literal["estimated", "manual", "none"] = "estimated"

    @model_validator(mode="after")
    def ordered(self):
        if self.end <= self.start:
            raise ValueError("歌詞の終了時刻は開始より後にしてください")
        if any(w.start < self.start - .05 or w.end > self.end + .05 for w in self.words):
            raise ValueError("単語時刻が行の範囲を超えています")
        return self


class Lyrics(BaseModel):
    mode: Literal["extract", "align", "demo"]
    language: str = Field(max_length=30)
    model: str = Field(max_length=100)
    source: Literal["original", "vocals", "demo"]
    segments: list[LyricLine] = Field(default_factory=list, max_length=10000)
    warnings: list[str] = Field(default_factory=list, max_length=20)
    edited: bool = False


def load_lyrics_model(size, device):
    import stable_whisper

    if size != "large-v3" or device != "cuda":
        return stable_whisper.load_model(size, device=device)

    import os
    import torch
    import whisper
    from stable_whisper.whisper_word_level.original_whisper import modify_model
    from server.cache import digest_file

    url = whisper._MODELS[size]
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache"))/"whisper"
    weights = root/f"{size}.pt"
    if not weights.is_file() or digest_file(weights) != url.split("/")[-2]:
        weights = Path(whisper._download(url, str(root), in_memory=False))
    checkpoint = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    # The regular loader briefly holds both the checkpoint and an FP32 model in RAM.
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        with torch.device(device):
            model = whisper.Whisper(whisper.ModelDimensions(**checkpoint["dims"]))
    finally:
        torch.set_default_dtype(dtype)
    for layer in model.modules():
        if isinstance(layer, torch.nn.LayerNorm):
            layer.float()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.set_alignment_heads(whisper._ALIGNMENT_HEADS[size])
    model.alignment_heads = model.alignment_heads.to(device)
    modify_model(model)
    return model.eval()


def extract(job_dir: Path, options: dict, device: str, emit):
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    source = options.get("lyrics_source", "original")
    filename = "stem_vocals.wav" if source == "vocals" else "audio.wav"
    audio, rate = sf.read(job_dir / filename, dtype="float32", always_2d=True)
    duration = len(audio) / rate
    mono = torch.from_numpy(audio.mean(axis=1).copy())
    if rate != 16000:
        mono = AF.resample(mono, rate, 16000)
    waveform = mono.numpy()
    size = options.get("lyrics_model", "small")
    emit(progress=.76, stage="歌詞モデルを読み込んでいます（初回はダウンロード）")
    model = load_lyrics_model(size, device)
    language = options.get("lyrics_language", "auto")
    mode = options.get("lyrics_mode", "extract")
    stage = "歌詞の同期" if mode == "align" else "歌詞の抽出・時刻付け"
    emit(progress=.80, stage=stage)

    def report_position(current, total):
        if total > 0:
            current = max(0, min(current, total))
            emit(progress=.80+.17*current/total, stage=f"{stage} · {current:.1f}/{total:.1f}秒")

    if mode == "align":
        if language == "auto":
            raise ValueError("入力歌詞の同期には言語を指定してください")
        result = model.align(waveform, options["lyrics_text"], language=language,
                             original_split=True, verbose=None, progress_callback=report_position)
    else:
        result = model.transcribe(waveform, language=None if language == "auto" else language,
                                  task="transcribe", condition_on_previous_text=False,
                                  word_timestamps=True, verbose=None, progress_callback=report_position)
    if result is None:
        raise RuntimeError("歌詞を音声に対応付けられませんでした。歌詞・区間・言語を確認してください。")
    raw = result.to_dict()
    lines = []
    for segment in raw.get("segments", []):
        start, end = max(0, float(segment["start"])), min(duration, float(segment["end"]))
        text = str(segment.get("text", "")).strip()
        if not text or end <= start:
            continue
        words = []
        for word in segment.get("words", []):
            ws, we = max(start, float(word["start"])), min(end, float(word["end"]))
            if we >= ws:
                words.append(dict(start=ws, end=we, text=str(word.get("word", ""))))
        lines.append(dict(start=start, end=end, text=text, words=words))
    return Lyrics(mode=mode, language=raw.get("language") or language, model=f"stable-ts/{size}", source=source,
                  segments=sorted(lines, key=lambda s: s["start"]), warnings=[
                      "歌唱・ハモリ・長い母音・伴奏により誤認識や時刻のずれが生じます。試聴して修正してください。",
                      "単語時刻は推定値です。音節・モーラ単位の正確な同期は保証しません。"
                  ]).model_dump()


def timestamp(seconds, separator="."):
    milliseconds = max(0, round(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{milliseconds:03}"


def export(lyrics: dict, format: str, offset=0.0):
    data = Lyrics.model_validate(lyrics).model_dump()
    for line in data["segments"]:
        line["start"] += offset
        line["end"] += offset
        for word in line["words"]:
            word["start"] += offset
            word["end"] += offset
    data.update(time_origin="original" if offset else "clip", offset_seconds=offset)
    lines = sorted(data["segments"], key=lambda line: line["start"])
    if format == "json":
        import json
        return json.dumps(data, ensure_ascii=False, indent=2)
    if format == "txt":
        return "\n".join(line["text"] for line in lines) + "\n"
    if format == "lrc":
        result = []
        for line in lines:
            centiseconds = max(0, round(line["start"] * 100))
            minutes, remainder = divmod(centiseconds, 6000)
            seconds, fraction = divmod(remainder, 100)
            text = line["text"].replace("\r", "").replace("\n", " ")
            result.append(f"[{minutes:02}:{seconds:02}.{fraction:02}]{text}")
        return "\n".join(result) + "\n"
    if format not in {"srt", "vtt"}:
        raise ValueError("未対応の歌詞形式です")
    blocks = ["WEBVTT\n"] if format == "vtt" else []
    for index, line in enumerate(lines, 1):
        text = html.escape(line["text"].replace("\r", "").replace("\n\n", "\n"), quote=False)
        separator = "," if format == "srt" else "."
        blocks.append(f"{index}\n{timestamp(line['start'], separator)} --> {timestamp(line['end'], separator)}\n{text}\n")
    return "\n".join(blocks)
