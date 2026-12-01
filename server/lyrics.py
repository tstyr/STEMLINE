"""Timed lyric data, local extraction/alignment, and portable subtitle exports."""
import html
import math
from pathlib import Path
import re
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
    needs_review: bool = False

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


LRC_CUE = re.compile(r"\[(\d{1,4}):([0-5]\d)(?:[.:](\d{1,3}))?\]")
LRC_OFFSET = re.compile(r"^\s*\[offset\s*:\s*([+-]?\d{1,8})\s*\]\s*$", re.I | re.M)


def lrc_windows(text, duration, origin=0.):
    """Return clip-relative windows while preserving the LRC spelling and repetitions."""
    shift = LRC_OFFSET.search(text)
    offset = int(shift[1])/1000 if shift else 0.
    cues = {}
    for line in text.splitlines():
        line = line.lstrip("\ufeff ").rstrip()
        tags = []
        while match := LRC_CUE.match(line):
            tags.append(match.groups())
            line = line[match.end():].lstrip()
        for minutes, seconds, fraction in tags:
            fraction = fraction or ""
            time = max(0., 60*int(minutes)+int(seconds)+int(fraction or 0)/10**len(fraction)-offset)
            entries = cues.setdefault(round(time-origin, 3), [])
            if line and line not in entries:
                entries.append(line)
    if not cues:
        return None
    times = sorted(cues)
    windows = []
    for index, time in enumerate(times):
        if not cues[time] or not 0 <= time < duration:
            continue
        following = times[index+1] if index+1 < len(times) else duration
        # Adjacent windows share a boundary shortly before the next line.
        lead = min(.65, (time-times[index-1])*.25) if index else .65
        next_lead = min(.65, (following-time)*.25) if index+1 < len(times) else 0.
        start, end = max(0., time-lead), min(duration, following-next_lead, time+14)
        if end-start >= .08:
            windows.append({"start": start, "end": end, "text": " ".join(cues[time]), "cue": max(0., time)})
    return windows


def clip_words(words, start, end):
    clipped = []
    for word in words:
        left, right = max(start, float(word["start"])), min(end, float(word["end"]))
        text = str(word.get("word", ""))
        if right > left and text.strip():
            clipped.append({"start": left, "end": right, "text": text})
    return clipped


def weak_words(words):
    times = [w for w in words if float(w["end"]) > float(w["start"])+.005]
    probabilities = [float(w["probability"]) for w in times if w.get("probability") is not None]
    # The token score is a review hint, not a calibrated confidence percentage.
    return not times or (bool(probabilities) and sum(probabilities)/len(probabilities) < .49)


def suppress_empty_vocal_lines(waveform, lines):
    """Require energy evidence before keeping recognized text in a near-silent stem."""
    import numpy as np

    hop = 320  # 20 ms at 16 kHz
    used = len(waveform)//hop*hop
    if used < hop or not lines:
        return lines
    levels = np.sqrt(np.mean(np.square(waveform[:used].reshape(-1, hop), dtype=np.float64), axis=1))
    floor, active = np.percentile(levels, [20, 90])
    threshold = max(.00012, min(active*.13, max(active*.08, floor*3)))
    retained = []
    for line in lines:
        start = max(0, math.floor((line["start"]-.20)*50))
        end = min(len(levels), math.ceil((line["end"]+.20)*50))
        region = levels[start:end]
        # Micro-pauses and low-energy consonants are part of a sung phrase.
        if len(region) < 32 or np.percentile(region, 95) > threshold:
            retained.append(line)
    return retained


def align_anchored(model, waveform, windows, language, notify):
    seeds = [{key: window[key] for key in ("start", "end", "text")} for window in windows]
    aligned = model.align_words(waveform, seeds, language=language, normalize_text=False,
                                verbose=None, progress_callback=notify, regroup=False,
                                min_silence_dur=.20, nonspeech_error=.14)
    raw = aligned.to_dict() if aligned is not None else {}
    segments = raw.get("segments", [])
    if len(segments) != len(windows):
        # Keep the known text and approximate cues when the model omits lines.
        segments = [{} for _ in windows]
    output = []
    for window, segment in zip(windows, segments):
        words = segment.get("words", [])
        ws, we = window["start"], window["end"]
        usable = clip_words(words, ws, we)
        combined = "".join(word["text"] for word in usable)
        complete = "".join(combined.split()) == "".join(window["text"].split())
        if complete and not weak_words(words):
            start, end = usable[0]["start"], usable[-1]["end"]
            # Large jumps from an independent timing cue need review even with strong tokens.
            review = abs(start-window["cue"]) > 1.0
        else:
            start, end, usable, review = min(window["cue"], we-.05), we, [], True
        output.append(dict(start=max(ws, start), end=end, text=window["text"], words=usable,
                           needs_review=review, word_timing="estimated" if usable else "none"))
    return output


def decode(model, waveform, options, duration, notify):
    language = options.get("lyrics_language", "auto")
    mode = options.get("lyrics_mode", "extract")
    quality = options.get("lyrics_quality", "standard") == "quality"
    shared = {"verbose": None, "progress_callback": notify}
    anchored = False
    if mode == "align":
        if language == "auto":
            raise ValueError("入力歌詞の同期には言語を指定してください")
        text = options["lyrics_text"]
        windows = lrc_windows(text, duration, options.get("start", 0.))
        if windows is not None:
            if not windows:
                raise ValueError("LRCの時刻が解析区間に含まれていません")
            return align_anchored(model, waveform, windows, language, notify), language, True
        align_options = {"min_silence_dur": .22, "nonspeech_error": .14} if quality else {}
        result = model.align(waveform, text, language=language, original_split=True, **shared, **align_options)
    else:
        decoding = {"temperature": (0., .2, .4), "beam_size": 5, "best_of": 3, "patience": 1.,
                    "min_silence_dur": .25, "nonspeech_skip": 2.5} if quality else {}
        result = model.transcribe(waveform, language=None if language == "auto" else language,
                                  task="transcribe", condition_on_previous_text=False,
                                  word_timestamps=True, **shared, **decoding)
    if result is None:
        raise RuntimeError("歌詞を音声に対応付けられませんでした。歌詞・区間・言語を確認してください。")
    raw = result.to_dict()
    lines = []
    for segment in raw.get("segments", []):
        start, end = max(0, float(segment["start"])), min(duration, float(segment["end"]))
        text = str(segment.get("text", "")).strip()
        if not text or not math.isfinite(start+end) or end <= start:
            continue
        words = segment.get("words", [])
        usable = clip_words(words, start, end)
        lines.append(dict(start=start, end=end, text=text, words=usable, needs_review=weak_words(words),
                          word_timing="estimated" if usable else "none"))
    return lines, raw.get("language") or language, anchored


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
    mode = options.get("lyrics_mode", "extract")
    stage = "歌詞の同期" if mode == "align" else "歌詞の抽出・時刻付け"
    emit(progress=.80, stage=stage)

    def report_position(current, total):
        if total > 0:
            current = max(0, min(current, total))
            emit(progress=.80+.17*current/total, stage=f"{stage} · {current:.1f}/{total:.1f}秒")

    lines, language, anchored = decode(model, waveform, options, duration, report_position)
    warnings = ["歌唱・ハモリ・長い母音・伴奏で誤認識や同期ずれが生じることがあります。"]
    if mode == "extract" and source == "vocals" and options.get("lyrics_quality") == "quality":
        retained = suppress_empty_vocal_lines(waveform, lines)
        if len(retained) != len(lines):
            warnings.append(f"歌声の根拠が薄い自動認識候補を{len(lines)-len(retained)}行除外しました。")
        lines = retained
    if anchored:
        warnings.append("LRCの行時刻を使って同期しました。要確認の行は、曲の版と時刻を確認してください。")
    return Lyrics(mode=mode, language=language, model=f"stable-ts/{size}", source=source,
                  segments=sorted(lines, key=lambda s: s["start"]), warnings=warnings).model_dump()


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
