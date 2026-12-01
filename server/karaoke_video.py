"""Offline karaoke renderer; coordinates use the same 1280×720 scene as Canvas."""
import bisect
from functools import lru_cache
import math
import os
from pathlib import Path
import shutil
import subprocess
import unicodedata

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 720
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows"))/"Fonts"
FONTS = {
    "gothic": [FONT_DIR/"meiryob.ttc", Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
               Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")],
    "rounded": [FONT_DIR/"BIZ-UDGothicB.ttc", Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")],
    "serif": [FONT_DIR/"msmincho.ttc", Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"),
              Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")],
}


def font_path(family):
    override = os.getenv("STEMLINE_KARAOKE_FONT")
    return next((str(p) for p in (([Path(override)] if override else [])+FONTS[family]+FONTS["gothic"])
                 if p.is_file()), None)


@lru_cache(maxsize=48)
def font(family, size):
    target = font_path(family)
    return ImageFont.truetype(target, size) if target else ImageFont.load_default(size)


def units(line):
    """Divide CJK words into estimated character units while retaining word boundaries."""
    if line.get("needs_review") and line.get("word_timing") == "none":
        return [[line["text"], line["end"], line["end"]]]
    def split(text, start, end):
        chars = list(text)
        if not chars:
            return []
        if not any(unicodedata.east_asian_width(c) in {"W", "F"} for c in chars):
            return [[text, start, end]]
        step = (end-start)/len(chars)
        return [[c, start+i*step, start+(i+1)*step] for i, c in enumerate(chars)]

    words = line.get("words", [])
    squash = lambda text: "".join(text.split())
    trusted = words and squash("".join(w["text"] for w in words)) == squash(line["text"])
    if trusted:
        if line.get("word_timing") == "manual":
            return [[w["text"], w["start"], w["end"]] for w in words]
        return [unit for w in words for unit in split(w["text"], w["start"], w["end"])]
    step = (line["end"]-line["start"])/max(1, len(line["text"]))
    return [[char, line["start"]+i*step, line["start"]+(i+1)*step] for i, char in enumerate(line["text"])]


def scene_data(notes, lyrics):
    lines = []
    for line in sorted((lyrics or {}).get("segments", []), key=lambda line: (line["start"], line["end"])):
        lines.append({**line, "units": units(line)})
    return {"notes": sorted(notes, key=lambda n: n["start"]), "lines": lines}


class Scene:
    def __init__(self, data, settings):
        self.notes = data["notes"]
        self.lines = data["lines"]
        self.starts = [n["start"] for n in self.notes]
        self.ends = []
        latest = 0
        for note in self.notes:
            latest = max(latest, note["end"])
            self.ends.append(latest)
        self.line_starts = [line["start"] for line in self.lines]
        self.settings = settings

    def state(self, time):
        span = self.settings["window"]
        start = max(0, time-span*.22)
        end = start+span
        notes = [n for n in self.notes[bisect.bisect_right(self.ends, start):bisect.bisect_left(self.starts, end)] if n["end"] > start]
        low, high = (min(n["pitch"] for n in notes)-1, max(n["pitch"] for n in notes)+1) if notes else (54, 66)
        if high-low < 10:
            low -= (10-high+low)//2
            high = low+10
        index = bisect.bisect_right(self.line_starts, time)-1
        line = self.lines[index] if index >= 0 and time <= self.lines[index]["end"] else None
        upcoming = self.lines[index+1] if index+1 < len(self.lines) else None
        return start, span, notes, low, high, line, upcoming

    def frame(self, seconds, width, height, transparent=False):
        s = self.settings
        scale = width/WIDTH
        image = Image.new("RGBA" if transparent else "RGB", (width, height), (0, 0, 0, 0) if transparent else s["background"])
        draw = ImageDraw.Draw(image)
        def box(x, y, r, b, fill):
            draw.rectangle(tuple(round(i*scale) for i in (x, y, r, b)), fill=fill)

        def text(x, y, value, size, color, anchor="mm", outline=2):
            draw.text((x*scale, y*scale), value, fill=color, font=font(s["font"], max(1, round(size*scale))),
                      anchor=anchor, stroke_width=round(outline*scale), stroke_fill="#141619")

        start, span, notes, low, high, line, next_line = self.state(seconds)
        accent = s["accent"]
        if s["show_pitch"]:
            x0, x1, y0, y1 = 78, 1202, 125, 396
            x = lambda value: x0+(x1-x0)*min(1, max(0, (value-start)/span))
            y = lambda pitch: y1-(pitch-low)*(y1-y0)/(high-low)
            box(x0, y0-8, x1, y1+8, (18, 21, 26, 210) if transparent else "#15181e")
            if s["grid"]:
                for pitch in range(low, high+1):
                    box(x0, y(pitch), x1, y(pitch)+1, "#404752" if pitch%12 == 0 else "#292d36")
                for second in range(math.ceil(start), math.ceil(start+span)):
                    box(x(second), y0, x(second)+1, y1, "#353c45")
            for note in notes:
                yp = y(note["pitch"])
                left, right = x(note["start"]), max(x(note["start"])+2, x(note["end"]))
                box(left, yp-5, min(x1, right), yp+5, "#8894a1")
                if seconds > note["start"]:
                    box(left, yp-5, min(right, x(seconds)), yp+5, accent)
            box(x(seconds), y0-5, x(seconds)+2, y1+5, "#f2f4f7")
        if s["show_lyrics"]:
            size = s["font_size"]
            y = 535
            if line:
                pieces = line["units"]
                value = "".join(item[0] for item in pieces)
                face = font(s["font"], round(size*scale))
                estimate = face.getlength(value)
                size = max(8, min(size, size*1120*scale/max(1, estimate)))
                face = font(s["font"], round(size*scale))
                left = 640-face.getlength(value)/(2*scale)
                if line.get("ruby"):
                    text(640, y-size*.78, line["ruby"], min(27, size*.48), "#d6dce3")
                for chars, a, b in pieces:
                    completed = min(1, max(0, (seconds-a)/max(.005, b-a)))
                    length = face.getlength(chars)/scale
                    text(left+2, y+3, chars, size, "#22252b", "lm")
                    text(left, y, chars, size, s["lyric_color"], "lm")
                    if completed > 0:
                        if completed >= 1:
                            text(left, y, chars, size, accent, "lm")
                        else:
                            # Clip the highlighted glyph only; the outline is always visible.
                            crop_x = max(0, round((left-3)*scale))
                            stop_x = min(width, round((left+length*completed)*scale))
                            if stop_x > crop_x:
                                top, bottom = round((y-size)*scale), round((y+size)*scale)
                                patch = image.crop((crop_x, top, stop_x, bottom))
                                ImageDraw.Draw(patch).text((left*scale-crop_x, y*scale-top), chars, fill=accent, font=face,
                                                         anchor="lm", stroke_width=round(2*scale), stroke_fill="#141619")
                                image.paste(patch, (crop_x, top))
                    left += length
            elif next_line and next_line["start"]-seconds <= 4:
                text(640, y, str(max(1, math.ceil(next_line["start"]-seconds))), 46, accent)
            elif self.lines:
                text(640, y, "間奏", 30, "#b6bfc8")
            if next_line:
                next_size = min(size*.78, 41)
                estimate = font(s["font"], round(next_size*scale)).getlength(next_line["text"])
                next_size = max(8, min(next_size, next_size*1120*scale/max(1, estimate)))
                text(640, 630, next_line["text"], next_size, "#b6bfc8")
        return image


def fftools():
    bundled = imageio_ffmpeg.get_ffmpeg_exe()
    installed = shutil.which("ffmpeg")
    return list(dict.fromkeys([binary for binary in (installed, bundled) if binary]))


@lru_cache(maxsize=8)
def can_encode(binary, encoder):
    cmd = [binary, "-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=s=320x180:r=30",
           "-frames:v", "4", "-c:v", encoder, "-f", "null", "-"]
    try:
        return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def encoder_candidates(prefer):
    binaries = fftools()
    if prefer != "cpu":
        for binary in binaries:
            if can_encode(binary, "h264_amf"):
                yield binary, "h264_amf"
                break
    for binary in binaries:
        if can_encode(binary, "libx264"):
            yield binary, "libx264"
            return


def encode(work, request, mix, report):
    settings = request["settings"]
    width, height = settings["width"], settings["height"]
    fps = settings["fps"]
    duration = request["duration"]
    image = request.get("background") if settings["background_mode"] in {"image", "video"} else None
    count = max(1, math.ceil(duration*fps))
    scene = Scene(request["scene"], settings)
    errors = []
    for binary, codec in encoder_candidates(settings["encoder"]):
        report(0, f"{codec} · 動画を書き出しています")
        args = [binary, "-v", "error", "-y", "-nostdin", "-filter_threads", "2", "-filter_complex_threads", "2",
                "-f", "rawvideo", "-pix_fmt", "rgba" if image else "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0"]
        if image:
            args += (["-loop", "1", "-framerate", str(fps)] if settings["background_mode"] == "image"
                     else ["-stream_loop", "-1"]) + ["-i", image]
        args += ["-i", str(mix)]
        if image:
            args += ["-filter_complex", f"[1:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,"
                     f"crop={width}:{height},setsar=1[bg];[bg][0:v]overlay=shortest=1[v]", "-map", "[v]", "-map", "2:a:0"]
        else:
            args += ["-map", "0:v:0", "-map", "1:a:0"]
        args += ["-c:v", codec, "-pix_fmt", "yuv420p", "-b:v", f"{settings['bitrate']}k"]
        if codec == "libx264":
            args += ["-preset", "veryfast", "-threads", "4"]
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", f"{duration:.8f}",
                 "-movflags", "+faststart", str(work/"video.tmp.mp4")]
        log = work/"ffmpeg.log"
        with log.open("wb") as errors_file, subprocess.Popen(args, stdin=subprocess.PIPE, stderr=errors_file,
                                                               stdout=subprocess.DEVNULL) as process:
            try:
                for index in range(count):
                    process.stdin.write(scene.frame(index/fps, width, height, bool(image)).tobytes())
                    if index % fps == 0:
                        report(index/count, f"{codec} · {index}/{count} フレーム")
            except OSError:
                pass
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            code = process.wait()
        if not code and (work/"video.tmp.mp4").stat().st_size > 0:
            (work/"video.tmp.mp4").replace(work/"video.mp4")
            return codec
        errors.append(log.read_text(encoding="utf-8", errors="replace")[-800:])
    raise RuntimeError("H.264の動画書き出しに失敗しました " + " ".join(errors))
