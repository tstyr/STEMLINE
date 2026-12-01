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


def glyphs(line):
    timed = []
    for text, start, end in units(line):
        step = (end-start)/max(1, len(text))
        timed.extend([char, start+i*step, start+(i+1)*step] for i, char in enumerate(text) if not char.isspace())
    output, index = [], 0
    for char in line["text"].strip():
        if char.isspace():
            at = timed[index-1][2] if index else line["start"]
            output.append([" ", at, at])
        else:
            output.append(timed[index])
            index += 1
    return output


def phonetic_spans(text):
    """Locate automatic readings on their matching kanji, leaving okurigana unmarked."""
    if not any("\u3400" <= c <= "\u9fff" for c in text):
        return []
    position = 0
    result = []
    for token in japanese_dictionary().convert(text):
        original, reading = token["orig"], token["hira"]
        start = text.find(original, position)
        if start < 0:
            continue
        position = start+len(original)
        if not any("\u3400" <= c <= "\u9fff" for c in original) or original == reading:
            continue
        left, right = 0, len(original)
        while left < right and reading and original[left] == reading[0] and not "\u3400" <= original[left] <= "\u9fff":
            left += 1
            reading = reading[1:]
        while right > left and reading and original[right-1] == reading[-1] and not "\u3400" <= original[right-1] <= "\u9fff":
            right -= 1
            reading = reading[:-1]
        if reading:
            result.append([start+left, start+right, reading])
    return result


@lru_cache(maxsize=1)
def japanese_dictionary():
    from pykakasi import kakasi

    return kakasi()


def lyric_phrases(line, language):
    chars = glyphs(line)
    if not chars:
        return []
    text = "".join(char[0] for char in chars)
    reading = [[0, len(chars), line["ruby"]]] if line.get("ruby") and len(chars) <= 21 else (
        phonetic_spans(text) if language == "ja" else [])
    cut, start, width = [], 0, 0.
    breaks = set(range(1, len(chars))) - {i for a, b, _ in reading for i in range(a+1, b)}
    for index, (char, *_) in enumerate(chars):
        width += 1 if unicodedata.east_asian_width(char) in {"W", "F"} else .63
        if width < 21 or index+1 >= len(chars):
            continue
        candidates = [i for i in range(max(start+9, index-6), index+1) if i in breaks]
        natural = [i for i in candidates if chars[i-1][0] in " 、。！？,.;!?"]
        stop = (natural or candidates or [index+1])[-1]
        if not any(c[0].strip() for c in chars[stop:]):
            break
        cut.append(stop)
        start = stop
        width = sum(1 if unicodedata.east_asian_width(c[0]) in {"W", "F"} else .63 for c in chars[start:index+1])
    result = []
    for a, b in zip([0, *cut], [*cut, len(chars)]):
        part = chars[a:b]
        start = line["start"] if a == 0 else part[0][1]
        end = line["end"] if b == len(chars) else part[-1][2]
        if end <= start:
            continue
        ruby = [[left-a, right-a, word] for left, right, word in reading if a <= left < right <= b]
        result.append({"start": start, "end": end, "text": "".join(c[0] for c in part),
                       "glyphs": part, "readings": ruby})
    return result


def phrase_pages(notes, lines, span, duration):
    """Prefer actual lyric starts and breaths as page boundaries."""
    if not duration or duration <= span:
        return [[0., max(span, duration or 0.)]]
    bounds = [line["start"]-.18 for line in lines]
    previous = 0.
    for note in notes:
        if note["start"]-previous >= .25:
            bounds.append(note["start"]-.12)
        previous = max(previous, note["end"])
    bounds.sort()
    pages, start = [], 0.
    while duration-start > span*1.2:
        candidate = [value for value in bounds[bisect.bisect_left(bounds, start+span*.72):
                                               bisect.bisect_right(bounds, start+span*1.22)]]
        end = min(candidate, key=lambda value: abs(value-start-span)) if candidate else start+span
        pages.append([start, end])
        start = end
    pages.append([start, max(start+span*.55, duration)])
    return pages


GEOMETRY = {"pitch": [34, 25, 1246, 210], "pitch_inner": [54, 52, 1226, 186],
            "lyrics": [76, 1204, 511, 635], "lead": 4.5, "hold": .54}


def scene_data(notes, lyrics, settings=None, duration=None):
    ordered = sorted(notes, key=lambda n: n["start"])
    lyrics = lyrics or {}
    lines = [phrase for line in sorted(lyrics.get("segments", []), key=lambda line: (line["start"], line["end"]))
             for phrase in lyric_phrases(line, lyrics.get("language"))]
    span = (settings or {}).get("window", 6.)
    if duration is None:
        duration = max([0., *(note["end"] for note in ordered), *(line["end"] for line in lines)])
    return {"notes": ordered, "lines": lines, "pages": phrase_pages(ordered, lines, span, duration), "layout": GEOMETRY}


@lru_cache(maxsize=64)
def lyric_images(glyphs_key, ruby_key, family, size, width, lyric_color, sung):
    """Render static glyph outlines once per lyric, resolution and color."""
    scale = width/WIDTH
    size = max(12, round(size*scale))
    face = font(family, size)
    widths = [face.getlength(char) for char in glyphs_key]
    maximum = (GEOMETRY["lyrics"][1]-GEOMETRY["lyrics"][0])*scale
    if sum(widths) > maximum:
        size = max(12, int(size*maximum/sum(widths)))
        face = font(family, size)
        widths = [face.getlength(char) for char in glyphs_key]
    starts = [0.]
    for advance in widths:
        starts.append(starts[-1]+advance)
    edge = math.ceil(9*scale)
    height, mid = math.ceil(size*1.66)+2*edge, round(size*1.12)+edge
    cap = max(1, math.ceil(starts[-1])+2*edge)
    readings = []
    for left, right, reading in ruby_key:
        reading_size = max(9, round(size*.405))
        ruby_face = font(family, reading_size)
        advance = ruby_face.getlength(reading)
        available = starts[right]-starts[left]+edge
        if advance > available:
            ruby_face = font(family, max(8, int(reading_size*available/advance)))
            advance = ruby_face.getlength(reading)
        center = edge+(starts[left]+starts[right])/2
        readings.append((left, right, reading, ruby_face, center, advance))
    layers = []
    for hi in (False, True):
        image = Image.new("RGBA", (cap, height))
        draw = ImageDraw.Draw(image)
        color, outline = (sung, "#f8faff") if hi else (lyric_color, "#080b10")
        for index, char in enumerate(glyphs_key):
            draw.text((edge+starts[index], mid), char, font=face, anchor="lm", fill=color,
                      stroke_fill=outline, stroke_width=max(2, round(size*(.075 if hi else .088))))
        for left, right, reading, ruby_face, center, advance in readings:
            draw.text((center, mid-size*.75), reading, font=ruby_face, anchor="mm", fill=color,
                      stroke_fill=outline, stroke_width=max(1, round(size*.05)))
        layers.append(image)
    return (layers[0], layers[1], starts, edge, mid, size,
            [(a, b, center-(advance+edge)/2, advance+edge) for a, b, _, _, center, advance in readings])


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
        self.pages = data.get("pages") or [[0, settings["window"]]]
        self.page_starts = [page[0] for page in self.pages]

    def state(self, time):
        span = self.settings["window"]
        if self.settings.get("pitch_motion", "phrase") == "scroll":
            start = max(0, time-span*.24)
            end = start+span
        else:
            start, end = self.pages[max(0, bisect.bisect_right(self.page_starts, time)-1)]
            span = end-start
        notes = [n for n in self.notes[bisect.bisect_right(self.ends, start):bisect.bisect_left(self.starts, end)] if n["end"] > start]
        low, high = (min(n["pitch"] for n in notes)-1, max(n["pitch"] for n in notes)+1) if notes else (54, 66)
        if high-low < 8:
            low -= (8-high+low)//2
            high = low+8
        index = bisect.bisect_right(self.line_starts, time)-1
        line = self.lines[index] if index >= 0 and time <= self.lines[index]["end"]+GEOMETRY["hold"] else None
        upcoming = self.lines[index+1] if index+1 < len(self.lines) else None
        return start, span, notes, low, high, line, upcoming

    def frame(self, seconds, width, height, transparent=False):
        s = self.settings
        scale = width/WIDTH
        image = Image.new("RGBA" if transparent else "RGB", (width, height), (0, 0, 0, 0) if transparent else s["background"])
        draw = ImageDraw.Draw(image)
        def point(x):
            return round(x*scale)

        def rect(x, y, right, bottom, fill, radius=0, outline=None):
            area = tuple(point(i) for i in (x, y, right, bottom))
            if area[2] < area[0] or area[3] < area[1]:
                return
            if radius:
                draw.rounded_rectangle(area, radius=max(1, point(radius)), fill=fill, outline=outline,
                                       width=max(1, point(1.4)))
            else:
                draw.rectangle(area, fill=fill)

        start, span, notes, low, high, line, upcoming = self.state(seconds)
        accent = s["accent"]
        if s["show_pitch"]:
            rect(*GEOMETRY["pitch"], (9, 16, 26, 190) if transparent else "#131d2a", 12, "#53647b")
            x0, y0, x1, y1 = GEOMETRY["pitch_inner"]
            x = lambda value: x0+(x1-x0)*min(1, max(0, (value-start)/span))
            y = lambda pitch: y1-(pitch-low)*(y1-y0)/(high-low)
            if s["grid"]:
                for pitch in range(low, high+1, max(1, math.ceil((high-low)/14))):
                    level = "#536982" if pitch%12 == 0 else "#2d4157"
                    rect(x0, y(pitch), x1, y(pitch)+.75, level)
                for division in range(1, 6):
                    row = x0+(x1-x0)*division/6
                    rect(row, y0, row+.7, y1, "#20354c")
            half = max(4.8, min(7.8, (y1-y0)/(high-low)*.47))
            for note in notes:
                level = y(note["pitch"])
                left, right = x(note["start"]), min(x1, max(x(note["start"])+3, x(note["end"])))
                rect(left, level-half, right, level+half, "#26354a", half*.85, "#8094ad")
                through = min(right, x(seconds))
                if through > left+.6:
                    rect(left+1, level-half+1, through, level+half-1, accent, half*.7)
            marker = x(seconds)
            rect(marker-1.3, y0-11, marker+1.3, y1+12, "#faf4da")
            draw.polygon([(point(marker-4), point(y0-13)), (point(marker+4), point(y0-13)), (point(marker), point(y0-6))],
                         fill="#f7d481")
        if not s["show_lyrics"]:
            return image

        if line is None and upcoming and upcoming["start"]-seconds <= GEOMETRY["lead"]:
            index = bisect.bisect_right(self.line_starts, seconds)
            line = upcoming
            upcoming = self.lines[index+1] if index+1 < len(self.lines) else None
            countdown = line["start"]-seconds
            if .05 < countdown <= 4:
                draw.text((point(78), point(394)), str(math.ceil(countdown)), fill="#ffffff",
                          font=font(s["font"], point(42)), stroke_width=point(4), stroke_fill="#0b1017")
        if line is not None:
            self.paint_line(image, line, seconds, width, False)
        if upcoming and upcoming["start"]-seconds <= 13:
            self.paint_line(image, upcoming, seconds, width, True)
        return image

    def paint_line(self, image, line, seconds, width, next_row):
        s = self.settings
        chars = line["glyphs"]
        lo, hi, top_y, bottom_y = GEOMETRY["lyrics"]
        size = s["font_size"]
        scale = width/WIDTH
        base, sung, starts, edge, mid, measured, ruby = lyric_images(
            tuple(char[0] for char in chars), tuple(map(tuple, line["readings"])) if s.get("furigana", True) else (),
            s["font"], size, width, s["lyric_color"], s.get("lyric_sung", "#174dbb"))
        left = round((hi*scale-starts[-1] if next_row else lo*scale)-edge)
        top = round((bottom_y if next_row else top_y)*scale-mid)

        def composite(layer, x, y):
            if image.mode == "RGBA":
                image.alpha_composite(layer, dest=(x, y))
            else:
                image.paste(layer, (x, y), layer)

        composite(base, left, top)
        amount = [min(1., max(0., (seconds-a)/max(.005, b-a))) for _, a, b in chars]
        if not any(amount):
            return
        painted = max((starts[i]+part*(starts[i+1]-starts[i]) for i, part in enumerate(amount) if part), default=0)
        row = max(0, round(mid-measured*.48))
        stop = min(sung.width, round(edge+painted+(edge if painted >= starts[-1] else 0)))
        if stop > 0:
            composite(sung.crop((0, row, stop, sung.height)), left, top+row)
        for a, b, x, length in ruby:
            fraction = sum(amount[a:b])/(b-a)
            if fraction <= 0:
                continue
            first, last = max(0, math.floor(x)), min(sung.width, round(x+length*fraction))
            if last > first:
                composite(sung.crop((first, 0, last, row)), left+first, top)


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
            brightness = settings.get("background_brightness", .76)
            args += ["-filter_complex", f"[1:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,"
                     f"crop={width}:{height},setsar=1,format=rgb24,colorchannelmixer="
                     f"rr={brightness}:gg={brightness}:bb={brightness}[bg];[bg][0:v]overlay=shortest=1[v]",
                     "-map", "[v]", "-map", "2:a:0"]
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
