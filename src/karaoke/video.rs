//! Karaoke videos: frames drawn here and encoded by FFmpeg.
//!
//! Positions are those of the preview in the browser, on a canvas of 1280 × 720.
use super::{audio::Report, canvas::{Color, Picture}, font, scene::{HOLD, LEAD, LYRICS, PITCH, PITCH_INNER, Phrase, Scene}, settings::{Settings, color}, text::{Anchor, Face}, worker::Request};
use crate::{media, model::music::Note, process::{self, Process}, store};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use skrifa::FontRef;
use std::{fs, io::Write, path::Path, process::Stdio, sync::{OnceLock, mpsc::sync_channel}, time::Duration};

/// Text of a row before and after it is sung, drawn once.
struct Layers {
    plain: Picture,
    sung: Picture,
    /// Where characters begin, and the end of the last.
    starts: Vec<i64>,
    /// Space around the text.
    edge: i64,
    /// Middle of the characters.
    middle: i64,
    size: i64,
    /// First and following character, left edge and width of the readings.
    readings: Vec<(usize, usize, f64, f64)>,
}

struct Stage<'a> {
    scene: &'a Scene,
    settings: &'a Settings,
    font: Option<FontRef<'a>>,
    width: usize,
    height: usize,
    /// Pixels per unit of the canvas.
    scale: f64,
    /// Whether another picture shows through.
    transparent: bool,
    /// The latest end of all notes up to each.
    ends: Vec<f64>,
    layers: Vec<OnceLock<Layers>>,
}

const fn rgb(value: u32) -> Color {
    [(value >> 16) as u8, (value >> 8) as u8, value as u8, 255]
}
fn chosen(value: &str) -> Color {
    let [r, g, b] = color(value).unwrap_or_default();
    [r, g, b, 255]
}
fn round(value: f64) -> i64 {
    value.round_ties_even() as i64
}

impl<'a> Stage<'a> {
    fn new(scene: &'a Scene, settings: &'a Settings, typeface: Option<&'a [u8]>, transparent: bool) -> Result<Self> {
        let font = typeface.map(|data| FontRef::from_index(data, 0)).transpose().context("フォントを読み込めませんでした")?;
        let mut latest = 0f64;
        Ok(Self {
            scene, settings, font, transparent, width: settings.width() as usize, height: settings.height as usize, scale: settings.width() as f64 / 1280.,
            ends: scene.notes.iter().map(|note| { latest = latest.max(note.end); latest }).collect(),
            layers: scene.lines.iter().map(|_| OnceLock::new()).collect(),
        })
    }
    fn point(&self, value: f64) -> i64 {
        round(value * self.scale)
    }

    fn draw_line(&self, font: &FontRef, line: &Phrase) -> Layers {
        let settings = self.settings;
        let mut size = round(settings.font_size as f64 * self.scale).max(12);
        let mut face = Face::new(font, size as u32);
        let widths = |face: &Face| line.glyphs.iter().map(|g| face.width(&g.0.to_string()) as i64).collect::<Vec<_>>();
        let mut advances = widths(&face);
        let (total, maximum) = (advances.iter().sum::<i64>() as f64, (LYRICS[1] - LYRICS[0]) * self.scale);
        if total > maximum {
            size = ((size as f64 * maximum / total) as i64).max(12);
            face = Face::new(font, size as u32);
            advances = widths(&face);
        }
        let mut starts = vec![0];
        advances.iter().for_each(|advance| starts.push(starts[starts.len() - 1] + advance));
        let edge = (9. * self.scale).ceil() as i64;
        let scaled = size as f64;
        let (height, middle) = ((scaled * 1.66).ceil() as i64 + 2 * edge, round(scaled * 1.12) + edge);
        let readings: Vec<_> = line.readings.iter().filter(|_| settings.furigana).map(|(left, right, text)| {
            let small = round(scaled * 0.405).max(9);
            let mut face = Face::new(font, small as u32);
            let mut advance = face.width(text) as f64;
            let available = (starts[*right] - starts[*left] + edge) as f64;
            if advance > available {
                face = Face::new(font, ((small as f64 * available / advance) as u32).max(8));
                advance = face.width(text) as f64;
            }
            (*left, *right, text, face, edge as f64 + (starts[*left] + starts[*right]) as f64 / 2., advance)
        }).collect();
        let draw = |fill: Color, outline: Color, weight: f64| {
            let mut picture = Picture::new((starts[starts.len() - 1] + 2 * edge).max(1) as usize, height as usize, 4, [0; 4]);
            let mut write = |face: &Face, text: &str, place: (f64, f64), anchor: Anchor, stroke: i64| {
                picture.ink(&face.mask(text, place, anchor, stroke as u32), outline);
                picture.ink(&face.mask(text, place, anchor, 0), fill);
            };
            for (glyph, start) in line.glyphs.iter().zip(&starts) {
                write(&face, &glyph.0.to_string(), ((edge + start) as f64, middle as f64), Anchor::Left, round(scaled * weight).max(2));
            }
            for (_, _, text, face, center, _) in &readings {
                write(face, text, (*center, middle as f64 - scaled * 0.75), Anchor::Center, round(scaled * 0.05).max(1));
            }
            picture
        };
        Layers {
            plain: draw(chosen(&settings.lyric_color), rgb(0x080b10), 0.088),
            sung: draw(chosen(&settings.lyric_sung), rgb(0xf8faff), 0.075),
            readings: readings.iter().map(|(left, right, _, _, center, advance)| (*left, *right, center - (advance + edge as f64) / 2., advance + edge as f64)).collect(),
            starts, edge, middle, size,
        }
    }

    /// A row of lyrics, painted over as far as it is sung.
    fn paint_line(&self, image: &mut Picture, index: usize, seconds: f64, lower: bool) {
        let (Some(line), Some(font)) = (self.scene.lines.get(index), &self.font) else { return };
        let layers = self.layers[index].get_or_init(|| self.draw_line(font, line));
        let (starts, edge) = (&layers.starts, layers.edge);
        let end = starts[starts.len() - 1];
        let left = round(if lower { LYRICS[1] * self.scale - end as f64 } else { LYRICS[0] * self.scale } - edge as f64);
        let top = round(LYRICS[if lower { 3 } else { 2 }] * self.scale - layers.middle as f64);
        let (width, height) = (layers.plain.width, layers.plain.height);
        image.paste(&layers.plain, [0, 0, width, height], left, top);
        let sung: Vec<f64> = line.glyphs.iter().map(|(_, from, to)| ((seconds - from) / (to - from).max(0.005)).clamp(0., 1.)).collect();
        if sung.iter().all(|part| *part == 0.) {
            return;
        }
        let painted = sung.iter().zip(starts.windows(2)).filter(|(part, _)| **part > 0.).map(|(part, at)| at[0] as f64 + part * (at[1] - at[0]) as f64).fold(0., f64::max);
        // Characters are painted from left to right, readings each at their own speed.
        let row = round(layers.middle as f64 - layers.size as f64 * 0.48).max(0) as usize;
        let stop = round(edge as f64 + painted + if painted >= end as f64 { edge as f64 } else { 0. }).clamp(0, width as i64) as usize;
        image.paste(&layers.sung, [0, row, stop, height], left, top + row as i64);
        for (from, to, x, length) in &layers.readings {
            let part = sung[*from..*to].iter().sum::<f64>() / (to - from) as f64;
            if part > 0. {
                let first = x.floor().max(0.) as usize;
                let last = round(x + length * part).min(width as i64).max(0) as usize;
                image.paste(&layers.sung, [first, 0, last, row], left + first as i64, top);
            }
        }
    }

    /// Notes of the current page with the part that was sung, and a marker for the current time.
    fn paint_melody(&self, image: &mut Picture, seconds: f64) {
        let area = |x: f64, y: f64, right: f64, bottom: f64| [x, y, right, bottom].map(|v| self.point(v));
        let line = self.point(1.4).max(1);
        let window = self.settings.window;
        let (start, span) = if self.settings.pitch_motion == "scroll" {
            ((seconds - window * 0.24).max(0.), window)
        } else {
            let pages = &self.scene.pages;
            let (start, end) = pages.get(pages.partition_point(|p| p.0 <= seconds).saturating_sub(1)).copied().unwrap_or((0., window));
            (start, end - start)
        };
        let end = start + span;
        let (first, last) = (self.ends.partition_point(|e| *e <= start), self.scene.notes.partition_point(|n| n.start < end));
        let notes: Vec<&Note> = self.scene.notes.get(first..last).unwrap_or_default().iter().filter(|n| n.end > start).collect();
        let pitches = || notes.iter().map(|n| n.pitch);
        let (mut low, mut high) = pitches().min().zip(pitches().max()).map_or((54, 66), |(low, high)| (low - 1, high + 1));
        if high - low < 8 {
            low -= (8 - high + low) / 2;
            high = low + 8;
        }
        let [x0, y0, x1, y1] = PITCH_INNER;
        let x = |time: f64| x0 + (x1 - x0) * ((time - start) / span).clamp(0., 1.);
        let y = |pitch: i64| y1 - (pitch - low) as f64 * (y1 - y0) / (high - low) as f64;

        image.rounded(PITCH.map(|v| self.point(v)), self.point(12.), if self.transparent { [9, 16, 26, 190] } else { rgb(0x131d2a) }, Some((rgb(0x53647b), line)));
        if self.settings.grid {
            for pitch in (low..=high).step_by(((high - low) as usize).div_ceil(14)) {
                image.rectangle(area(x0, y(pitch), x1, y(pitch) + 0.75), rgb(if pitch % 12 == 0 { 0x536982 } else { 0x2d4157 }));
            }
            for division in 1..6 {
                let column = x0 + (x1 - x0) * division as f64 / 6.;
                image.rectangle(area(column, y0, column + 0.7, y1), rgb(0x20354c));
            }
        }
        let half = ((y1 - y0) / (high - low) as f64 * 0.47).clamp(4.8, 7.8);
        let radius = |value: f64| self.point(value).max(1);
        for note in &notes {
            let (level, left) = (y(note.pitch), x(note.start));
            let right = x(note.end).max(left + 3.).min(x1);
            image.rounded(area(left, level - half, right, level + half), radius(half * 0.85), rgb(0x26354a), Some((rgb(0x8094ad), line)));
            let through = right.min(x(seconds));
            let sung = area(left + 1., level - half + 1., through, level + half - 1.);
            if through > left + 0.6 && sung[2] >= sung[0] {
                image.rounded(sung, radius(half * 0.7), chosen(&self.settings.accent), None);
            }
        }
        let marker = x(seconds);
        image.rectangle(area(marker - 1.3, y0 - 11., marker + 1.3, y1 + 12.), rgb(0xfaf4da));
        let [left, top, right, bottom] = area(marker - 4., y0 - 13., marker + 4., y0 - 6.);
        image.arrow([left, right, top], (self.point(marker), bottom), rgb(0xf7d481));
    }

    /// Row that is sung at a time or was sung just before, and the first row after that.
    fn rows(&self, seconds: f64) -> (Option<usize>, usize) {
        let lines = &self.scene.lines;
        let next = lines.partition_point(|l| l.start <= seconds);
        (next.checked_sub(1).filter(|i| seconds <= lines[*i].end + HOLD), next)
    }
    fn frame(&self, seconds: f64) -> Picture {
        let (depth, background) = if self.transparent { (4, [0; 4]) } else { (3, chosen(&self.settings.background)) };
        let mut image = Picture::new(self.width, self.height, depth, background);
        if self.settings.show_pitch {
            self.paint_melody(&mut image, seconds);
        }
        if !self.settings.show_lyrics {
            return image;
        }
        let ahead = |index: usize| self.scene.lines.get(index).map_or(f64::INFINITY, |l| l.start - seconds);
        let (mut row, mut next) = self.rows(seconds);
        if row.is_none() && ahead(next) <= LEAD {
            let countdown = ahead(next);
            if let Some(font) = self.font.as_ref().filter(|_| countdown > 0.05 && countdown <= 4.) {
                let face = Face::new(font, self.point(42.) as u32);
                let (place, text) = ((self.point(78.) as f64, self.point(394.) as f64), countdown.ceil().to_string());
                image.ink(&face.mask(&text, place, Anchor::Top, self.point(4.) as u32), rgb(0x0b1017));
                image.ink(&face.mask(&text, place, Anchor::Top, 0), rgb(0xffffff));
            }
            (row, next) = (Some(next), next + 1);
        }
        if let Some(row) = row {
            self.paint_line(&mut image, row, seconds, false);
        }
        if ahead(next) <= 13. {
            self.paint_line(&mut image, next, seconds, true);
        }
        image
    }
}

/// Hardware encoders that work on this computer, then the one that always does.
fn encoders(preference: &str) -> Result<Vec<&'static str>> {
    let works = |encoder: &str| -> Result<bool> {
        let mut command = process::command(media::ffmpeg()?);
        command.args(["-v", "error", "-nostdin", "-f", "lavfi", "-i", "color=s=320x180:r=30", "-frames:v", "4", "-c:v", encoder, "-f", "null", "-"]);
        Ok(process::output(&mut command, Duration::from_secs(20)).is_ok_and(|(status, ..)| status.success()))
    };
    let hardware = if preference == "cpu" { &[][..] } else { &["h264_amf", "h264_nvenc"] };
    let mut found = Vec::new();
    for encoder in hardware {
        if found.is_empty() && works(encoder)? {
            found.push(*encoder);
        }
    }
    if works("libx264")? {
        found.push("libx264");
    }
    Ok(found)
}

/// Input options that read a whole file as one picture.  FFmpeg would otherwise look for more
/// pictures behind the first one, and never end when it repeats a file with something else there.
pub const PICTURE: [&str; 4] = ["-f", "image2", "-pattern_type", "none"];

/// Write `video.mp4` into `work` and return the encoder that made it.

pub fn encode(work: &Path, request: &Request, mix: &Path, report: Report) -> Result<&'static str> {
    let settings = &request.settings;
    let scene = request.scene.as_ref().context("動画の内容がありません")?;
    let image = request.background.as_ref().filter(|_| settings.background_mode != "solid");
    let typeface = if settings.show_lyrics && !scene.lines.is_empty() {
        Some(fs::read(font(&settings.font).context("歌詞の表示に使う日本語フォントが見つかりません")?)?)
    } else {
        None
    };
    let (fps, count) = (settings.fps as usize, (request.duration * settings.fps as f64).ceil().max(1.) as usize);
    let (width, height, rate) = (settings.width(), settings.height, fps.to_string());
    let mut errors = String::new();
    for encoder in encoders(&settings.encoder)? {
        report(0., &format!("{encoder} · 動画を書き出しています"));
        let partial = work.join("video.tmp.mp4");
        let mut command = process::command(media::ffmpeg()?);
        command.args(["-v", "error", "-y", "-nostdin", "-filter_threads", "2", "-filter_complex_threads", "2", "-f", "rawvideo", "-pix_fmt"])
            .args([if image.is_some() { "rgba" } else { "rgb24" }, "-s", &format!("{width}x{height}"), "-r", &rate, "-i", "pipe:0"]);
        if let Some(image) = image {
            if settings.background_mode == "image" {
                command.args(PICTURE).args(["-loop", "1", "-framerate", &rate]);
            } else {
                command.args(["-stream_loop", "-1"]);
            }
            command.arg("-i").arg(image);
        }
        command.arg("-i").arg(mix);
        if image.is_some() {
            let light = settings.background_brightness;
            command.args(["-filter_complex", &format!("[1:v]fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},setsar=1,format=rgb24,\
                colorchannelmixer=rr={light}:gg={light}:bb={light}[bg];[bg][0:v]overlay=shortest=1[v]"), "-map", "[v]", "-map", "2:a:0"]);
        } else {
            command.args(["-map", "0:v:0", "-map", "1:a:0"]);
        }
        command.args(["-c:v", encoder, "-pix_fmt", "yuv420p", "-b:v", &format!("{}k", settings.bitrate)]);
        if encoder == "libx264" {
            command.args(["-preset", "veryfast", "-threads", "4"]);
        }
        command.args(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-t", &format!("{:.8}", request.duration), "-movflags", "+faststart"]).arg(&partial);
        let log = work.join("ffmpeg.log");
        let process = Process::start(command.stdin(Stdio::piped()).stdout(Stdio::null()).stderr(fs::File::create(&log)?)).context("FFmpegを起動できませんでした")?;
        let mut input = process.child().stdin.take().context("FFmpegを起動できませんでした")?;
        let mut stage = Stage::new(scene, settings, typeface.as_deref(), image.is_some())?;
        // One group of frames is drawn while the one before is encoded.  Large ones hold fewer.
        let group = rayon::current_num_threads().min((128 << 20) / (width * height * 4) as usize).max(1);
        let (sender, frames) = sync_channel::<Vec<Picture>>(1);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                for first in (0..count).step_by(group) {
                    let time = |index: usize| index as f64 / fps as f64;
                    let past = stage.rows(time(first)).0.unwrap_or_else(|| stage.rows(time(first)).1);
                    stage.layers.iter_mut().take(past).for_each(|layers| drop(layers.take()));
                    let pictures = (first..count.min(first + group)).into_par_iter().map(|index| stage.frame(time(index))).collect();
                    if sender.send(pictures).is_err() {
                        break;
                    }
                }
            });
            for (index, picture) in frames.into_iter().flatten().enumerate() {
                // FFmpeg tells in its log why it does not take more.
                if input.write_all(&picture.data).is_err() {
                    break;
                }
                if index % fps == 0 {
                    report(index as f64 / count as f64, &format!("{encoder} · {index}/{count} フレーム"));
                }
            }
            drop(input);
        });
        if process.wait(None).is_some_and(|status| status.success()) && fs::metadata(&partial)?.len() > 0 {
            store::replace(&partial, &work.join("video.mp4"))?;
            return Ok(encoder);
        }
        let text = String::from_utf8_lossy(&fs::read(&log)?).into_owned();
        errors += &format!(" {}", text.char_indices().rev().nth(799).map_or(&*text, |(at, _)| &text[at..]));
    }
    bail!("H.264の動画書き出しに失敗しました{errors}")
}
