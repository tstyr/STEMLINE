//! Text as coverage masks: hinted glyphs at whole pixels, with round outlines.
//!
//! Lyrics look the same as in videos made with FreeType: the same metrics, hinting, bitmaps for
//! small sizes and rounding of the coverage.
use ab_glyph_rasterizer::{Rasterizer, point};
use skrifa::{FontRef, GlyphId, MetadataProvider, bitmap::{BitmapData, BitmapGlyph, BitmapStrike}, charmap::Charmap, instance::{LocationRef, Size}, metrics::Metrics,
    outline::{DrawSettings, HintingInstance, HintingOptions, OutlineGlyphCollection, OutlinePen}};
use std::{f64::consts::{FRAC_PI_2, PI, TAU}, path::PathBuf};

/// Font file for a family of Japanese typefaces.
pub fn font(family: &str) -> Option<PathBuf> {
    let windows = PathBuf::from(std::env::var_os("WINDIR").unwrap_or("C:/Windows".into())).join("Fonts");
    let noto = PathBuf::from("/usr/share/fonts/opentype/noto");
    // Meiryo is optional outside Japan; Yu Gothic or MS Gothic is always there.
    let gothic = [windows.join("meiryob.ttc"), windows.join("YuGothB.ttc"), windows.join("msgothic.ttc"), noto.join("NotoSansCJK-Bold.ttc"), noto.join("NotoSansCJK-Regular.ttc")];
    let chosen = match family {
        "rounded" => vec![windows.join("BIZ-UDGothicB.ttc"), noto.join("NotoSansCJK-Regular.ttc")],
        "serif" => vec![windows.join("msmincho.ttc"), noto.join("NotoSerifCJK-Regular.ttc"), "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf".into()],
        _ => Vec::new(),
    };
    std::env::var_os("STEMLINE_KARAOKE_FONT").map(PathBuf::from).into_iter().chain(chosen).chain(gothic).find(|path| path.is_file())
}

/// Coverage of pixels; `left` and `top` are relative to where the text is put.
#[derive(Default)]
pub struct Mask {
    pub left: i32,
    pub top: i32,
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Where the given position lies in a text.
#[derive(Clone, Copy, PartialEq)]
pub enum Anchor {
    /// Start of the text, top of the font.
    Top,
    /// Start of the text, middle of the font.
    Left,
    /// Middle of both.
    Center,
}

/// Position in pixels, up is positive.
type Point = (f64, f64);

/// Flattened contours; the flag tells that a line to a point is a piece of a curve.
#[derive(Default)]
struct Outline(Vec<Vec<(Point, bool)>>);
impl Outline {
    fn last(&self) -> Point {
        self.0.last().and_then(|c| c.last()).map_or((0., 0.), |p| p.0)
    }
    fn add(&mut self, point: Point, curved: bool) {
        self.0.last_mut().expect("contours start with a move").push((point, curved));
    }
    /// Divide a curve until pieces deviate from it by less than a sixteenth of a pixel.
    fn curve(&mut self, bend: f64, at: impl Fn(f64) -> Point) {
        let mut pieces = 1;
        while bend / (pieces * pieces) as f64 > 0.25 {
            pieces *= 2;
        }
        (1..=pieces).for_each(|i| self.add(at(i as f64 / pieces as f64), true));
    }
}
fn bend(a: Point, b: Point, c: Point) -> f64 {
    (a.0 - 2. * b.0 + c.0).abs().max((a.1 - 2. * b.1 + c.1).abs())
}
impl OutlinePen for Outline {
    fn move_to(&mut self, x: f32, y: f32) {
        self.0.push(vec![((x as f64, y as f64), false)]);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.add((x as f64, y as f64), false);
    }
    fn quad_to(&mut self, bx: f32, by: f32, x: f32, y: f32) {
        let (a, b, c) = (self.last(), (bx as f64, by as f64), (x as f64, y as f64));
        self.curve(bend(a, b, c), |t| {
            let mix = |a: f64, b: f64, c: f64| (1. - t) * (1. - t) * a + 2. * t * (1. - t) * b + t * t * c;
            (mix(a.0, b.0, c.0), mix(a.1, b.1, c.1))
        });
    }
    fn curve_to(&mut self, bx: f32, by: f32, cx: f32, cy: f32, x: f32, y: f32) {
        let (a, b, c, d) = (self.last(), (bx as f64, by as f64), (cx as f64, cy as f64), (x as f64, y as f64));
        self.curve(3. * bend(a, b, c).max(bend(b, c, d)), |t| {
            let mix = |a: f64, b: f64, c: f64, d: f64| (1. - t).powi(3) * a + 3. * t * (1. - t) * ((1. - t) * b + t * c) + t.powi(3) * d;
            (mix(a.0, b.0, c.0, d.0), mix(a.1, b.1, c.1, d.1))
        });
    }
    fn close(&mut self) {}
}
impl Outline {
    /// Every contour moved outwards by `radius`: filled together they are the glyph with a round
    /// pen drawn along its edge.
    fn stroked(self, radius: f64) -> Self {
        let next = |points: &[(Point, bool)], i: usize| points[(i + 1) % points.len()];
        let area: f64 = self.0.iter().flat_map(|c| (0..c.len()).map(|i| (c[i].0, next(c, i).0))).map(|(a, b)| a.0 * b.1 - b.0 * a.1).sum();
        // Contours run clockwise around ink in TrueType fonts, and the other way in PostScript fonts.
        let left = if area < 0. { FRAC_PI_2 } else { -FRAC_PI_2 };
        Self(self.0.iter().map(|contour| {
            // Direction, length (zero for pieces of curves) and end of each line.
            let lines: Vec<(f64, f64, Point)> = (0..contour.len()).filter_map(|i| {
                let ((from, _), (to, curved)) = (contour[i], next(contour, i));
                let (x, y) = (to.0 - from.0, to.1 - from.1);
                (x != 0. || y != 0.).then(|| (y.atan2(x), if curved { 0. } else { x.hypot(y) }, to))
            }).collect();
            let mut points = Vec::new();
            for (i, &(angle, length, center)) in lines.iter().enumerate() {
                let (following, room, _) = lines[(i + 1) % lines.len()];
                let mut add = |distance: f64, angle: f64| {
                    let place = |center: f64, offset: f64| ((center + distance * offset) * 64.).round() / 64.;
                    points.push(((place(center.0, angle.cos()), place(center.1, angle.sin())), false));
                };
                let mut turn = (following - angle).rem_euclid(TAU);
                if turn > PI {
                    turn -= TAU;
                }
                if turn != 0. && (turn > 0.) == (left > 0.) && turn.abs() < PI {
                    // Inner corner: lines meet at their intersection if they are long enough.
                    let needed = radius * (turn / 2.).tan().abs();
                    if length.min(room) > needed + 0.001 && turn.abs() < 3.13 {

                        add(radius / (turn / 2.).cos(), angle + turn / 2. + left);
                    } else {
                        add(radius, angle + left);
                        add(radius, following + left);
                    }
                } else {
                    if turn.abs() == PI {
                        turn = -2. * left;
                    }
                    let steps = (turn.abs() * radius.sqrt() * 2.).ceil();
                    (0..=steps as usize).for_each(|step| add(radius, angle + left + turn * step as f64 / steps.max(1.)));
                }
            }
            points
        }).collect())
    }
    fn mask(&self) -> Mask {
        let points = || self.0.iter().flatten().map(|p| p.0);
        let edge = |values: &mut dyn Iterator<Item = f64>| values.fold(None, |found: Option<(f64, f64)>, v| Some(found.map_or((v, v), |(a, b)| (a.min(v), b.max(v)))));
        let (Some((left, right)), Some((bottom, top))) = (edge(&mut points().map(|p| p.0)), edge(&mut points().map(|p| p.1))) else { return Mask::default() };
        let (left, top) = (left.floor(), top.ceil());
        let (width, height) = ((right.ceil() - left) as usize, (top - bottom.floor()) as usize);
        let mut raster = Rasterizer::new(width, height);
        let place = |p: Point| point((p.0 - left) as f32, (top - p.1) as f32);
        for contour in &self.0 {
            for (i, (from, _)) in contour.iter().enumerate() {
                raster.draw_line(place(*from), place(contour[(i + 1) % contour.len()].0));
            }
        }
        let mut data = vec![0; width * height];
        raster.for_each_pixel(|i, coverage| data[i] = (coverage * 256.).min(255.) as u8);
        Mask { left: left as i32, top: -top as i32, width, height, data }
    }
}

/// A font at a size.
pub struct Face<'a> {
    charmap: Charmap<'a>,
    outlines: OutlineGlyphCollection<'a>,
    /// Fonts whose instructions fail at a size are drawn without them.
    hinting: Option<HintingInstance>,
    size: Size,
    /// Bitmaps drawn for exactly this size.
    strike: Option<BitmapStrike<'a>>,
    ascent: i32,
    descent: i32,
}
impl<'a> Face<'a> {
    pub fn new(font: &FontRef<'a>, size: u32) -> Self {
        let (pixels, place) = (Size::new(size as f32), LocationRef::default());
        let outlines = font.outline_glyphs();
        let hinting = HintingInstance::new(&outlines, pixels, place, HintingOptions::default()).ok();
        let metrics = Metrics::new(font, pixels, place);
        let strike = font.bitmap_strikes().iter().find(|s| s.ppem() == size as f32);
        Self { charmap: font.charmap(), outlines, hinting, size: pixels, strike, ascent: metrics.ascent.ceil() as i32, descent: metrics.descent.floor() as i32 }
    }
    fn glyph(&self, character: char) -> GlyphId {
        self.charmap.map(character).unwrap_or_default()
    }
    fn bitmap(&self, character: char) -> Option<(BitmapGlyph<'a>, Vec<u8>)> {
        let glyph = self.strike.as_ref()?.get(self.glyph(character))?;
        let BitmapData::Mask(mask) = &glyph.data else { return None };
        let data = mask.decode(glyph.width, glyph.height).ok()?;
        Some((glyph, data))
    }
    fn outline(&self, character: char) -> (Outline, i32) {
        let mut outline = Outline::default();
        let settings = self.hinting.as_ref().map_or_else(|| DrawSettings::unhinted(self.size, LocationRef::default()), |hinting| DrawSettings::hinted(hinting, false));
        let metrics = self.outlines.get(self.glyph(character)).and_then(|glyph| glyph.draw(settings, &mut outline).ok());
        (outline, metrics.and_then(|m| m.advance_width).unwrap_or(0.).round() as i32)
    }
    fn advance(&self, character: char) -> i32 {
        self.bitmap(character).and_then(|(glyph, _)| glyph.advance).map_or_else(|| self.outline(character).1, |advance| advance as i32)
    }
    /// Pixels from the start of a text to the start of what follows.
    pub fn width(&self, text: &str) -> i32 {
        text.chars().map(|c| self.advance(c)).sum()
    }
    /// Coverage of a text at a position, surrounded by an outline of `stroke` pixels.
    pub fn mask(&self, text: &str, (x, y): (f64, f64), anchor: Anchor, stroke: u32) -> Mask {
        let half = |value: i32| (value + 1).div_euclid(2);
        let row = y.trunc() as i32 + (y.fract() - 0.5).ceil() as i32 + if anchor == Anchor::Top { self.ascent } else { half(self.ascent + self.descent) };
        let mut pen = x.trunc() as i32 + (x.fract() + 0.5).floor() as i32 - if anchor == Anchor::Center { half(self.width(text)) } else { 0 };
        let mut glyphs = Vec::new();
        for character in text.chars() {
            let mut mask = match self.bitmap(character).filter(|_| stroke == 0) {
                Some((glyph, data)) => Mask { left: glyph.inner_bearing_x as i32, top: -glyph.inner_bearing_y as i32, width: glyph.width as usize, height: glyph.height as usize, data },
                None if stroke == 0 => self.outline(character).0.mask(),
                None => self.outline(character).0.stroked(stroke as f64).mask(),
            };
            (mask.left, mask.top) = (mask.left + pen, mask.top + row);
            pen += self.advance(character);
            glyphs.push(mask);
        }
        if glyphs.len() == 1 {
            return glyphs.remove(0);
        }
        glyphs.retain(|m| !m.data.is_empty());
        let edge = |of: fn(&Mask) -> i32| glyphs.iter().map(of).max().unwrap_or(0);
        let (left, top) = (-edge(|m| -m.left), -edge(|m| -m.top));
        let (width, height) = ((edge(|m| m.left + m.width as i32) - left) as usize, (edge(|m| m.top + m.height as i32) - top) as usize);
        let mut data = vec![0; width * height];
        for mask in &glyphs {
            for (row, values) in mask.data.chunks(mask.width).enumerate() {
                let start = (mask.top - top) as usize * width + row * width + (mask.left - left) as usize;
                for (out, value) in data[start..].iter_mut().zip(values) {
                    *out = value.saturating_add(by_255(*out as u32 * (255 - *value as u32)));
                }
            }
        }
        Mask { left, top, width, height, data }
    }
}

/// A product with a part of 255 divided by 255, rounded.
pub fn by_255(product: u32) -> u8 {
    let sum = product + 128;
    ((sum + (sum >> 8)) >> 8) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pen_rounds_corners_and_narrows_holes() {
        let square = |at: f32, size: f32, clockwise: bool| {
            let corners = [(at, at), (at, at + size), (at + size, at + size), (at + size, at)];
            if clockwise { corners.to_vec() } else { corners.into_iter().rev().collect() }
        };
        let mut glyph = Outline::default();
        for corners in [square(0., 20., true), square(4., 12., false)] {
            glyph.move_to(corners[0].0, corners[0].1);
            corners[1..].iter().for_each(|c| glyph.line_to(c.0, c.1));
        }
        let mask = glyph.stroked(4.).mask();
        assert_eq!((mask.left, mask.top, mask.width, mask.height), (-4, -24, 28, 28));
        let at = |x: usize, y: usize| mask.data[y * 28 + x];
        assert_eq!((at(0, 0), at(14, 0), at(0, 14), at(11, 14), at(12, 14), at(15, 14), at(16, 14)), (0, 255, 255, 255, 0, 0, 255));
        assert_eq!((mask.data.iter().filter(|v| **v == 0).count(), at(1, 1)), (20, at(26, 26)));


    }
}
