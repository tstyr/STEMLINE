//! Pictures with the few shapes that karaoke needs.  Edges fall on the same pixels as with
//! Pillow, which drew the videos of earlier versions.
use super::text::{Mask, by_255};

pub type Color = [u8; 4];

/// Rows of pixels with red, green and blue, and opacity if `depth` is 4.
pub struct Picture {
    pub width: usize,
    pub height: usize,
    depth: usize,
    pub data: Vec<u8>,
}

fn mix(part: u8, below: u8, above: u8) -> u8 {
    by_255(below as u32 * (255 - part as u32) + above as u32 * part as u32)
}

/// Rows of a quarter of an ellipse, from the middle outwards, with the largest and smallest
/// distance of its curve from the middle.  Distances are in half pixels.
fn quarter(a: i64, b: i64) -> Vec<(i64, i64)> {
    if a < 0 || b < 0 {
        return Vec::new();
    }
    let deviation = |x: i64, y: i64| (a * a * y * y + b * b * x * x - a * a * b * b).abs();
    let (mut x, mut y, mut rows) = (a, b % 2, vec![(a, a)]);
    while (x, y) != (a % 2, b) {
        let mut next = (x, y + 2);
        for other in [(x - 2, y + 2), (x - 2, y)] {
            if x > 1 && deviation(other.0, other.1) < deviation(next.0, next.1) {
                next = other;
            }
        }
        (x, y) = next;
        if y / 2 == rows.len() as i64 {
            rows.push((x, x));
        }
        rows.last_mut().expect("starts with a row").1 = x;
    }
    rows
}

impl Picture {
    pub fn new(width: usize, height: usize, depth: usize, color: Color) -> Self {
        Self { width, height, depth, data: color[..depth].repeat(width * height) }
    }
    /// Fill an area; the right and lower edge belong to it.
    pub fn rectangle(&mut self, [left, top, right, bottom]: [i64; 4], color: Color) {
        let (left, right) = (left.max(0) as usize, (right + 1).clamp(0, self.width as i64) as usize);
        for y in top.max(0)..(bottom + 1).min(self.height as i64) {
            let row = y as usize * self.width;
            if left < right {
                self.data[(row + left) * self.depth..(row + right) * self.depth].chunks_exact_mut(self.depth).for_each(|pixel| pixel.copy_from_slice(&color[..pixel.len()]));
            }
        }
    }
    /// Fill an area with round corners, and draw a line of the given width along its edge.
    pub fn rounded(&mut self, [left, top, right, bottom]: [i64; 4], radius: i64, fill: Color, outline: Option<(Color, i64)>) {
        let (width, height) = (right - left, bottom - top);
        // Sides without a straight part belong to one arc.
        let mut size = width.min(height).min(radius * 2);
        let round_width = size >= width - 1;
        if round_width {
            size = width;
        }
        let round_height = size >= height - 1;
        if round_height {
            size = height;
        }
        let (a, b) = if round_width && round_height { (width, height) } else { (size, size) };
        if size == 0 {
            self.rectangle([left, top, right, bottom], fill);
            if let Some((color, line)) = outline {
                for i in 0..line {
                    self.rectangle([left, top + i, right, top + i], color);
                    self.rectangle([left, bottom - i, right, bottom - i], color);
                    let (from, to) = (top + line, bottom - line + 1);
                    self.rectangle([right - i, from.min(to), right - i, from.max(to)], color);
                    self.rectangle([left + i, from.min(to), left + i, from.max(to)], color);
                }
            }
            return;
        }
        let inset = size / 2 + 1;
        let outer = quarter(a, b);
        self.rectangle([left, top + inset, right, bottom - inset], fill);
        for (row, (far, _)) in outer.iter().enumerate() {
            let (y, x) = ((b - b % 2 - 2 * row as i64) / 2, (a - far) / 2);
            self.rectangle([left + x, top + y, right - x, top + y], fill);
            self.rectangle([left + x, bottom - y, right - x, bottom - y], fill);
        }
        let Some((color, line)) = outline else { return };
        let inner = quarter(a - 2 * (line - 1), b - 2 * (line - 1));
        for (row, (far, _)) in outer.iter().enumerate() {
            let near = inner.get(row).map_or(a % 2, |r| r.1);
            let (y, from, to) = ((b - b % 2 - 2 * row as i64) / 2, (a - far) / 2, (a - near) / 2);
            for y in [top + y, bottom - y] {
                self.rectangle([left + from, y, left + to, y], color);
                self.rectangle([right - to, y, right - from, y], color);
            }
        }
        if !round_width {
            self.rectangle([left + inset, top, right - inset, top + line - 1], color);
            self.rectangle([left + inset, bottom - line + 1, right - inset, bottom], color);
        }
        if !round_height {
            self.rectangle([left, top + inset, left + line - 1, bottom - inset], color);
            self.rectangle([right - line + 1, top + inset, right, bottom - inset], color);
        }
    }
    /// Fill a triangle that points down from its upper edge.
    pub fn arrow(&mut self, [left, right, top]: [i64; 3], (x, y): (i64, i64), color: Color) {
        self.rectangle([left, top, right, top], color);
        let slope = |from: i64| (x - from) as f32 / (y - top) as f32;
        for row in 0..=y - top {
            let edge = |from: i64| row as f32 * slope(from) + from as f32;
            self.rectangle([(edge(left) + 0.5).floor() as i64, top + row, (edge(right) - 0.5).ceil() as i64, top + row], color);
        }
    }
    /// Draw text.
    pub fn ink(&mut self, mask: &Mask, color: Color) {
        for (row, values) in mask.data.chunks(mask.width.max(1)).enumerate() {
            let y = mask.top as i64 + row as i64;
            if y < 0 || y >= self.height as i64 {
                continue;
            }
            for (column, &part) in values.iter().enumerate() {
                let x = mask.left as i64 + column as i64;
                if part == 0 || x < 0 || x >= self.width as i64 {
                    continue;
                }
                let at = (y as usize * self.width + x as usize) * self.depth;
                let out = &mut self.data[at..at + self.depth];
                // Transparent pixels have no colour that could shine through.
                let tint = if out.get(3) == Some(&0) { 255 } else { part };
                for (i, out) in out.iter_mut().enumerate() {
                    *out = mix(if i == 3 { part } else { tint }, *out, color[i]);
                }
            }
        }
    }
    /// Put an area of a picture with opacity on this one, its upper left corner at `x` and `y`.
    pub fn paste(&mut self, layer: &Picture, [left, top, right, bottom]: [usize; 4], x: i64, y: i64) {
        let skip = (-x).max(0) as usize;
        let count = (right.saturating_sub(left) as i64).min(self.width as i64 - x) - skip as i64;
        if count <= 0 {
            return;
        }
        for row in top..bottom {
            let target = y + (row - top) as i64;
            if target < 0 || target >= self.height as i64 {
                continue;
            }
            let from = (row * layer.width + left + skip) * 4;
            let to = (target as usize * self.width + (x + skip as i64) as usize) * self.depth;
            let pixels = layer.data[from..from + count as usize * 4].as_chunks::<4>().0;
            for (above, out) in pixels.iter().zip(self.data[to..to + count as usize * self.depth].chunks_exact_mut(self.depth)) {
                match (above[3], out) {
                    (0, _) => (),
                    (255, out) => out.copy_from_slice(&above[..out.len()]),
                    (part, [red, green, blue]) => (*red, *green, *blue) = (mix(part, *red, above[0]), mix(part, *green, above[1]), mix(part, *blue, above[2])),
                    (part, out) => {
                        let (part, below) = (part as u32, out[3] as u32);
                        let opacity = part * 255 + below * (255 - part);
                        // Seven more bits for the weights of both colours.
                        let weight = part * 255 * 255 * 128 / opacity;
                        for i in 0..3 {
                            let sum = above[i] as u32 * weight + out[i] as u32 * (255 * 128 - weight) + (128 << 7);
                            out[i] = ((((sum >> 8) + sum) >> 8) >> 7) as u8;
                        }
                        out[3] = by_255(opacity);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_cover_the_same_pixels_as_in_earlier_videos() {
        let mut picture = Picture::new(15, 19, 3, *b".  .");
        picture.rounded([1, 1, 13, 9], 3, *b"o  .", Some((*b"#  .", 1)));
        picture.rounded([0, 11, 8, 17], 5, *b"o  .", Some((*b"#  .", 2)));
        picture.arrow([10, 14, 12], (12, 17), *b"v  .");
        let rows: Vec<String> = picture.data.chunks(45).map(|row| row.iter().step_by(3).map(|v| *v as char).collect()).collect();
        assert_eq!(rows, [
            "...............",
            "...#########...",
            "..#ooooooooo#..",
            ".#ooooooooooo#.",
            ".#ooooooooooo#.",
            ".#ooooooooooo#.",
            ".#ooooooooooo#.",
            ".#ooooooooooo#.",
            "..#ooooooooo#..",
            "...#########...",
            "...............",
            "..#####........",
            ".#######..vvvvv",
            "##ooooo##.vvvvv",
            "##ooooo##..vvv.",
            "##ooooo##..vvv.",
            ".#######....v..",
            "..#####.....v..",
            "...............",
        ]);
    }

    #[test]
    fn opacity_of_layers_adds_up() {
        let mut layer = Picture::new(1, 1, 4, [0; 4]);
        layer.ink(&Mask { width: 1, height: 1, data: vec![128], ..Mask::default() }, [200, 100, 0, 255]);
        assert_eq!(layer.data, [200, 100, 0, 128]);
        let (mut solid, mut clear) = (Picture::new(2, 1, 3, [0, 0, 100, 255]), Picture::new(1, 1, 4, [0, 0, 100, 128]));
        solid.paste(&layer, [0, 0, 1, 1], 1, 0);
        clear.paste(&layer, [0, 0, 1, 1], 0, 0);
        assert_eq!((solid.data, clear.data), (vec![0, 0, 100, 100, 50, 50], vec![134, 67, 33, 192]));
    }
}
