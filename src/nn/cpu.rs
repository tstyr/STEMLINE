//! CPU evaluation of the note transcription transformer.
//!
//! One token needs every weight once, so speed is limited by memory bandwidth.  Weights are
//! kept in half precision and widened while they are read; all arithmetic is single precision.
use half::f16;
use rayon::prelude::*;

pub struct Matrix {
    pub inputs: usize,
    pub data: Vec<f16>,
}

pub struct Layer {
    pub norm1: [Vec<f32>; 2],
    pub qkv: Matrix,
    pub join: Matrix,
    pub norm2: [Vec<f32>; 2],
    pub widen: Matrix,
    pub narrow: Matrix,
}

pub struct Transformer {
    pub dim: usize,
    pub heads: usize,
    pub layers: Vec<Layer>,
    pub norm: [Vec<f32>; 2],
    pub head: Matrix,
}

/// Keys and values per layer and head, one row per token.
#[derive(Default)]
pub struct Memory {
    heads: Vec<(Vec<f32>, Vec<f32>)>,
}

#[inline(always)]
fn dot_lanes<const FUSED: bool>(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [[0f32; 8]; 4];
    let (x, y) = (a.chunks_exact(32), b.chunks_exact(32));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (x, y) in x.zip(y) {
        for lane in 0..4 {
            for i in 0..8 {
                let (x, y) = (x[lane * 8 + i], y[lane * 8 + i]);
                sum[lane][i] = if FUSED { x.mul_add(y, sum[lane][i]) } else { sum[lane][i] + x * y };
            }
        }
    }
    sum.iter().flatten().sum::<f32>() + rest
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;
    use std::{arch::x86_64::*, sync::LazyLock};
    pub static AVAILABLE: LazyLock<bool> = LazyLock::new(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"));

    #[target_feature(enable = "avx2,fma")]
    pub fn dot(a: &[f32], b: &[f32]) -> f32 {
        dot_lanes::<true>(a, b)
    }
    #[target_feature(enable = "avx2,fma")]
    pub fn add(out: &mut [f32], gain: f32, row: &[f32]) {
        out.iter_mut().zip(row).for_each(|(o, v)| *o = gain.mul_add(*v, *o));
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub fn unpack(row: &[f16], out: &mut [f32]) {
        let whole = row.len().min(out.len()) / 8 * 8;
        for i in (0..whole).step_by(8) {
            // SAFETY: both slices hold at least `i + 8` elements; unaligned access is allowed.
            unsafe { _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(i).cast()))) };
        }
        out[whole..].iter_mut().zip(&row[whole..]).for_each(|(o, v)| *o = v.to_f32());
    }
    /// Dot product of a half precision row without an intermediate buffer.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub fn dot_half(row: &[f16], x: &[f32]) -> f32 {
        let size = row.len().min(x.len());
        let whole = size / 32 * 32;
        let mut sum = [_mm256_setzero_ps(); 4];
        for i in (0..whole).step_by(32) {
            for (lane, sum) in sum.iter_mut().enumerate() {
                let at = i + lane * 8;
                // SAFETY: `at + 8 <= whole`, which is within both slices.
                let (w, v) = unsafe { (_mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(at).cast())), _mm256_loadu_ps(x.as_ptr().add(at))) };
                *sum = _mm256_fmadd_ps(w, v, *sum);
            }
        }
        let total = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]), _mm256_add_ps(sum[2], sum[3]));
        let mut lanes = [0f32; 8];
        // SAFETY: the buffer holds exactly eight values.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), total) };
        lanes.iter().sum::<f32>() + row[whole..size].iter().zip(&x[whole..size]).map(|(w, v)| w.to_f32() * v).sum::<f32>()
    }
}

macro_rules! pick {
    ($name:ident($($arg:expr),*), $plain:expr) => {{
        #[cfg(target_arch = "x86_64")]
        if *wide::AVAILABLE {
            // SAFETY: the required CPU features were detected.
            return unsafe { wide::$name($($arg),*) };
        }
        $plain
    }};
}
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    pick!(dot(a, b), dot_lanes::<false>(a, b))
}
#[inline]
fn add(out: &mut [f32], gain: f32, row: &[f32]) {
    pick!(add(out, gain, row), out.iter_mut().zip(row).for_each(|(o, v)| *o += gain * v))
}
fn unpack(row: &[f16], out: &mut [f32]) {
    pick!(unpack(row, out), out.iter_mut().zip(row).for_each(|(o, v)| *o = v.to_f32()))
}
fn dot_half(row: &[f16], x: &[f32]) -> f32 {
    pick!(dot_half(row, x), row.iter().zip(x).map(|(w, v)| w.to_f32() * v).sum())
}

impl Matrix {
    /// `x` holds rows of `inputs` values; the result has one row of outputs for each.
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let (rows, outputs) = (x.len() / self.inputs, self.data.len() / self.inputs);
        if rows == 1 {
            let mut out = vec![0f32; outputs];
            out.par_chunks_mut(64).zip(self.data.par_chunks(64 * self.inputs)).for_each(|(out, weights)| {
                out.iter_mut().zip(weights.chunks_exact(self.inputs)).for_each(|(o, row)| *o = dot_half(row, x));
            });
            return out;
        }
        // Rows of weights are widened once per block of tokens that fits the second-level cache.
        const TOKENS: usize = 32;
        let mut flipped = vec![0f32; outputs * rows];
        flipped.par_chunks_mut(16 * rows).zip(self.data.par_chunks(16 * self.inputs)).for_each_init(|| vec![0f32; 16 * self.inputs], |wide, (out, weights)| {
            let count = weights.len() / self.inputs;
            unpack(weights, &mut wide[..weights.len()]);
            for (block, x) in x.chunks(TOKENS * self.inputs).enumerate() {
                for row in 0..count {
                    let weights = &wide[row * self.inputs..][..self.inputs];
                    for (o, x) in out[row * rows + block * TOKENS..].iter_mut().zip(x.chunks_exact(self.inputs)) {
                        *o = dot(weights, x);
                    }
                }
            }
        });
        let mut out = vec![0f32; outputs * rows];
        out.par_chunks_exact_mut(outputs).enumerate().for_each(|(row, out)| out.iter_mut().enumerate().for_each(|(i, o)| *o = flipped[i * rows + row]));
        out
    }
}

fn norm(x: &[f32], [weight, bias]: &[Vec<f32>; 2]) -> Vec<f32> {
    let size = weight.len();
    let mut out = x.to_vec();
    out.par_chunks_exact_mut(size).for_each(|row| {
        let mean = row.iter().sum::<f32>() / size as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / size as f32;
        let scale = (variance + 1e-5).sqrt().recip();
        row.iter_mut().zip(weight).zip(bias).for_each(|((v, w), b)| *v = (*v - mean) * scale * w + b);
    });
    out
}

impl Transformer {
    /// Append rows of input embeddings to `memory` and return the logits of the last one.
    pub fn run(&self, mut x: Vec<f32>, memory: &mut Memory) -> Vec<f32> {
        let (dim, heads, size) = (self.dim, self.heads, self.dim / self.heads);
        let rows = x.len() / dim;
        memory.heads.resize_with(self.layers.len() * heads, Default::default);
        for (layer, memory) in self.layers.iter().zip(memory.heads.chunks_exact_mut(heads)) {
            let packed = layer.qkv.apply(&norm(&x, &layer.norm1));
            let results: Vec<Vec<f32>> = memory.par_iter_mut().enumerate().map(|(head, (keys, values))| {
                let part = |row: usize, kind: usize| &packed[(row * 3 + kind) * dim + head * size..][..size];
                let past = keys.len() / size;
                for row in 0..rows {
                    keys.extend_from_slice(part(row, 1));
                    values.extend_from_slice(part(row, 2));
                }
                let scale = (size as f32).sqrt().recip();
                let mut out = vec![0f32; rows * size];
                let mut scores = Vec::with_capacity(past + rows);
                for (row, out) in out.chunks_exact_mut(size).enumerate() {
                    let query = part(row, 0);
                    scores.clear();
                    scores.extend(keys.chunks_exact(size).take(past + row + 1).map(|key| dot(query, key) * scale));
                    let highest = scores.iter().copied().fold(f32::MIN, f32::max);
                    scores.iter_mut().for_each(|s| *s = (*s - highest).exp());
                    let total = scores.iter().sum::<f32>().recip();
                    scores.iter().zip(values.chunks_exact(size)).for_each(|(s, value)| add(out, s * total, value));
                }
                out
            }).collect();
            let mut joined = vec![0f32; rows * dim];
            for (row, out) in joined.chunks_exact_mut(dim).enumerate() {
                out.chunks_exact_mut(size).zip(&results).for_each(|(out, head)| out.copy_from_slice(&head[row * size..][..size]));
            }
            x.iter_mut().zip(layer.join.apply(&joined)).for_each(|(x, y)| *x += y);
            let mut wide = layer.widen.apply(&norm(&x, &layer.norm2));
            wide.par_chunks_mut(1024).for_each(|part| part.iter_mut().for_each(|v| *v *= 0.5 * (1. + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2))));
            x.iter_mut().zip(layer.narrow.apply(&wide)).for_each(|(x, y)| *x += y);
        }
        self.head.apply(&norm(&x[(rows - 1) * dim..], &self.norm))
    }
}
