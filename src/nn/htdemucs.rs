//! Hybrid Transformer Demucs, described as an ONNX graph and fed from the published weights.
//! The STFT, its inverse and the normalization run outside the graph.
use super::{Device, Options, onnx::{Attr, Dim, Graph, Type}, session, torchfile::{Tensor, Tensors, TorchFile}};
use crate::dsp::stft;
use anyhow::{Context, Result, bail, ensure};
use ort::{session::Session, value::Tensor as Value};
use std::path::Path;

pub const RATE: usize = 44100;
/// Training segment of 7.8 seconds; every call processes exactly this many samples.
pub const SAMPLES: usize = 343980;
const FRAMES: usize = SAMPLES.div_ceil(1024);
const BINS: usize = 2048;

struct Net<'a> {
    g: Graph,
    w: &'a Tensors,
}

impl<'a> Net<'a> {
    fn tensor(&self, name: &str) -> Result<&'a Tensor> {
        self.w.get(name).with_context(|| format!("モデルに重みがありません: {name}"))
    }
    fn weight(&mut self, name: &str) -> Result<String> {
        let t = self.tensor(name)?;
        Ok(self.g.floats(&t.shape, &t.data))
    }
    fn conv(&mut self, x: &str, name: &str, stride: &[i64], pads: &[i64], dilation: &[i64]) -> Result<String> {
        let (w, b) = (self.weight(&format!("{name}.weight"))?, self.weight(&format!("{name}.bias"))?);
        let transposed = name.ends_with("conv_tr");
        Ok(self.g.op(if transposed { "ConvTranspose" } else { "Conv" }, &[x, &w, &b],
            &[("strides", Attr::Ints(stride)), ("pads", Attr::Ints(pads)), ("dilations", Attr::Ints(dilation))]))
    }
    fn gelu(&mut self, x: &str) -> String {
        self.g.op("com.microsoft::Gelu", &[x], &[])
    }
    fn glu(&mut self, x: &str) -> String {
        let parts = self.g.split(x, 1, 2);
        let gate = self.g.op("Sigmoid", &[&parts[1]], &[]);
        self.g.op("Mul", &[&parts[0], &gate], &[])
    }
    fn reshape(&mut self, x: &str, shape: &[i64]) -> String {
        let shape = self.g.ints(shape);
        self.g.op("Reshape", &[x, &shape], &[])
    }
    fn transpose(&mut self, x: &str, order: &[i64]) -> String {
        self.g.op("Transpose", &[x], &[("perm", Attr::Ints(order))])
    }
    /// Normalize over everything but the batch, then apply per-channel weight and bias.
    /// `gain` scales the leading channels of the result.
    fn group_norm(&mut self, x: &str, name: &str, last: bool, gain: &[f32]) -> Result<String> {
        let mut factor = [String::new(), String::new()];
        for (slot, part) in factor.iter_mut().zip(["weight", "bias"]) {
            let mut data = self.tensor(&format!("{name}.{part}"))?.data.clone();
            data.iter_mut().zip(gain).for_each(|(value, gain)| *value *= gain);
            *slot = self.g.floats(&if last { [1, data.len()] } else { [data.len(), 1] }, &data);
        }
        Ok(self.g.op("LayerNormalization", &[x, &factor[0], &factor[1]], &[("axis", Attr::Int(1)), ("epsilon", Attr::Float(1e-5))]))
    }
    /// Residual dilated branches on (rows, channels, time).
    fn dconv(&mut self, x: &str, name: &str) -> Result<String> {
        let mut x = x.to_owned();
        for depth in 0..2i64 {
            let (at, dilation) = (format!("{name}.layers.{depth}"), 1 << depth);
            let y = self.conv(&x, &format!("{at}.0"), &[1], &[dilation; 2], &[dilation])?;
            let y = self.group_norm(&y, &format!("{at}.1"), false, &[])?;
            let y = self.gelu(&y);
            let y = self.conv(&y, &format!("{at}.3"), &[1], &[0; 2], &[1])?;
            let y = self.group_norm(&y, &format!("{at}.4"), false, &self.tensor(&format!("{at}.6.scale"))?.data)?;
            let y = self.glu(&y);
            x = self.g.op("Add", &[&x, &y], &[]);
        }
        Ok(x)
    }
    fn freq_dconv(&mut self, x: &str, name: &str, channels: i64, bins: i64) -> Result<String> {
        let time = FRAMES as i64;
        let y = self.transpose(x, &[0, 2, 1, 3]);
        let y = self.reshape(&y, &[bins, channels, time]);
        let y = self.dconv(&y, name)?;
        let y = self.reshape(&y, &[1, bins, channels, time]);
        Ok(self.transpose(&y, &[0, 2, 1, 3]))
    }
    fn layer_norm(&mut self, x: &str, name: &str) -> Result<String> {
        let (w, b) = (self.weight(&format!("{name}.weight"))?, self.weight(&format!("{name}.bias"))?);
        Ok(self.g.op("LayerNormalization", &[x, &w, &b], &[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))]))
    }
    /// Linear layer on (tokens, width).  `part` selects one of the packed projections and
    /// `gain` scales the outputs.
    fn linear(&mut self, x: &str, weight: &str, bias: &str, part: usize, parts: usize, gain: &[f32]) -> Result<String> {
        let (w, b) = (self.tensor(weight)?, self.tensor(bias)?);
        let (rows, cols) = (w.shape[0] / parts, w.shape[1]);
        let mut w = w.data[part * rows * cols..][..rows * cols].to_vec();
        let mut b = b.data[part * rows..][..rows].to_vec();
        for (row, gain) in gain.iter().enumerate() {
            w[row * cols..][..cols].iter_mut().chain([&mut b[row]]).for_each(|value| *value *= gain);
        }
        let (w, b) = (self.g.floats(&[rows, cols], &w), self.g.floats(&[rows], &b));
        Ok(self.g.op("Gemm", &[x, &w, &b], &[("transB", Attr::Int(1))]))
    }
    /// Pre-norm transformer layer over (tokens, width), attending to `other` if given.
    fn layer(&mut self, x: &str, other: Option<&str>, name: &str) -> Result<String> {
        let attention = if other.is_some() { "cross_attn" } else { "self_attn" };
        let query = self.layer_norm(x, &format!("{name}.norm1"))?;
        let key = match other {
            Some(other) => self.layer_norm(other, &format!("{name}.norm2"))?,
            None => query.clone(),
        };
        let mut heads = Vec::new();
        for (part, source) in [&query, &key, &key].into_iter().enumerate() {
            let y = self.linear(source, &format!("{name}.{attention}.in_proj_weight"), &format!("{name}.{attention}.in_proj_bias"), part, 3, &[])?;
            heads.push(self.batch(&y));
        }
        let y = self.g.op("com.microsoft::MultiHeadAttention", &[&heads[0], &heads[1], &heads[2]], &[("num_heads", Attr::Int(8))]);
        let y = self.unbatch(&y);
        let gain = &self.tensor(&format!("{name}.gamma_1.scale"))?.data;
        let y = self.linear(&y, &format!("{name}.{attention}.out_proj.weight"), &format!("{name}.{attention}.out_proj.bias"), 0, 1, gain)?;
        let x = self.g.op("Add", &[x, &y], &[]);
        let y = self.layer_norm(&x, &format!("{name}.{}", if other.is_some() { "norm3" } else { "norm2" }))?;
        let y = self.linear(&y, &format!("{name}.linear1.weight"), &format!("{name}.linear1.bias"), 0, 1, &[])?;
        let y = self.gelu(&y);
        let gain = &self.tensor(&format!("{name}.gamma_2.scale"))?.data;
        let y = self.linear(&y, &format!("{name}.linear2.weight"), &format!("{name}.linear2.bias"), 0, 1, gain)?;
        let x = self.g.op("Add", &[&x, &y], &[]);
        let x = self.batch(&x);
        let x = self.group_norm(&x, &format!("{name}.norm_out"), true, &[])?;
        Ok(self.unbatch(&x))
    }
    fn batch(&mut self, x: &str) -> String {
        let axis = self.g.ints(&[0]);
        self.g.op("Unsqueeze", &[x, &axis], &[])
    }
    fn unbatch(&mut self, x: &str) -> String {
        let axis = self.g.ints(&[0]);
        self.g.op("Squeeze", &[x, &axis], &[])
    }
}

/// Sine and cosine position code of (time, bin), laid out as (time * bins, width).
fn positions_2d(width: usize, bins: usize, frames: usize) -> Vec<f32> {
    let half = width / 2;
    let mut out = vec![0f32; frames * bins * width];
    for (at, row) in out.chunks_exact_mut(width).enumerate() {
        for i in (0..half).step_by(2) {
            let rate = (i as f64 * -(10000f64.ln() / half as f64)).exp();
            let (t, b) = ((at / bins) as f64 * rate, (at % bins) as f64 * rate);
            (row[i], row[i + 1], row[half + i], row[half + i + 1]) = (t.sin() as f32, t.cos() as f32, b.sin() as f32, b.cos() as f32);
        }
    }
    out
}
pub fn positions_1d(width: usize, count: usize) -> Vec<f32> {
    let half = width / 2;
    let mut out = vec![0f32; count * width];
    for (at, row) in out.chunks_exact_mut(width).enumerate() {
        for i in 0..half {
            let phase = at as f64 / 10000f64.powf(i as f64 / (half - 1) as f64);
            (row[i], row[half + i]) = (phase.cos() as f32, phase.sin() as f32);
        }
    }
    out
}

pub fn graph(weights: &Tensors, sources: usize) -> Result<Vec<u8>> {
    let mut n = Net { g: Graph::default(), w: weights };
    let t = FRAMES as i64;
    n.g.input("mag", Type::F32, &[Dim::Is(1), Dim::Is(4), Dim::Is(BINS), Dim::Is(FRAMES)]);
    n.g.input("mix", Type::F32, &[Dim::Is(1), Dim::Is(2), Dim::Is(SAMPLES)]);
    let (mut x, mut xt) = ("mag".to_owned(), "mix".to_owned());
    let (mut skips, mut skips_t, mut lengths) = (Vec::new(), Vec::new(), Vec::new());
    let (mut bins, mut length) = (BINS as i64, SAMPLES as i64);
    for i in 0..4 {
        let channels = 48i64 << i;
        lengths.push(length);
        let extra = (4 - length % 4) % 4;
        length = (length + extra) / 4;
        bins /= 4;
        // Zero padding to a multiple of the stride is folded into the convolution.
        xt = n.conv(&xt, &format!("tencoder.{i}.conv"), &[4], &[2, 2 + extra], &[1])?;
        xt = n.gelu(&xt);
        xt = n.dconv(&xt, &format!("tencoder.{i}.dconv"))?;
        xt = n.conv(&xt, &format!("tencoder.{i}.rewrite"), &[1], &[0; 2], &[1])?;
        xt = n.glu(&xt);
        skips_t.push(xt.clone());
        x = n.conv(&x, &format!("encoder.{i}.conv"), &[4, 1], &[2, 0, 2, 0], &[1, 1])?;
        x = n.gelu(&x);
        x = n.freq_dconv(&x, &format!("encoder.{i}.dconv"), channels, bins)?;
        x = n.conv(&x, &format!("encoder.{i}.rewrite"), &[1, 1], &[0; 4], &[1, 1])?;
        x = n.glu(&x);
        if i == 0 {
            let e = n.tensor("freq_emb.embedding.weight")?;
            let (rows, cols) = (e.shape[0], e.shape[1]);
            // Embedding scale 10 times mixing factor 0.2.
            let table: Vec<f32> = (0..rows * cols).map(|at| e.data[at % rows * cols + at / rows] * 10. * 0.2).collect();
            let table = n.g.floats(&[1, cols, rows, 1], &table);
            x = n.g.op("Add", &[&x, &table], &[]);
        }
        skips.push(x.clone());
    }
    let resample = weights.contains_key("channel_upsampler.weight");
    let width: i64 = if resample { 512 } else { 384 };
    x = n.reshape(&x, &[1, 384, bins * t]);
    if resample {
        x = n.conv(&x, "channel_upsampler", &[1], &[0; 2], &[1])?;
        xt = n.conv(&xt, "channel_upsampler_t", &[1], &[0; 2], &[1])?;
    }
    x = n.reshape(&x, &[1, width, bins, t]);
    x = n.transpose(&x, &[0, 3, 2, 1]);
    x = n.reshape(&x, &[t * bins, width]);
    xt = n.transpose(&xt, &[0, 2, 1]);
    xt = n.unbatch(&xt);
    x = n.layer_norm(&x, "crosstransformer.norm_in")?;
    xt = n.layer_norm(&xt, "crosstransformer.norm_in_t")?;
    let code = n.g.floats(&[(t * bins) as usize, width as usize], &positions_2d(width as usize, bins as usize, FRAMES));
    x = n.g.op("Add", &[&x, &code], &[]);
    let code = n.g.floats(&[length as usize, width as usize], &positions_1d(width as usize, length as usize));
    xt = n.g.op("Add", &[&xt, &code], &[]);
    for i in 0..5 {
        let (name, name_t) = (format!("crosstransformer.layers.{i}"), format!("crosstransformer.layers_t.{i}"));
        let cross = i % 2 == 1;
        let next = n.layer(&x, cross.then_some(&*xt), &name)?;
        xt = n.layer(&xt, cross.then_some(&*x), &name_t)?;
        x = next;
    }
    x = n.reshape(&x, &[1, t, bins, width]);
    x = n.transpose(&x, &[0, 3, 2, 1]);
    xt = n.batch(&xt);
    xt = n.transpose(&xt, &[0, 2, 1]);
    if resample {
        x = n.reshape(&x, &[1, width, bins * t]);
        x = n.conv(&x, "channel_downsampler", &[1], &[0; 2], &[1])?;
        x = n.reshape(&x, &[1, 384, bins, t]);
        xt = n.conv(&xt, "channel_downsampler_t", &[1], &[0; 2], &[1])?;
    }
    for i in 0..4 {
        let channels = 384i64 >> i;
        let (skip, skip_t, target) = (skips.pop().unwrap(), skips_t.pop().unwrap(), lengths.pop().unwrap());
        x = n.g.op("Add", &[&x, &skip], &[]);
        x = n.conv(&x, &format!("decoder.{i}.rewrite"), &[1, 1], &[1; 4], &[1, 1])?;
        x = n.glu(&x);
        x = n.freq_dconv(&x, &format!("decoder.{i}.dconv"), channels, bins)?;
        x = n.conv(&x, &format!("decoder.{i}.conv_tr"), &[4, 1], &[2, 0, 2, 0], &[1, 1])?;
        xt = n.g.op("Add", &[&xt, &skip_t], &[]);
        xt = n.conv(&xt, &format!("tdecoder.{i}.rewrite"), &[1], &[1; 2], &[1])?;
        xt = n.glu(&xt);
        xt = n.dconv(&xt, &format!("tdecoder.{i}.dconv"))?;
        xt = n.conv(&xt, &format!("tdecoder.{i}.conv_tr"), &[4], &[2, 4 * length + 2 - target], &[1])?;
        if i < 3 {
            x = n.gelu(&x);
            xt = n.gelu(&xt);
        }
        bins *= 4;
        length = target;
    }
    n.g.output(&x, "spec", Type::F32, &[Dim::Is(1), Dim::Is(sources * 4), Dim::Is(BINS), Dim::Is(FRAMES)]);
    n.g.output(&xt, "wave", Type::F32, &[Dim::Is(1), Dim::Is(sources * 2), Dim::Is(SAMPLES)]);
    Ok(n.g.finish())
}

pub struct Model {
    session: Session,
    pub sources: Vec<String>,
}

/// Remove mean and (unbiased) standard deviation in place and return them.
fn scale(data: &mut [f32]) -> (f32, f32) {
    let mean = data.iter().map(|v| *v as f64).sum::<f64>() / data.len() as f64;
    let square = data.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>();
    let (mean, std) = (mean as f32, (square / (data.len() - 1) as f64).sqrt() as f32);
    data.iter_mut().for_each(|v| *v = (*v - mean) / (1e-5 + std));
    (mean, std)
}

impl Model {
    pub fn load(path: &Path, device: &Device, options: &Options) -> Result<Self> {
        let mut file = TorchFile::open(path)?;
        let get = |name| file.root.get(name).with_context(|| format!("分離モデルに{name}がありません"));
        let (kwargs, state) = (get("kwargs")?, get("state")?);
        let int = |name| kwargs.get(name).and_then(|v| v.int());
        ensure!(int("nfft") == Some(4096) && int("depth") == Some(4) && int("channels") == Some(48) && int("t_layers") == Some(5), "対応していない分離モデルです");
        let sources: Vec<String> = kwargs.get("sources").map(|v| v.items().iter().filter_map(|v| v.text()).collect()).unwrap_or_default();
        if sources.is_empty() {
            bail!("分離モデルにパート名がありません");
        }
        let weights = file.tensors(&state)?;
        Ok(Self { session: session(&graph(&weights, sources.len())?, device, options)?, sources })
    }

    pub fn run(&mut self, input: Input) -> Result<Output> {
        let Input { spec, wave, std, mean, std_t, mean_t } = input;
        let outputs = self.session.run(ort::inputs![
            "mag" => Value::from_array(([1, 4, BINS, FRAMES], spec))?,
            "mix" => Value::from_array(([1, 2, SAMPLES], wave))?,
        ])?;
        let get = |name: &str| -> Result<Vec<f32>> { Ok(outputs[name].try_extract_tensor::<f32>()?.1.to_vec()) };
        Ok(Output { spec: get("spec")?, wave: get("wave")?, std, mean, std_t, mean_t })
    }
}

/// Spectrum and waveform of exactly [`SAMPLES`] stereo samples, normalized for the network.
pub struct Input {
    spec: Vec<f32>,
    wave: Vec<f32>,
    std: f32,
    mean: f32,
    std_t: f32,
    mean_t: f32,
}
impl Input {
    /// `mix` holds the left channel followed by the right one.
    pub fn new(mut mix: Vec<f32>) -> Self {
        assert_eq!(mix.len(), SAMPLES * 2);
        let mut spec = stft::forward(&mix, SAMPLES, FRAMES);
        let ((mean, std), (mean_t, std_t)) = rayon::join(|| scale(&mut spec), || scale(&mut mix));
        Self { spec, wave: mix, std, mean, std_t, mean_t }
    }
}

/// Raw network output; the inverse transform runs per source and only when asked for.
pub struct Output {
    spec: Vec<f32>,
    wave: Vec<f32>,
    std: f32,
    mean: f32,
    std_t: f32,
    mean_t: f32,
}
impl Output {
    /// Left then right channel of one source.
    pub fn source(&self, index: usize) -> Vec<f32> {
        const SPEC: usize = 4 * BINS * FRAMES;
        let mut out = stft::inverse(&self.spec[index * SPEC..][..SPEC], SAMPLES, FRAMES, self.std, self.mean);
        out.iter_mut().zip(&self.wave[index * 2 * SAMPLES..]).for_each(|(a, b)| *a += b * self.std_t + self.mean_t);
        out
    }
}
