//! The Whisper network (published by OpenAI under the MIT licence) as ONNX graphs.
//!
//! The encoder reads 30 seconds and stores the keys and values of the cross attention, which
//! the decoder then uses to write text token by token, and to say when each token is sung.
//! Weights are graph inputs, so all graphs share one copy in device memory.
use super::FRAMES;
use crate::nn::{Device, Options, onnx::{Attr, Dim, Graph, Type}, pool::{Named, Pool, tensor}, session, torchfile::TorchFile};
use anyhow::{Context, Result, ensure};
use ort::{memory::MemoryInfo, session::{IoBinding, Session}, value::Tensor};
use std::path::Path;

/// Length of the encoded audio, in steps of 20 ms.
pub const STEPS: usize = FRAMES / 2;
/// Start tokens and at most 224 written ones.
const WINDOW: usize = 228;
/// Text lengths with a graph of their own for word timing; the last is the model's limit.
const LENGTHS: [usize; 4] = [64, 128, 256, 448];

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub mels: usize,
    pub vocabulary: usize,
    dim: usize,
    heads: usize,
    layers: usize,
    half: bool,
}

/// Attention heads (layer, head) that follow the audio, for models by number of layers.
fn timing_heads(layers: usize) -> &'static [(usize, usize)] {
    match layers {
        4 => &[(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
        6 => &[(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)],
        12 => &[(5, 3), (5, 9), (8, 0), (8, 4), (8, 7), (8, 8), (9, 0), (9, 7), (9, 9), (10, 5)],
        24 => &[(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
        _ => &[(7, 0), (10, 17), (12, 18), (13, 12), (16, 1), (17, 14), (19, 11), (21, 4), (24, 1), (25, 6)],
    }
}

/// A weight as the graphs use it: checkpoint tensors joined along the first axis.
struct Weight {
    name: String,
    parts: Vec<String>,
    shape: Vec<usize>,
    half: bool,
}

impl Config {
    fn head(&self) -> usize {
        self.dim / self.heads
    }
    fn kind(&self) -> Type {
        if self.half { Type::F16 } else { Type::F32 }
    }

    fn weights(&self, encoder: bool) -> Vec<Weight> {
        let d = self.dim;
        let mut all = Vec::new();
        let mut add = |name: String, parts: &[&str], shape: &[usize], half: bool| {
            let parts = parts.iter().map(|part| format!("{name}{part}")).collect();
            all.push(Weight { name, parts, shape: shape.to_vec(), half: half && self.half });
        };
        let side = if encoder { "encoder" } else { "decoder" };
        for i in 0..self.layers {
            let at = format!("{side}.blocks.{i}");
            for name in ["attn_ln", "cross_attn_ln", "mlp_ln"].iter().filter(|n| !encoder || **n != "cross_attn_ln") {
                add(format!("{at}.{name}"), &[".weight"], &[d], false);
                add(format!("{at}.{name}.bias"), &[""], &[d], false);
            }
            add(format!("{at}.attn"), &[".query.weight", ".key.weight", ".value.weight"], &[3 * d, d], true);
            // Keys have no bias.
            add(format!("{at}.attn.bias"), &[], &[3 * d], true);
            let cross: &[&str] = if encoder { &[] } else { &["cross_attn.query", "cross_attn.out"] };
            for (name, rows, columns) in ["attn.out"].iter().chain(cross).map(|n| (*n, d, d)).chain([("mlp.0", 4 * d, d), ("mlp.2", d, 4 * d)]) {
                add(format!("{at}.{name}"), &[".weight"], &[rows, columns], true);
                add(format!("{at}.{name}.bias"), &[""], &[rows], true);
            }
            if encoder {
                let at = format!("decoder.blocks.{i}.cross_attn");
                for name in ["key", "value"] {
                    add(format!("{at}.{name}"), &[".weight"], &[d, d], true);
                }
                add(format!("{at}.value.bias"), &[""], &[d], true);
            }
        }
        let last = if encoder { "ln_post" } else { "ln" };
        add(format!("{side}.{last}"), &[".weight"], &[d], false);
        add(format!("{side}.{last}.bias"), &[""], &[d], false);
        if encoder {
            add("encoder.positional_embedding".into(), &[""], &[STEPS, d], false);
            for (name, inputs) in [("encoder.conv1", self.mels), ("encoder.conv2", d)] {
                add(name.into(), &[".weight"], &[d, inputs, 3], true);
                add(format!("{name}.bias"), &[""], &[d], true);
            }
        } else {
            add("decoder.positional_embedding".into(), &[""], &[LENGTHS[3], d], false);
            add("decoder.token_embedding.weight".into(), &[""], &[self.vocabulary, d], true);
        }
        all
    }
}

/// Layers shared by the graphs.  The sum that runs through all layers and its normalisation
/// stay in single precision.
struct Builder {
    g: Graph,
    c: Config,
    scale: String,
}
impl Builder {
    fn new(c: Config, encoder: bool) -> Self {
        let mut g = Graph::default();
        for w in c.weights(encoder) {
            g.input(&w.name, if w.half { Type::F16 } else { Type::F32 }, &w.shape.iter().copied().map(Dim::Is).collect::<Vec<_>>());
        }
        let mut b = Self { g, c, scale: String::new() };
        b.scale = b.number((c.head() as f32).sqrt().recip());
        b
    }
    fn number(&mut self, value: f32) -> String {
        self.numbers(&[1], &[value])
    }
    fn numbers(&mut self, shape: &[usize], data: &[f32]) -> String {
        if !self.c.half {
            return self.g.floats(shape, data);
        }
        let data: Vec<half::f16> = data.iter().map(|v| half::f16::from_f32(*v)).collect();
        self.g.constant(Type::F16, shape, bytemuck::cast_slice(&data))
    }
    fn hidden(&self) -> f32 {
        if self.c.half { -6e4 } else { -1e9 }
    }
    fn cast(&mut self, x: String, to: Type) -> String {
        if self.c.half { self.g.op("Cast", &[&x], &[("to", Attr::Int(to as i64))]) } else { x }
    }
    fn norm(&mut self, x: &str, name: &str) -> String {
        let y = self.g.op("LayerNormalization", &[x, name, &format!("{name}.bias")], &[("axis", Attr::Int(-1)), ("epsilon", Attr::Float(1e-5))]);
        self.cast(y, self.c.kind())
    }
    fn linear(&mut self, x: &str, name: &str, bias: bool) -> String {
        let offset = format!("{name}.bias");
        self.g.op("Gemm", &if bias { vec![x, name, &offset] } else { vec![x, name] }, &[("transB", Attr::Int(1))])
    }
    /// (rows, width) to (batch, heads, rows / batch, head width); keys have the last two swapped.
    fn heads(&mut self, x: &str, batch: usize, key: bool) -> String {
        let shape = self.g.ints(&[batch as i64, -1, self.c.heads as i64, self.c.head() as i64]);
        let y = self.g.op("Reshape", &[x, &shape], &[]);
        self.g.op("Transpose", &[&y], &[("perm", Attr::Ints(if key { &[0, 2, 3, 1] } else { &[0, 2, 1, 3] }))])
    }
    fn join(&mut self, x: &str) -> String {
        let y = self.g.op("Transpose", &[x], &[("perm", Attr::Ints(&[0, 2, 1, 3]))]);
        let shape = self.g.ints(&[-1, self.c.dim as i64]);
        self.g.op("Reshape", &[&y, &shape], &[])
    }
    fn scores(&mut self, q: &str, k: &str) -> String {
        let q = self.g.op("Mul", &[q, &self.scale], &[]);
        self.g.op("MatMul", &[&q, k], &[])
    }
    fn attend(&mut self, scores: &str, v: &str) -> String {
        let y = self.g.op("Softmax", &[scores], &[("axis", Attr::Int(3))]);
        let y = self.g.op("MatMul", &[&y, v], &[]);
        self.join(&y)
    }
    fn add(&mut self, x: &str, y: String) -> String {
        let y = self.cast(y, Type::F32);
        self.g.op("Add", &[x, &y], &[])
    }
    /// Queries, keys and values of the self attention of rows `x`.
    fn project(&mut self, x: &str, at: &str, batch: usize) -> [String; 3] {
        let y = self.norm(x, &format!("{at}.attn_ln"));
        let y = self.linear(&y, &format!("{at}.attn"), true);
        let parts = self.g.split(&y, 1, 3);
        [0, 1, 2].map(|part| self.heads(&parts[part], batch, part == 1))
    }
    fn mlp(&mut self, x: &str, at: &str) -> String {
        let y = self.norm(x, &format!("{at}.mlp_ln"));
        let y = self.linear(&y, &format!("{at}.mlp.0"), true);
        let y = self.g.op("com.microsoft::Gelu", &[&y], &[]);
        let y = self.linear(&y, &format!("{at}.mlp.2"), true);
        self.add(x, y)
    }
    fn cross_shapes(&self) -> [[Dim<'static>; 4]; 2] {
        let (h, d) = (self.c.heads, self.c.head());
        [[1, h, d, STEPS].map(Dim::Is), [1, h, STEPS, d].map(Dim::Is)]
    }

    /// Log-mel spectrogram to the keys and values of all decoder layers.
    fn encoder(mut self) -> Vec<u8> {
        let (c, kind) = (self.c, self.c.kind());
        self.g.input("mel", kind, &[1, c.mels, FRAMES].map(Dim::Is));
        let mut x = "mel".to_owned();
        for (name, stride) in [("encoder.conv1", 1), ("encoder.conv2", 2)] {
            let y = self.g.op("Conv", &[&x, name, &format!("{name}.bias")], &[("pads", Attr::Ints(&[1, 1])), ("strides", Attr::Ints(&[stride]))]);
            x = self.g.op("com.microsoft::Gelu", &[&y], &[]);
        }
        let shape = self.g.ints(&[c.dim as i64, STEPS as i64]);
        let y = self.g.op("Reshape", &[&x, &shape], &[]);
        let y = self.g.op("Transpose", &[&y], &[("perm", Attr::Ints(&[1, 0]))]);
        x = self.add("encoder.positional_embedding", y);
        for i in 0..c.layers {
            let at = format!("encoder.blocks.{i}");
            let [q, k, v] = self.project(&x, &at, 1);
            let y = self.scores(&q, &k);
            let y = self.attend(&y, &v);
            let y = self.linear(&y, &format!("{at}.attn.out"), true);
            x = self.add(&x, y);
            x = self.mlp(&x, &at);
        }
        let x = self.norm(&x, "encoder.ln_post");
        let [shape_k, shape_v] = self.cross_shapes();
        for i in 0..c.layers {
            for (name, short, is_key, shape) in [("key", "k", true, &shape_k), ("value", "v", false, &shape_v)] {
                let y = self.linear(&x, &format!("decoder.blocks.{i}.cross_attn.{name}"), !is_key);
                let y = self.heads(&y, 1, is_key);
                self.g.output(&y, &format!("cross_{short}{i}"), kind, shape);
            }
        }
        self.g.finish()
    }

    /// Cross attention and feed-forward part of a decoder layer, with the attention scores.
    fn listen(&mut self, x: &str, i: usize) -> (String, String) {
        let at = format!("decoder.blocks.{i}");
        for (short, shape) in ["k", "v"].into_iter().zip(self.cross_shapes()) {
            self.g.input(&format!("cross_{short}{i}"), self.c.kind(), &shape);
        }
        let y = self.norm(x, &format!("{at}.cross_attn_ln"));
        let y = self.linear(&y, &format!("{at}.cross_attn.query"), true);
        // Texts decoded side by side listen to the same audio, like the rows of one text.
        let q = self.heads(&y, 1, false);
        let scores = self.scores(&q, &format!("cross_k{i}"));
        let y = self.attend(&scores, &format!("cross_v{i}"));
        let y = self.linear(&y, &format!("{at}.cross_attn.out"), true);
        let x = self.add(x, y);
        (self.mlp(&x, &at), scores)
    }
    fn embed(&mut self, tokens: &str, positions: &str) -> String {
        let y = self.g.op("Gather", &["decoder.token_embedding.weight", tokens], &[("axis", Attr::Int(0))]);
        let p = self.g.op("Gather", &["decoder.positional_embedding", positions], &[("axis", Attr::Int(0))]);
        self.add(&p, y)
    }
    fn logits(&mut self, x: &str) -> String {
        let y = self.norm(x, "decoder.ln");
        let y = self.linear(&y, "decoder.token_embedding.weight", false);
        self.cast(y, Type::F32)
    }

    /// One token for each of `batch` texts.  Text number `n` continues text `source[n]`.
    fn step(mut self, batch: usize) -> Vec<u8> {
        let (c, kind) = (self.c, self.c.kind());
        self.g.input("tokens", Type::I64, &[Dim::Is(batch)]);
        self.g.input("position", Type::I64, &[Dim::Is(1)]);
        self.g.input("mask", kind, &[1, 1, 1, WINDOW].map(Dim::Is));
        self.g.input("at", Type::Bool, &[1, 1, 1, WINDOW].map(Dim::Is));
        self.g.input("at_t", Type::Bool, &[1, 1, WINDOW, 1].map(Dim::Is));
        if batch > 1 {
            self.g.input("source", Type::I64, &[Dim::Is(batch)]);
        }
        let mut x = self.embed("tokens", "position");
        let mut caches = Vec::new();
        for i in 0..c.layers {
            let at = format!("decoder.blocks.{i}");
            let [q, k, v] = self.project(&x, &at, batch);
            let [k, v] = [(k, "k", "at", [batch, c.heads, c.head(), WINDOW]), (v, "v", "at_t", [batch, c.heads, WINDOW, c.head()])].map(|(new, short, at, shape)| {
                let mut old = format!("{short}{i}");
                self.g.input(&old, kind, &shape.map(Dim::Is));
                if batch > 1 {
                    old = self.g.op("Gather", &[&old, "source"], &[("axis", Attr::Int(0))]);
                }
                let all = self.g.op("Where", &[at, &new, &old], &[]);
                caches.push((all.clone(), format!("new_{short}{i}"), shape));
                all
            });
            let y = self.scores(&q, &k);
            let y = self.g.op("Add", &[&y, "mask"], &[]);
            let y = self.attend(&y, &v);
            let y = self.linear(&y, &format!("{at}.attn.out"), true);
            x = self.add(&x, y);
            x = self.listen(&x, i).0;
        }
        let y = self.logits(&x);
        self.g.output(&y, "logits", Type::F32, &[batch, c.vocabulary].map(Dim::Is));
        for (value, name, shape) in caches {
            self.g.output(&value, &name, kind, &shape.map(Dim::Is));
        }
        self.g.finish()
    }

    /// Scores between a complete text and the audio, and the probability of each next token.
    fn timing(mut self, length: usize) -> Vec<u8> {
        let c = self.c;
        self.g.input("tokens", Type::I64, &[Dim::Is(length)]);
        self.g.input("next", Type::I64, &[length, 1].map(Dim::Is));
        let positions = self.g.ints(&(0..length as i64).collect::<Vec<_>>());
        let hidden = self.hidden();
        let causal: Vec<f32> = (0..length * length).map(|i| if i % length > i / length { hidden } else { 0. }).collect();
        let causal = self.numbers(&[1, 1, length, length], &causal);
        let mut x = self.embed("tokens", &positions);
        let mut found = Vec::new();
        for i in 0..c.layers {
            let at = format!("decoder.blocks.{i}");
            let [q, k, v] = self.project(&x, &at, 1);
            let y = self.scores(&q, &k);
            let y = self.g.op("Add", &[&y, &causal], &[]);
            let y = self.attend(&y, &v);
            let y = self.linear(&y, &format!("{at}.attn.out"), true);
            x = self.add(&x, y);
            let (y, scores) = self.listen(&x, i);
            x = y;
            let heads: Vec<i64> = timing_heads(c.layers).iter().filter(|(layer, _)| *layer == i).map(|(_, head)| *head as i64).collect();
            if !heads.is_empty() {
                let heads = self.g.ints(&heads);
                found.push(self.g.op("Gather", &[&scores, &heads], &[("axis", Attr::Int(1))]));
            }
        }
        let y = self.logits(&x);
        // Only text tokens compete with each other here.
        let [from, to, axis] = [0, super::tokenizer::Tokenizer::END as i64, 1].map(|v| self.g.ints(&[v]));
        let y = self.g.op("Slice", &[&y, &from, &to, &axis], &[]);
        let y = self.g.op("Softmax", &[&y], &[("axis", Attr::Int(1))]);
        let y = self.g.op("GatherElements", &[&y, "next"], &[("axis", Attr::Int(1))]);
        self.g.output(&y, "probabilities", Type::F32, &[length, 1].map(Dim::Is));
        let y = self.g.op("Concat", &found.iter().map(String::as_str).collect::<Vec<_>>(), &[("axis", Attr::Int(1))]);
        let y = self.cast(y, Type::F32);
        self.g.output(&y, "scores", Type::F32, &[1, timing_heads(c.layers).len(), length, STEPS].map(Dim::Is));
        self.g.finish()
    }
}

/// The decoder for a fixed number of texts, with two bindings that alternate between two caches.
struct Stepper {
    batch: usize,
    session: Session,
    bindings: [IoBinding; 2],
    _caches: [Named; 2],
}

pub struct Network {
    pub config: Config,
    device: Device,
    encoder: (Session, IoBinding),
    steppers: Vec<Stepper>,
    timing: Vec<(usize, Session, IoBinding)>,
    weights: Named,
    cross: Named,
    _encoder_weights: Named,
    // Dropped last: it owns the memory of the tensors above.
    pool: Pool,
}

fn options() -> Options {
    Options { fusion: true, ..Default::default() }
}
fn flags(shape: [usize; 4], at: usize) -> Result<Tensor<bool>> {
    Ok(Tensor::from_array((shape, (0..WINDOW).map(|i| i == at).collect::<Vec<_>>()))?)
}

impl Network {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut file = TorchFile::open(path)?;
        let dims = file.root.get("dims").context("歌詞モデルの形式が不正です")?;
        let size = |name: &str| dims.get(name).and_then(|v| v.int()).map(|v| v as usize).context("歌詞モデルの形が不正です");
        let mut config = Config { mels: size("n_mels")?, vocabulary: size("n_vocab")?, dim: size("n_text_state")?, heads: size("n_text_head")?, layers: size("n_text_layer")?, half: false };
        ensure!(size("n_audio_layer")? == config.layers && size("n_audio_state")? == config.dim && size("n_audio_ctx")? == STEPS && size("n_text_ctx")? == LENGTHS[3] && config.vocabulary >= 51865, "この歌詞モデルには対応していません");
        // Files hold half precision.  The larger models also run in it, to fit into 8 GB.
        config.half = device.is_gpu() && path.metadata()?.len() > 1 << 30;
        let state = file.root.get("model_state_dict").context("歌詞モデルの形式が不正です")?;
        let mut pool = Pool::new(device)?;
        let mut load = |encoder: bool| -> Result<Named> {
            config.weights(encoder).into_iter().map(|w| {
                let mut data = Vec::with_capacity(w.shape.iter().product());
                for part in &w.parts {
                    let item = state.get(part).with_context(|| format!("歌詞モデルに重みがありません: {part}"))?;
                    data.extend(file.tensor(&item)?.data);
                }
                if w.parts.is_empty() {
                    // Queries and values have a bias, keys have none.
                    let at = w.name.trim_end_matches(".bias");
                    for part in ["query", "", "value"] {
                        match state.get(&format!("{at}.{part}.bias")) {
                            Some(item) => data.extend(file.tensor(&item)?.data),
                            None => data.resize(data.len() + config.dim, 0.),
                        }
                    }
                }
                ensure!(data.len() == w.shape.iter().product::<usize>(), "歌詞モデルのテンソルの形が不正です: {}", w.name);
                let value = pool.upload(w.half, &w.shape, &data)?;
                Ok((w.name, value))
            }).collect()
        };
        let (encoder_weights, weights) = (load(true)?, load(false)?);
        let (h, d) = (config.heads, config.head());
        let mut cross: Named = (0..config.layers).flat_map(|i| [(format!("cross_k{i}"), [1, h, d, STEPS]), (format!("cross_v{i}"), [1, h, STEPS, d])])
            .map(|(name, shape)| Ok((name, pool.empty(config.half, &shape)?))).collect::<Result<_>>()?;
        let encoder = session(&Builder::new(config, true).encoder(), device, &options())?;
        let mut binding = encoder.create_binding()?;
        for (name, value) in &encoder_weights {
            binding.bind_input(name, value)?;
        }
        for (name, value) in &mut cross {
            binding.bind_output(&**name, value)?;
        }
        Ok(Self { config, device: device.clone(), encoder: (encoder, binding), steppers: Vec::new(), timing: Vec::new(), weights, cross, _encoder_weights: encoder_weights, pool })
    }

    /// Listen to 30 seconds, given as (mel, frame).  Everything below refers to them.
    pub fn listen(&mut self, mel: &[f32]) -> Result<()> {
        let (session, binding) = &mut self.encoder;
        binding.bind_input("mel", &tensor(self.config.half, &[1, self.config.mels, FRAMES], mel)?)?;
        session.run_binding(binding)?;
        // The decoder is another session and does not wait for this one.
        binding.synchronize_outputs()?;
        Ok(())
    }

    /// Feed one token to each text and return the scores of all possible next ones, text after
    /// text.  `source` says which text of the previous call each one continues.
    pub fn step(&mut self, tokens: &[usize], position: usize, source: &[usize]) -> Result<Vec<f32>> {
        let batch = tokens.len();
        if self.steppers.iter().all(|s| s.batch != batch) {
            self.prepare(batch)?;
        }
        let stepper = self.steppers.iter_mut().find(|s| s.batch == batch).context("歌詞モデルの準備に失敗しました")?;
        let ids = |list: &[usize]| Tensor::from_array(([list.len()], list.iter().map(|v| *v as i64).collect::<Vec<_>>()));
        let hidden = if self.config.half { -6e4 } else { -1e9 };
        let mask: Vec<f32> = (0..WINDOW).map(|i| if i <= position { 0. } else { hidden }).collect();
        let binding = &mut stepper.bindings[position % 2];
        binding.bind_input("tokens", &ids(tokens)?)?;
        binding.bind_input("position", &ids(&[position])?)?;
        binding.bind_input("mask", &tensor(self.config.half, &[1, 1, 1, WINDOW], &mask)?)?;
        binding.bind_input("at", &flags([1, 1, 1, WINDOW], position)?)?;
        binding.bind_input("at_t", &flags([1, 1, WINDOW, 1], position)?)?;
        if batch > 1 {
            binding.bind_input("source", &ids(source)?)?;
        }
        Ok(stepper.session.run_binding(binding)?["logits"].try_extract_tensor::<f32>()?.1.to_vec())
    }

    fn prepare(&mut self, batch: usize) -> Result<()> {
        let c = self.config;
        let session = session(&Builder::new(c, false).step(batch), &self.device, &options())?;
        let mut new = || -> Result<Named> {
            (0..c.layers).flat_map(|i| [(format!("k{i}"), [batch, c.heads, c.head(), WINDOW]), (format!("v{i}"), [batch, c.heads, WINDOW, c.head()])])
                // Hidden entries still enter the products, so they must be finite numbers.
                .map(|(name, shape)| Ok((name, self.pool.upload(c.half, &shape, &vec![0.; shape.iter().product()])?))).collect()
        };
        let mut caches = [new()?, new()?];
        let mut bindings = [session.create_binding()?, session.create_binding()?];
        for (turn, binding) in bindings.iter_mut().enumerate() {
            for (name, value) in self.weights.iter().chain(&self.cross).chain(&caches[turn]) {
                binding.bind_input(name, value)?;
            }
            for (name, value) in &mut caches[1 - turn] {
                binding.bind_output(format!("new_{name}"), value)?;
            }
            binding.bind_output_to_device("logits", &MemoryInfo::default())?;
        }
        self.steppers.push(Stepper { batch, session, bindings, _caches: caches });
        Ok(())
    }

    /// For every token of a text: how likely it is after the ones before it.  And for every
    /// timing head and token: scores of all audio steps, as (head, token, step).
    pub fn timing(&mut self, tokens: &[usize]) -> Result<(Vec<f32>, Vec<f32>)> {
        let length = LENGTHS.into_iter().find(|l| *l >= tokens.len()).context("歌詞の1区間が長すぎます。改行で分けてください")?;
        if self.timing.iter().all(|(l, ..)| *l != length) {
            let session = session(&Builder::new(self.config, false).timing(length), &self.device, &options())?;
            let mut binding = session.create_binding()?;
            for (name, value) in self.weights.iter().chain(&self.cross) {
                binding.bind_input(name, value)?;
            }
            for name in ["probabilities", "scores"] {
                binding.bind_output_to_device(name, &MemoryInfo::default())?;
            }
            self.timing.push((length, session, binding));
        }
        let (_, session, binding) = self.timing.iter_mut().find(|(l, ..)| *l == length).context("歌詞モデルの準備に失敗しました")?;
        let mut ids: Vec<i64> = tokens.iter().map(|t| *t as i64).collect();
        ids.resize(length, 0);
        let next: Vec<i64> = ids.iter().skip(1).chain(&[0]).map(|t| if *t < super::tokenizer::Tokenizer::END as i64 { *t } else { 0 }).collect();
        binding.bind_input("tokens", &Tensor::from_array(([length], ids))?)?;
        binding.bind_input("next", &Tensor::from_array(([length, 1], next))?)?;
        let out = session.run_binding(binding)?;
        let (probabilities, scores) = (out["probabilities"].try_extract_tensor::<f32>()?.1, out["scores"].try_extract_tensor::<f32>()?.1);
        let mut chances = vec![0.];
        chances.extend(&probabilities[..tokens.len() - 1]);
        Ok((chances, scores.chunks_exact(length * STEPS).flat_map(|head| &head[..tokens.len() * STEPS]).copied().collect()))
    }
}
