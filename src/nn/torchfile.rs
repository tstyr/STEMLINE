//! Reader for PyTorch checkpoints (zip archives with a pickle index).
//!
//! The pickle is interpreted by a small stack machine that can only build plain data and
//! tensor descriptions.  Classes are kept as opaque names and nothing is ever executed.
use anyhow::{Context, Result, anyhow, bail};
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;
use std::{collections::BTreeMap, fs::File, io::Read, path::Path, rc::Rc};

#[derive(Clone, Debug)]
pub enum Item {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(Rc<str>),
    Bytes(Rc<[u8]>),
    List(Rc<std::cell::RefCell<Vec<Item>>>),
    Tuple(Rc<Vec<Item>>),
    Dict(Rc<std::cell::RefCell<Vec<(Item, Item)>>>),
    Global(Rc<str>),
    /// A call of an unknown class: name, arguments, and the state set afterwards.
    Object(Rc<str>, Rc<Vec<Item>>, Rc<std::cell::RefCell<Option<Item>>>),
    Storage { kind: Rc<str>, key: Rc<str> },
    Tensor { kind: Rc<str>, key: Rc<str>, offset: usize, shape: Vec<usize>, stride: Vec<usize> },
}

impl Item {
    pub fn get(&self, name: &str) -> Option<Item> {
        match self {
            Item::Dict(items) => items.borrow().iter().find(|(key, _)| matches!(key, Item::Text(t) if &**t == name)).map(|(_, v)| v.clone()),
            _ => None,
        }
    }
    pub fn entries(&self) -> Vec<(String, Item)> {
        match self {
            Item::Dict(items) => items.borrow().iter().filter_map(|(k, v)| match k {
                Item::Text(t) => Some((t.to_string(), v.clone())),
                _ => None,
            }).collect(),
            _ => Vec::new(),
        }
    }
    pub fn items(&self) -> Vec<Item> {
        match self {
            Item::List(v) => v.borrow().clone(),
            Item::Tuple(v) => v.to_vec(),
            _ => Vec::new(),
        }
    }
    pub fn int(&self) -> Option<i64> {
        match self {
            Item::Int(v) => Some(*v),
            Item::Bool(v) => Some(*v as i64),
            _ => None,
        }
    }
    pub fn text(&self) -> Option<String> {
        if let Item::Text(v) = self { Some(v.to_string()) } else { None }
    }
}

/// Dense float32 tensor in row-major order.
#[derive(Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
pub type Tensors = BTreeMap<String, Tensor>;

pub struct TorchFile {
    archive: zip::ZipArchive<File>,
    prefix: String,
    pub root: Item,
}

struct Machine<'a> {
    data: &'a [u8],
    at: usize,
}
impl Machine<'_> {
    fn take(&mut self, count: usize) -> Result<&[u8]> {
        let slice = self.data.get(self.at..self.at + count).context("pickleが途中で切れています")?;
        self.at += count;
        Ok(slice)
    }
    fn uint(&mut self, count: usize) -> Result<usize> {
        Ok(self.take(count)?.iter().rev().fold(0, |sum, byte| sum << 8 | *byte as usize))
    }
    fn line(&mut self) -> Result<String> {
        let end = self.data[self.at..].iter().position(|b| *b == b'\n').context("pickleの行が不正です")?;
        let text = String::from_utf8_lossy(self.take(end)?).into_owned();
        self.at += 1;
        Ok(text)
    }
}

fn unpickle(data: &[u8]) -> Result<Item> {
    use std::cell::RefCell;
    let mut m = Machine { data, at: 0 };
    let (mut stack, mut marks, mut memo): (Vec<Item>, Vec<usize>, BTreeMap<usize, Item>) = Default::default();
    let list = |v| Item::List(Rc::new(RefCell::new(v)));
    macro_rules! pop { () => { stack.pop().context("pickleのスタックが空です")? } }
    macro_rules! since_mark { () => {{ let at = marks.pop().context("pickleの印がありません")?; stack.split_off(at) }} }
    loop {
        let code = m.uint(1)? as u8;
        match code {
            0x80 => { m.take(1)?; }
            0x95 => { m.take(8)?; }
            b'.' => return Ok(pop!()),
            b'(' => marks.push(stack.len()),
            b'0' => { pop!(); }
            b'1' => { since_mark!(); }
            b'2' => { let top = stack.last().context("pickleのスタックが空です")?.clone(); stack.push(top) }
            b'N' => stack.push(Item::None),
            0x88 => stack.push(Item::Bool(true)),
            0x89 => stack.push(Item::Bool(false)),
            b'K' => { let v = m.uint(1)?; stack.push(Item::Int(v as i64)) }
            b'M' => { let v = m.uint(2)?; stack.push(Item::Int(v as i64)) }
            b'J' => { let v = m.uint(4)?; stack.push(Item::Int(v as u32 as i32 as i64)) }
            0x8a => {
                let count = m.uint(1)?;
                let raw = m.take(count)?;
                if count > 8 { bail!("pickleの整数が大きすぎます") }
                let negative = raw.last().is_some_and(|b| b & 0x80 != 0);
                let mut value = if negative { -1i64 } else { 0 };
                for (i, byte) in raw.iter().enumerate() {
                    value = value & !(0xff << (8 * i)) | (*byte as i64) << (8 * i);
                }
                stack.push(Item::Int(value))
            }
            b'G' => { let v = f64::from_be_bytes(m.take(8)?.try_into()?); stack.push(Item::Float(v)) }
            b'X' | 0x8c | 0x8d => {
                let size = m.uint(match code { b'X' => 4, 0x8c => 1, _ => 8 })?;
                let text = String::from_utf8_lossy(m.take(size)?).into_owned();
                stack.push(Item::Text(text.into()))
            }
            b'U' | b'T' | b'C' | b'B' | 0x8e => {
                let size = m.uint(match code { b'U' | b'C' => 1, 0x8e => 8, _ => 4 })?;
                let raw = m.take(size)?.to_vec();
                stack.push(if matches!(code, b'U' | b'T') { Item::Text(String::from_utf8_lossy(&raw).into_owned().into()) } else { Item::Bytes(raw.into()) })
            }
            b'}' => stack.push(Item::Dict(Default::default())),
            b']' => stack.push(list(vec![])),
            b')' => stack.push(Item::Tuple(Rc::new(vec![]))),
            b'l' => { let v = since_mark!(); stack.push(list(v)) }
            b't' => { let v = since_mark!(); stack.push(Item::Tuple(Rc::new(v))) }
            0x85..=0x87 => {
                let at = stack.len().checked_sub(code as usize - 0x84).context("pickleのスタックが空です")?;
                let v = stack.split_off(at);
                stack.push(Item::Tuple(Rc::new(v)))
            }
            0x8f => stack.push(list(vec![])),
            b'a' => { let v = pop!(); if let Some(Item::List(l)) = stack.last() { l.borrow_mut().push(v) } }
            b'e' | 0x90 => { let v = since_mark!(); if let Some(Item::List(l)) = stack.last() { l.borrow_mut().extend(v) } }
            b's' => {
                let (v, k) = (pop!(), pop!());
                if let Some(Item::Dict(d)) = stack.last() { d.borrow_mut().push((k, v)) }
            }
            b'u' => {
                let v = since_mark!();
                if let Some(Item::Dict(d)) = stack.last() {
                    d.borrow_mut().extend(v.chunks_exact(2).map(|p| (p[0].clone(), p[1].clone())))
                }
            }
            b'q' => { let i = m.uint(1)?; memo.insert(i, stack.last().context("pickleのスタックが空です")?.clone()); }
            b'r' => { let i = m.uint(4)?; memo.insert(i, stack.last().context("pickleのスタックが空です")?.clone()); }
            0x94 => { let i = memo.len(); memo.insert(i, stack.last().context("pickleのスタックが空です")?.clone()); }
            b'h' => { let i = m.uint(1)?; stack.push(memo.get(&i).context("pickleの参照が不正です")?.clone()) }
            b'j' => { let i = m.uint(4)?; stack.push(memo.get(&i).context("pickleの参照が不正です")?.clone()) }
            b'c' => { let name = format!("{}.{}", m.line()?, m.line()?); stack.push(Item::Global(name.into())) }
            0x93 => {
                let (name, module) = (pop!(), pop!());
                stack.push(Item::Global(format!("{}.{}", module.text().unwrap_or_default(), name.text().unwrap_or_default()).into()))
            }
            b'Q' => {
                // ("storage", type, key, location, element count)
                let id = pop!().items();
                match (id.get(1), id.get(2)) {
                    (Some(Item::Global(kind)), Some(Item::Text(key))) => stack.push(Item::Storage { kind: kind.clone(), key: key.clone() }),
                    _ => bail!("対応していない保存形式のモデルです"),
                }
            }
            b'R' | 0x81 => {
                let (args, callee) = (pop!().items(), pop!());
                let Item::Global(name) = callee else { bail!("モデルのpickleが不正です") };
                stack.push(call(name, args)?)
            }
            b'b' => {
                let state = pop!();
                match stack.last() {
                    Some(Item::Object(_, _, slot)) => *slot.borrow_mut() = Some(state),
                    Some(Item::Dict(_)) => (),
                    _ => bail!("モデルのpickleが不正です"),
                }
            }
            other => bail!("モデルのpickleに未対応の命令があります: {other:#x}"),
        }
    }
}

fn call(name: Rc<str>, args: Vec<Item>) -> Result<Item> {
    let sizes = |item: &Item| item.items().iter().map(|v| v.int().map(|v| v as usize)).collect::<Option<Vec<_>>>().context("テンソルの形が不正です");
    Ok(match &*name {
        "collections.OrderedDict" => Item::Dict(Default::default()),
        "torch._utils._rebuild_tensor_v2" => {
            let Some(Item::Storage { kind, key }) = args.first() else { bail!("テンソルの保存先が不正です") };
            Item::Tensor { kind: kind.clone(), key: key.clone(), offset: args[1].int().context("テンソルの位置が不正です")? as usize, shape: sizes(&args[2])?, stride: sizes(&args[3])? }
        }
        "torch._utils._rebuild_parameter" => args.into_iter().next().context("テンソルがありません")?,
        _ => Item::Object(name, Rc::new(args), Default::default()),
    })
}

fn decode(kind: &str, raw: &[u8]) -> Result<Vec<f32>> {
    fn map<const N: usize>(raw: &[u8], f: impl Fn([u8; N]) -> f32 + Sync) -> Vec<f32> {
        raw.par_chunks_exact(N).with_min_len(1 << 14).map(|c| f(c.try_into().unwrap())).collect()
    }
    Ok(match kind.rsplit('.').next().unwrap_or_default() {
        "FloatStorage" | "<f4" | "f4" => map(raw, f32::from_le_bytes),
        "HalfStorage" => {
            let mut values = vec![0.; raw.len() / 2];
            values.par_chunks_mut(1 << 16).zip(raw.par_chunks(1 << 17)).for_each(|(to, from)| {
                let bits: Vec<half::f16> = from.chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]])).collect();
                bits.convert_to_f32_slice(to);
            });
            values
        }
        "DoubleStorage" | "<f8" | "f8" => map(raw, |b| f64::from_le_bytes(b) as f32),
        "LongStorage" | "<i8" | "i8" => map(raw, |b| i64::from_le_bytes(b) as f32),
        "IntStorage" | "i4" => map(raw, |b| i32::from_le_bytes(b) as f32),
        other => bail!("未対応の数値形式です: {other}"),
    })
}

impl TorchFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut archive = zip::ZipArchive::new(File::open(path).with_context(|| path.display().to_string())?)?;
        let index = archive.file_names().find(|n| n.ends_with("/data.pkl")).map(str::to_owned).ok_or_else(|| anyhow!("PyTorch形式のモデルではありません"))?;
        let mut pickle = Vec::new();
        archive.by_name(&index)?.read_to_end(&mut pickle)?;
        Ok(Self { root: unpickle(&pickle)?, prefix: index.trim_end_matches("data.pkl").to_owned(), archive })
    }

    pub fn tensor(&mut self, item: &Item) -> Result<Tensor> {
        match item {
            Item::Tensor { kind, key, offset, shape, stride } => {
                let mut entry = self.archive.by_name(&format!("{}data/{key}", self.prefix))?;
                let mut raw = Vec::with_capacity(entry.size() as usize);
                entry.read_to_end(&mut raw)?;
                let all = decode(kind, &raw)?;
                let count: usize = shape.iter().product();
                // Row by row: weights converted from other frameworks are stored transposed.
                let (outer, width, step) = match (shape.split_last(), stride.last()) {
                    (Some((width, outer)), Some(step)) => (outer, *width, *step),
                    _ => (&shape[..0], 1, 1),
                };
                let mut data = vec![0f32; count];
                data.par_chunks_mut(width.max(1)).enumerate().try_for_each(|(row, out)| {
                    let (mut rest, mut at) = (row, *offset);
                    for (size, stride) in outer.iter().zip(stride).rev() {
                        at += rest % size * stride;
                        rest /= size;
                    }
                    let values = all.get(at..).filter(|v| v.len() > (width - 1) * step).context("テンソルが途中で切れています")?;
                    if step == 1 {
                        out.copy_from_slice(&values[..width]);
                    } else {
                        out.iter_mut().zip(values.iter().step_by(step.max(1))).for_each(|(o, v)| *o = *v);
                    }
                    anyhow::Ok(())
                })?;
                Ok(Tensor { shape: shape.clone(), data })
            }
            // numpy.ndarray: state = (version, shape, dtype, fortran_order, bytes)
            Item::Object(name, _, state) if name.ends_with("multiarray._reconstruct") => {
                let state = state.borrow().as_ref().context("配列の内容がありません")?.items();
                let [_, shape, kind, order, raw] = &state[..] else { bail!("NumPy配列の形式が不正です") };
                let shape: Vec<usize> = shape.items().iter().filter_map(|v| v.int().map(|v| v as usize)).collect();
                let Item::Object(_, args, _) = kind else { bail!("NumPy配列の型が不正です") };
                let raw = match raw {
                    Item::Bytes(raw) => raw.to_vec(),
                    // Protocol 2 stores bytes as text passed to _codecs.encode(text, "latin1").
                    Item::Object(name, args, _) if &**name == "_codecs.encode" => args[0].text().unwrap_or_default().chars().map(|c| c as u8).collect(),
                    _ => bail!("NumPy配列の内容が不正です"),
                };
                let mut data = decode(&args[0].text().unwrap_or_default(), &raw)?;
                if order.int() == Some(1) && shape.len() == 2 {
                    data = (0..shape[0] * shape[1]).map(|i| data[i % shape[1] * shape[0] + i / shape[1]]).collect();
                }
                Ok(Tensor { shape, data })
            }
            _ => bail!("テンソルではありません"),
        }
    }

    /// Every tensor in a (possibly nested) dictionary of the checkpoint.
    pub fn tensors(&mut self, dict: &Item) -> Result<Tensors> {
        dict.entries().into_iter().filter(|(_, v)| matches!(v, Item::Tensor { .. } | Item::Object(..)))
            .map(|(name, item)| Ok((name, self.tensor(&item)?))).collect()
    }
}
