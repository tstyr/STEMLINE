//! Read-only access to a safetensors file through a memory map.
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use rayon::prelude::*;
use std::{collections::BTreeMap, fs::File, path::Path};

struct Entry {
    kind: String,
    shape: Vec<usize>,
    range: std::ops::Range<usize>,
}

pub struct SafeTensors {
    map: memmap2::Mmap,
    entries: BTreeMap<String, Entry>,
}

impl SafeTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| path.display().to_string())?;
        // SAFETY: model files are written once under their final name and never modified in place.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let size: [u8; 8] = map.get(..8).context("モデルファイルが空です")?.try_into()?;
        let length = u64::from_le_bytes(size) as usize;
        ensure!((2..=100_000_000).contains(&length) && length + 8 <= map.len(), "モデルファイルのヘッダーが不正です");
        let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&map[8..8 + length]).context("モデルファイルのヘッダーが不正です")?;
        let mut entries = BTreeMap::new();
        for (name, value) in header.into_iter().filter(|(name, _)| name != "__metadata__") {
            let numbers = |key: &str| -> Option<Vec<usize>> { value[key].as_array()?.iter().map(|v| v.as_u64().map(|v| v as usize)).collect() };
            let (Some(kind), Some(shape), Some(offsets)) = (value["dtype"].as_str(), numbers("shape"), numbers("data_offsets")) else {
                bail!("モデルのテンソル情報が不正です: {name}");
            };
            let width = match kind { "F32" => 4, "F16" | "BF16" => 2, _ => bail!("モデルの数値形式に対応していません: {kind}") };
            let [left, right] = offsets[..] else { bail!("モデルのテンソル情報が不正です: {name}") };
            ensure!(left <= right && right - left == shape.iter().product::<usize>() * width && 8 + length + right <= map.len(), "モデルのテンソルが途中で切れています: {name}");
            entries.insert(name, Entry { kind: kind.to_owned(), shape, range: 8 + length + left..8 + length + right });
        }
        Ok(Self { map, entries })
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }
    fn entry(&self, name: &str) -> Result<&Entry> {
        self.entries.get(name).with_context(|| format!("モデルに重みがありません: {name}"))
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.entry(name)?.shape)
    }
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let e = self.entry(name)?;
        let raw = &self.map[e.range.clone()];
        Ok(match &*e.kind {
            "F32" => raw.par_chunks_exact(4).with_min_len(1 << 16).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            "F16" => raw.par_chunks_exact(2).with_min_len(1 << 16).map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32()).collect(),
            _ => raw.par_chunks_exact(2).with_min_len(1 << 16).map(|b| bf16::from_le_bytes(b.try_into().unwrap()).to_f32()).collect(),
        })
    }
    pub fn f16(&self, name: &str) -> Result<Vec<f16>> {
        let e = self.entry(name)?;
        let raw = &self.map[e.range.clone()];
        Ok(if e.kind == "F16" {
            raw.par_chunks_exact(2).with_min_len(1 << 16).map(|b| f16::from_le_bytes(b.try_into().unwrap())).collect()
        } else {
            self.f32(name)?.par_iter().with_min_len(1 << 16).map(|v| f16::from_f32(*v)).collect()
        })
    }
}
