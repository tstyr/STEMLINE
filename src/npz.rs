//! Pairs of numbers in NumPy's compressed archive format (`numpy.savez_compressed(path, values=…)`).
use crate::store;
use anyhow::{Context, Result, ensure};
use std::{fs::File, io::{BufReader, Read, Write}, path::Path};
use zip::{ZipArchive, ZipWriter, write::SimpleFileOptions};

/// The `float32` array `values` with two columns.
pub fn read(path: &Path) -> Result<Vec<[f32; 2]>> {
    let mut archive = ZipArchive::new(BufReader::new(File::open(path)?))?;
    let mut entry = archive.by_name("values.npy")?;
    let mut start = [0; 8];
    entry.read_exact(&mut start)?;
    ensure!(start[..6] == *b"\x93NUMPY", "NumPyの配列ではありません");
    let mut length = [0; 4];
    entry.read_exact(&mut length[..if start[6] == 1 { 2 } else { 4 }])?;
    let mut header = String::new();
    entry.by_ref().take(u32::from_le_bytes(length).min(4096) as u64).read_to_string(&mut header)?;
    let layout = regex_lite::Regex::new(r"'descr': '<f4', 'fortran_order': (True|False), 'shape': \((\d+), 2\)").expect("fixed pattern");
    let layout = layout.captures(&header).context("対応していない配列です")?;
    let count: usize = layout[2].parse()?;
    let mut data = Vec::new();
    entry.read_to_end(&mut data)?;
    ensure!(data.len() == count * 8, "配列が途中で切れています");
    let value = |i: usize| f32::from_le_bytes([data[4 * i], data[4 * i + 1], data[4 * i + 2], data[4 * i + 3]]);
    Ok((0..count).map(|i| if &layout[1] == "True" { [value(i), value(count + i)] } else { [value(2 * i), value(2 * i + 1)] }).collect())
}

pub fn write(path: &Path, values: &[[f32; 2]]) -> Result<()> {
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 2), }}", values.len());
    // The data starts at a multiple of 64 bytes.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let temporary = path.with_extension("npz.tmp");
    let mut archive = ZipWriter::new(File::create(&temporary)?);
    archive.start_file("values.npy", SimpleFileOptions::default())?;
    archive.write_all(b"\x93NUMPY\x01\0")?;
    archive.write_all(&(header.len() as u16).to_le_bytes())?;
    archive.write_all(header.as_bytes())?;
    archive.write_all(&values.as_flattened().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    archive.finish()?;
    store::replace(&temporary, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrays_survive_and_damage_is_refused() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("f0.npz");
        for values in [vec![], vec![[440.1, 0.9], [0., 0.]]] {
            write(&path, &values).unwrap();
            assert_eq!(read(&path).unwrap(), values);
        }
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() / 2]).unwrap();
        assert!(read(&path).is_err());
    }
}
