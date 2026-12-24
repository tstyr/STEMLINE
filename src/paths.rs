//! Where the program keeps its files.
use std::path::{Path, PathBuf};

/// Folder with `web/` and `scripts/`: `STEMLINE_ROOT`, or the closest one above the program.
pub fn root() -> PathBuf {
    if let Some(root) = std::env::var_os("STEMLINE_ROOT") {
        return absolute(root.into());
    }
    let program = std::env::current_exe().unwrap_or_default();
    let here = std::env::current_dir().unwrap_or_default();
    program.ancestors().skip(1).chain(here.ancestors()).find(|p| p.join("web/index.html").is_file()).map_or(here.clone(), Path::to_owned)
}

pub fn data() -> PathBuf {
    std::env::var_os("STEMLINE_DATA").map_or_else(|| root().join(".data"), |data| absolute(data.into()))
}
fn absolute(path: PathBuf) -> PathBuf {
    std::path::absolute(&path).unwrap_or(path)
}

pub fn runtime() -> PathBuf {
    std::env::var_os("STEMLINE_ONNXRUNTIME").map_or_else(|| data().join("runtime").join(crate::install::RUNTIME).join(crate::install::LIBRARY), PathBuf::from)
}
