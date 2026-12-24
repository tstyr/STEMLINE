//! Downloads from the original publishers, each pinned by size and SHA-256.
//! STEMLINE itself redistributes neither model weights nor runtime libraries.
use crate::paths;
use anyhow::{Context, Result, anyhow, ensure};
use sha2::{Digest, Sha256};
use std::{fs::{self, File}, io::{Read, Write}, path::Path, time::Duration};

pub struct Download {
    pub name: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
    pub licence: &'static str,
}

pub const RUNTIME: &str = "onnxruntime-directml-1.24.4";
#[cfg(windows)]
pub const LIBRARY: &str = "onnxruntime.dll";
#[cfg(not(windows))]
pub const LIBRARY: &str = "libonnxruntime.so";

/// NuGet packages with the files taken from them.
const RUNTIME_PACKAGES: [(Download, &[(&str, &str, &str)]); 2] = [
    (Download {
        name: "ONNX Runtime 1.24.4 (DirectML)", licence: "MIT", size: 0,
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
        sha256: "57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681",
    }, &[("runtimes/win-x64/native/onnxruntime.dll", "onnxruntime.dll", "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40")]),
    (Download {
        name: "DirectML 1.15.4", licence: "Microsoft DirectML License", size: 0,
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg",
        sha256: "4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9",
    }, &[("bin/x64-win/DirectML.dll", "DirectML.dll", "9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1")]),
];

pub fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    let mut file = File::open(path)?;
    let mut block = vec![0; 1 << 20];
    loop {
        let count = file.read(&mut block)?;
        if count == 0 {
            return Ok(hex(&hash.finalize()));
        }
        hash.update(&block[..count]);
    }
}
pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Fetch `item` to `path` through a temporary file; an unexpected file is never kept.
pub fn fetch(item: &Download, path: &Path, mut report: impl FnMut(u64, u64) -> Result<()>) -> Result<()> {
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let partial = path.with_added_extension(format!("{}.part", std::process::id()));
    let result = (|| {
        let agent: ureq::Agent = ureq::Agent::config_builder().user_agent("STEMLINE").timeout_connect(Some(Duration::from_secs(30))).timeout_recv_response(Some(Duration::from_secs(60))).build().into();
        let mut response = agent.get(item.url).call().map_err(|e| anyhow!("{}をダウンロードできません: {e}", item.name))?;
        let total = response.body().content_length().unwrap_or(item.size);
        let mut source = response.body_mut().with_config().limit(u64::MAX).reader();
        let (mut output, mut hash, mut done, mut block) = (File::create(&partial)?, Sha256::new(), 0, vec![0; 1 << 20]);
        loop {
            let count = source.read(&mut block).with_context(|| format!("{}のダウンロードが途中で切れました", item.name))?;
            if count == 0 {
                break;
            }
            output.write_all(&block[..count])?;
            hash.update(&block[..count]);
            done += count as u64;
            ensure!(item.size == 0 || done <= item.size, "{}の大きさが公開値と一致しません", item.name);
            report(done, total)?;
        }
        output.sync_all()?;
        ensure!(hex(&hash.finalize()) == item.sha256, "{}のハッシュが公開値と一致しません。ファイルは使用しません", item.name);
        Ok(fs::rename(&partial, path)?)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

/// Install the inference runtime into the data folder unless it is already complete.
pub fn runtime(report: &mut dyn FnMut(&str)) -> Result<()> {
    ensure!(cfg!(all(windows, target_arch = "x86_64")), "この環境向けの実行部品は自動導入できません。環境変数 STEMLINE_ONNXRUNTIME で指定してください");
    let library = paths::runtime();
    let folder = library.parent().context("保存先が不正です")?;
    for (package, files) in &RUNTIME_PACKAGES {
        if files.iter().all(|(_, name, sha)| digest(&folder.join(name)).is_ok_and(|found| found == *sha)) {
            report(&format!("{}: 導入済み", package.name));
            continue;
        }
        report(&format!("{}: {} / {}", package.name, package.licence, package.url));
        let archive = folder.join("download.zip");
        fetch(package, &archive, |_, _| Ok(()))?;
        let mut zip = zip::ZipArchive::new(File::open(&archive)?)?;
        for (inside, name, sha) in *files {
            let partial = folder.join(format!("{name}.part"));
            std::io::copy(&mut zip.by_name(inside)?, &mut File::create(&partial)?)?;
            ensure!(digest(&partial)? == *sha, "{name} のハッシュが一致しません");
            fs::rename(partial, folder.join(name))?;
        }
        drop(zip);
        fs::remove_file(archive)?;
        report(&format!("{}: SHA-256を確認して保存しました", package.name));
    }
    Ok(())
}
