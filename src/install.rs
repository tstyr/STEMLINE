//! Downloads from the original publishers, each pinned by size and SHA-256.
//! STEMLINE itself redistributes neither model weights nor runtime libraries.
use crate::{karaoke::readings, models, paths};
use anyhow::{Context, Result, anyhow, bail, ensure};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::{self, File}, io::{Read, Write}, path::Path, time::Duration};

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

/// A published archive, the files taken from it (path inside, name, SHA-256), and where they go.
struct Package {
    archive: Download,
    files: &'static [(&'static str, &'static str, &'static str)],
}
#[cfg(windows)]
const INFERENCE: &[Package] = &[
    Package {
        archive: Download {
            name: "ONNX Runtime 1.24.4 (DirectML)", licence: "MIT", size: 0,
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.24.4/microsoft.ml.onnxruntime.directml.1.24.4.nupkg",
            sha256: "57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681",
        },
        files: &[("runtimes/win-x64/native/onnxruntime.dll", "onnxruntime.dll", "e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40")],
    },
    Package {
        archive: Download {
            name: "DirectML 1.15.4", licence: "Microsoft DirectML License", size: 0,
            url: "https://api.nuget.org/v3-flatcontainer/microsoft.ai.directml/1.15.4/microsoft.ai.directml.1.15.4.nupkg",
            sha256: "4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9",
        },
        files: &[("bin/x64-win/DirectML.dll", "DirectML.dll", "9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1")],
    },
];
#[cfg(not(windows))]
const INFERENCE: &[Package] = &[];
/// Static builds that the imageio-ffmpeg project publishes on PyPI.
#[cfg(windows)]
const FFMPEG: Package = Package {
    archive: Download {
        name: "FFmpeg 7.1", licence: "GPL-3.0", size: 31247004,
        url: "https://files.pythonhosted.org/packages/e5/55/1d50cdd78d862a30c2ce44f01cea387f77b364b21fa2fecf1590258b215b/imageio_ffmpeg-0.7.0-py3-none-win_amd64.whl",
        sha256: "7a22b45f60321d4172bdf2bc61f716bce4c81b85727bd59c7c7e371055a6a440",
    },
    files: &[("imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe", "ffmpeg.exe", "2ce797a0f88d7f067180338fb227f7b1928ea727bd9a4d7a1d022f7c52af71a3")],
};
#[cfg(not(windows))]
const FFMPEG: Package = Package {
    archive: Download {
        name: "FFmpeg 7.0.2", licence: "GPL-3.0", size: 29498414,
        url: "https://files.pythonhosted.org/packages/04/96/15fe7ef562f7494c358cbd9b521d2da82d7a331b5513703756166478bd5f/imageio_ffmpeg-0.7.0-py3-none-manylinux2014_x86_64.whl",
        sha256: "4e1f36bef7bedd4bc5dc25f60a8345d88f57133fa1e754f09b411ac61b854408",
    },
    files: &[("imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2", "ffmpeg", "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99")],
};

pub fn digest(path: &Path) -> Result<String> {
    digest_of(&mut File::open(path)?)
}
pub fn digest_of(file: &mut File) -> Result<String> {
    let mut hash = Sha256::new();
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

/// `stemline install [--with band,pitch] [--lyrics SIZE] [--pitch-model FILE]`
///
/// Separation, transcription and lyrics models are otherwise fetched when they are first used.
pub fn run(mut options: BTreeMap<String, String>) -> Result<()> {
    let report = &mut |line: &str| println!("{line}");
    let copy = options.remove("pitch-model");
    basics(report)?;
    for extra in options.remove("with").iter().flat_map(|list| list.split(',')) {
        match extra {
            "band" => models::install_band(report)?,
            "pitch" => models::install_pitch(copy.as_ref().map(Path::new), report)?,
            other => bail!("--with には band / pitch を指定してください: {other}"),
        }
    }
    if let Some(size) = options.remove("lyrics") {
        models::lyrics(&size, |line| { println!("{line}"); Ok(()) })?;
    }
    ensure!(options.is_empty(), "不明な引数です: {}", options.into_keys().collect::<Vec<_>>().join(", "));
    Ok(())
}
/// What every installation needs: the inference runtime, FFmpeg and the dictionary for readings.
fn basics(report: &mut dyn FnMut(&str)) -> Result<()> {
    ensure!(cfg!(target_arch = "x86_64"), "この環境向けの実行部品は自動導入できません");
    if INFERENCE.is_empty() {
        report("推論エンジンはWindows以外では自動導入しません。環境変数 STEMLINE_ONNXRUNTIME で指定してください");
    }
    let library = paths::runtime();
    for package in INFERENCE {
        package.install(library.parent().context("保存先が不正です")?, report)?;
    }
    FFMPEG.install(&paths::data().join("runtime"), report)?;
    readings::install(report)
}

impl Package {
    fn install(&self, folder: &Path, report: &mut dyn FnMut(&str)) -> Result<()> {
        let Download { name, licence, url, .. } = self.archive;
        if self.files.iter().all(|(_, file, sha)| digest(&folder.join(file)).is_ok_and(|found| found == *sha)) {
            report(&format!("{name}: 導入済み"));
            return Ok(());
        }
        report(&format!("{name}: {licence} / {url}"));
        let archive = folder.join("download.zip");
        fetch(&self.archive, &archive, |_, _| Ok(()))?;
        let mut zip = zip::ZipArchive::new(File::open(&archive)?)?;
        for (inside, file, sha) in self.files {
            let partial = folder.join(format!("{file}.part"));
            std::io::copy(&mut zip.by_name(inside)?, &mut File::create(&partial)?)?;
            ensure!(digest(&partial)? == *sha, "{file} のハッシュが一致しません");
            #[cfg(unix)]
            fs::set_permissions(&partial, <fs::Permissions as std::os::unix::fs::PermissionsExt>::from_mode(0o755))?;
            fs::rename(partial, folder.join(file))?;
        }
        drop(zip);
        fs::remove_file(archive)?;
        report(&format!("{name}: SHA-256を確認して保存しました"));
        Ok(())
    }
}
