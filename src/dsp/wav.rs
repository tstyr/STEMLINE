//! Streaming WAV input and output for PCM and float files, including files above 4 GiB headers.
use anyhow::{Context, Result, bail, ensure};
use std::{fs::File, io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write}, path::Path};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
    Float64,
}
impl Format {
    fn bytes(self) -> usize {
        match self { Self::Pcm16 => 2, Self::Pcm24 => 3, Self::Pcm32 | Self::Float32 => 4, Self::Float64 => 8 }
    }
}

pub struct Reader {
    file: BufReader<File>,
    data: u64,
    pub rate: usize,
    pub channels: usize,
    pub frames: usize,
    pub format: Format,
}

impl Reader {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = BufReader::with_capacity(1 << 18, File::open(path).with_context(|| path.display().to_string())?);
        let size = file.get_ref().metadata()?.len();
        let mut head = [0; 12];
        file.read_exact(&mut head).context("WAVファイルが途中で切れています")?;
        ensure!(matches!(&head[..4], b"RIFF" | b"RF64" | b"RIFX") && &head[8..] == b"WAVE", "WAVファイルではありません");
        let (mut layout, mut long) = (None, None);
        loop {
            let mut chunk = [0; 8];
            file.read_exact(&mut chunk).context("WAVに音声データがありません")?;
            let length = u32::from_le_bytes(chunk[4..].try_into()?) as u64;
            let at = file.stream_position()?;
            match &chunk[..4] {
                b"ds64" => {
                    let mut body = [0; 16];
                    file.read_exact(&mut body)?;
                    long = Some(u64::from_le_bytes(body[8..].try_into()?));
                }
                b"fmt " => {
                    let mut body = vec![0; length.min(64) as usize];
                    file.read_exact(&mut body)?;
                    ensure!(body.len() >= 16, "WAVの形式情報が不正です");
                    let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
                    let mut code = u16_at(0);
                    if code == 0xfffe && body.len() >= 26 {
                        code = u16_at(24);
                    }
                    let format = match (code, u16_at(14)) {
                        (1, 16) => Format::Pcm16,
                        (1, 24) => Format::Pcm24,
                        (1, 32) => Format::Pcm32,
                        (3, 32) => Format::Float32,
                        (3, 64) => Format::Float64,
                        (code, bits) => bail!("対応していないWAV形式です: {code}/{bits}bit"),
                    };
                    layout = Some((format, u16_at(2) as usize, u32::from_le_bytes(body[4..8].try_into()?) as usize));
                }
                b"data" => {
                    let (format, channels, rate) = layout.context("WAVの形式情報がありません")?;
                    ensure!(channels > 0 && rate > 0, "WAVの形式情報が不正です");
                    let length = if length == u32::MAX as u64 { long.unwrap_or(size - at) } else { length }.min(size - at);
                    return Ok(Self { file, data: at, rate, channels, frames: length as usize / (format.bytes() * channels), format });
                }
                _ => (),
            }
            file.seek(SeekFrom::Start(at + length + length % 2))?;
        }
    }

    /// Interleaved samples of `count` frames starting at frame `start`, clipped to the file.
    pub fn read(&mut self, start: usize, count: usize) -> Result<Vec<f32>> {
        let count = count.min(self.frames.saturating_sub(start));
        let width = self.format.bytes();
        self.file.seek(SeekFrom::Start(self.data + (start * self.channels * width) as u64))?;
        let mut raw = vec![0; count * self.channels * width];
        self.file.read_exact(&mut raw)?;
        let samples = raw.chunks_exact(width);
        Ok(match self.format {
            Format::Pcm16 => samples.map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.).collect(),
            Format::Pcm24 => samples.map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8388608.).collect(),
            Format::Pcm32 => samples.map(|b| (i32::from_le_bytes(b.try_into().unwrap()) as f64 / 2147483648.) as f32).collect(),
            Format::Float32 => samples.map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            Format::Float64 => samples.map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32).collect(),
        })
    }
}

/// Whole file as separate channels.
pub fn read(path: &Path) -> Result<(usize, Vec<Vec<f32>>)> {
    let mut reader = Reader::open(path)?;
    let all = reader.read(0, reader.frames)?;
    let channels = reader.channels;
    Ok((reader.rate, (0..channels).map(|c| all.iter().skip(c).step_by(channels).copied().collect()).collect()))
}

/// Write separate channels.
pub fn write(path: &Path, rate: usize, channels: &[Vec<f32>], format: Format) -> Result<()> {
    let mut writer = Writer::create(path, rate, channels.len(), format)?;
    for start in (0..channels[0].len()).step_by(rate) {
        writer.write(&interleaved(channels, start, rate, 1.))?;
    }
    writer.finish()
}
/// Up to `count` frames from `start`, times `gain`.
pub fn interleaved(channels: &[Vec<f32>], start: usize, count: usize, gain: f64) -> Vec<f32> {
    let end = channels[0].len().min(start + count);
    (start..end).flat_map(|i| channels.iter().map(move |c| c[i] * gain as f32)).collect()
}

pub struct Writer {
    file: BufWriter<File>,
    channels: usize,
    format: Format,
    bytes: u64,
}
impl Writer {
    pub fn create(path: &Path, rate: usize, channels: usize, format: Format) -> Result<Self> {
        let mut file = BufWriter::with_capacity(1 << 18, File::create(path).with_context(|| path.display().to_string())?);
        let (code, width) = (if matches!(format, Format::Float32 | Format::Float64) { 3u16 } else { 1 }, format.bytes());
        file.write_all(b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0")?;
        file.write_all(&code.to_le_bytes())?;
        file.write_all(&(channels as u16).to_le_bytes())?;
        file.write_all(&(rate as u32).to_le_bytes())?;
        file.write_all(&((rate * channels * width) as u32).to_le_bytes())?;
        file.write_all(&((channels * width) as u16).to_le_bytes())?;
        file.write_all(&(width as u16 * 8).to_le_bytes())?;
        file.write_all(b"data\0\0\0\0")?;
        Ok(Self { file, channels, format, bytes: 0 })
    }
    /// Append interleaved samples.
    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        debug_assert_eq!(samples.len() % self.channels, 0);
        for value in samples {
            match self.format {
                Format::Pcm16 => self.file.write_all(&((*value as f64 * 32768.).round_ties_even().clamp(-32768., 32767.) as i16).to_le_bytes())?,
                Format::Pcm24 => self.file.write_all(&((*value as f64 * 8388608.).round_ties_even().clamp(-8388608., 8388607.) as i32).to_le_bytes()[..3])?,
                Format::Pcm32 => self.file.write_all(&((*value as f64 * 2147483648.).round_ties_even().clamp(-2147483648., 2147483647.) as i32).to_le_bytes())?,
                Format::Float32 => self.file.write_all(&value.to_le_bytes())?,
                Format::Float64 => self.file.write_all(&(*value as f64).to_le_bytes())?,
            }
        }
        self.bytes += (samples.len() * self.format.bytes()) as u64;
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        ensure!(self.bytes + 36 <= u32::MAX as u64, "WAVファイルが4GBを超えます");
        if self.bytes % 2 == 1 {
            self.file.write_all(&[0])?;
        }
        for (at, value) in [(4, self.bytes + self.bytes % 2 + 36), (40, self.bytes)] {
            self.file.seek(SeekFrom::Start(at))?;
            self.file.write_all(&(value as u32).to_le_bytes())?;
        }
        self.file.flush()?;
        Ok(())
    }
}

/// A mono file that is deleted together with the returned folder.
#[cfg(test)]
pub fn temporary(rate: usize, samples: impl Iterator<Item = f64>) -> (tempfile::TempDir, std::path::PathBuf) {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("audio.wav");
    let mut writer = Writer::create(&path, rate, 1, Format::Float32).unwrap();
    writer.write(&samples.map(|v| v as f32).collect::<Vec<_>>()).unwrap();
    writer.finish().unwrap();
    (folder, path)
}
