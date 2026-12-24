//! Where a recording is audible.  Conservative: quiet attacks and phase differences count.
use crate::dsp::wav;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Activity {
    pub peak_db: f64,
    pub rms_db: f64,
    /// Start and end in seconds.
    pub active_regions: Vec<(f64, f64)>,
    pub duration: f64,
    pub threshold_db: f64,
    pub silent: bool,
}
impl Activity {
    pub fn intersects(&self, start: f64, end: f64) -> bool {
        self.active_regions.iter().any(|(left, right)| *left < end && *right > start)
    }
}

pub fn analyze(path: &Path, threshold_db: f64) -> Result<Activity> {
    let mut audio = wav::Reader::open(path)?;
    let (rate, duration) = (audio.rate as f64, audio.frames as f64 / audio.rate as f64);
    let threshold = 10f64.powf(threshold_db / 20.);
    let block = ((rate * 0.02).round_ties_even() as usize).max(1);
    let (mut peak, mut square, mut regions) = (0f64, 0f64, Vec::<(f64, f64)>::new());
    let mut index = 0;
    while index * block < audio.frames {
        let samples = audio.read(index * block, block * 512)?;
        for frames in samples.chunks(block * audio.channels) {
            ensure!(frames.iter().all(|v| v.is_finite()), "音声に有限値でないサンプルが含まれています");
            let loudest = frames.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            peak = peak.max(loudest);
            square += frames.iter().map(|v| *v as f64 * *v as f64).sum::<f64>();
            if loudest >= threshold {
                let (start, end) = ((index * block) as f64 / rate, duration.min(((index + 1) * block) as f64 / rate));
                match regions.last_mut() {
                    Some(last) if start - last.1 <= 0.25 => last.1 = end,
                    _ => regions.push((start, end)),
                }
            }
            index += 1;
        }
    }
    let count = (audio.frames * audio.channels).max(1) as f64;
    Ok(Activity { peak_db: 20. * peak.max(1e-15).log10(), rms_db: 10. * (square / count).max(1e-30).log10(), silent: regions.is_empty(), active_regions: regions, duration, threshold_db })
}
