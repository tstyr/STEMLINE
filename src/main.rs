mod dsp;
mod nn;
mod separation;

use anyhow::Result;
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = |i: usize| Path::new(&args[i]);
    nn::load(a(0))?;
    let device = nn::Device::choose(&args[1])?;
    let clock = Instant::now();
    match &*args[2] {
        "separate" => {
            let weights: Vec<_> = args[5..].iter().map(|v| v.into()).collect();
            let wanted = if args[5].contains("5c90dfd2") { separation::Wanted::Refined } else { separation::Wanted::All };
            separation::separate(a(3), a(4), &weights, &device, &separation::Settings::preset("standard", None), wanted, |w| { println!("{w:?} {:?}", clock.elapsed()); Ok(()) })?;
        }
        "drums" => {
            let audio = dsp::resample::load_mono(a(3), nn::drums::RATE)?;
            let mut model = nn::drums::Model::load(a(5))?;
            println!("loaded {:?}", clock.elapsed());
            std::fs::write(a(4), bytemuck::cast_slice(&model.activations(&audio)?))?;
        }
        "notes" | "notes32" => {
            let mut model = nn::muscriptor::Transcriber::load(a(5), &device, device.is_gpu() && args[2] == "notes", |_, _| Ok(()))?;
            println!("loaded {:?}", clock.elapsed());
            let instruments: Vec<String> = args[6..].to_vec();
            for _ in 0..1 {
                let notes = model.transcribe(a(3), &instruments, |done, total, whole, notes| { if whole { println!("{done}/{total} {} {:?}", notes.len(), clock.elapsed()) } Ok(()) })?;
                std::fs::write(a(4), notes.iter().map(|n| format!("{} {} {:.4} {:.4}\n", n.instrument, n.pitch, n.start, n.end)).collect::<String>())?;
            }
        }
        _ => {
            let audio = dsp::resample::load_mono(a(3), nn::bass::RATE)?;
            let mut model = nn::bass::Model::load(a(5), &device)?;
            println!("loaded {:?}", clock.elapsed());
            let c = model.transposed(&audio, |_, _| { println!("{:?}", clock.elapsed()); Ok(()) })?;
            println!("{} notes", nn::bass::decode(&c, 0.12, 0.3, 0.05).len());
            std::fs::write(a(4), bytemuck::cast_slice(&[c.onset, c.offset, c.frame, c.velocity].concat()))?;
        }
    }
    println!("{:?}", clock.elapsed());
    Ok(())
}
