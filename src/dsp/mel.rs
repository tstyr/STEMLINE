//! Mel filter banks.

/// Triangular filters on Slaney's mel scale with equal area, as librosa builds them: for every
/// band the first bin and its weights.
pub fn slaney(rate: usize, size: usize, bands: usize) -> Vec<(usize, Vec<f32>)> {
    const LINEAR: f64 = 200. / 3.;
    let step = 6.4f64.ln() / 27.;
    let top = rate as f64 / 2.;
    let to_mel = |hz: f64| if hz < 1000. { hz / LINEAR } else { 15. + (hz / 1000.).ln() / step };
    let to_hz = |mel: f64| if mel < 15. { mel * LINEAR } else { 1000. * ((mel - 15.) * step).exp() };
    let edges: Vec<f64> = (0..bands + 2).map(|i| to_hz(to_mel(top) * i as f64 / (bands + 1) as f64)).collect();
    edges.windows(3).map(|e| {
        let weight = |bin: usize| {
            let hz = bin as f64 * rate as f64 / size as f64;
            ((hz - e[0]) / (e[1] - e[0])).min((e[2] - hz) / (e[2] - e[1])) * 2. / (e[2] - e[0])
        };
        let bins: Vec<usize> = (0..=size / 2).filter(|bin| weight(*bin) > 0.).collect();
        (bins.first().copied().unwrap_or(0), bins.iter().map(|bin| weight(*bin) as f32).collect())
    }).collect()
}
