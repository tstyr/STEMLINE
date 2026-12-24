//! Order statistics and smoothing with the conventions of NumPy and SciPy.

/// Middle value, or the mean of the two middle values.  Zero for an empty list.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let half = sorted.len() / 2;
    match sorted.len() { 0 => 0., n if n % 2 == 1 => sorted[half], _ => (sorted[half - 1] + sorted[half]) / 2. }
}

/// Arithmetic mean, added up in the order of NumPy so that even the last digit agrees.
pub fn mean(values: &[f64]) -> f64 {
    fn sum(values: &[f64]) -> f64 {
        let count = values.len();
        if count < 8 {
            return values.iter().sum();
        }
        if count > 128 {
            let (left, right) = values.split_at(count / 2 / 8 * 8);
            return sum(left) + sum(right);
        }
        let blocks = values.chunks_exact(8);
        let rest = blocks.remainder();
        let mut lanes = [0.; 8];
        blocks.for_each(|block| lanes.iter_mut().zip(block).for_each(|(lane, v)| *lane += v));
        let [a, b, c, d, e, f, g, h] = lanes;
        rest.iter().fold(((a + b) + (c + d)) + ((e + f) + (g + h)), |total, v| total + v)
    }
    sum(values) / values.len() as f64
}

/// Linear-interpolation quantile.
pub fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let at = q * (sorted.len() - 1) as f64;
    let low = at.floor() as usize;
    let high = (low + 1).min(sorted.len() - 1);
    let (step, part) = (sorted[high] - sorted[low], at - low as f64);
    if part < 0.5 { sorted[low] + step * part } else { sorted[high] - step * (1. - part) }
}

/// Median of `size` (odd) neighbouring values; the first and last value continue beyond the ends.
pub fn median_filter(values: &[f64], size: usize) -> Vec<f64> {
    let (half, last) = (size as isize / 2, values.len() as isize - 1);
    let mut window = vec![0.; size];
    (0..=last).map(|i| {
        window.iter_mut().zip(i - half..).for_each(|(w, at)| *w = values[at.clamp(0, last) as usize]);
        *window.select_nth_unstable_by(size / 2, f64::total_cmp).1
    }).collect()
}

/// Piecewise linear function through `(xs, ys)`, constant outside; `xs` must increase.
pub fn interpolate(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let after = xs.partition_point(|v| *v <= x);
    if after == 0 { return ys[0] }
    if after == xs.len() { return ys[after - 1] }
    let slope = (ys[after] - ys[after - 1]) / (xs[after] - xs[after - 1]);
    slope * (x - xs[after - 1]) + ys[after - 1]
}

/// Indices of local maxima of at least `height`, at least `distance` apart (higher ones win),
/// that rise by `prominence` above the higher of the valleys around them.
pub fn peaks(x: &[f64], height: f64, prominence: f64, distance: usize) -> Vec<usize> {
    let mut found = Vec::new();
    let mut i = 1;
    while i + 1 < x.len() {
        if x[i - 1] < x[i] {
            // The middle of a plateau counts.
            let end = (i + 1..x.len()).find(|at| x[*at] != x[i]).unwrap_or(x.len());
            if end < x.len() && x[end] < x[i] && x[i] >= height {
                found.push((i + end - 1) / 2);
            }
            i = end;
        } else {
            i += 1;
        }
    }
    let mut order: Vec<usize> = (0..found.len()).collect();
    order.sort_by(|a, b| x[found[*a]].total_cmp(&x[found[*b]]));
    let mut kept = vec![true; found.len()];
    for at in order.into_iter().rev() {
        if kept[at] {
            (0..at).rev().take_while(|other| found[at] - found[*other] < distance).for_each(|other| kept[other] = false);
            (at + 1..found.len()).take_while(|other| found[*other] - found[at] < distance).for_each(|other| kept[other] = false);
        }
    }
    let valley = |range: &mut dyn Iterator<Item = usize>, top: f64| range.map(|at| x[at]).take_while(|v| *v <= top).fold(top, f64::min);
    found.into_iter().zip(kept).filter(|(at, kept)| {
        let top = x[*at];
        *kept && top - valley(&mut (0..*at).rev(), top).max(valley(&mut (*at..x.len()), top)) >= prominence
    }).map(|(at, _)| at).collect()
}
