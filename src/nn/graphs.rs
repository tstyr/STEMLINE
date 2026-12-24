//! Layers shared by the drum and bass networks.
use super::onnx::{Attr, Graph};

pub fn conv2d(g: &mut Graph, x: &str, weight: &[f32], shape: [usize; 4], bias: Option<&[f32]>) -> String {
    let w = g.floats(&shape, weight);
    let b = bias.map(|b| g.floats(&[b.len()], b));
    let inputs: Vec<&str> = [x, &w].into_iter().chain(b.as_deref()).collect();
    g.op("Conv", &inputs, &[("pads", Attr::Ints(&[1; 4]))])
}

/// Batch normalization with fixed statistics; `stats` is weight, bias, mean, variance.
pub fn batch_norm(g: &mut Graph, x: &str, stats: [&[f32]; 4], epsilon: f32) -> String {
    let stats = stats.map(|s| g.floats(&[s.len()], s));
    g.op("BatchNormalization", &[x, &stats[0], &stats[1], &stats[2], &stats[3]], &[("epsilon", Attr::Float(epsilon))])
}

/// Bidirectional GRU on (time, batch, inputs).  Gates are ordered update, reset, candidate.
/// Weights are (direction, 3 * units, inputs), (direction, 3 * units, units), (direction, 6 * units).
pub fn gru(g: &mut Graph, x: &str, inputs: usize, units: usize, weights: [&[f32]; 3]) -> String {
    let w = g.floats(&[2, 3 * units, inputs], weights[0]);
    let r = g.floats(&[2, 3 * units, units], weights[1]);
    let b = g.floats(&[2, 6 * units], weights[2]);
    let y = g.op("GRU", &[x, &w, &r, &b], &[("hidden_size", Attr::Int(units as i64)), ("linear_before_reset", Attr::Int(1)), ("direction", Attr::Str("bidirectional"))]);
    // (time, direction, batch, units) -> (time, batch, 2 * units)
    let y = g.op("Transpose", &[&y], &[("perm", Attr::Ints(&[0, 2, 1, 3]))]);
    let shape = g.ints(&[0, 0, 2 * units as i64]);
    g.op("Reshape", &[&y, &shape], &[])
}

/// Fully connected layer on (..., inputs); `weight` is (inputs, outputs).
pub fn dense(g: &mut Graph, x: &str, weight: &[f32], outputs: usize, bias: Option<&[f32]>) -> String {
    let w = g.floats(&[weight.len() / outputs, outputs], weight);
    let y = g.op("MatMul", &[x, &w], &[]);
    match bias {
        Some(bias) => {
            let b = g.floats(&[outputs], bias);
            g.op("Add", &[&y, &b], &[])
        }
        None => y,
    }
}

pub fn transposed(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols).map(|i| data[i % rows * cols + i / rows]).collect()
}
