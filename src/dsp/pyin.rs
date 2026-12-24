//! Pitch of a single voice by probabilistic YIN.
//!
//! After Mauch and Dixon, "pYIN: A fundamental frequency estimator using probabilistic
//! threshold distributions" (2014), with the parameters of librosa: every dip of the YIN
//! difference function is a candidate, weighted by how many thresholds would accept it, and the
//! most likely path through the candidates and an unvoiced state gives the pitch.
use rayon::prelude::*;
use realfft::RealFftPlanner;

const SIZE: usize = 2048;
/// Pitch steps per semitone.
const STEPS: usize = 10;
/// Fastest change of pitch in octaves per second.
const GLIDE: f64 = 35.92;
/// Probability of a voice starting or ending between two frames.
const SWITCH: f64 = 0.01;

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub hz: Option<f64>,
    /// How likely the frame has a pitch at all.
    pub voiced: f64,
}

pub fn hertz(midi: f64) -> f64 {
    440. * 2f64.powf((midi - 69.) / 12.)
}

/// Likelihood of the pitch steps that have any, in ascending order, and of the frame being voiced.
struct Heard {
    steps: Vec<(usize, f64)>,
    voiced: f64,
}

struct Search {
    rate: f64,
    lowest: f64,
    /// Range of periods in samples.
    periods: (usize, usize),
    steps: usize,
    /// Prior probability of each of the thresholds 0.01, 0.02, …, 1.
    thresholds: Vec<f64>,
}
impl Search {
    /// Candidates of one frame, given its autocorrelation.
    fn candidates(&self, frame: &[f64], correlation: &[f64]) -> Heard {
        let (first, last) = self.periods;
        let (mut energy, mut sum) = (0., 0.);
        let mut curve = Vec::with_capacity(last + 1 - first);
        for period in 1..=last {
            energy += frame[period - 1] * frame[period - 1];
            let difference = 2. * (correlation[0] - correlation[period]) - energy;
            sum += difference;
            if period >= first {
                curve.push(difference / (sum / period as f64 + f64::MIN_POSITIVE));
            }
        }
        let end = curve.len() - 1;
        let dips: Vec<usize> = (0..=end).filter(|&i| if i == 0 { curve[0] < curve[1] } else { curve[i] < curve[i - 1] && (i == end || curve[i] <= curve[i + 1]) }).collect();
        // Shorter periods are preferred among the dips below a threshold.
        let mut weights = vec![0.; dips.len()];
        for (at, prior) in self.thresholds.iter().enumerate() {
            let limit = (at + 1) as f64 / self.thresholds.len() as f64;
            let below = || dips.iter().enumerate().filter(|(_, dip)| curve[**dip] < limit);
            let count = below().count();
            let share = (1. - (-2f64).exp()) / (1. - (-2. * count as f64).exp());
            below().enumerate().for_each(|(rank, (dip, _))| weights[dip] += share * (-2. * rank as f64).exp() * prior);
        }
        // The deepest dip keeps a small chance below lower thresholds.
        if let Some(deepest) = (0..dips.len()).min_by(|a, b| curve[dips[*a]].total_cmp(&curve[dips[*b]])) {
            let missed = self.thresholds.iter().enumerate().take_while(|(at, _)| curve[dips[deepest]] >= (at + 1) as f64 / self.thresholds.len() as f64);
            weights[deepest] += 0.01 * missed.map(|(_, prior)| prior).sum::<f64>();
        }
        let mut steps: Vec<(usize, f64)> = Vec::new();
        for (dip, weight) in dips.into_iter().zip(weights).filter(|(_, weight)| *weight != 0.) {
            let shift = if dip == 0 || dip == end { 0. } else {
                let (bend, slope) = (curve[dip + 1] + curve[dip - 1] - 2. * curve[dip], (curve[dip + 1] - curve[dip - 1]) / 2.);
                if slope.abs() >= bend.abs() { 0. } else { -slope / bend }
            };
            let step = (12. * STEPS as f64 * (self.rate / ((first + dip) as f64 + shift) / self.lowest).log2()).round_ties_even().max(0.) as usize;
            // The longest period decides if several fall on the same step.
            match steps.iter_mut().find(|(other, _)| *other == step) {
                Some(same) => same.1 = weight,
                None if step < self.steps => steps.push((step, weight)),
                None => (),
            }
        }
        steps.sort_unstable_by_key(|(step, _)| *step);
        let voiced = steps.iter().map(|(_, weight)| weight).sum::<f64>().clamp(0., 1.);
        Heard { steps, voiced }
    }
}

/// Logarithms of the transition probabilities into every state, by distance from the previous
/// pitch step: `[same voicing, other voicing][step + reach - previous][state]`.
fn transitions(steps: usize, reach: usize) -> [Vec<Vec<f64>>; 2] {
    let weight = |distance: usize| (reach + 1 - distance) as f64 / (reach + 1) as f64;
    let total: Vec<f64> = (0..steps).map(|from| (from.saturating_sub(reach)..steps.min(from + reach + 1)).map(|to| weight(from.abs_diff(to))).sum()).collect();
    [1. - SWITCH, 1. - (1. - SWITCH)].map(|chance| (0..=2 * reach).map(|offset| (0..steps).map(|to| {
        (to + offset).checked_sub(reach).filter(|from| *from < steps).map_or(f64::NEG_INFINITY, |from| (weight(from.abs_diff(to)) / total[from] * chance + f64::MIN_POSITIVE).ln())
    }).collect()).collect())
}

/// Most likely state in every frame; states from `steps` on are unvoiced.
fn decode(heard: &[Heard], steps: usize, reach: usize) -> Vec<usize> {
    // Transitions that are not possible still get the smallest number, as in the reference.
    let never = f64::MIN_POSITIVE.ln();
    let table = transitions(steps, reach);
    let likelihood = |frame: &Heard| {
        let mut out = vec![never; 2 * steps];
        out[steps..].fill(((1. - frame.voiced) / steps as f64 + f64::MIN_POSITIVE).ln());
        frame.steps.iter().for_each(|(step, weight)| out[*step] = (weight + f64::MIN_POSITIVE).ln());
        out
    };
    let start = (1. / (2 * steps) as f64 + f64::MIN_POSITIVE).ln();
    let mut score: Vec<f64> = likelihood(&heard[0]).into_iter().map(|v| v + start).collect();
    let mut previous = vec![0u16; heard.len() * 2 * steps];
    let (mut best, mut from) = (vec![0.; steps], vec![0u64; steps]);
    for (frame, previous) in heard.iter().zip(previous.chunks_exact_mut(2 * steps)).skip(1) {
        let mut next = likelihood(frame);
        let highest = (1..2 * steps).fold(0, |high, i| if score[i] + never > score[high] + never { i } else { high });
        for voicing in 0..2 {
            best.fill(f64::NEG_INFINITY);
            for source in 0..2 {
                for (offset, chances) in table[(source != voicing) as usize].iter().enumerate() {
                    let range = reach.saturating_sub(offset)..steps.min(steps + reach - offset);
                    let first = source * steps + range.start + offset - reach;
                    let scores = &score[first..][..range.len()];
                    for (i, (((best, from), chance), score)) in best[range.clone()].iter_mut().zip(&mut from[range.clone()]).zip(&chances[range]).zip(scores).enumerate() {
                        let candidate = score + chance;
                        let better = candidate > *best;
                        *best = if better { candidate } else { *best };
                        *from = if better { (first + i) as u64 } else { *from };
                    }
                }
            }
            for (state, (best, from)) in best.iter().zip(&from).enumerate() {
                let jump = score[highest] + never;
                let jumps = jump > *best || jump == *best && highest < *from as usize;
                let (value, origin) = if jumps { (jump, highest) } else { (*best, *from as usize) };
                next[voicing * steps + state] += value;
                previous[voicing * steps + state] = origin as u16;
            }
        }
        score = next;
    }
    let mut state = (1..2 * steps).fold(0, |high, i| if score[i] > score[high] { i } else { high });
    let mut path: Vec<usize> = previous.chunks_exact(2 * steps).rev().map(|previous| { let now = state; state = previous[now] as usize; now }).collect();
    path.reverse();
    path
}

/// Pitch between two MIDI keys, one value per `hop` samples.
pub fn track(audio: &[f32], rate: usize, (low, high): (usize, usize), hop: usize) -> Vec<Frame> {
    let lowest = hertz(low as f64);
    // Cumulative beta distribution with parameters 2 and 18.
    let accepted = |i: i32| { let rest = 1. - i as f64 / 100.; 1. - rest.powi(19) - 19. * (1. - rest) * rest.powi(18) };
    let search = Search {
        rate: rate as f64, lowest, steps: (high - low) * STEPS + 1,
        periods: ((rate as f64 / hertz(high as f64)).floor() as usize, ((rate as f64 / lowest).ceil() as usize).min(SIZE - 1)),
        thresholds: (0..100).map(|i| accepted(i + 1) - accepted(i)).collect(),
    };
    let size = (SIZE + search.periods.1 + 1).next_power_of_two();
    let mut planner = RealFftPlanner::<f64>::new();
    let (forward, inverse) = (planner.plan_fft_forward(size), planner.plan_fft_inverse(size));
    let heard: Vec<Heard> = (0..1 + audio.len() / hop).into_par_iter().map(|frame| {
        let skip = (SIZE / 2).saturating_sub(frame * hop);
        let mut wave = vec![0.; size];
        wave[skip..SIZE].iter_mut().zip(&audio[(frame * hop).saturating_sub(SIZE / 2).min(audio.len())..]).for_each(|(o, v)| *o = *v as f64);
        let sound = wave[..=search.periods.1].to_vec();
        let mut spectrum = forward.make_output_vec();
        forward.process(&mut wave, &mut spectrum).expect("fixed sizes");
        spectrum.iter_mut().for_each(|v| *v = v.norm_sqr().into());
        inverse.process(&mut spectrum, &mut wave).expect("fixed sizes");
        wave.iter_mut().for_each(|v| *v /= size as f64);
        search.candidates(&sound, &wave)
    }).collect();
    let reach = (GLIDE * 12. * hop as f64 / rate as f64).round_ties_even() as usize * STEPS / 2;
    let path = decode(&heard, search.steps, reach);
    path.into_iter().zip(heard).map(|(state, heard)| Frame { hz: (state < search.steps).then(|| lowest * 2f64.powf(state as f64 / (12 * STEPS) as f64)), voiced: heard.voiced }).collect()
}
