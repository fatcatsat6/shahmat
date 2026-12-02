//! Texel tuning: fit the evaluation's weights to the results of real games.
//!
//! The idea, from Peter Österlund's Texel engine: a good evaluation should
//! predict who wins. Map each score to an expected result with a sigmoid,
//!
//!     expected = 1 / (1 + 10^(-K * eval / 400))
//!
//! and choose the weights that minimise the mean squared error between that
//! and the actual result (1, ½ or 0) over a large set of positions.
//!
//! The evaluation is linear in its weights, so each position is traced once
//! into a vector of feature counts and every later evaluation is a dot
//! product. That makes plain gradient descent over hundreds of thousands of
//! positions take seconds.
//!
//! Run as `engine tune <data file> [epochs]`. Each line of the data file is
//! `<fen> | <result>` with the result from white's point of view.

use crate::eval::{current_weights, trace, traced_eval, Trace, FEATURE_NAMES, N_FEATURES};
use crate::position::Position;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

struct Sample {
    trace: Trace,
    result: f64,
}

type Weights = ([f64; N_FEATURES], [f64; N_FEATURES]);

/// Features 0..5 are material. They stay fixed: PeSTO fitted its material
/// values and its tables together, so moving one without the other breaks
/// what the tables mean. Material also defines the game phase, so its
/// middlegame and endgame values can trade off against each other almost
/// freely, and on this much data they do (a first run put the queen at 2471
/// in the middlegame and 146 in the endgame).
const FIRST_TUNED: usize = 5;

fn sigmoid(k: f64, eval: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-k * eval / 400.0))
}

fn mean_error(samples: &[Sample], w: &Weights, k: f64) -> f64 {
    let total: f64 = samples
        .iter()
        .map(|s| {
            let d = s.result - sigmoid(k, traced_eval(&s.trace, &w.0, &w.1));
            d * d
        })
        .sum();
    total / samples.len() as f64
}

/// The scaling constant K, chosen so the engine's current weights fit the
/// data as well as they can. It converts centipawns to win probability and is
/// a property of the data and the engine's scale, not something to tune
/// alongside the weights: doing that would just rescale every weight.
fn fit_k(samples: &[Sample], w: &Weights) -> f64 {
    // Golden-section search; the error is smooth and has one minimum in K.
    let (mut lo, mut hi) = (0.1f64, 3.0f64);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..40 {
        let a = hi - phi * (hi - lo);
        let b = lo + phi * (hi - lo);
        if mean_error(samples, w, a) < mean_error(samples, w, b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    (lo + hi) / 2.0
}

/// Read one or more data files, comma-separated, keeping their order so that
/// each game's positions stay together for the validation split.
fn load(paths: &str) -> Vec<Sample> {
    use std::hash::{Hash, Hasher};
    let mut seen = HashSet::new();
    let mut samples = Vec::new();
    let (mut duplicates, mut bad) = (0, 0);
    for path in paths.split(',') {
        let file = File::open(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
        for line in BufReader::new(file).lines().map_while(Result::ok) {
            let Some((fen, result)) = line.split_once('|') else {
                bad += 1;
                continue;
            };
            let fen = fen.trim();
            let Ok(result) = result.trim().parse::<f64>() else {
                bad += 1;
                continue;
            };
            // The same position reached in different games is one data point
            // with several results; keep the first rather than let common
            // positions outweigh the rest. Move counters do not change the
            // position, so they are left out of the key, and the key is
            // hashed so millions of them fit in memory.
            let mut h = std::collections::hash_map::DefaultHasher::new();
            for part in fen.split_whitespace().take(4) {
                part.hash(&mut h);
            }
            if !seen.insert(h.finish()) {
                duplicates += 1;
                continue;
            }
            match Position::from_fen(fen) {
                Ok(pos) => samples.push(Sample { trace: trace(&pos), result }),
                Err(_) => bad += 1,
            }
        }
    }
    println!(
        "{} positions ({} duplicates and {} bad lines skipped)",
        samples.len(),
        duplicates,
        bad
    );
    samples
}

/// The gradient of the mean squared error over `samples`, split across
/// threads. Each thread sums its share; the shares are added at the end.
fn gradient(samples: &[Sample], w: &Weights, k: f64) -> Vec<f64> {
    let n = 2 * N_FEATURES;
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).max(1);
    let chunk = samples.len().div_ceil(threads).max(1);
    let ln10 = std::f64::consts::LN_10;
    let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = samples
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    let mut grad = vec![0.0f64; n];
                    for s in part {
                        let e = traced_eval(&s.trace, &w.0, &w.1);
                        let p = sigmoid(k, e);
                        let g = -(s.result - p) * p * (1.0 - p) * k * ln10 / 400.0;
                        let ph = s.trace.phase as f64 / 24.0;
                        for i in FIRST_TUNED..N_FEATURES {
                            let x = s.trace.features[i] as f64;
                            if x != 0.0 {
                                grad[i] += g * x * ph;
                                grad[N_FEATURES + i] += g * x * (1.0 - ph);
                            }
                        }
                    }
                    grad
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("gradient thread")).collect()
    });
    let mut total = vec![0.0f64; n];
    for part in parts {
        for (t, g) in total.iter_mut().zip(part) {
            *t += g;
        }
    }
    let scale = 2.0 / samples.len() as f64;
    total.iter_mut().for_each(|g| *g *= scale);
    total
}

/// Adam over the whole data set at once. The gradient of the squared error
/// with respect to the evaluation is shared by every weight; each weight's
/// share of it is just its feature count, split between middlegame and
/// endgame by the position's phase.
///
/// `lambda` adds a penalty of lambda * (w - w0)^2 for every weight, w0 being
/// where it started. Without it, a weight the data barely constrains can
/// drift anywhere that fits the noise; with it, a weight only moves as far as
/// the evidence pays for.
fn descend(
    train: &[Sample],
    valid: &[Sample],
    start: Weights,
    k: f64,
    epochs: usize,
    lambda: f64,
) -> Weights {
    let mut w = start;
    let n = 2 * N_FEATURES;
    let (mut m, mut v) = (vec![0.0f64; n], vec![0.0f64; n]);
    let (b1, b2, lr, eps) = (0.9f64, 0.999f64, 1.0f64, 1e-8f64);
    let started = Instant::now();

    for epoch in 1..=epochs {
        let grad = gradient(train, &w, k);
        for j in 0..n {
            if j % N_FEATURES < FIRST_TUNED {
                continue;
            }
            let (cur, orig) = if j < N_FEATURES {
                (w.0[j], start.0[j])
            } else {
                (w.1[j - N_FEATURES], start.1[j - N_FEATURES])
            };
            let gj = grad[j] + 2.0 * lambda * (cur - orig);
            m[j] = b1 * m[j] + (1.0 - b1) * gj;
            v[j] = b2 * v[j] + (1.0 - b2) * gj * gj;
            let mh = m[j] / (1.0 - b1.powi(epoch as i32));
            let vh = v[j] / (1.0 - b2.powi(epoch as i32));
            let step = lr * mh / (vh.sqrt() + eps);
            if j < N_FEATURES {
                w.0[j] -= step;
            } else {
                w.1[j - N_FEATURES] -= step;
            }
        }
        if epoch % 100 == 0 || epoch == epochs {
            println!(
                "epoch {epoch:5}  train {:.6}  validation {:.6}  ({:.0}s)",
                mean_error(train, &w, k),
                mean_error(valid, &w, k),
                started.elapsed().as_secs_f64()
            );
        }
    }
    w
}

pub fn run(args: &[String]) {
    let Some(path) = args.first() else {
        eprintln!("usage: engine tune <file>[,<file>...] [epochs] [lambda]");
        return;
    };
    let epochs: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let lambda: f64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);

    let mut samples = load(path);
    if samples.len() < 1000 {
        eprintln!("too few positions to tune on");
        return;
    }
    // Hold back a tenth of the data. If the weights only got better on the
    // positions they were fitted to, that is memorising, not learning.
    //
    // The split is by blocks of consecutive lines, not every tenth line. A
    // game's positions are written together and share its result, so taking
    // every tenth line would put most games in both halves, and the held-out
    // error would just echo the training error.
    let valid: Vec<Sample> = {
        let mut v = Vec::new();
        let mut t = Vec::new();
        for (i, s) in samples.drain(..).enumerate() {
            if (i / 1000) % 10 == 0 { v.push(s) } else { t.push(s) }
        }
        samples = t;
        v
    };
    let train = samples;

    let start = current_weights();
    let k = fit_k(&train, &start);
    println!("K = {k:.4}");
    println!(
        "current weights: train {:.6}  validation {:.6}",
        mean_error(&train, &start, k),
        mean_error(&valid, &start, k)
    );

    println!("lambda = {lambda:e}");
    let tuned = descend(&train, &valid, start, k, epochs, lambda);

    println!("\n{:<22} {:>14} {:>14}", "term", "mg old -> new", "eg old -> new");
    for i in 0..N_FEATURES {
        println!(
            "{:<22} {:>5} -> {:>5}   {:>5} -> {:>5}",
            FEATURE_NAMES[i],
            start.0[i].round(),
            tuned.0[i].round(),
            start.1[i].round(),
            tuned.1[i].round()
        );
    }
}
