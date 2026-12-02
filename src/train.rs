//! Trains the network on the positions `datagen` writes, on the CPU.
//!
//! The network is small enough that a GPU is not needed: one position
//! touches about 30 of the 768 first-layer columns, so a forward and
//! backward pass is a few thousand multiply-adds, and a few cores get
//! through millions of positions a minute.
//!
//! Training is in `f32`, in the same units the engine's integer network
//! uses with the scales taken off: an activation of 1.0 is 255 stored, a
//! first-layer weight of 1.0 is 255, an output weight of 1.0 is 64. Every
//! weight is kept within +/-1.98 so that it still fits once scaled. The
//! output is a logit: times `SCALE` (400) it is the score in centipawns.
//!
//! The target for each position blends what the search said with how the
//! game ended:
//!
//! ```text
//!   target = (1 - wdl) * sigmoid(score / 400) + wdl * result
//! ```
//!
//! and the loss is the squared difference between that and
//! sigmoid(output). Optimised with Adam, the learning rate falling along a
//! cosine to 1% of where it started.
//!
//! Run as
//! `engine train <data> <out.nnue> [epochs] [threads] [lr] [wdl] [batch] [seed]`.
//! The network is saved after every epoch, so a run can be stopped early.

use crate::datagen::Rng;
use crate::nnue::{self, Network, HIDDEN, INPUTS, SCALE};
use crate::position::Position;
use crate::types::{Color, Piece, PieceType};
use std::io::{BufRead, BufReader};
use std::time::Instant;

// Where each part of the network sits in the one flat parameter vector.
const W1: usize = 0;
const B1: usize = W1 + INPUTS * HIDDEN;
const W2: usize = B1 + HIDDEN;
const B2: usize = W2 + 2 * HIDDEN;
const PARAMS: usize = B2 + 1;

/// No weight may grow past this, or it would not fit an i16 once scaled.
const CLIP: f32 = 1.98;
/// One position in this many is held out to measure overfitting.
const VALIDATION_EVERY: usize = 50;

/// One training position. Its pieces are in `Data::features`, as the
/// input indices white sees.
#[derive(Clone, Copy)]
struct Sample {
    start: u32,
    len: u8,
    black_to_move: bool,
    /// Centipawns, white's point of view.
    score: i16,
    /// 0, 1 or 2 for a loss, draw or win, white's point of view.
    result: u8,
}

struct Data {
    features: Vec<u16>,
    samples: Vec<Sample>,
}

/// The input index black sees for the piece white sees as `f`: the colours
/// swap and the board flips top to bottom.
#[inline]
fn black_feature(f: u16) -> usize {
    let f = f as usize;
    (1 - f / 384) * 384 + (f % 384 ^ 56)
}

impl Data {
    fn new() -> Self {
        Data { features: Vec::new(), samples: Vec::new() }
    }

    /// Add one `fen | score | result` line. A line that does not parse,
    /// such as a half-written last line while datagen is still running, is
    /// skipped.
    fn push_line(&mut self, line: &str) -> bool {
        let mut parts = line.split('|').map(str::trim);
        let (Some(fen), Some(score), Some(result)) = (parts.next(), parts.next(), parts.next()) else {
            return false;
        };
        let (Ok(score), Ok(result)) = (score.parse::<i32>(), result.parse::<f32>()) else {
            return false;
        };
        let Ok(pos) = Position::from_fen(fen) else {
            return false;
        };
        let start = self.features.len() as u32;
        for color in [Color::White, Color::Black] {
            for kind in PieceType::ALL {
                let mut bb = pos.pieces_cp(color, kind);
                while let Some(sq) = bb.next() {
                    self.features.push(nnue::feature(Color::White, Piece::new(color, kind), sq) as u16);
                }
            }
        }
        self.samples.push(Sample {
            start,
            len: (self.features.len() as u32 - start) as u8,
            black_to_move: pos.side_to_move() == Color::Black,
            score: score.clamp(-30_000, 30_000) as i16,
            result: (result * 2.0).round().clamp(0.0, 2.0) as u8,
        });
        true
    }

    fn features_of(&self, s: &Sample) -> &[u16] {
        &self.features[s.start as usize..s.start as usize + s.len as usize]
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

/// What the network should output for a sample, as a probability from the
/// side to move's point of view.
fn target(s: &Sample, wdl: f32) -> f32 {
    let (score, result) = if s.black_to_move {
        (-(s.score as f32), 1.0 - s.result as f32 / 2.0)
    } else {
        (s.score as f32, s.result as f32 / 2.0)
    };
    (1.0 - wdl) * sigmoid(score / SCALE as f32) + wdl * result
}

/// The hidden layer before activation from one side's point of view.
fn accumulate(p: &[f32], features: &[u16], black: bool, acc: &mut [f32; HIDDEN]) {
    acc.copy_from_slice(&p[B1..B1 + HIDDEN]);
    for &f in features {
        let i = if black { black_feature(f) } else { f as usize };
        let column = &p[W1 + i * HIDDEN..W1 + (i + 1) * HIDDEN];
        for (a, w) in acc.iter_mut().zip(column) {
            *a += w;
        }
    }
}

/// The two accumulators, side to move first, and the output logit.
fn forward(p: &[f32], features: &[u16], black_to_move: bool) -> ([f32; HIDDEN], [f32; HIDDEN], f32) {
    let mut us = [0.0; HIDDEN];
    let mut them = [0.0; HIDDEN];
    accumulate(p, features, black_to_move, &mut us);
    accumulate(p, features, !black_to_move, &mut them);
    let mut out = p[B2];
    for i in 0..HIDDEN {
        out += p[W2 + i] * screlu(us[i]) + p[W2 + HIDDEN + i] * screlu(them[i]);
    }
    (us, them, out)
}

/// Add one sample's gradient to `grad` and return its loss.
fn backprop(p: &[f32], features: &[u16], black_to_move: bool, target: f32, grad: &mut [f32]) -> f32 {
    let (us, them, out) = forward(p, features, black_to_move);
    let prob = sigmoid(out);
    let err = prob - target;
    // d(loss)/d(out), for loss = (sigmoid(out) - target)^2.
    let g = 2.0 * err * prob * (1.0 - prob);

    grad[B2] += g;
    let mut d_us = [0.0; HIDDEN];
    let mut d_them = [0.0; HIDDEN];
    for i in 0..HIDDEN {
        grad[W2 + i] += g * screlu(us[i]);
        grad[W2 + HIDDEN + i] += g * screlu(them[i]);
        // screlu'(x) = 2x inside (0, 1), and 0 where it is clipped.
        if us[i] > 0.0 && us[i] < 1.0 {
            d_us[i] = g * p[W2 + i] * 2.0 * us[i];
        }
        if them[i] > 0.0 && them[i] < 1.0 {
            d_them[i] = g * p[W2 + HIDDEN + i] * 2.0 * them[i];
        }
    }
    for i in 0..HIDDEN {
        grad[B1 + i] += d_us[i] + d_them[i];
    }
    for &f in features {
        let (iu, it) = if black_to_move {
            (black_feature(f), f as usize)
        } else {
            (f as usize, black_feature(f))
        };
        for (gw, d) in grad[W1 + iu * HIDDEN..W1 + (iu + 1) * HIDDEN].iter_mut().zip(&d_us) {
            *gw += d;
        }
        for (gw, d) in grad[W1 + it * HIDDEN..W1 + (it + 1) * HIDDEN].iter_mut().zip(&d_them) {
            *gw += d;
        }
    }
    err * err
}

/// Starting weights: small and random, sized for about 32 active inputs.
fn initial_params(seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut uniform = |range: f32| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 * range - range;
    let mut p = vec![0.0; PARAMS];
    let r1 = 1.0 / 32f32.sqrt();
    p[W1..B1].iter_mut().for_each(|w| *w = uniform(r1));
    let r2 = 1.0 / (2.0 * HIDDEN as f32).sqrt();
    p[W2..B2].iter_mut().for_each(|w| *w = uniform(r2));
    p
}

fn to_network(p: &[f32]) -> Box<Network> {
    Network::quantise(&p[W1..B1], &p[B1..W2], &p[W2..B2], p[B2])
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1e-8;

    fn new() -> Self {
        Adam { m: vec![0.0; PARAMS], v: vec![0.0; PARAMS], t: 0 }
    }

    fn step(&mut self, p: &mut [f32], grad: &[f32], lr: f32) {
        self.t += 1;
        let c1 = 1.0 - Self::BETA1.powi(self.t);
        let c2 = 1.0 - Self::BETA2.powi(self.t);
        for i in 0..PARAMS {
            let g = grad[i];
            self.m[i] = Self::BETA1 * self.m[i] + (1.0 - Self::BETA1) * g;
            self.v[i] = Self::BETA2 * self.v[i] + (1.0 - Self::BETA2) * g * g;
            let step = lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + Self::EPS);
            p[i] = (p[i] - step).clamp(-CLIP, CLIP);
        }
    }
}

/// Mean loss over `samples`, split across threads.
fn mean_loss(p: &[f32], data: &Data, samples: &[Sample], wdl: f32, threads: usize) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let chunk = samples.len().div_ceil(threads);
    let total: f64 = std::thread::scope(|scope| {
        let handles: Vec<_> = samples
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|s| {
                            let (_, _, out) = forward(p, data.features_of(s), s.black_to_move);
                            let e = sigmoid(out) - target(s, wdl);
                            (e * e) as f64
                        })
                        .sum::<f64>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    });
    (total / samples.len() as f64) as f32
}

struct Settings {
    epochs: usize,
    threads: usize,
    lr: f32,
    wdl: f32,
    batch: usize,
    seed: u64,
}

/// Train on `train`, reporting after every epoch, and call `save` with the
/// parameters after each one.
fn train(
    data: &Data,
    train: &mut [Sample],
    validation: &[Sample],
    settings: &Settings,
    mut save: impl FnMut(&[f32]),
) -> Vec<f32> {
    let mut p = initial_params(settings.seed);
    let mut adam = Adam::new();
    let mut rng = Rng(settings.seed ^ 0xA5A5_A5A5);
    let mut grads: Vec<Vec<f32>> = vec![vec![0.0; PARAMS]; settings.threads];
    let batches_per_epoch = train.len().div_ceil(settings.batch);
    let total_batches = (batches_per_epoch * settings.epochs).max(1);
    let started = Instant::now();

    for epoch in 0..settings.epochs {
        // Shuffle, so that one batch is not all from the same few games.
        for i in (1..train.len()).rev() {
            train.swap(i, rng.below(i + 1));
        }
        let mut epoch_loss = 0.0f64;
        for (b, batch) in train.chunks(settings.batch).enumerate() {
            let progress = (epoch * batches_per_epoch + b) as f32 / total_batches as f32;
            let lr = settings.lr * (0.01 + 0.99 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

            let chunk = batch.len().div_ceil(settings.threads);
            let params = &p;
            let loss: f64 = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .chunks(chunk)
                    .zip(grads.iter_mut())
                    .map(|(part, grad)| {
                        scope.spawn(move || {
                            grad.iter_mut().for_each(|g| *g = 0.0);
                            part.iter()
                                .map(|s| {
                                    let t = target(s, settings.wdl);
                                    backprop(params, data.features_of(s), s.black_to_move, t, grad) as f64
                                })
                                .sum::<f64>()
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).sum()
            });
            epoch_loss += loss;

            // Sum the threads' gradients into the first, as a batch mean.
            let used = batch.len().div_ceil(chunk);
            let (first, rest) = grads.split_at_mut(1);
            for other in &rest[..used - 1] {
                for (a, b) in first[0].iter_mut().zip(other.iter()) {
                    *a += b;
                }
            }
            let scale = 1.0 / batch.len() as f32;
            first[0].iter_mut().for_each(|g| *g *= scale);
            adam.step(&mut p, &first[0], lr);
        }

        let val = mean_loss(&p, data, validation, settings.wdl, settings.threads);
        let secs = started.elapsed().as_secs_f64();
        println!(
            "epoch {:3}  train loss {:.6}  validation loss {:.6}  {:6.0}s  {:7.0} positions/s",
            epoch + 1,
            epoch_loss / train.len() as f64,
            val,
            secs,
            ((epoch + 1) * train.len()) as f64 / secs
        );
        save(&p);
    }
    p
}

/// Positions to show the trained network's opinion of: a sanity check that
/// it has learned material and whose move it is.
const SHOW: [(&str, &str); 5] = [
    ("start position", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("white a queen up", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("same, black to move", "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"),
    ("white a knight up", "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("KR v K", "8/8/4k3/8/8/8/8/R3K3 w - - 0 1"),
];

pub fn run(args: &[String]) {
    let (Some(data_path), Some(out_path)) = (args.first(), args.get(1)) else {
        eprintln!("usage: engine train <data> <out.nnue> [epochs] [threads] [lr] [wdl] [batch] [seed]");
        return;
    };
    let arg = |i: usize| args.get(i).map(String::as_str);
    let settings = Settings {
        epochs: arg(2).and_then(|s| s.parse().ok()).unwrap_or(10),
        threads: arg(3).and_then(|s| s.parse().ok()).unwrap_or(2usize).max(1),
        lr: arg(4).and_then(|s| s.parse().ok()).unwrap_or(0.001),
        wdl: arg(5).and_then(|s| s.parse().ok()).unwrap_or(0.25),
        batch: arg(6).and_then(|s| s.parse().ok()).unwrap_or(16_384usize).max(1),
        seed: arg(7).and_then(|s| s.parse().ok()).unwrap_or(1),
    };

    let started = Instant::now();
    let file = match std::fs::File::open(data_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot open {data_path}: {e}");
            return;
        }
    };
    let mut data = Data::new();
    let mut skipped = 0;
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        if !data.push_line(&line) {
            skipped += 1;
        }
    }
    // Hold out every 50th position. Positions from one game sit together in
    // the file, so this spreads the validation set over all the games.
    let (mut train_set, validation): (Vec<Sample>, Vec<Sample>) = {
        let (mut t, mut v) = (Vec::new(), Vec::new());
        for (i, s) in data.samples.iter().enumerate() {
            if i % VALIDATION_EVERY == 0 { v.push(*s) } else { t.push(*s) }
        }
        (t, v)
    };
    println!(
        "{} positions ({} training, {} validation, {skipped} lines skipped) loaded in {:.0}s",
        data.samples.len(),
        train_set.len(),
        validation.len(),
        started.elapsed().as_secs_f64()
    );
    println!(
        "{} epochs, {} threads, lr {}, wdl {}, batch {}, seed {}",
        settings.epochs, settings.threads, settings.lr, settings.wdl, settings.batch, settings.seed
    );

    let p = train(&data, &mut train_set, &validation, &settings, |p| {
        if let Err(e) = std::fs::write(out_path, to_network(p).to_bytes()) {
            eprintln!("cannot write {out_path}: {e}");
        }
    });

    println!("saved {out_path}");
    let net = to_network(&p);
    for (name, fen) in SHOW {
        let pos = Position::from_fen(fen).unwrap();
        let mut d = Data::new();
        d.push_line(&format!("{fen} | 0 | 0.5"));
        let (_, _, out) = forward(&p, d.features_of(&d.samples[0]), d.samples[0].black_to_move);
        println!(
            "  {name:<20} {:+6} cp  (float {:+.0})",
            nnue::evaluate_with(&net, &pos),
            out * SCALE as f32
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FENS: [&str; 4] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 b - - 0 10",
    ];

    fn data_of(lines: &[String]) -> Data {
        let mut d = Data::new();
        for l in lines {
            assert!(d.push_line(l), "{l}");
        }
        d
    }

    #[test]
    fn black_feature_matches_the_engines_own() {
        for color in [Color::White, Color::Black] {
            for kind in PieceType::ALL {
                for sq in 0..64u8 {
                    let piece = Piece::new(color, kind);
                    let white = nnue::feature(Color::White, piece, sq.into()) as u16;
                    assert_eq!(black_feature(white), nnue::feature(Color::Black, piece, sq.into()));
                }
            }
        }
    }

    #[test]
    fn bad_lines_are_skipped() {
        let mut d = Data::new();
        assert!(!d.push_line("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 12"));
        assert!(!d.push_line("not a fen | 12 | 0.5"));
        assert!(!d.push_line(""));
        assert!(d.push_line("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 12 | 0.5"));
        assert_eq!(d.samples.len(), 1);
        assert_eq!(d.samples[0].len, 32);
    }

    /// The analytic gradient against a numerical one, by nudging single
    /// weights of every kind up and down.
    #[test]
    fn gradients_match_finite_differences() {
        let lines: Vec<String> = FENS.iter().map(|f| format!("{f} | 150 | 1.0")).collect();
        let data = data_of(&lines);
        // Larger starting weights than training uses, so more neurons sit
        // inside (0, 1) and the check covers the first layer properly.
        let mut p: Vec<f64> = initial_params(3).iter().map(|&x| x as f64 * 2.0).collect();
        p.iter_mut().skip(B1).take(HIDDEN).enumerate().for_each(|(i, b)| *b = 0.3 + 0.002 * i as f64);
        p[B2] = 0.1;

        let loss = |p: &[f64]| -> f64 {
            let p32: Vec<f32> = p.iter().map(|&x| x as f32).collect();
            data.samples
                .iter()
                .map(|s| {
                    let (_, _, out) = forward(&p32, data.features_of(s), s.black_to_move);
                    ((sigmoid(out) - target(s, 0.25)) as f64).powi(2)
                })
                .sum()
        };
        let p32: Vec<f32> = p.iter().map(|&x| x as f32).collect();
        let mut grad = vec![0.0f32; PARAMS];
        for s in &data.samples {
            backprop(&p32, data.features_of(s), s.black_to_move, target(s, 0.25), &mut grad);
        }

        // First-layer weights of pieces actually on the board, both
        // perspectives, plus biases and output weights.
        let s0 = &data.samples[0];
        let f = data.features_of(s0)[5];
        let mut checks = vec![B2, W2 + 3, W2 + HIDDEN + 7, B1 + 2, B1 + 40];
        for n in [0, 9, 33, 100] {
            checks.push(W1 + f as usize * HIDDEN + n);
            checks.push(W1 + black_feature(f) * HIDDEN + n);
        }
        let mut checked = 0;
        for &i in &checks {
            if grad[i].abs() < 1e-5 {
                continue; // a clipped neuron: nothing to compare
            }
            let h = 1e-3;
            let mut up = p.clone();
            up[i] += h;
            let mut down = p.clone();
            down[i] -= h;
            let numeric = (loss(&up) - loss(&down)) / (2.0 * h);
            let rel = (numeric - grad[i] as f64).abs() / numeric.abs().max(1e-6);
            assert!(rel < 0.03, "param {i}: analytic {} numeric {numeric}", grad[i]);
            checked += 1;
        }
        assert!(checked >= 6, "only {checked} gradients were non-zero");
    }

    /// The integer network the engine runs must compute what the float one
    /// does, once the float weights are rounded to the steps the integers
    /// can hold. (Rounding itself moves scores by a few centipawns: an
    /// output weight only has steps of 1/64.) This checks the file layout
    /// and every scale factor.
    #[test]
    fn quantised_network_matches_the_float_one() {
        let mut p = initial_params(9);
        let snap = |x: &mut f32, scale: f32| *x = (*x * scale).round() / scale;
        p[W1..W2].iter_mut().for_each(|x| snap(x, nnue::QA as f32));
        p[W2..B2].iter_mut().for_each(|x| snap(x, nnue::QB as f32));
        snap(&mut p[B2], (nnue::QA * nnue::QB) as f32);
        let net = to_network(&p);
        for fen in FENS {
            let pos = Position::from_fen(fen).unwrap();
            let d = data_of(&[format!("{fen} | 0 | 0.5")]);
            let (_, _, out) = forward(&p, d.features_of(&d.samples[0]), d.samples[0].black_to_move);
            let float_cp = out * SCALE as f32;
            let int_cp = nnue::evaluate_with(&net, &pos) as f32;
            assert!((float_cp - int_cp).abs() < 3.0, "{fen}: float {float_cp}, integer {int_cp}");
        }
    }

    /// A short training run on positions whose scores follow material must
    /// fit them: the loss falls well below where it started.
    #[test]
    fn training_lowers_the_loss() {
        let mut lines = Vec::new();
        let mut rng = Rng(5);
        let values = [100, 300, 300, 500, 900];
        let symbols = ['p', 'n', 'b', 'r', 'q'];
        for _ in 0..600 {
            // Kings plus a few random pieces on free squares.
            let mut board = ['.'; 64];
            board[4] = 'K';
            board[60] = 'k';
            let mut score = 0;
            for _ in 0..6 {
                let sq = 8 + rng.below(48);
                if board[sq] != '.' {
                    continue;
                }
                let k = rng.below(5);
                let white = rng.below(2) == 0;
                board[sq] = if white { symbols[k].to_ascii_uppercase() } else { symbols[k] };
                score += if white { values[k] } else { -values[k] };
            }
            let mut fen = String::new();
            for rank in (0..8).rev() {
                let mut empty = 0;
                for file in 0..8 {
                    let c = board[rank * 8 + file];
                    if c == '.' {
                        empty += 1;
                    } else {
                        if empty > 0 {
                            fen.push_str(&empty.to_string());
                            empty = 0;
                        }
                        fen.push(c);
                    }
                }
                if empty > 0 {
                    fen.push_str(&empty.to_string());
                }
                if rank > 0 {
                    fen.push('/');
                }
            }
            let side = if rng.below(2) == 0 { "w" } else { "b" };
            lines.push(format!("{fen} {side} - - 0 1 | {score} | 0.5"));
        }
        let mut data = Data::new();
        for l in &lines {
            data.push_line(l); // a few are illegal (side not to move in check) and are skipped
        }
        let mut set = data.samples.clone();
        let settings = Settings { epochs: 30, threads: 2, lr: 0.01, wdl: 0.0, batch: 64, seed: 1 };
        let before = mean_loss(&initial_params(1), &data, &set, 0.0, 1);
        let p = train(&data, &mut set, &[], &settings, |_| {});
        let after = mean_loss(&p, &data, &set, 0.0, 1);
        assert!(after < before * 0.3, "loss {before} -> {after}");
    }
}
