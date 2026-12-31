//! NNUE: an evaluation by a small neural network, kept up to date
//! incrementally as moves are made.
//!
//! The network is the simplest kind that works well:
//!
//! ```text
//!   768 inputs  ->  HIDDEN per side (x2)  ->  1 output
//! ```
//!
//! An input is one (piece colour, piece type, square) triple, 2 x 6 x 64 =
//! 768 of them, and is 1 when that piece stands on that square. The hidden
//! layer is computed twice, once from each side's point of view: for black,
//! the board is flipped top to bottom and the colours swapped, so both sides
//! see "my pieces" and "their pieces" the same way. The two halves are put
//! side to move first and fed to the output.
//!
//! The trick that makes it fast ("efficiently updatable", the UE in NNUE) is
//! that the inputs are sparse and change little from move to move. The first
//! layer's output, the accumulator, is a sum of one weight column per piece
//! on the board, so a quiet move just subtracts one column and adds another:
//! two vector updates instead of thirty-two. Only the small output layer is
//! computed from scratch at each evaluation.
//!
//! It is also lazy. Making a move only notes which columns change; the sums
//! are done when a position is actually scored, and kept for its siblings.
//! Unmaking a move just drops the last entry. See [`AccumulatorStack`].
//!
//! The inner loops are plain Rust, compiled twice: once for the processor the
//! build is aimed at, and once for AVX2, which works on 16 numbers at a time.
//! The right one is picked while running, so one executable is fast on a new
//! processor and still runs on an old one. Both give the same answers.
//!
//! Everything is integer arithmetic. The weights are trained as floats and
//! stored scaled: the first layer by `QA`, the output layer by `QB`. The
//! layout and the scaling match what the `bullet` trainer writes for this
//! architecture, so a network it trains can be loaded as it is.

use crate::position::Position;
use crate::types::{Color, Piece, PieceType, Square};
use std::cell::{Ref, RefCell};
use std::sync::OnceLock;

/// Neurons in the hidden layer, per side.
pub const HIDDEN: usize = 256;
pub const INPUTS: usize = 768;

/// First-layer scale: a weight of 1.0 is stored as 255.
pub const QA: i32 = 255;
/// Output-layer scale: a weight of 1.0 is stored as 64.
pub const QB: i32 = 64;
/// Converts the network's output, a win-probability logit, to centipawns.
pub const SCALE: i32 = 400;

/// The largest output weight the fast forward pass can take: a clipped
/// activation times this still fits in 16 bits.
const MAX_FAST_WEIGHT: i16 = 128;

/// The trained weights.
#[repr(C, align(64))]
pub struct Network {
    /// One column of `HIDDEN` weights per input.
    feature_weights: [[i16; HIDDEN]; INPUTS],
    feature_bias: [i16; HIDDEN],
    /// Side to move's half first, then the opponent's.
    output_weights: [i16; 2 * HIDDEN],
    output_bias: i16,
    /// Every output weight is within `MAX_FAST_WEIGHT`.
    fast_output: bool,
}

/// The hidden layer before activation, from each side's point of view,
/// indexed by colour.
#[derive(Clone, PartialEq, Eq, Debug)]
#[repr(align(64))]
pub struct Accumulator {
    pub vals: [[i16; HIDDEN]; 2],
}

/// Which input a piece on a square is, seen from `perspective`'s side.
#[inline]
pub fn feature(perspective: Color, piece: Piece, sq: Square) -> usize {
    let (theirs, sq) = match perspective {
        Color::White => (piece.color != Color::White, sq),
        Color::Black => (piece.color != Color::Black, sq ^ 56),
    };
    theirs as usize * 384 + piece.kind.index() * 64 + sq as usize
}

impl Accumulator {
    /// The accumulator of an empty board: just the biases.
    pub fn new() -> Self {
        let b = net().feature_bias;
        Accumulator { vals: [b, b] }
    }

    /// Built from scratch, by summing a column for every piece on the board.
    /// The incremental one must always equal this.
    pub fn refresh(pos: &Position) -> Self {
        let mut acc = Self::new();
        for color in [Color::White, Color::Black] {
            for kind in PieceType::ALL {
                let mut bb = pos.pieces_cp(color, kind);
                while let Some(sq) = bb.next() {
                    acc.add(Piece::new(color, kind), sq);
                }
            }
        }
        acc
    }

    fn add(&mut self, piece: Piece, sq: Square) {
        self.add_with(net(), piece, sq);
    }

    #[inline]
    fn add_with(&mut self, net: &Network, piece: Piece, sq: Square) {
        for persp in [Color::White, Color::Black] {
            let column = &net.feature_weights[feature(persp, piece, sq)];
            for (v, w) in self.vals[persp.index()].iter_mut().zip(column) {
                *v = v.wrapping_add(*w);
            }
        }
    }
}

impl Default for Accumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// The pieces a move takes off the board and puts on it, as input indices
/// from both points of view. No move changes more than two of each.
#[derive(Copy, Clone, Default)]
pub struct Change {
    subs: [[u16; 2]; 2],
    adds: [[u16; 2]; 2],
    sub_count: u8,
    add_count: u8,
}

impl Change {
    #[inline]
    pub fn sub(&mut self, piece: Piece, sq: Square) {
        self.subs[self.sub_count as usize] = Self::features(piece, sq);
        self.sub_count += 1;
    }

    #[inline]
    pub fn add(&mut self, piece: Piece, sq: Square) {
        self.adds[self.add_count as usize] = Self::features(piece, sq);
        self.add_count += 1;
    }

    #[inline]
    fn features(piece: Piece, sq: Square) -> [u16; 2] {
        [Color::White, Color::Black].map(|persp| feature(persp, piece, sq) as u16)
    }
}

/// One position on the way to the current one.
#[derive(Clone)]
struct Entry {
    acc: Accumulator,
    /// What the move into this position changed.
    change: Change,
    /// `acc` has been worked out.
    ready: bool,
}

/// The accumulator of the current position and of every one before it back
/// to where the position was set up, each worked out only when needed.
///
/// Reading a score may fill in entries, though it changes nothing anyone can
/// see, so the entries are in a `RefCell`.
#[derive(Clone)]
pub struct AccumulatorStack {
    entries: RefCell<Vec<Entry>>,
    /// Which entry is the current position. Those after it are left over
    /// from moves since unmade, and will be written over.
    top: usize,
}

impl AccumulatorStack {
    pub fn new() -> Self {
        let base = Entry { acc: Accumulator::new(), change: Change::default(), ready: true };
        AccumulatorStack { entries: RefCell::new(vec![base]), top: 0 }
    }

    /// Start again from a position with this accumulator.
    pub fn reset(&mut self, acc: Accumulator) {
        self.top = 0;
        self.entries.get_mut()[0] = Entry { acc, change: Change::default(), ready: true };
    }

    #[inline]
    pub fn push(&mut self, change: Change) {
        self.top += 1;
        let entries = self.entries.get_mut();
        if let Some(entry) = entries.get_mut(self.top) {
            entry.change = change;
            entry.ready = false;
        } else {
            let acc = Accumulator { vals: [[0; HIDDEN]; 2] };
            entries.push(Entry { acc, change, ready: false });
        }
    }

    #[inline]
    pub fn pop(&mut self) {
        self.top -= 1;
    }

    /// The current accumulator, first bringing it up to date from the last
    /// position that was scored.
    pub fn current(&self) -> Ref<'_, Accumulator> {
        if !self.entries.borrow()[self.top].ready {
            let mut entries = self.entries.borrow_mut();
            // The first entry is always ready, so this stops there at worst.
            let last_ready = entries[..self.top].iter().rposition(|e| e.ready).unwrap();
            for i in last_ready..self.top {
                let (before, after) = entries.split_at_mut(i + 1);
                let next = &mut after[0];
                apply(net(), &before[i].acc, &mut next.acc, &next.change);
                next.ready = true;
            }
        }
        Ref::map(self.entries.borrow(), |entries| &entries[self.top].acc)
    }
}

/// Can this processor run the AVX2 versions? The answer is remembered by the
/// standard library, so asking costs one load.
#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

/// `to` = `from` with a move's columns taken away and added.
#[inline]
fn apply(net: &Network, from: &Accumulator, to: &mut Accumulator, change: &Change) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: just checked that the processor has AVX2.
        return unsafe { apply_avx2(net, from, to, change) };
    }
    apply_body(net, from, to, change)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn apply_avx2(net: &Network, from: &Accumulator, to: &mut Accumulator, change: &Change) {
    apply_body(net, from, to, change)
}

#[inline(always)]
fn apply_body(net: &Network, from: &Accumulator, to: &mut Accumulator, change: &Change) {
    for persp in 0..2 {
        let from = &from.vals[persp];
        let to = &mut to.vals[persp];
        let column = |f: &[u16; 2]| &net.feature_weights[f[persp] as usize];
        let (s0, a0) = (column(&change.subs[0]), column(&change.adds[0]));
        // One pass over the numbers whatever the move, rather than one for
        // each piece that changed.
        match (change.sub_count, change.add_count) {
            (1, 1) => {
                for i in 0..HIDDEN {
                    to[i] = from[i].wrapping_sub(s0[i]).wrapping_add(a0[i]);
                }
            }
            (2, 1) => {
                let s1 = column(&change.subs[1]);
                for i in 0..HIDDEN {
                    to[i] = from[i].wrapping_sub(s0[i]).wrapping_sub(s1[i]).wrapping_add(a0[i]);
                }
            }
            (2, 2) => {
                let (s1, a1) = (column(&change.subs[1]), column(&change.adds[1]));
                for i in 0..HIDDEN {
                    to[i] = from[i]
                        .wrapping_sub(s0[i])
                        .wrapping_sub(s1[i])
                        .wrapping_add(a0[i])
                        .wrapping_add(a1[i]);
                }
            }
            (subs, adds) => unreachable!("no move takes off {subs} pieces and adds {adds}"),
        }
    }
}

/// Squared clipped ReLU: clamp to [0, 1], then square. Squaring lets one
/// hidden layer express more than plain clipping does, at almost no cost.
#[inline]
fn screlu(x: i16) -> i32 {
    let x = (x as i32).clamp(0, QA);
    x * x
}

/// The position's score in centipawns, from the side to move's point of
/// view, the same convention as the hand-written evaluation.
pub fn evaluate(pos: &Position) -> i32 {
    forward(&pos.accumulator(), pos.side_to_move()).clamp(-MAX_EVAL, MAX_EVAL)
}

/// The largest score the network may return. The search reserves scores
/// from `MATE_THRESHOLD` up for forced mates and treats them specially, so
/// a static score up there would be read as a mate; a network has no
/// limit of its own, so it is clamped well short of that.
const MAX_EVAL: i32 = crate::search::MATE_THRESHOLD - 1_000;

fn forward(acc: &Accumulator, stm: Color) -> i32 {
    forward_with(net(), acc, stm)
}

/// `evaluate` with any network, not just the one built in, from scratch.
/// The trainer uses it to check what it is about to save.
pub fn evaluate_with(net: &Network, pos: &Position) -> i32 {
    let mut acc = Accumulator { vals: [net.feature_bias; 2] };
    for color in [Color::White, Color::Black] {
        for kind in PieceType::ALL {
            let mut bb = pos.pieces_cp(color, kind);
            while let Some(sq) = bb.next() {
                acc.add_with(net, Piece::new(color, kind), sq);
            }
        }
    }
    forward_with(net, &acc, pos.side_to_move()).clamp(-MAX_EVAL, MAX_EVAL)
}

fn forward_with(net: &Network, acc: &Accumulator, stm: Color) -> i32 {
    let us = &acc.vals[stm.index()];
    let them = &acc.vals[stm.flip().index()];
    let (w_us, w_them) = net.output_weights.split_at(HIDDEN);

    let sum = if net.fast_output {
        fast_half(us, w_us) as i64 + fast_half(them, w_them) as i64
    } else {
        wide_half(us, w_us) + wide_half(them, w_them)
    };

    // The squared activations carry QA twice and the weights QB once; take
    // one QA off before adding the bias, which carries QA * QB, and the rest
    // off at the end.
    let out = sum / QA as i64 + net.output_bias as i64;
    (out * SCALE as i64 / (QA * QB) as i64) as i32
}

/// One side's part of the output sum, for weights of any size. Each term is
/// under 255^2 * 2^15, but enough of them pass 2^31, so it adds in 64 bits.
fn wide_half(vals: &[i16; HIDDEN], weights: &[i16]) -> i64 {
    vals.iter().zip(weights).map(|(&v, &w)| (screlu(v) * w as i32) as i64).sum()
}

/// The same sum, for weights within `MAX_FAST_WEIGHT`.
#[inline]
fn fast_half(vals: &[i16; HIDDEN], weights: &[i16]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: just checked that the processor has AVX2.
        return unsafe { fast_half_avx2(vals, weights) };
    }
    fast_half_body(vals, weights)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fast_half_avx2(vals: &[i16; HIDDEN], weights: &[i16]) -> i32 {
    fast_half_body(vals, weights)
}

// The whole sum must fit in 32 bits even if every term is as big as it gets.
const _: () = assert!(HIDDEN as i64 * (QA * QA) as i64 * (MAX_FAST_WEIGHT as i64) < i32::MAX as i64);

/// v * v * w, done as (v * w) * v. The clipped v is at most 255 and w at most
/// 128, so v * w fits in 16 bits, and the processor has one instruction that
/// multiplies 16-bit numbers and adds the products in pairs.
#[inline(always)]
fn fast_half_body(vals: &[i16; HIDDEN], weights: &[i16]) -> i32 {
    let mut sum = 0i32;
    for (&v, &w) in vals.iter().zip(weights) {
        let v = v.clamp(0, QA as i16);
        sum = sum.wrapping_add(v.wrapping_mul(w) as i32 * v as i32);
    }
    sum
}

impl Network {
    /// Read a network in the layout `bullet` saves: every value a
    /// little-endian i16, in field order, then padding to a multiple of 64
    /// bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Box<Network>, String> {
        let needed = 2 * (INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN + 1);
        if bytes.len() < needed {
            return Err(format!("network file is {} bytes, expected at least {needed}", bytes.len()));
        }
        let mut vals = bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]));
        let mut net = Network::zeroed();
        for column in net.feature_weights.iter_mut() {
            column.iter_mut().for_each(|w| *w = vals.next().unwrap());
        }
        net.feature_bias.iter_mut().for_each(|b| *b = vals.next().unwrap());
        net.output_weights.iter_mut().for_each(|w| *w = vals.next().unwrap());
        net.output_bias = vals.next().unwrap();
        net.check_output();
        Ok(net)
    }

    /// See whether the output weights are small enough for the fast sum.
    fn check_output(&mut self) {
        let max = MAX_FAST_WEIGHT as u16;
        self.fast_output = self.output_weights.iter().all(|w| w.unsigned_abs() <= max);
    }

    /// The file `from_bytes` reads.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut push = |v: i16| out.extend_from_slice(&v.to_le_bytes());
        self.feature_weights.iter().flatten().for_each(|&w| push(w));
        self.feature_bias.iter().for_each(|&b| push(b));
        self.output_weights.iter().for_each(|&w| push(w));
        push(self.output_bias);
        while out.len() % 64 != 0 {
            out.push(0);
        }
        out
    }

    /// Round trained float weights to the stored integers. `w1` is one
    /// column of `HIDDEN` per input, as in the file.
    pub fn quantise(w1: &[f32], b1: &[f32], w2: &[f32], b2: f32) -> Box<Network> {
        let q = |x: f32, scale: i32| (x * scale as f32).round().clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        let mut net = Network::zeroed();
        for (column, src) in net.feature_weights.iter_mut().zip(w1.chunks_exact(HIDDEN)) {
            for (w, &x) in column.iter_mut().zip(src) {
                *w = q(x, QA);
            }
        }
        for (b, &x) in net.feature_bias.iter_mut().zip(b1) {
            *b = q(x, QA);
        }
        for (w, &x) in net.output_weights.iter_mut().zip(w2) {
            *w = q(x, QB);
        }
        net.output_bias = q(b2, QA * QB);
        net.check_output();
        net
    }

    fn zeroed() -> Box<Network> {
        // Allocated zeroed on the heap: the first layer alone is 384 KB,
        // too big to build on the stack and move.
        //
        // SAFETY: every field is an integer, an array of integers or a bool,
        // for which all-zero bits are a valid value.
        unsafe { Box::<Network>::new_zeroed().assume_init() }
    }

    /// Pseudo-random weights of roughly the size a trained network has,
    /// for testing the file format.
    #[cfg(test)]
    fn random(seed: u64) -> Box<Network> {
        let mut state = seed;
        let mut next = |range: i32| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z % (2 * range as u64 + 1)) as i32 - range) as i16
        };
        let mut net = Network::zeroed();
        for column in net.feature_weights.iter_mut() {
            column.iter_mut().for_each(|w| *w = next(40));
        }
        net.feature_bias.iter_mut().for_each(|b| *b = next(40) + 60);
        // Small output weights keep scores in the hundreds of centipawns,
        // like a trained network's, rather than tens of thousands.
        net.output_weights.iter_mut().for_each(|w| *w = next(4));
        net.output_bias = next(1000);
        net
    }
}

static NET: OnceLock<Box<Network>> = OnceLock::new();

/// The trained network, built into the executable, so the engine is still
/// one file that lichess-bot can start. To try another network, copy it
/// over `nets/default.nnue` and rebuild.
static DEFAULT_NET: &[u8] = include_bytes!("../nets/default.nnue");

/// The network in use, read from the built-in bytes on first use.
#[inline]
pub fn net() -> &'static Network {
    NET.get_or_init(|| Network::from_bytes(DEFAULT_NET).expect("nets/default.nnue is a valid network"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::generate_legal;

    const FENS: [&str; 6] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        // Castling both ways, en passant chances, pins.
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        // Promotions, with and without capture.
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        // En passant available right now.
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ];

    /// Walk a pseudo-random line through every kind of move, checking the
    /// incremental accumulator against a full rebuild after each make, and
    /// again on the way back up after each unmake.
    #[test]
    fn incremental_updates_match_a_full_refresh() {
        let mut seed = 12345u64;
        let mut rand = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for fen in FENS {
            for _line in 0..20 {
                let mut pos = Position::from_fen(fen).unwrap();
                assert_eq!(*pos.accumulator(), Accumulator::refresh(&pos), "after from_fen {fen}");
                let mut played = Vec::new();
                for _ in 0..40 {
                    let moves = generate_legal(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[rand(moves.len())];
                    pos.make_move(mv);
                    played.push(mv);
                    assert_eq!(
                        *pos.accumulator(),
                        Accumulator::refresh(&pos),
                        "after {mv} in {}",
                        pos.to_fen()
                    );
                }
                while let Some(mv) = played.pop() {
                    pos.unmake_move(mv);
                    assert_eq!(
                        *pos.accumulator(),
                        Accumulator::refresh(&pos),
                        "after unmaking {mv} in {}",
                        pos.to_fen()
                    );
                }
            }
        }
    }

    /// Positions that are never scored on the way down must not matter: the
    /// accumulator has to catch up over any number of moves, forwards and
    /// after going back and down another line.
    #[test]
    fn skipped_positions_catch_up() {
        let mut seed = 99u64;
        let mut rand = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for fen in FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            let mut played = Vec::new();
            for step in 0..3000 {
                let moves = generate_legal(&pos);
                if moves.is_empty() || played.len() > 60 || (!played.is_empty() && rand(3) == 0) {
                    pos.unmake_move(played.pop().expect("a move to take back"));
                } else {
                    let mv = moves[rand(moves.len())];
                    pos.make_move(mv);
                    played.push(mv);
                }
                if rand(5) == 0 {
                    assert_eq!(*pos.accumulator(), Accumulator::refresh(&pos), "step {step}, {fen}");
                }
            }
        }
    }

    /// Every version of the output sum must give the same answer, up to the
    /// largest values each can meet, on this processor and on older ones.
    #[test]
    fn fast_and_wide_sums_agree() {
        let mut seed = 5u64;
        let mut rand = |range: i32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as i32).rem_euclid(2 * range + 1) - range
        };
        let max = MAX_FAST_WEIGHT as i32;
        for round in 0..200 {
            let mut vals = [0i16; HIDDEN];
            let mut weights = [0i16; HIDDEN];
            vals.iter_mut().for_each(|v| *v = rand(if round % 2 == 0 { 400 } else { 32_000 }) as i16);
            weights.iter_mut().for_each(|w| *w = rand(max) as i16);
            if round < 2 {
                vals = [i16::MAX; HIDDEN];
                weights = [if round == 0 { max } else { -max } as i16; HIDDEN];
            }
            let wide = wide_half(&vals, &weights);
            assert_eq!(fast_half(&vals, &weights) as i64, wide);
            assert_eq!(fast_half_body(&vals, &weights) as i64, wide);
        }
        assert!(net().fast_output, "the built-in network should get the fast sum");
    }

    /// Flip the board top to bottom, swap the colours and the side to move:
    /// the same position for the other player, so it must score the same.
    /// This catches a perspective or square-flip mistake in `feature`.
    #[test]
    fn mirrored_positions_score_the_same() {
        fn mirror(fen: &str) -> String {
            let f: Vec<&str> = fen.split_whitespace().collect();
            let board: Vec<String> = f[0]
                .split('/')
                .rev()
                .map(|rank| {
                    rank.chars()
                        .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
                        .collect()
                })
                .collect();
            let side = if f[1] == "w" { "b" } else { "w" };
            let castling: String = if f[2] == "-" {
                "-".into()
            } else {
                let mut c: Vec<char> = f[2]
                    .chars()
                    .map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() })
                    .collect();
                c.sort();
                c.into_iter().collect()
            };
            let ep = if f[3] == "-" {
                "-".to_string()
            } else {
                let b = f[3].as_bytes();
                format!("{}{}", b[0] as char, (b'1' + b'8' - b[1]) as char)
            };
            format!("{} {side} {castling} {ep} 0 1", board.join("/"))
        }

        for fen in FENS {
            let a = Position::from_fen(fen).unwrap();
            let b = Position::from_fen(&mirror(fen)).unwrap();
            assert_eq!(evaluate(&a), evaluate(&b), "{fen} vs {}", mirror(fen));
        }
    }

    /// The built-in network must be a trained one: level at the start, and
    /// a queen up must be a big plus for whoever has it, whoever is to move.
    #[test]
    fn the_built_in_network_knows_material() {
        let score = |fen: &str| evaluate(&Position::from_fen(fen).unwrap());
        assert!(score(FENS[0]).abs() < 100, "start position {}", score(FENS[0]));
        let white_up = score("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let black_to_move = score("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
        assert!(white_up > 500, "queen up, white to move: {white_up}");
        assert!(black_to_move < -500, "queen up, black to move: {black_to_move}");
    }

    #[test]
    fn a_saved_network_loads_back_the_same() {
        let net = Network::random(7);
        let bytes = net.to_bytes();
        assert_eq!(bytes.len() % 64, 0);
        let back = Network::from_bytes(&bytes).unwrap();
        assert_eq!(net.feature_weights, back.feature_weights);
        assert_eq!(net.feature_bias, back.feature_bias);
        assert_eq!(net.output_weights, back.output_weights);
        assert_eq!(net.output_bias, back.output_bias);
        assert!(Network::from_bytes(&bytes[..100]).is_err());
    }

    /// The forward pass, checked against the same sum done in floating
    /// point with the scales undone, on a few positions.
    #[test]
    fn integer_forward_pass_matches_floating_point() {
        let net = net();
        for fen in FENS {
            let pos = Position::from_fen(fen).unwrap();
            let acc = Accumulator::refresh(&pos);
            let stm = pos.side_to_move();
            let act = |x: i16| ((x as f64) / QA as f64).clamp(0.0, 1.0).powi(2);
            let mut out = net.output_bias as f64 / (QA * QB) as f64;
            for i in 0..HIDDEN {
                out += act(acc.vals[stm.index()][i]) * net.output_weights[i] as f64 / QB as f64;
                out += act(acc.vals[stm.flip().index()][i]) * net.output_weights[HIDDEN + i] as f64
                    / QB as f64;
            }
            let expected = (out * SCALE as f64).clamp(-MAX_EVAL as f64, MAX_EVAL as f64);
            let got = evaluate(&pos) as f64;
            assert!((got - expected).abs() <= 1.5,"{fen}: integer {got}, float {expected}");
        }
    }
}
