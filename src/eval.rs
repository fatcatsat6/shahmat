//! Static evaluation: material plus piece-square tables, tapered between
//! middlegame and endgame.
//!
//! The tables are written out as you would see a board, a8 in the top-left and
//! h1 in the bottom-right, so they can be read and checked by eye. A white
//! piece on square `sq` therefore indexes the table at `sq ^ 56`, which flips
//! the rank; a black piece indexes at `sq` and so reads the mirrored square.
//!
//! Every score is in centipawns from the point of view of the side to move.

use crate::attacks;
use crate::bitboard::{Bitboard, EMPTY};
use crate::position::Position;
use crate::types::{file_of, rank_of, square, Color, PieceType, Square};
use std::sync::OnceLock;

pub const MG_VALUE: [i32; 6] = [82, 337, 365, 477, 1025, 0];
pub const EG_VALUE: [i32; 6] = [94, 281, 297, 512, 936, 0];

/// How much each piece contributes to "this is still a middlegame".
pub const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
pub const TOTAL_PHASE: i32 = 24; // 4 knights + 4 bishops + 4 rooks(2) + 2 queens(4)

#[rustfmt::skip]
const MG_PAWN: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
     98, 134,  61,  95,  68, 126,  34, -11,
     -6,   7,  26,  31,  65,  56,  25, -20,
    -14,  13,   6,  21,  23,  12,  17, -23,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -35,  -1, -20, -23, -15,  24,  38, -22,
      0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const EG_PAWN: [i32; 64] = [
      0,   0,   0,   0,   0,   0,   0,   0,
    178, 173, 158, 134, 147, 132, 165, 187,
     94, 100,  85,  67,  56,  53,  82,  84,
     32,  24,  13,   5,  -2,   4,  17,  17,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   8,   8,  10,  13,   0,   2,  -7,
      0,   0,   0,   0,   0,   0,   0,   0,
];

#[rustfmt::skip]
const MG_KNIGHT: [i32; 64] = [
    -167, -89, -34, -49,  61, -97, -15, -107,
     -73, -41,  72,  36,  23,  62,   7,  -17,
     -47,  60,  37,  65,  84, 129,  73,   44,
      -9,  17,  19,  53,  37,  69,  18,   22,
     -13,   4,  16,  13,  28,  19,  21,   -8,
     -23,  -9,  12,  10,  19,  17,  25,  -16,
     -29, -53, -12,  -3,  -1,  18, -14,  -19,
    -105, -21, -58, -33, -17, -28, -19,  -23,
];

#[rustfmt::skip]
const EG_KNIGHT: [i32; 64] = [
    -58, -38, -13, -28, -31, -27, -63, -99,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -29, -51, -23, -15, -22, -18, -50, -64,
];

#[rustfmt::skip]
const MG_BISHOP: [i32; 64] = [
    -29,   4, -82, -37, -25, -42,   7,  -8,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -16,  37,  43,  40,  35,  50,  37,  -2,
     -4,   5,  19,  50,  37,  37,   7,  -2,
     -6,  13,  13,  26,  34,  12,  10,   4,
      0,  15,  15,  15,  14,  27,  18,  10,
      4,  15,  16,   0,   7,  21,  33,   1,
    -33,  -3, -14, -21, -13, -12, -39, -21,
];

#[rustfmt::skip]
const EG_BISHOP: [i32; 64] = [
    -14, -21, -11,  -8,  -7,  -9, -17, -24,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -3,   9,  12,   9,  14,  10,   3,   2,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
];

#[rustfmt::skip]
const MG_ROOK: [i32; 64] = [
     32,  42,  32,  51,  63,   9,  31,  43,
     27,  32,  58,  62,  80,  67,  26,  44,
     -5,  19,  26,  36,  17,  45,  61,  16,
    -24, -11,   7,  26,  24,  35,  -8, -20,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -19, -13,   1,  17,  16,   7, -37, -26,
];

#[rustfmt::skip]
const EG_ROOK: [i32; 64] = [
     13,  10,  18,  15,  12,  12,   8,   5,
     11,  13,  13,  11,  -3,   3,   8,   3,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
      4,   3,  13,   1,   2,   1,  -1,   2,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -9,   2,   3,  -1,  -5, -13,   4, -20,
];

#[rustfmt::skip]
const MG_QUEEN: [i32; 64] = [
    -28,   0,  29,  12,  59,  44,  43,  45,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
     -1, -18,  -9,  10, -15, -25, -31, -50,
];

#[rustfmt::skip]
const EG_QUEEN: [i32; 64] = [
     -9,  22,  22,  27,  27,  19,  10,  20,
    -17,  20,  32,  41,  58,  25,  30,   0,
    -20,   6,   9,  49,  47,  35,  19,   9,
      3,  22,  24,  45,  57,  40,  57,  36,
    -18,  28,  19,  47,  31,  34,  39,  23,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -33, -28, -22, -43,  -5, -32, -20, -41,
];

#[rustfmt::skip]
const MG_KING: [i32; 64] = [
    -65,  23,  16, -15, -56, -34,   2,  13,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
     -9,  24,   2, -16, -20,   6,  22, -22,
    -17, -20, -12, -27, -30, -25, -14, -36,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -14, -14, -22, -46, -44, -30, -15, -27,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -15,  36,  12, -54,   8, -28,  24,  14,
];

#[rustfmt::skip]
const EG_KING: [i32; 64] = [
    -74, -35, -18, -18, -11,  15,   4, -17,
    -12,  17,  14,  17,  17,  38,  23,  11,
     10,  17,  23,  15,  20,  45,  44,  13,
     -8,  22,  24,  27,  26,  33,  26,   3,
    -18,  -4,  21,  24,  27,  23,   9, -11,
    -19,  -3,  11,  21,  23,  16,   7,  -9,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -53, -34, -21, -11, -28, -14, -24, -43,
];

const MG_TABLES: [&[i32; 64]; 6] = [
    &MG_PAWN, &MG_KNIGHT, &MG_BISHOP, &MG_ROOK, &MG_QUEEN, &MG_KING,
];
const EG_TABLES: [&[i32; 64]; 6] = [
    &EG_PAWN, &EG_KNIGHT, &EG_BISHOP, &EG_ROOK, &EG_QUEEN, &EG_KING,
];

/// Material folded into the piece-square tables, once, at startup.
///
/// This is how PeSTO itself is written. A piece's entire contribution becomes
/// one array lookup rather than a material value plus a table entry, and
/// indexing by colour bakes in the rank flip so it costs nothing at run time.
pub struct Tables {
    mg: [[[i32; 64]; 6]; 2],
    eg: [[[i32; 64]; 6]; 2],
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let mut t = Tables {
            mg: [[[0; 64]; 6]; 2],
            eg: [[[0; 64]; 6]; 2],
        };
        let (w, b) = (Color::White.index(), Color::Black.index());
        for piece in 0..6 {
            for sq in 0..64 {
                // White reads the table flipped; black reads it as written.
                t.mg[w][piece][sq] = MG_VALUE[piece] + MG_TABLES[piece][sq ^ 56];
                t.eg[w][piece][sq] = EG_VALUE[piece] + EG_TABLES[piece][sq ^ 56];
                t.mg[b][piece][sq] = MG_VALUE[piece] + MG_TABLES[piece][sq];
                t.eg[b][piece][sq] = EG_VALUE[piece] + EG_TABLES[piece][sq];
            }
        }
        t
    })
}

/// Build the tables up front so the cost is not paid mid-search.
pub fn init() {
    tables();
}

/// What a piece on a square is worth: (middlegame, endgame, phase weight).
///
/// `Position` calls this as pieces are placed and removed, so the running
/// totals stay correct without anything ever walking the board.
#[inline]
pub fn piece_contribution(color: Color, kind: PieceType, sq: Square) -> (i32, i32, i32) {
    let t = tables();
    let (c, p, s) = (color.index(), kind.index(), sq as usize);
    (t.mg[c][p][s], t.eg[c][p][s], PHASE_WEIGHT[p])
}


// ---------------------------------------------------------------- structure

/// Bonus for a passed pawn, by how far it has advanced from its own side.
/// A pawn one square from promoting is worth far more than the material on
/// the board says, especially once the pieces come off.
const PASSED_MG: [i32; 8] = [0, 5, 10, 20, 35, 60, 100, 0];
const PASSED_EG: [i32; 8] = [0, 10, 25, 45, 80, 130, 200, 0];

const DOUBLED_MG: i32 = -10;
const DOUBLED_EG: i32 = -22;
const ISOLATED_MG: i32 = -14;
const ISOLATED_EG: i32 = -12;
const BISHOP_PAIR_MG: i32 = 25;
const BISHOP_PAIR_EG: i32 = 45;
const ROOK_OPEN_MG: i32 = 25;
const ROOK_OPEN_EG: i32 = 10;
const ROOK_SEMI_MG: i32 = 12;
const ROOK_SEMI_EG: i32 = 5;
const SHIELD_MG: i32 = 12;
const SHIELD_EG: i32 = 0;

/// Average number of squares each piece attacks, so mobility scores the
/// difference from normal rather than handing out a flat bonus that would
/// just inflate every piece's value.
const MOB_AVG: [i32; 6] = [0, 4, 6, 7, 13, 0];
const MOB_MG: [i32; 6] = [0, 4, 3, 2, 1, 0];
const MOB_EG: [i32; 6] = [0, 4, 3, 4, 2, 0];

struct Masks {
    file: [Bitboard; 8],
    adjacent: [Bitboard; 8],
    /// Squares an enemy pawn would have to occupy to stop this one passing.
    passed: [[Bitboard; 64]; 2],
    /// Squares ahead on the same file, for spotting doubled pawns.
    forward: [[Bitboard; 64]; 2],
}

static MASKS: OnceLock<Masks> = OnceLock::new();

fn masks() -> &'static Masks {
    MASKS.get_or_init(|| {
        let mut file = [EMPTY; 8];
        for (f, bb) in file.iter_mut().enumerate() {
            for r in 0..8 {
                bb.set(square(f as u8, r));
            }
        }

        let mut adjacent = [EMPTY; 8];
        for f in 0..8usize {
            if f > 0 {
                adjacent[f] |= file[f - 1];
            }
            if f < 7 {
                adjacent[f] |= file[f + 1];
            }
        }

        let mut passed = [[EMPTY; 64]; 2];
        let mut forward = [[EMPTY; 64]; 2];
        for sq in 0..64u8 {
            let (f, r) = (file_of(sq) as usize, rank_of(sq) as i32);
            let span = file[f] | adjacent[f];
            let (w, b) = (Color::White.index(), Color::Black.index());
            for rank in 0..8i32 {
                let rank_bb = {
                    let mut bb = EMPTY;
                    for ff in 0..8 {
                        bb.set(square(ff, rank as u8));
                    }
                    bb
                };
                if rank > r {
                    passed[w][sq as usize] |= span & rank_bb;
                    forward[w][sq as usize] |= file[f] & rank_bb;
                }
                if rank < r {
                    passed[b][sq as usize] |= span & rank_bb;
                    forward[b][sq as usize] |= file[f] & rank_bb;
                }
            }
        }

        Masks {
            file,
            adjacent,
            passed,
            forward,
        }
    })
}

/// How far advanced a square is from `color`'s own back rank.
#[inline]
fn relative_rank(color: Color, sq: Square) -> usize {
    match color {
        Color::White => rank_of(sq) as usize,
        Color::Black => 7 - rank_of(sq) as usize,
    }
}

/// With the feature off, the evaluation is plain PeSTO again. Kept so the two
/// can be played against each other rather than assumed about.
#[cfg(not(feature = "positional-eval"))]
fn positional(_pos: &Position, _color: Color) -> (i32, i32) {
    (0, 0)
}

/// Everything the piece-square tables do not know about, for one side.
///
/// Returns (middlegame, endgame). The caller takes the difference between the
/// two sides, so a term that applies equally to both costs nothing.
#[cfg(feature = "positional-eval")]
fn positional(pos: &Position, color: Color) -> (i32, i32) {
    let m = masks();
    let ci = color.index();
    let them = color.flip();

    let our_pawns = pos.pieces_cp(color, PieceType::Pawn);
    let their_pawns = pos.pieces_cp(them, PieceType::Pawn);
    let all_pawns = our_pawns | their_pawns;
    let occ = pos.occupied();
    let own = pos.pieces(color);

    let mut mg = 0;
    let mut eg = 0;

    // Two bishops cover both colours of square, which is worth more than the
    // sum of the pieces; the tables cannot express a relationship.
    if pos.pieces_cp(color, PieceType::Bishop).count() >= 2 {
        mg += BISHOP_PAIR_MG;
        eg += BISHOP_PAIR_EG;
    }

    for sq in our_pawns {
        let f = file_of(sq) as usize;

        // Doubled: another of our pawns already stands ahead on this file.
        if (m.forward[ci][sq as usize] & our_pawns).any() {
            mg += DOUBLED_MG;
            eg += DOUBLED_EG;
        }
        // Isolated: no friendly pawn on either neighbouring file to defend it.
        if (m.adjacent[f] & our_pawns).is_empty() {
            mg += ISOLATED_MG;
            eg += ISOLATED_EG;
        }
        // Passed: no enemy pawn can block it or capture it on the way.
        if (m.passed[ci][sq as usize] & their_pawns).is_empty() {
            let r = relative_rank(color, sq);
            mg += PASSED_MG[r];
            eg += PASSED_EG[r];
        }
    }

    for sq in pos.pieces_cp(color, PieceType::Rook) {
        let f = file_of(sq) as usize;
        if (m.file[f] & all_pawns).is_empty() {
            mg += ROOK_OPEN_MG;
            eg += ROOK_OPEN_EG;
        } else if (m.file[f] & our_pawns).is_empty() {
            mg += ROOK_SEMI_MG;
            eg += ROOK_SEMI_EG;
        }
    }

    // Mobility. A piece with nowhere to go is nearly worthless however much
    // it nominally weighs, and the piece-square tables cannot see that.
    for (kind, reach) in [
        (PieceType::Knight, None),
        (PieceType::Bishop, Some(false)),
        (PieceType::Rook, Some(true)),
        (PieceType::Queen, Some(false)),
    ] {
        let pi = kind.index();
        for sq in pos.pieces_cp(color, kind) {
            let squares = match (kind, reach) {
                (PieceType::Knight, _) => attacks::knight_attacks(sq),
                (PieceType::Bishop, _) => attacks::bishop_attacks(sq, occ),
                (PieceType::Rook, Some(true)) => attacks::rook_attacks(sq, occ),
                _ => attacks::queen_attacks(sq, occ),
            };
            let count = (squares & !own).count() as i32 - MOB_AVG[pi];
            mg += count * MOB_MG[pi];
            eg += count * MOB_EG[pi];
        }
    }

    // King safety, middlegame only: pawns next to the king are a shelter in
    // the middlegame and an irrelevance once the queens are gone, which the
    // taper already handles by scaling this term away.
    let ksq = pos.king_square(color);
    let shield = (attacks::king_attacks(ksq) & our_pawns).count() as i32;
    mg += shield * SHIELD_MG;
    eg += shield * SHIELD_EG;

    (mg, eg)
}

// ------------------------------------------------------------------- tuning

/// Every term the tuner adjusts, each with a middlegame and an endgame weight.
///
/// The piece-square tables are not in here. PeSTO's tables were themselves
/// fitted to millions of positions, far more than self-play here produces, so
/// they are held fixed and only the terms on top of them are fitted.
pub const N_FEATURES: usize = 21;
pub const FEATURE_NAMES: [&str; N_FEATURES] = [
    "pawn", "knight", "bishop", "rook", "queen",
    "passed rank 2", "passed rank 3", "passed rank 4",
    "passed rank 5", "passed rank 6", "passed rank 7",
    "doubled", "isolated", "bishop pair", "rook open file", "rook semi-open file",
    "king shield", "knight mobility", "bishop mobility", "rook mobility", "queen mobility",
];

/// One position broken down into what the evaluation counts, so that the
/// score for any set of weights is a dot product rather than a fresh walk
/// over the board. All counts are white's minus black's.
pub struct Trace {
    /// Piece-square table entries alone, without material: the fixed part.
    pub base_mg: i32,
    pub base_eg: i32,
    pub phase: i32,
    pub features: [i16; N_FEATURES],
}

/// The weights the engine currently uses, in the tuner's layout.
pub fn current_weights() -> ([f64; N_FEATURES], [f64; N_FEATURES]) {
    let mut mg = [0.0; N_FEATURES];
    let mut eg = [0.0; N_FEATURES];
    for i in 0..5 {
        mg[i] = MG_VALUE[i] as f64;
        eg[i] = EG_VALUE[i] as f64;
    }
    for r in 1..7 {
        mg[4 + r] = PASSED_MG[r] as f64;
        eg[4 + r] = PASSED_EG[r] as f64;
    }
    let pairs = [
        (DOUBLED_MG, DOUBLED_EG),
        (ISOLATED_MG, ISOLATED_EG),
        (BISHOP_PAIR_MG, BISHOP_PAIR_EG),
        (ROOK_OPEN_MG, ROOK_OPEN_EG),
        (ROOK_SEMI_MG, ROOK_SEMI_EG),
        (SHIELD_MG, SHIELD_EG),
    ];
    for (i, (m, e)) in pairs.iter().enumerate() {
        mg[11 + i] = *m as f64;
        eg[11 + i] = *e as f64;
    }
    for (i, pi) in (1..5).enumerate() {
        mg[17 + i] = MOB_MG[pi] as f64;
        eg[17 + i] = MOB_EG[pi] as f64;
    }
    (mg, eg)
}

/// Break a position down for the tuner. Must count exactly what `positional`
/// and the tables score; `trace_reproduces_the_evaluation` holds it to that.
#[cfg(feature = "positional-eval")]
pub fn trace(pos: &Position) -> Trace {
    let m = masks();
    let mut t = Trace { base_mg: 0, base_eg: 0, phase: 0, features: [0; N_FEATURES] };

    for color in [Color::White, Color::Black] {
        let sign: i16 = if color == Color::White { 1 } else { -1 };
        let ci = color.index();
        let them = color.flip();
        let f = &mut t.features;

        for kind in PieceType::ALL {
            let pi = kind.index();
            for sq in pos.pieces_cp(color, kind) {
                let idx = if color == Color::White { sq as usize ^ 56 } else { sq as usize };
                t.base_mg += sign as i32 * MG_TABLES[pi][idx];
                t.base_eg += sign as i32 * EG_TABLES[pi][idx];
                t.phase += PHASE_WEIGHT[pi];
                if pi < 5 {
                    f[pi] += sign;
                }
            }
        }

        let our_pawns = pos.pieces_cp(color, PieceType::Pawn);
        let their_pawns = pos.pieces_cp(them, PieceType::Pawn);
        let all_pawns = our_pawns | their_pawns;
        let occ = pos.occupied();
        let own = pos.pieces(color);

        if pos.pieces_cp(color, PieceType::Bishop).count() >= 2 {
            f[13] += sign;
        }
        for sq in our_pawns {
            let file = file_of(sq) as usize;
            if (m.forward[ci][sq as usize] & our_pawns).any() {
                f[11] += sign;
            }
            if (m.adjacent[file] & our_pawns).is_empty() {
                f[12] += sign;
            }
            if (m.passed[ci][sq as usize] & their_pawns).is_empty() {
                let r = relative_rank(color, sq);
                if (1..7).contains(&r) {
                    f[4 + r] += sign;
                }
            }
        }
        for sq in pos.pieces_cp(color, PieceType::Rook) {
            let file = file_of(sq) as usize;
            if (m.file[file] & all_pawns).is_empty() {
                f[14] += sign;
            } else if (m.file[file] & our_pawns).is_empty() {
                f[15] += sign;
            }
        }
        for (i, kind) in [PieceType::Knight, PieceType::Bishop, PieceType::Rook, PieceType::Queen]
            .into_iter()
            .enumerate()
        {
            for sq in pos.pieces_cp(color, kind) {
                let squares = match kind {
                    PieceType::Knight => attacks::knight_attacks(sq),
                    PieceType::Bishop => attacks::bishop_attacks(sq, occ),
                    PieceType::Rook => attacks::rook_attacks(sq, occ),
                    _ => attacks::queen_attacks(sq, occ),
                };
                let count = (squares & !own).count() as i32 - MOB_AVG[kind.index()];
                f[17 + i] += sign * count as i16;
            }
        }
        let ksq = pos.king_square(color);
        f[16] += sign * (attacks::king_attacks(ksq) & our_pawns).count() as i16;
    }
    t.phase = t.phase.min(TOTAL_PHASE);
    t
}

/// The evaluation, from white's point of view, for a traced position and any
/// set of weights. With the engine's own weights this is `evaluate` exactly.
pub fn traced_eval(t: &Trace, mg_w: &[f64; N_FEATURES], eg_w: &[f64; N_FEATURES]) -> f64 {
    let mut mg = t.base_mg as f64;
    let mut eg = t.base_eg as f64;
    for i in 0..N_FEATURES {
        let x = t.features[i] as f64;
        mg += mg_w[i] * x;
        eg += eg_w[i] * x;
    }
    let ph = t.phase as f64;
    (mg * ph + eg * (TOTAL_PHASE as f64 - ph)) / TOTAL_PHASE as f64
}

/// Score the position in centipawns, from the side to move's point of view.
///
/// The per-colour totals are maintained incrementally by make/unmake, so this
/// is a few arithmetic operations rather than a walk over 32 pieces. Since
/// evaluation runs at nearly every node, that difference is most of the cost.
#[cfg(all(feature = "incremental-eval", not(feature = "nnue")))]
pub fn hand_crafted(pos: &Position) -> i32 {
    let us = pos.side_to_move();
    let them = us.flip();

    let (our_mg, our_eg) = positional(pos, us);
    let (their_mg, their_eg) = positional(pos, them);

    let mg = pos.mg_score(us) - pos.mg_score(them) + our_mg - their_mg;
    let eg = pos.eg_score(us) - pos.eg_score(them) + our_eg - their_eg;

    // Promotions can push the phase above its starting value; clamp so the
    // interpolation stays between the two tables rather than extrapolating.
    let phase = pos.phase().min(TOTAL_PHASE);
    (mg * phase + eg * (TOTAL_PHASE - phase)) / TOTAL_PHASE
}

#[cfg(any(not(feature = "incremental-eval"), feature = "nnue"))]
pub fn hand_crafted(pos: &Position) -> i32 {
    evaluate_from_scratch(pos)
}

/// The evaluation the search uses: the hand-written one, or with the `nnue`
/// feature, the network.
#[inline]
pub fn evaluate(pos: &Position) -> i32 {
    #[cfg(feature = "nnue")]
    return crate::nnue::evaluate(pos);
    #[cfg(not(feature = "nnue"))]
    return hand_crafted(pos);
}

/// The same score, computed by walking the board.
///
/// Only used to prove the incremental totals have not drifted. If this and
/// `evaluate` ever disagree, the bug is in make/unmake, not here.
pub fn evaluate_from_scratch(pos: &Position) -> i32 {
    let mut mg = [0i32; 2];
    let mut eg = [0i32; 2];
    let mut phase = 0;

    for color in [Color::White, Color::Black] {
        let ci = color.index();
        for kind in PieceType::ALL {
            let mut pieces: Bitboard = pos.pieces_cp(color, kind);
            while let Some(sq) = pieces.next() {
                let (m, e, p) = piece_contribution(color, kind, sq);
                mg[ci] += m;
                eg[ci] += e;
                phase += p;
            }
        }
    }

    let side = pos.side_to_move();
    let us = side.index();
    let them = us ^ 1;

    let (our_mg, our_eg) = positional(pos, side);
    let (their_mg, their_eg) = positional(pos, side.flip());

    let phase = phase.min(TOTAL_PHASE);
    let mg_total = mg[us] - mg[them] + our_mg - their_mg;
    let eg_total = eg[us] - eg[them] + our_eg - their_eg;
    (mg_total * phase + eg_total * (TOTAL_PHASE - phase)) / TOTAL_PHASE
}

#[cfg(test)]
mod tests {
    use super::*;
    // These tests are about the hand-written terms, whichever evaluation
    // the search is built with.
    use super::hand_crafted as evaluate;
    use crate::position::{Position, STARTPOS_FEN};

    #[test]
    fn start_position_is_balanced() {
        assert_eq!(evaluate(&Position::from_fen(STARTPOS_FEN).unwrap()), 0);
    }

    #[test]
    fn a_mirrored_position_evaluates_the_same() {
        // The same structure for both sides must score zero whoever moves.
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
            "4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(evaluate(&pos), 0, "{fen}");
        }
    }

    /// Flip a FEN top to bottom and swap the colours. The resulting position
    /// is the same game seen from the other side, so it must score the same.
    fn mirror_fen(fen: &str) -> String {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        let board: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|rank| {
                rank.chars()
                    .map(|c| {
                        if c.is_ascii_uppercase() {
                            c.to_ascii_lowercase()
                        } else if c.is_ascii_lowercase() {
                            c.to_ascii_uppercase()
                        } else {
                            c
                        }
                    })
                    .collect()
            })
            .collect();

        let side = if parts[1] == "w" { "b" } else { "w" };
        let castling: String = if parts[2] == "-" {
            "-".to_string()
        } else {
            parts[2]
                .chars()
                .map(|c| {
                    if c.is_ascii_uppercase() {
                        c.to_ascii_lowercase()
                    } else {
                        c.to_ascii_uppercase()
                    }
                })
                .collect()
        };
        let ep = if parts[3] == "-" {
            "-".to_string()
        } else {
            let b = parts[3].as_bytes();
            format!("{}{}", b[0] as char, (b'1' + (b'8' - b[1])) as char)
        };

        format!("{} {} {} {} 0 1", board.join("/"), side, castling, ep)
    }

    /// The strongest check on an evaluation: every term must treat the two
    /// sides identically. An asymmetric term gives the engine a permanent
    /// bias towards one colour, which no amount of search will correct.
    #[test]
    fn evaluation_is_colour_symmetric() {
        for fen in [
            STARTPOS_FEN,
            // Doubled, isolated and passed pawns, open files, uneven material.
            "r3k2r/pp1b1ppp/2n1pn2/q1ppP3/3P4/P1PB1N2/2P2PPP/R1BQ1RK1 w kq - 0 1",
            "7k/2p2pp1/1p5p/p2Pp3/P1P5/1P3PP1/7P/7K w - - 0 1",
            "r1bq1rk1/ppp2ppp/2n5/3np3/1bB5/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 1",
            "8/3k4/1p1p4/pPpPp3/P1P1P3/8/4K3/8 w - - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        ] {
            let normal = Position::from_fen(fen).unwrap();
            let mirrored_fen = mirror_fen(fen);
            let mirrored = Position::from_fen(&mirrored_fen)
                .unwrap_or_else(|e| panic!("bad mirror of {fen}: {mirrored_fen}: {e}"));

            assert_eq!(
                evaluate(&normal),
                evaluate(&mirrored),
                "\n  {fen}\n  {mirrored_fen}"
            );
        }
    }

    /// The tuner fits weights to `traced_eval`, so if that drifts from what
    /// the engine actually computes, the tuned weights mean nothing.
    #[cfg(feature = "positional-eval")]
    #[test]
    fn trace_reproduces_the_evaluation() {
        let (mg, eg) = current_weights();
        for fen in [
            STARTPOS_FEN,
            "r3k2r/pp1b1ppp/2n1pn2/q1ppP3/3P4/P1PB1N2/2P2PPP/R1BQ1RK1 w kq - 0 1",
            "7k/2p2pp1/1p5p/p2Pp3/P1P5/1P3PP1/7P/7K w - - 0 1",
            "r1bq1rk1/ppp2ppp/2n5/3np3/1bB5/2NP1N2/PPP2PPP/R1BQ1RK1 b - - 0 1",
            "8/3k4/1p1p4/pPpPp3/P1P1P3/8/4K3/8 w - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "8/1P4k1/8/8/8/8/6Kp/8 b - - 0 1",
            "1r4k1/5ppp/8/8/8/8/5PPP/1Q2R1K1 w - - 0 1",
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let white = traced_eval(&trace(&pos), &mg, &eg);
            let engine = evaluate(&pos);
            let engine_white = if pos.side_to_move() == Color::White { engine } else { -engine };
            // `evaluate` divides in integers, so allow the rounding.
            assert!(
                (white - engine_white as f64).abs() < 1.0,
                "{fen}: traced {white}, engine {engine_white}"
            );
        }
    }

    #[test]
    fn being_a_queen_up_is_worth_roughly_a_queen() {
        // Black is missing its queen, so white to move should be ~900 ahead.
        let pos = Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .unwrap();
        let score = evaluate(&pos);
        assert!(
            (850..=1150).contains(&score),
            "expected roughly a queen, got {score}"
        );
    }

    #[test]
    fn the_score_flips_sign_with_the_side_to_move() {
        let white = Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .unwrap();
        let black = Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
            .unwrap();
        assert_eq!(evaluate(&white), -evaluate(&black));
    }

    #[test]
    fn the_king_wants_the_centre_in_the_endgame() {
        // With only kings and a pawn left, a central king beats a cornered one.
        let central = Position::from_fen("8/8/8/3K4/8/8/4P3/7k w - - 0 1").unwrap();
        let corner = Position::from_fen("K7/8/8/8/8/8/4P3/7k w - - 0 1").unwrap();
        assert!(evaluate(&central) > evaluate(&corner));
    }

    /// The incremental totals are only trustworthy if they match a full
    /// recount at every reachable position. Anything that makes or unmakes a
    /// move asymmetrically would show up here as drift.
    #[cfg(all(feature = "incremental-eval", not(feature = "nnue")))]
    #[test]
    fn incremental_totals_never_drift() {
        use crate::movegen::generate_legal;

        fn walk(pos: &mut Position, depth: u32) {
            assert_eq!(
                evaluate(pos),
                evaluate_from_scratch(pos),
                "incremental eval drifted at {}",
                pos.to_fen()
            );
            if depth == 0 {
                return;
            }
            for mv in generate_legal(pos) {
                pos.make_move(mv);
                walk(pos, depth - 1);
                pos.unmake_move(mv);
            }
        }

        // Chosen to exercise captures, promotions, castling and en passant.
        for fen in [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ] {
            let mut pos = Position::from_fen(fen).unwrap();
            walk(&mut pos, 3);
        }
    }

    #[test]
    fn advanced_pawns_are_worth_more_in_the_endgame() {
        let near = Position::from_fen("7k/P7/8/8/8/8/8/7K w - - 0 1").unwrap();
        let far = Position::from_fen("7k/8/8/8/8/8/P7/7K w - - 0 1").unwrap();
        assert!(evaluate(&near) > evaluate(&far));
    }
}
