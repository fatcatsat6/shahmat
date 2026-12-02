//! Attack lookup tables, built once on first use.

use crate::bitboard::{Bitboard, EMPTY};
use crate::magics::{self, Magic, BISHOP_DIRS, ROOK_DIRS};
use crate::types::{file_of, rank_of, square, Color, Square};
use std::sync::OnceLock;

const KNIGHT_DELTAS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

const KING_DELTAS: [(i8, i8); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

fn offset_table(deltas: &[(i8, i8); 8]) -> [Bitboard; 64] {
    let mut table = [EMPTY; 64];
    for sq in 0..64u8 {
        let (f0, r0) = (file_of(sq) as i8, rank_of(sq) as i8);
        let mut bb = EMPTY;
        for &(df, dr) in deltas {
            let (f, r) = (f0 + df, r0 + dr);
            if (0..8).contains(&f) && (0..8).contains(&r) {
                bb.set(square(f as u8, r as u8));
            }
        }
        table[sq as usize] = bb;
    }
    table
}

fn pawn_table() -> [[Bitboard; 64]; 2] {
    let mut table = [[EMPTY; 64]; 2];
    for sq in 0..64u8 {
        let (f0, r0) = (file_of(sq) as i8, rank_of(sq) as i8);
        for (ci, dr) in [(Color::White.index(), 1i8), (Color::Black.index(), -1i8)] {
            let mut bb = EMPTY;
            for df in [-1i8, 1] {
                let (f, r) = (f0 + df, r0 + dr);
                if (0..8).contains(&f) && (0..8).contains(&r) {
                    bb.set(square(f as u8, r as u8));
                }
            }
            table[ci][sq as usize] = bb;
        }
    }
    table
}

pub struct Tables {
    pawn: [[Bitboard; 64]; 2],
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    rook_magics: Vec<Magic>,
    rook_table: Vec<Bitboard>,
    bishop_magics: Vec<Magic>,
    bishop_table: Vec<Bitboard>,
    /// Squares strictly between two aligned squares, empty if not aligned.
    between: Box<[[Bitboard; 64]; 64]>,
    /// The whole line through two aligned squares, empty if not aligned.
    line: Box<[[Bitboard; 64]; 64]>,
}

impl Tables {
    fn new() -> Self {
        let (rook_magics, rook_table) = magics::build(&ROOK_DIRS, &magics::ROOK_MAGICS);
        let (bishop_magics, bishop_table) = magics::build(&BISHOP_DIRS, &magics::BISHOP_MAGICS);

        // Legal move generation asks two geometric questions constantly:
        // "which squares could block this check?" and "is this pinned piece
        // still on its pin ray?". Both are lookups once these are built.
        let rook_at = |sq: Square, occ: Bitboard| rook_table[rook_magics[sq as usize].index(occ)];
        let bishop_at =
            |sq: Square, occ: Bitboard| bishop_table[bishop_magics[sq as usize].index(occ)];

        let mut between = Box::new([[EMPTY; 64]; 64]);
        let mut line = Box::new([[EMPTY; 64]; 64]);
        for a in 0..64u8 {
            for b in 0..64u8 {
                if a == b {
                    continue;
                }
                let (bb_a, bb_b) = (Bitboard::from_square(a), Bitboard::from_square(b));
                let (ai, bi) = (a as usize, b as usize);

                // Attacking from each end with the other as a blocker gives
                // two rays that overlap exactly on the squares in between.
                if rook_at(a, EMPTY).contains(b) {
                    between[ai][bi] = rook_at(a, bb_b) & rook_at(b, bb_a);
                    line[ai][bi] = (rook_at(a, EMPTY) & rook_at(b, EMPTY)) | bb_a | bb_b;
                } else if bishop_at(a, EMPTY).contains(b) {
                    between[ai][bi] = bishop_at(a, bb_b) & bishop_at(b, bb_a);
                    line[ai][bi] = (bishop_at(a, EMPTY) & bishop_at(b, EMPTY)) | bb_a | bb_b;
                }
            }
        }

        Tables {
            pawn: pawn_table(),
            knight: offset_table(&KNIGHT_DELTAS),
            king: offset_table(&KING_DELTAS),
            rook_magics,
            rook_table,
            bishop_magics,
            bishop_table,
            between,
            line,
        }
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline]
fn tables() -> &'static Tables {
    TABLES.get_or_init(Tables::new)
}

/// Build the tables up front so the cost is not paid mid-search.
pub fn init() {
    tables();
}

#[inline]
pub fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    tables().pawn[color.index()][sq as usize]
}

#[inline]
pub fn knight_attacks(sq: Square) -> Bitboard {
    tables().knight[sq as usize]
}

#[inline]
pub fn king_attacks(sq: Square) -> Bitboard {
    tables().king[sq as usize]
}

#[inline]
pub fn rook_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    let t = tables();
    t.rook_table[t.rook_magics[sq as usize].index(occupied)]
}

#[inline]
pub fn bishop_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    let t = tables();
    t.bishop_table[t.bishop_magics[sq as usize].index(occupied)]
}

#[inline]
pub fn queen_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    rook_attacks(sq, occupied) | bishop_attacks(sq, occupied)
}

/// Squares strictly between `a` and `b`. Empty if they do not share a line.
#[inline]
pub fn between(a: Square, b: Square) -> Bitboard {
    tables().between[a as usize][b as usize]
}

/// The whole line through `a` and `b`, both ends included and extending past
/// them. Empty if they do not share a line.
#[inline]
pub fn line(a: Square, b: Square) -> Bitboard {
    tables().line[a as usize][b as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitboard::Bitboard;
    use crate::types::parse_square;

    fn sq(name: &str) -> Square {
        parse_square(name).unwrap()
    }

    #[test]
    fn knight_in_corner_has_two_moves() {
        assert_eq!(knight_attacks(sq("a1")).count(), 2);
        assert_eq!(knight_attacks(sq("h8")).count(), 2);
    }

    #[test]
    fn knight_in_centre_has_eight_moves() {
        assert_eq!(knight_attacks(sq("d4")).count(), 8);
    }

    #[test]
    fn king_in_corner_has_three_moves() {
        assert_eq!(king_attacks(sq("a1")).count(), 3);
    }

    #[test]
    fn white_pawn_attacks_diagonally_forward() {
        let a = pawn_attacks(Color::White, sq("e4"));
        assert!(a.contains(sq("d5")) && a.contains(sq("f5")));
        assert_eq!(a.count(), 2);
    }

    #[test]
    fn edge_pawn_attacks_only_inward() {
        assert_eq!(pawn_attacks(Color::White, sq("a2")).count(), 1);
        assert_eq!(pawn_attacks(Color::Black, sq("h7")).count(), 1);
    }

    #[test]
    fn rook_on_empty_board_sees_fourteen_squares() {
        assert_eq!(rook_attacks(sq("d4"), Bitboard(0)).count(), 14);
    }

    #[test]
    fn rook_stops_on_blocker_and_includes_it() {
        let occ = Bitboard::from_square(sq("d6"));
        let a = rook_attacks(sq("d4"), occ);
        assert!(a.contains(sq("d5")), "should reach the empty square before");
        assert!(a.contains(sq("d6")), "should include the blocker itself");
        assert!(!a.contains(sq("d7")), "should not see past the blocker");
    }

    #[test]
    fn bishop_on_empty_board_sees_thirteen_squares() {
        assert_eq!(bishop_attacks(sq("d4"), Bitboard(0)).count(), 13);
    }

    #[test]
    fn bishop_stops_on_blocker() {
        let occ = Bitboard::from_square(sq("f6"));
        let a = bishop_attacks(sq("d4"), occ);
        assert!(a.contains(sq("e5")) && a.contains(sq("f6")));
        assert!(!a.contains(sq("g7")));
    }

    /// Magic lookups must agree with a plain ray walk for every square and
    /// every occupancy pattern of the relevant squares.
    #[test]
    fn magic_lookups_match_slow_ray_walk() {
        use crate::magics::{BISHOP_DIRS, ROOK_DIRS};

        // Re-derive the slow answer independently of the magic tables.
        fn slow(sq: Square, occ: Bitboard, dirs: &[(i8, i8); 4]) -> Bitboard {
            let mut bb = Bitboard(0);
            let (f0, r0) = (file_of(sq) as i8, rank_of(sq) as i8);
            for &(df, dr) in dirs {
                let (mut f, mut r) = (f0 + df, r0 + dr);
                while (0..8).contains(&f) && (0..8).contains(&r) {
                    let s = square(f as u8, r as u8);
                    bb.set(s);
                    if occ.contains(s) {
                        break;
                    }
                    f += df;
                    r += dr;
                }
            }
            bb
        }

        // A handful of pseudo-random occupancies is enough to catch a bad magic.
        let mut state = 0x1234_5678_9abc_def0u64;
        for sq in 0..64u8 {
            for _ in 0..64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let occ = Bitboard(state);
                assert_eq!(rook_attacks(sq, occ), slow(sq, occ, &ROOK_DIRS), "rook {sq}");
                assert_eq!(
                    bishop_attacks(sq, occ),
                    slow(sq, occ, &BISHOP_DIRS),
                    "bishop {sq}"
                );
            }
        }
    }
}
