//! Perft: count the leaf nodes of the move tree to a fixed depth.
//!
//! This is the only real proof that move generation is correct. The expected
//! counts below are the long-established published values, so any mismatch is
//! a bug here, not in the numbers.

use crate::movegen::generate_legal;
use crate::position::Position;
use crate::types::Move;

pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = generate_legal(pos);
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for mv in moves {
        pos.make_move(mv);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(mv);
    }
    nodes
}

/// Per-root-move node counts, for comparing against another engine to find
/// exactly which move generates a wrong subtree.
pub fn divide(pos: &mut Position, depth: u32) -> Vec<(Move, u64)> {
    let mut out = Vec::new();
    for mv in generate_legal(pos) {
        pos.make_move(mv);
        let nodes = if depth <= 1 { 1 } else { perft(pos, depth - 1) };
        pos.unmake_move(mv);
        out.push((mv, nodes));
    }
    out
}

/// The standard perft suite: (name, FEN, counts starting at depth 1).
pub const SUITE: &[(&str, &str, &[u64])] = &[
    (
        "startpos",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        &[20, 400, 8902, 197_281, 4_865_609],
    ),
    (
        "kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2039, 97_862, 4_085_603],
    ),
    (
        "endgame",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[14, 191, 2812, 43_238, 674_624],
    ),
    (
        "promotions",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[6, 264, 9467, 422_333],
    ),
    (
        "position-5",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1486, 62_379, 2_103_487],
    ),
    (
        "position-6",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2079, 89_890, 3_894_594],
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Depths kept modest so the suite stays fast in debug builds.
    /// Run the deeper counts with: cargo run --release -- perft
    #[test]
    fn perft_suite_matches_published_counts() {
        for (name, fen, counts) in SUITE {
            let mut pos = Position::from_fen(fen).unwrap_or_else(|e| panic!("{name}: {e}"));
            for (i, &expected) in counts.iter().enumerate().take(3) {
                let depth = i as u32 + 1;
                let got = perft(&mut pos, depth);
                assert_eq!(got, expected, "{name} at depth {depth}");
            }
        }
    }

    #[test]
    fn make_unmake_leaves_the_position_untouched() {
        for (name, fen, _) in SUITE {
            let mut pos = Position::from_fen(fen).unwrap();
            let before = pos.to_fen();
            let hash = pos.hash();
            perft(&mut pos, 3);
            assert_eq!(pos.to_fen(), before, "{name} position drifted");
            assert_eq!(pos.hash(), hash, "{name} hash drifted");
        }
    }
}
