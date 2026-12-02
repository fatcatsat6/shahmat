//! Static exchange evaluation: what a capture wins or loses once every
//! piece that can recapture on that square has had its turn.
//!
//! MVV-LVA only looks at the first two pieces involved. It rates queen takes
//! pawn as a poor capture but still a capture, and tries it early, even when
//! the pawn is defended and the queen is simply lost. SEE plays the whole
//! exchange out on one square, without making any moves:
//!
//! * Each side recaptures with its least valuable piece, because that is what
//!   a sensible player does: risk the pawn before the queen.
//! * When a piece leaves the square's line of attack, whatever stood behind
//!   it is uncovered and joins in. A rook behind a rook, a queen behind a
//!   bishop. These are the x-rays, and they are why the attackers are
//!   recomputed from the occupancy after every capture.
//! * Either side may stop capturing whenever carrying on would lose more.
//!   That choice is what the final backwards pass resolves.
//!
//! It is static in the sense that only this one square is considered. Pins,
//! checks and threats elsewhere are ignored. That makes it wrong
//! occasionally, and cheap always, which is the right trade for something
//! asked about every capture at every node.

use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{Move, PieceType};

/// Piece values for exchanges. Round numbers are enough here: SEE only has
/// to tell a winning exchange from a losing one, not grade it finely.
///
/// The king's value never counts in a result, because a king is never
/// captured (see `see`), but it must be the largest so that the king is
/// always the last piece a side chooses to recapture with.
pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

/// The material `mv` wins for the side making it, assuming both sides then
/// capture on the destination square for as long as it pays them to.
///
/// Positive means the move wins material, zero an even trade, negative that
/// it loses material. A quiet move gets a score too: zero if the piece is
/// safe where it lands, negative if it can simply be taken.
pub fn see(pos: &Position, mv: Move) -> i32 {
    let from = mv.from();
    let to = mv.to();
    let mover = pos.side_to_move();

    let Some(moving) = pos.piece_at(from) else {
        return 0;
    };

    let mut occ = pos.occupied();

    // What the move itself captures, and what then stands on the square
    // waiting to be captured in turn.
    let mut first_gain = if mv.is_en_passant() {
        // The captured pawn is not on the destination square, so lift it
        // off the board by hand; otherwise it would still block a rook or
        // queen behind it on the same file.
        let captured = if mover == crate::types::Color::White { to - 8 } else { to + 8 };
        occ ^= Bitboard::from_square(captured);
        SEE_VALUE[PieceType::Pawn.index()]
    } else {
        pos.piece_at(to).map_or(0, |p| SEE_VALUE[p.kind.index()])
    };
    let mut on_square = SEE_VALUE[moving.kind.index()];
    if let Some(promo) = mv.promotion_piece() {
        // The pawn becomes the new piece on arrival, so that is what is
        // gained and also what the opponent gets to take back.
        first_gain += SEE_VALUE[promo.index()] - SEE_VALUE[PieceType::Pawn.index()];
        on_square = SEE_VALUE[promo.index()];
    }

    // gain[i] is the score, for whoever made capture i, of the exchange if
    // it stopped right after capture i. Thirty-two captures on one square
    // is every piece on the board, so the array cannot overflow.
    let mut gain = [0i32; 32];
    gain[0] = first_gain;
    let mut depth = 1;

    occ ^= Bitboard::from_square(from);
    let mut attackers = pos.attackers_to(to, occ) & occ;
    let mut side = mover.flip();

    loop {
        let ours = attackers & pos.pieces(side);
        if ours.is_empty() {
            break;
        }

        // The least valuable piece that can recapture.
        let Some((kind, sq)) = PieceType::ALL.iter().find_map(|&kind| {
            let candidates = ours & pos.pieces_of_type(kind);
            candidates.any().then(|| (kind, candidates.lsb()))
        }) else {
            break;
        };

        let occ_after = occ ^ Bitboard::from_square(sq);

        // A king may only recapture if nothing can take it back. Otherwise
        // the capture is illegal and the exchange ends here.
        if kind == PieceType::King {
            let defenders = pos.attackers_to(to, occ_after) & occ_after & pos.pieces(side.flip());
            if defenders.any() {
                break;
            }
        }

        // This side takes whatever is on the square, giving back the score
        // the other side had after the previous capture.
        gain[depth] = on_square - gain[depth - 1];
        depth += 1;

        on_square = SEE_VALUE[kind.index()];
        occ = occ_after;
        // Recompute from the new occupancy: removing the piece that just
        // captured may have uncovered a slider behind it.
        attackers = pos.attackers_to(to, occ) & occ;
        side = side.flip();
    }

    // Walk back from the end. At each step the side to capture chooses the
    // better of stopping (keeping what it had, which is minus the previous
    // gain) and capturing (whatever the rest of the exchange gives it).
    while depth > 1 {
        depth -= 1;
        gain[depth - 1] = -(-gain[depth - 1]).max(gain[depth]);
    }
    gain[0]
}

/// Does `mv` at least break even, by SEE?
///
/// Most captures answer this without playing the exchange out: taking a
/// piece worth at least as much as the one capturing can never lose, since
/// the worst case is losing the capturer straight back. Only the remaining
/// captures -- a more valuable piece taking a cheaper one -- need the full
/// `see`. That is the minority, and this runs on every capture at every
/// node, so the shortcut matters.
pub fn does_not_lose_material(pos: &Position, mv: Move) -> bool {
    if mv.is_capture() && !mv.is_promotion() && !mv.is_en_passant() {
        if let (Some(victim), Some(attacker)) = (pos.piece_at(mv.to()), pos.piece_at(mv.from())) {
            if SEE_VALUE[victim.kind.index()] >= SEE_VALUE[attacker.kind.index()] {
                return true;
            }
        }
    }
    see(pos, mv) >= 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::generate_legal;

    /// The SEE of the move written as `uci` in `fen`.
    fn see_of(fen: &str, uci: &str) -> i32 {
        let pos = Position::from_fen(fen).unwrap();
        let mv = generate_legal(&pos)
            .into_iter()
            .find(|m| m.to_uci() == uci)
            .unwrap_or_else(|| panic!("{uci} is not legal in {fen}"));
        see(&pos, mv)
    }

    const P: i32 = SEE_VALUE[0];
    const N: i32 = SEE_VALUE[1];
    const B: i32 = SEE_VALUE[2];
    const R: i32 = SEE_VALUE[3];
    const Q: i32 = SEE_VALUE[4];

    #[test]
    fn an_undefended_piece_is_won_outright() {
        assert_eq!(see_of("4k3/8/8/3n4/4P3/8/8/4K3 w - - 0 1", "e4d5"), N);
    }

    #[test]
    fn a_defended_piece_taken_by_a_pawn_still_wins() {
        // Pawn takes knight, pawn takes back: up a knight for a pawn.
        assert_eq!(see_of("4k3/4p3/3n4/4P3/8/8/8/4K3 w - - 0 1", "e5d6"), N - P);
    }

    #[test]
    fn queen_takes_a_defended_pawn_loses_the_queen() {
        // MVV-LVA tries this; SEE knows better.
        assert_eq!(see_of("4k3/2p5/3p4/8/8/8/8/3QK3 w - - 0 1", "d1d6"), P - Q);
    }

    #[test]
    fn an_equal_trade_is_zero() {
        assert_eq!(see_of("4k3/4p3/3n4/8/2N5/8/8/4K3 w - - 0 1", "c4d6"), N - N);
    }

    #[test]
    fn the_defender_may_decline_to_recapture() {
        // Rook takes a pawn defended only by the queen. Recapturing would
        // let the bishop take the queen, so black stops: white keeps a pawn.
        assert_eq!(see_of("4k3/8/3q4/3p4/8/8/B2R4/4K3 w - - 0 1", "d2d5"), P);
    }

    #[test]
    fn a_rook_behind_a_rook_joins_in() {
        // Two rooks against one defender: the back rook is an x-ray, only
        // visible once the front rook has captured.
        assert_eq!(see_of("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"), P);
    }

    #[test]
    fn without_the_xray_the_same_capture_loses() {
        // The same position minus white's back rook.
        assert_eq!(see_of("3rk3/8/8/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5"), P - R);
    }

    #[test]
    fn a_king_cannot_recapture_into_a_defended_square() {
        // Rook takes the pawn next to the black king. The king would like
        // to take back, but the bishop covers the square.
        assert_eq!(see_of("8/8/8/3pk3/8/1B6/8/3RK3 w - - 0 1", "d1d5"), P);
        // Without the bishop the king does take back.
        assert_eq!(see_of("8/8/8/3pk3/8/8/8/3RK3 w - - 0 1", "d1d5"), P - R);
    }

    #[test]
    fn en_passant_counts_the_pawn_and_clears_its_square() {
        assert_eq!(see_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), P);
    }

    #[test]
    fn a_promotion_gains_the_new_piece() {
        assert_eq!(see_of("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"), Q - P);
        // Promoting onto a defended square gives the queen straight back.
        assert_eq!(see_of("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7b8q"), -P);
    }

    #[test]
    fn a_quiet_move_onto_an_attacked_square_loses_the_piece() {
        assert_eq!(see_of("4k3/8/2p5/8/8/8/8/3BK3 w - - 0 1", "d1b3"), 0);
        assert_eq!(see_of("4k3/8/2p5/8/8/8/8/1N2K3 w - - 0 1", "b1d2"), 0);
        assert_eq!(see_of("4k3/8/2p5/8/8/2N5/8/4K3 w - - 0 1", "c3d5"), -N);
    }

    #[test]
    fn is_the_same_for_both_colours() {
        // The queen-takes-defended-pawn case, flipped.
        assert_eq!(see_of("3qk3/8/8/8/8/3P4/2P5/4K3 b - - 0 1", "d8d3"), P - Q);
    }

    /// The shortcut must agree with the full exchange on every capture in
    /// a spread of positions, or it is not a shortcut but a different rule.
    #[test]
    fn the_shortcut_agrees_with_the_full_exchange() {
        for (_, fen, _) in crate::perft::SUITE {
            let pos = Position::from_fen(fen).unwrap();
            for mv in generate_legal(&pos) {
                assert_eq!(
                    does_not_lose_material(&pos, mv),
                    see(&pos, mv) >= 0,
                    "{mv} in {fen}"
                );
            }
        }
    }

    #[test]
    fn recaptures_with_the_cheapest_piece() {
        // Bishop takes a knight that both a pawn and the queen defend.
        // Black takes back with the pawn, not the queen.
        assert_eq!(see_of("4k3/8/2q1p3/3n4/8/1B6/8/4K3 w - - 0 1", "b3d5"), N - B);
    }
}
