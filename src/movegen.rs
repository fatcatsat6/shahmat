//! Legal move generation.
//!
//! Moves are generated legal directly: nothing is made and unmade to find out
//! whether it was allowed. That takes three pieces of information, all worked
//! out once per position:
//!
//! * **Checkers** -- the enemy pieces attacking our king. None, and anything
//!   goes. One, and every non-king move must capture it or block it. Two, and
//!   only the king may move, because no single move answers both.
//! * **Danger squares** -- everything the enemy attacks, computed with our own
//!   king lifted off the board, so a rook checking the king also covers the
//!   square behind it. Without that the king would step backwards along the
//!   line of the piece checking it.
//! * **Pins** -- our pieces that stand alone between our king and an enemy
//!   slider. They may still move, but only along the line of the pin.
//!
//! En passant is the one case left to brute force. It removes two pawns from
//! one rank at once, which can expose the king along that rank in a way no pin
//! mask describes, so the handful of en passant moves are verified by building
//! the resulting occupancy and asking whether the king is attacked.

use crate::attacks;
use crate::bitboard::{self, Bitboard, EMPTY};
use crate::position::Position;
use crate::types::*;

/// Every legal move in the position.
pub fn generate_legal(pos: &Position) -> Vec<Move> {
    let mut moves = Vec::with_capacity(48);

    let us = pos.side_to_move();
    let them = us.flip();
    let ksq = pos.king_square(us);
    let occ = pos.occupied();
    let own = pos.pieces(us);

    let checkers = pos.attackers_to(ksq, occ) & pos.pieces(them);

    // The king is the one piece whose own square must be excluded from the
    // occupancy, or sliders would stop at it instead of seeing through.
    let danger = pos.attacked_by(them, occ ^ Bitboard::from_square(ksq));
    gen_king_moves(pos, &mut moves, ksq, own, danger, occ);

    if checkers.count() >= 2 {
        return moves; // Double check: nothing but the king can help.
    }

    // Where everything else is allowed to land.
    let target = if checkers.any() {
        let checker = checkers.lsb();
        (attacks::between(ksq, checker) | checkers) & !own
    } else {
        !own
    };

    let pinned = pinned_pieces(pos, ksq, us, them, occ);

    gen_pawn_moves(pos, &mut moves, us, them, ksq, occ, target, pinned);
    gen_piece_moves(pos, &mut moves, us, ksq, occ, target, pinned);

    if checkers.is_empty() {
        gen_castling(pos, &mut moves, us, occ, danger);
    }
    moves
}

/// Our pieces standing alone between our king and an enemy slider.
fn pinned_pieces(
    pos: &Position,
    ksq: Square,
    us: Color,
    them: Color,
    occ: Bitboard,
) -> Bitboard {
    let queens = pos.pieces_cp(them, PieceType::Queen);

    // Enemy sliders that would hit the king on an empty board. Anything else
    // cannot possibly be pinning, so this is the only set worth examining.
    let snipers = (attacks::rook_attacks(ksq, EMPTY)
        & (pos.pieces_cp(them, PieceType::Rook) | queens))
        | (attacks::bishop_attacks(ksq, EMPTY)
            & (pos.pieces_cp(them, PieceType::Bishop) | queens));

    let mut pinned = EMPTY;
    for sniper in snipers {
        let blockers = attacks::between(ksq, sniper) & occ;
        // Exactly one piece in the way, and it is ours: that is a pin. Two or
        // more and nothing is pinned; zero and it is a check, not a pin.
        if blockers.count() == 1 && (blockers & pos.pieces(us)).any() {
            pinned |= blockers;
        }
    }
    pinned
}

/// Targets are already free of our own pieces, so anything occupied is theirs.
fn add_moves(out: &mut Vec<Move>, from: Square, targets: Bitboard, occ: Bitboard) {
    for to in targets {
        let flag = if occ.contains(to) {
            flags::CAPTURE
        } else {
            flags::QUIET
        };
        out.push(Move::new(from, to, flag));
    }
}

fn push_promotions(out: &mut Vec<Move>, from: Square, to: Square, is_capture: bool) {
    let base = if is_capture {
        flags::PROMO_KNIGHT_CAPTURE
    } else {
        flags::PROMO_KNIGHT
    };
    // Knight, bishop, rook, queen: the flag encoding puts them consecutively.
    for i in 0..4 {
        out.push(Move::new(from, to, base + i));
    }
}

fn gen_king_moves(
    pos: &Position,
    out: &mut Vec<Move>,
    ksq: Square,
    own: Bitboard,
    danger: Bitboard,
    occ: Bitboard,
) {
    let _ = pos;
    add_moves(out, ksq, attacks::king_attacks(ksq) & !own & !danger, occ);
}

#[allow(clippy::too_many_arguments)]
fn gen_pawn_moves(
    pos: &Position,
    out: &mut Vec<Move>,
    us: Color,
    them: Color,
    ksq: Square,
    occ: Bitboard,
    target: Bitboard,
    pinned: Bitboard,
) {
    let enemies = pos.pieces(them);
    let ep = pos.ep_square();

    let (forward, start_rank, promo_rank) = if us == Color::White {
        (8i8, bitboard::RANK_1 << 8, bitboard::RANK_8)
    } else {
        (-8i8, bitboard::RANK_8 >> 8, bitboard::RANK_1)
    };

    for from in pos.pieces_cp(us, PieceType::Pawn) {
        // A pinned pawn may still move, but only along the pin.
        let allowed = if pinned.contains(from) {
            target & attacks::line(ksq, from)
        } else {
            target
        };

        let one = (from as i8 + forward) as Square;
        if !occ.contains(one) {
            if allowed.contains(one) {
                if promo_rank.contains(one) {
                    push_promotions(out, from, one, false);
                } else {
                    out.push(Move::new(from, one, flags::QUIET));
                }
            }
            // The square skipped over must be empty, but only the landing
            // square has to satisfy the check mask.
            if start_rank.contains(from) {
                let two = (one as i8 + forward) as Square;
                if !occ.contains(two) && allowed.contains(two) {
                    out.push(Move::new(from, two, flags::DOUBLE_PAWN));
                }
            }
        }

        for to in attacks::pawn_attacks(us, from) & enemies & allowed {
            if promo_rank.contains(to) {
                push_promotions(out, from, to, true);
            } else {
                out.push(Move::new(from, to, flags::CAPTURE));
            }
        }

        // En passant is checked against the real resulting board rather than
        // the masks, which also covers the case where the pawn being captured
        // is the one giving check.
        if ep != SQ_NONE
            && attacks::pawn_attacks(us, from).contains(ep)
            && ep_is_safe(pos, us, them, ksq, occ, from, ep)
        {
            out.push(Move::new(from, ep, flags::EP_CAPTURE));
        }
    }
}

/// Would this en passant capture leave our king attacked?
fn ep_is_safe(
    pos: &Position,
    us: Color,
    them: Color,
    ksq: Square,
    occ: Bitboard,
    from: Square,
    ep: Square,
) -> bool {
    let captured = if us == Color::White { ep - 8 } else { ep + 8 };
    let captured_bb = Bitboard::from_square(captured);

    // Both pawns leave their squares and ours arrives on the ep square.
    let occ_after = (occ ^ Bitboard::from_square(from) ^ captured_bb) | Bitboard::from_square(ep);
    let their_pieces_after = pos.pieces(them) ^ captured_bb;

    (pos.attackers_to(ksq, occ_after) & their_pieces_after).is_empty()
}

fn gen_piece_moves(
    pos: &Position,
    out: &mut Vec<Move>,
    us: Color,
    ksq: Square,
    occ: Bitboard,
    target: Bitboard,
    pinned: Bitboard,
) {
    for kind in [
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
    ] {
        for from in pos.pieces_cp(us, kind) {
            let reachable = match kind {
                PieceType::Knight => attacks::knight_attacks(from),
                PieceType::Bishop => attacks::bishop_attacks(from, occ),
                PieceType::Rook => attacks::rook_attacks(from, occ),
                _ => attacks::queen_attacks(from, occ),
            };

            let mut targets = reachable & target;
            if pinned.contains(from) {
                // A knight is simply stuck: no knight move stays on a line.
                targets &= attacks::line(ksq, from);
            }
            add_moves(out, from, targets, occ);
        }
    }
}

fn gen_castling(pos: &Position, out: &mut Vec<Move>, us: Color, occ: Bitboard, danger: Bitboard) {
    let rights = pos.castling_rights();

    // (right, king from, king to, rook from, must be empty, must be safe)
    let plans: [(u8, Square, Square, Square, &[Square], &[Square]); 2] = if us == Color::White {
        [
            (castling::WHITE_KING, 4, 6, 7, &[5, 6], &[5, 6]),
            (castling::WHITE_QUEEN, 4, 2, 0, &[1, 2, 3], &[3, 2]),
        ]
    } else {
        [
            (castling::BLACK_KING, 60, 62, 63, &[61, 62], &[61, 62]),
            (castling::BLACK_QUEEN, 60, 58, 56, &[57, 58, 59], &[59, 58]),
        ]
    };

    for (right, king_from, king_to, rook_from, must_be_empty, must_be_safe) in plans {
        if rights & right == 0 {
            continue;
        }
        // Rights alone should imply the rook is home, but a hand-written FEN
        // can claim otherwise, and castling without a rook would panic later.
        if pos.piece_at(rook_from) != Some(Piece::new(us, PieceType::Rook)) {
            continue;
        }
        if must_be_empty.iter().any(|&sq| occ.contains(sq)) {
            continue;
        }
        // The caller only reaches here when not in check, so the king's own
        // square needs no test; the squares it crosses and lands on do.
        if must_be_safe.iter().any(|&sq| danger.contains(sq)) {
            continue;
        }
        let flag = if king_to > king_from {
            flags::KING_CASTLE
        } else {
            flags::QUEEN_CASTLE
        };
        out.push(Move::new(king_from, king_to, flag));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legal_count(fen: &str) -> usize {
        generate_legal(&Position::from_fen(fen).unwrap()).len()
    }

    fn moves_of(fen: &str) -> Vec<String> {
        let mut v: Vec<String> = generate_legal(&Position::from_fen(fen).unwrap())
            .iter()
            .map(|m| m.to_uci())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn startpos_has_twenty_legal_moves() {
        assert_eq!(legal_count(crate::position::STARTPOS_FEN), 20);
    }

    #[test]
    fn pinned_knight_cannot_move() {
        // The knight on e2 is pinned to the king on e1 by the rook on e8, so
        // only the king's four escape squares remain.
        assert_eq!(legal_count("4r2k/8/8/8/8/8/4N3/4K3 w - - 0 1"), 4);
    }

    #[test]
    fn pinned_rook_may_still_slide_along_the_pin() {
        // Rook on e2 pinned by the rook on e8 can move up and down the e-file,
        // including capturing the pinner, but nowhere else.
        let moves = moves_of("4r2k/8/8/8/8/8/4R3/4K3 w - - 0 1");
        assert!(moves.contains(&"e2e8".to_string()), "should capture pinner");
        assert!(moves.contains(&"e2e3".to_string()), "should slide on the pin");
        assert!(!moves.iter().any(|m| m.starts_with("e2") && !m.starts_with("e2e")));
    }

    #[test]
    fn only_king_moves_when_in_check_by_a_knight() {
        let pos = Position::from_fen("4k3/8/8/8/8/5n2/8/4K3 w - - 0 1").unwrap();
        let king = pos.king_square(Color::White);
        let moves = generate_legal(&pos);
        assert!(moves.iter().all(|m| m.from() == king));
        assert_eq!(moves.len(), 4);
    }

    #[test]
    fn double_check_allows_only_king_moves() {
        // Knight on f3 and rook on e8 both attack the king on e1.
        let pos = Position::from_fen("4r2k/8/8/8/8/5n2/8/R3K3 w - - 0 1").unwrap();
        let king = pos.king_square(Color::White);
        let moves = generate_legal(&pos);
        assert!(
            moves.iter().all(|m| m.from() == king),
            "the rook must not be allowed to interpose in a double check"
        );
    }

    #[test]
    fn a_check_can_be_blocked() {
        // Rook on e8 checks the king on e1; the rook on a4 can block on e4.
        let moves = moves_of("4r2k/8/8/8/R7/8/8/4K3 w - - 0 1");
        assert!(moves.contains(&"a4e4".to_string()), "block was not generated");
    }

    #[test]
    fn king_cannot_retreat_along_the_checking_line() {
        // Rook on e8 checks the king on e2. Stepping to e3 stays on the line,
        // which is only visible if the king is removed from the occupancy.
        let moves = moves_of("4r2k/8/8/8/8/8/4K3/8 w - - 0 1");
        assert!(!moves.contains(&"e2e3".to_string()), "e3 is still on the rook's line");
        assert!(!moves.contains(&"e2e1".to_string()), "e1 is still on the rook's line");
        assert!(moves.contains(&"e2d3".to_string()));
    }

    #[test]
    fn castling_through_an_attacked_square_is_rejected() {
        let moves = moves_of("5rk1/8/8/8/8/8/8/4K2R w K - 0 1");
        assert!(!moves.iter().any(|m| m.as_str() == "e1g1"));
    }

    #[test]
    fn castling_is_offered_when_the_path_is_clear() {
        let moves = moves_of("4k3/8/8/8/8/8/8/4K2R w K - 0 1");
        assert!(moves.contains(&"e1g1".to_string()));
    }

    #[test]
    fn cannot_castle_out_of_check() {
        let moves = moves_of("4r1k1/8/8/8/8/8/8/4K2R w K - 0 1");
        assert!(!moves.iter().any(|m| m.as_str() == "e1g1"));
    }

    #[test]
    fn queenside_castling_allowed_with_b1_attacked() {
        // The king never crosses b1, so a rook covering it does not prevent
        // castling -- only d1 and c1 matter.
        let moves = moves_of("1r4k1/8/8/8/8/8/8/R3K3 w Q - 0 1");
        assert!(moves.contains(&"e1c1".to_string()), "b1 being attacked is irrelevant");
    }

    #[test]
    fn promotion_offers_four_pieces() {
        let moves = moves_of("8/4P3/8/8/8/8/8/4K2k w - - 0 1");
        assert_eq!(moves.iter().filter(|m| m.starts_with("e7e8")).count(), 4);
    }

    #[test]
    fn en_passant_that_would_expose_the_king_is_rejected() {
        // Taking en passant clears both pawns off the 5th rank, which would
        // leave the king on a5 facing the rook on h5.
        let moves = moves_of("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1");
        assert!(!moves.contains(&"e5d6".to_string()));
    }

    #[test]
    fn en_passant_is_allowed_when_it_is_safe() {
        let moves = moves_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
        assert!(moves.contains(&"e5d6".to_string()));
    }

    #[test]
    fn en_passant_may_capture_the_checking_pawn() {
        // Black's d7-d5 gives check from d5. Capturing it en passant is the
        // only pawn move that answers the check, and the landing square is
        // not the checker's square, so a naive check mask would miss it.
        let pos = Position::from_fen("8/8/8/3pP3/4K3/8/8/7k w - d6 0 1").unwrap();
        assert!(pos.in_check(), "test position should be a check");
        let moves = moves_of("8/8/8/3pP3/4K3/8/8/7k w - d6 0 1");
        assert!(
            moves.contains(&"e5d6".to_string()),
            "en passant capture of the checking pawn was not generated: {moves:?}"
        );
    }

    #[test]
    fn pinned_pawn_may_capture_its_pinner_but_not_push() {
        // Bishop on g5 pins the pawn on f4 against the king on e3.
        let moves = moves_of("7k/8/8/6b1/5P2/4K3/8/8 w - - 0 1");
        assert!(moves.contains(&"f4g5".to_string()), "should capture the pinner");
        assert!(!moves.contains(&"f4f5".to_string()), "pushing breaks the pin");
    }

    #[test]
    fn checkmate_has_no_legal_moves() {
        assert_eq!(
            legal_count("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"),
            0
        );
    }

    #[test]
    fn stalemate_has_no_legal_moves() {
        assert_eq!(legal_count("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 0);
    }
}
