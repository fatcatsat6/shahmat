//! Board state, FEN handling, and make/unmake.

use crate::attacks;
use crate::bitboard::{Bitboard, EMPTY};
#[cfg(all(feature = "incremental-eval", not(feature = "nnue")))]
use crate::eval;
use crate::types::*;
use std::sync::OnceLock;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

struct Zobrist {
    pieces: [[[u64; 64]; PieceType::COUNT]; Color::COUNT],
    side: u64,
    castling: [u64; 16],
    ep_file: [u64; 8],
}

impl Zobrist {
    fn new() -> Self {
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut pieces = [[[0u64; 64]; PieceType::COUNT]; Color::COUNT];
        for color in pieces.iter_mut() {
            for kind in color.iter_mut() {
                for sq in kind.iter_mut() {
                    *sq = splitmix64(&mut s);
                }
            }
        }
        let side = splitmix64(&mut s);
        let mut castling = [0u64; 16];
        for c in castling.iter_mut() {
            *c = splitmix64(&mut s);
        }
        let mut ep_file = [0u64; 8];
        for e in ep_file.iter_mut() {
            *e = splitmix64(&mut s);
        }
        Zobrist {
            pieces,
            side,
            castling,
            ep_file,
        }
    }
}

static ZOBRIST: OnceLock<Zobrist> = OnceLock::new();

fn zobrist() -> &'static Zobrist {
    ZOBRIST.get_or_init(Zobrist::new)
}

/// Castling rights that survive a piece leaving or arriving at each square.
///
/// ANDing with the mask of both the from- and to-square handles king moves,
/// rook moves, and a rook being captured on its home square, all at once.
const fn castle_masks() -> [u8; 64] {
    let mut m = [castling::ALL; 64];
    m[0] &= !castling::WHITE_QUEEN; // a1
    m[4] &= !(castling::WHITE_KING | castling::WHITE_QUEEN); // e1
    m[7] &= !castling::WHITE_KING; // h1
    m[56] &= !castling::BLACK_QUEEN; // a8
    m[60] &= !(castling::BLACK_KING | castling::BLACK_QUEEN); // e8
    m[63] &= !castling::BLACK_KING; // h8
    m
}

static CASTLE_MASK: [u8; 64] = castle_masks();

/// State that make_move cannot reconstruct, saved so unmake_move can restore it.
#[derive(Copy, Clone)]
struct Undo {
    captured: Option<Piece>,
    castling: u8,
    ep: Square,
    halfmove: u16,
    hash: u64,
}

#[derive(Clone)]
pub struct Position {
    by_type: [Bitboard; PieceType::COUNT],
    by_color: [Bitboard; Color::COUNT],
    mailbox: [Option<Piece>; 64],
    side: Color,
    castling: u8,
    ep: Square,
    halfmove: u16,
    fullmove: u16,
    hash: u64,
    history: Vec<Undo>,
    /// Running PeSTO totals, kept in step by `put_piece` and `remove_piece`.
    /// Because every board change goes through those two, make and unmake
    /// keep these correct for free. Only the hand-written evaluation reads
    /// them, so with the network built in they are not kept up to date.
    mg: [i32; Color::COUNT],
    eg: [i32; Color::COUNT],
    phase: i32,
    /// The network's first layer, here and at every position leading here.
    #[cfg(feature = "nnue")]
    acc: crate::nnue::AccumulatorStack,
}

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

impl Position {
    fn empty() -> Self {
        Position {
            by_type: [EMPTY; PieceType::COUNT],
            by_color: [EMPTY; Color::COUNT],
            mailbox: [None; 64],
            side: Color::White,
            castling: 0,
            ep: SQ_NONE,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            history: Vec::with_capacity(256),
            mg: [0; Color::COUNT],
            eg: [0; Color::COUNT],
            phase: 0,
            #[cfg(feature = "nnue")]
            acc: crate::nnue::AccumulatorStack::new(),
        }
    }

    pub fn startpos() -> Self {
        Self::from_fen(STARTPOS_FEN).expect("start position FEN is valid")
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let mut pos = Position::empty();
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() < 4 {
            return Err(format!("FEN needs at least 4 fields, got {}", fields.len()));
        }

        // Ranks are listed from 8 down to 1.
        let mut rank: i32 = 7;
        let mut file: i32 = 0;
        for ch in fields[0].chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                    if rank < 0 {
                        return Err("too many ranks in FEN".to_string());
                    }
                }
                '1'..='8' => file += ch as i32 - '0' as i32,
                _ => {
                    let piece =
                        Piece::from_char(ch).ok_or_else(|| format!("bad piece char '{ch}'"))?;
                    if !(0..8).contains(&file) || !(0..8).contains(&rank) {
                        return Err("piece placed off the board".to_string());
                    }
                    pos.put_piece(square(file as u8, rank as u8), piece);
                    file += 1;
                }
            }
        }

        pos.side = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("bad side to move '{other}'")),
        };

        pos.castling = 0;
        if fields[2] != "-" {
            for ch in fields[2].chars() {
                pos.castling |= match ch {
                    'K' => castling::WHITE_KING,
                    'Q' => castling::WHITE_QUEEN,
                    'k' => castling::BLACK_KING,
                    'q' => castling::BLACK_QUEEN,
                    other => return Err(format!("bad castling char '{other}'")),
                };
            }
        }

        pos.ep = if fields[3] == "-" {
            SQ_NONE
        } else {
            parse_square(fields[3]).ok_or_else(|| format!("bad ep square '{}'", fields[3]))?
        };

        pos.halfmove = fields.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        pos.fullmove = fields.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

        // A position without exactly one king a side is not a chess position,
        // and several things here would index off the end of a table rather
        // than fail cleanly. Reject it here instead of crashing mid-game.
        for color in [Color::White, Color::Black] {
            let kings = pos.pieces_cp(color, PieceType::King).count();
            if kings != 1 {
                return Err(format!("{color:?} has {kings} kings, expected exactly 1"));
            }
        }

        pos.hash = pos.compute_hash();
        #[cfg(feature = "nnue")]
        {
            let acc = crate::nnue::Accumulator::refresh(&pos);
            pos.acc.reset(acc);
        }
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for rank in (0..8).rev() {
            let mut run = 0;
            for file in 0..8 {
                match self.mailbox[square(file, rank) as usize] {
                    Some(p) => {
                        if run > 0 {
                            out.push_str(&run.to_string());
                            run = 0;
                        }
                        out.push(p.to_char());
                    }
                    None => run += 1,
                }
            }
            if run > 0 {
                out.push_str(&run.to_string());
            }
            if rank > 0 {
                out.push('/');
            }
        }

        out.push(' ');
        out.push(if self.side == Color::White { 'w' } else { 'b' });

        out.push(' ');
        if self.castling == 0 {
            out.push('-');
        } else {
            for (bit, ch) in [
                (castling::WHITE_KING, 'K'),
                (castling::WHITE_QUEEN, 'Q'),
                (castling::BLACK_KING, 'k'),
                (castling::BLACK_QUEEN, 'q'),
            ] {
                if self.castling & bit != 0 {
                    out.push(ch);
                }
            }
        }

        out.push(' ');
        out.push_str(&square_name(self.ep));
        out.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        out
    }

    // -- accessors ------------------------------------------------------

    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.side
    }

    #[inline]
    pub fn castling_rights(&self) -> u8 {
        self.castling
    }

    #[inline]
    pub fn ep_square(&self) -> Square {
        self.ep
    }

    #[inline]
    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove
    }

    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline]
    pub fn piece_at(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq as usize]
    }

    #[inline]
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    #[inline]
    pub fn pieces(&self, color: Color) -> Bitboard {
        self.by_color[color.index()]
    }

    #[inline]
    pub fn pieces_of_type(&self, kind: PieceType) -> Bitboard {
        self.by_type[kind.index()]
    }

    #[inline]
    pub fn pieces_cp(&self, color: Color, kind: PieceType) -> Bitboard {
        self.by_color[color.index()] & self.by_type[kind.index()]
    }

    #[inline]
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces_cp(color, PieceType::King).lsb()
    }

    /// Running middlegame total for one side, material and placement together.
    #[inline]
    pub fn mg_score(&self, color: Color) -> i32 {
        self.mg[color.index()]
    }

    /// Running endgame total for one side.
    #[inline]
    pub fn eg_score(&self, color: Color) -> i32 {
        self.eg[color.index()]
    }

    /// How much material is left, as a game-phase weight. 24 is a full board.
    #[inline]
    pub fn phase(&self) -> i32 {
        self.phase
    }

    /// The network's first layer for this position, from both sides.
    #[cfg(feature = "nnue")]
    #[inline]
    pub fn accumulator(&self) -> std::cell::Ref<'_, crate::nnue::Accumulator> {
        self.acc.current()
    }

    // -- board mutation -------------------------------------------------

    fn put_piece(&mut self, sq: Square, piece: Piece) {
        debug_assert!(self.mailbox[sq as usize].is_none());
        self.mailbox[sq as usize] = Some(piece);
        self.by_type[piece.kind.index()].set(sq);
        self.by_color[piece.color.index()].set(sq);
        self.hash ^= zobrist().pieces[piece.color.index()][piece.kind.index()][sq as usize];

        #[cfg(all(feature = "incremental-eval", not(feature = "nnue")))]
        {
            let (mg, eg, phase) = eval::piece_contribution(piece.color, piece.kind, sq);
            self.mg[piece.color.index()] += mg;
            self.eg[piece.color.index()] += eg;
            self.phase += phase;
        }
    }

    fn remove_piece(&mut self, sq: Square) -> Piece {
        let piece = self.mailbox[sq as usize].take().expect("no piece to remove");
        self.by_type[piece.kind.index()].clear(sq);
        self.by_color[piece.color.index()].clear(sq);
        self.hash ^= zobrist().pieces[piece.color.index()][piece.kind.index()][sq as usize];

        #[cfg(all(feature = "incremental-eval", not(feature = "nnue")))]
        {
            let (mg, eg, phase) = eval::piece_contribution(piece.color, piece.kind, sq);
            self.mg[piece.color.index()] -= mg;
            self.eg[piece.color.index()] -= eg;
            self.phase -= phase;
        }
        piece
    }

    fn move_piece(&mut self, from: Square, to: Square) {
        let piece = self.remove_piece(from);
        self.put_piece(to, piece);
    }

    fn compute_hash(&self) -> u64 {
        let z = zobrist();
        let mut h = 0u64;
        for sq in 0..64u8 {
            if let Some(p) = self.mailbox[sq as usize] {
                h ^= z.pieces[p.color.index()][p.kind.index()][sq as usize];
            }
        }
        if self.side == Color::Black {
            h ^= z.side;
        }
        h ^= z.castling[self.castling as usize];
        if self.ep != SQ_NONE {
            h ^= z.ep_file[file_of(self.ep) as usize];
        }
        h
    }

    // -- attacks --------------------------------------------------------

    /// Is `sq` attacked by any piece of `by`? Works for empty squares too.
    pub fn is_square_attacked(&self, sq: Square, by: Color) -> bool {
        let occ = self.occupied();

        // A pawn of `by` attacks sq exactly when a pawn of the other colour
        // standing on sq would attack that pawn's square.
        if (attacks::pawn_attacks(by.flip(), sq) & self.pieces_cp(by, PieceType::Pawn)).any() {
            return true;
        }
        if (attacks::knight_attacks(sq) & self.pieces_cp(by, PieceType::Knight)).any() {
            return true;
        }
        if (attacks::king_attacks(sq) & self.pieces_cp(by, PieceType::King)).any() {
            return true;
        }

        let queens = self.pieces_cp(by, PieceType::Queen);
        if (attacks::rook_attacks(sq, occ) & (self.pieces_cp(by, PieceType::Rook) | queens)).any() {
            return true;
        }
        if (attacks::bishop_attacks(sq, occ) & (self.pieces_cp(by, PieceType::Bishop) | queens))
            .any()
        {
            return true;
        }
        false
    }

    /// Every piece of either colour attacking `sq`, given an occupancy.
    ///
    /// The occupancy is a parameter rather than the board's own because legal
    /// move generation needs to ask about hypothetical boards: what attacks
    /// the king once it steps aside, or once an en passant capture removes
    /// two pawns from a rank.
    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let queens = self.pieces_of_type(PieceType::Queen);
        (attacks::pawn_attacks(Color::White, sq) & self.pieces_cp(Color::Black, PieceType::Pawn))
            | (attacks::pawn_attacks(Color::Black, sq)
                & self.pieces_cp(Color::White, PieceType::Pawn))
            | (attacks::knight_attacks(sq) & self.pieces_of_type(PieceType::Knight))
            | (attacks::king_attacks(sq) & self.pieces_of_type(PieceType::King))
            | (attacks::rook_attacks(sq, occ) & (self.pieces_of_type(PieceType::Rook) | queens))
            | (attacks::bishop_attacks(sq, occ)
                & (self.pieces_of_type(PieceType::Bishop) | queens))
    }

    /// Every square `color` attacks, given an occupancy.
    ///
    /// Used to find where the king may not go. The caller passes an occupancy
    /// with our own king removed, so that a sliding piece checking the king is
    /// seen to cover the square behind it too -- otherwise the king would
    /// happily step backwards along the line of a rook still checking it.
    pub fn attacked_by(&self, color: Color, occ: Bitboard) -> Bitboard {
        let mut attacked = EMPTY;

        let mut pawns = self.pieces_cp(color, PieceType::Pawn);
        while let Some(sq) = pawns.next() {
            attacked |= attacks::pawn_attacks(color, sq);
        }
        let mut knights = self.pieces_cp(color, PieceType::Knight);
        while let Some(sq) = knights.next() {
            attacked |= attacks::knight_attacks(sq);
        }
        let queens = self.pieces_cp(color, PieceType::Queen);
        let mut diagonal = self.pieces_cp(color, PieceType::Bishop) | queens;
        while let Some(sq) = diagonal.next() {
            attacked |= attacks::bishop_attacks(sq, occ);
        }
        let mut straight = self.pieces_cp(color, PieceType::Rook) | queens;
        while let Some(sq) = straight.next() {
            attacked |= attacks::rook_attacks(sq, occ);
        }
        attacked | attacks::king_attacks(self.king_square(color))
    }

    /// Is the side to move in check?
    pub fn in_check(&self) -> bool {
        self.is_square_attacked(self.king_square(self.side), self.side.flip())
    }

    /// Has this exact position already occurred in the game?
    ///
    /// Only positions since the last capture or pawn move can recur, which is
    /// exactly what the halfmove clock counts. Positions two plies apart share
    /// a side to move, so stepping back in twos is enough.
    pub fn is_repetition(&self) -> bool {
        let n = self.history.len();
        let limit = (self.halfmove as usize).min(n);
        let mut back = 2;
        while back <= limit {
            if self.history[n - back].hash == self.hash {
                return true;
            }
            back += 2;
        }
        false
    }

    // -- make / unmake --------------------------------------------------

    /// The rook's from- and to-square for a castling move by `color`.
    fn castle_rook_squares(color: Color, flag: u16) -> (Square, Square) {
        match (color, flag) {
            (Color::White, flags::KING_CASTLE) => (7, 5),    // h1 -> f1
            (Color::White, _) => (0, 3),                     // a1 -> d1
            (Color::Black, flags::KING_CASTLE) => (63, 61),  // h8 -> f8
            (Color::Black, _) => (56, 59),                   // a8 -> d8
        }
    }

    pub fn make_move(&mut self, mv: Move) {
        let z = zobrist();
        let us = self.side;
        let from = mv.from();
        let to = mv.to();
        let moving = self.mailbox[from as usize].expect("no piece on the from-square");

        // Work out what is captured before touching the board.
        let captured = if mv.is_en_passant() {
            let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
            self.mailbox[cap_sq as usize]
        } else if mv.is_capture() {
            self.mailbox[to as usize]
        } else {
            None
        };

        self.history.push(Undo {
            captured,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            hash: self.hash,
        });

        // Only note what changed. The network works it out if this position
        // is ever scored; many are pruned or left before that.
        #[cfg(feature = "nnue")]
        {
            let mut change = crate::nnue::Change::default();
            change.sub(moving, from);
            change.add(mv.promotion_piece().map_or(moving, |kind| Piece::new(us, kind)), to);
            if let Some(piece) = captured {
                let behind = if us == Color::White { to.wrapping_sub(8) } else { to + 8 };
                change.sub(piece, if mv.is_en_passant() { behind } else { to });
            }
            if mv.is_castle() {
                let rook = Piece::new(us, PieceType::Rook);
                let (rook_from, rook_to) = Self::castle_rook_squares(us, mv.flag());
                change.sub(rook, rook_from);
                change.add(rook, rook_to);
            }
            self.acc.push(change);
        }

        // The old en passant file leaves the hash whatever happens next.
        if self.ep != SQ_NONE {
            self.hash ^= z.ep_file[file_of(self.ep) as usize];
        }

        if mv.is_en_passant() {
            let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
            self.remove_piece(cap_sq);
        } else if mv.is_capture() {
            self.remove_piece(to);
        }

        self.move_piece(from, to);

        if let Some(promo) = mv.promotion_piece() {
            self.remove_piece(to);
            self.put_piece(to, Piece::new(us, promo));
        }

        if mv.is_castle() {
            let (rook_from, rook_to) = Self::castle_rook_squares(us, mv.flag());
            self.move_piece(rook_from, rook_to);
        }

        self.hash ^= z.castling[self.castling as usize];
        self.castling &= CASTLE_MASK[from as usize] & CASTLE_MASK[to as usize];
        self.hash ^= z.castling[self.castling as usize];

        self.ep = SQ_NONE;
        if mv.flag() == flags::DOUBLE_PAWN {
            let ep_sq = if us == Color::White { from + 8 } else { from - 8 };
            self.ep = ep_sq;
            self.hash ^= z.ep_file[file_of(ep_sq) as usize];
        }

        if moving.kind == PieceType::Pawn || captured.is_some() {
            self.halfmove = 0;
        } else {
            self.halfmove += 1;
        }

        if us == Color::Black {
            self.fullmove += 1;
        }

        self.side = us.flip();
        self.hash ^= z.side;

        debug_assert_eq!(
            self.hash,
            self.compute_hash(),
            "incremental hash drifted after {mv}"
        );
    }

    pub fn unmake_move(&mut self, mv: Move) {
        let undo = self.history.pop().expect("no move to unmake");
        #[cfg(feature = "nnue")]
        self.acc.pop();

        self.side = self.side.flip();
        let us = self.side;
        if us == Color::Black {
            self.fullmove -= 1;
        }

        let from = mv.from();
        let to = mv.to();

        if mv.is_castle() {
            let (rook_from, rook_to) = Self::castle_rook_squares(us, mv.flag());
            self.move_piece(rook_to, rook_from);
        }

        if mv.is_promotion() {
            self.remove_piece(to);
            self.put_piece(to, Piece::new(us, PieceType::Pawn));
        }

        self.move_piece(to, from);

        if mv.is_en_passant() {
            let cap_sq = if us == Color::White { to - 8 } else { to + 8 };
            self.put_piece(cap_sq, undo.captured.expect("ep capture had no pawn"));
        } else if let Some(piece) = undo.captured {
            self.put_piece(to, piece);
        }

        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
    }

    /// Pass the turn to the opponent without moving.
    ///
    /// Not a chess move, but a search device: if the opponent gets a free move
    /// and we are still winning, the position is good enough that searching it
    /// properly would be wasted effort. See the null move pruning in `search`.
    ///
    /// The halfmove clock is reset rather than incremented, so that repetition
    /// detection stops at the null and never pairs a real position with one
    /// reached by passing.
    pub fn make_null_move(&mut self) {
        debug_assert!(!self.in_check(), "a null move while in check leaves the king capturable");
        let z = zobrist();

        self.history.push(Undo {
            captured: None,
            castling: self.castling,
            ep: self.ep,
            halfmove: self.halfmove,
            hash: self.hash,
        });

        if self.ep != SQ_NONE {
            self.hash ^= z.ep_file[file_of(self.ep) as usize];
            self.ep = SQ_NONE;
        }
        self.halfmove = 0;

        if self.side == Color::Black {
            self.fullmove += 1;
        }
        self.side = self.side.flip();
        self.hash ^= z.side;

        debug_assert_eq!(self.hash, self.compute_hash(), "hash drifted after a null move");
    }

    pub fn unmake_null_move(&mut self) {
        let undo = self.history.pop().expect("no null move to unmake");
        self.side = self.side.flip();
        if self.side == Color::Black {
            self.fullmove -= 1;
        }
        self.castling = undo.castling;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
    }

    /// Does this side have anything but pawns and a king?
    ///
    /// Null move pruning assumes passing is worse than any real move. In a
    /// pawn endgame that is false: zugzwang positions exist where every legal
    /// move loses and passing would save you. Requiring a piece avoids them.
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let pawns_and_king =
            self.pieces_of_type(PieceType::Pawn) | self.pieces_of_type(PieceType::King);
        (self.pieces(color) & !pawns_and_king).any()
    }
}

impl std::fmt::Display for Position {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f)?;
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                let c = match self.mailbox[square(file, rank) as usize] {
                    Some(p) => p.to_char(),
                    None => '.',
                };
                write!(f, "{c} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")?;
        writeln!(f, "{}", self.to_fen())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startpos_round_trips_through_fen() {
        let pos = Position::startpos();
        assert_eq!(pos.to_fen(), STARTPOS_FEN);
    }

    #[test]
    fn startpos_has_the_right_material() {
        let pos = Position::startpos();
        assert_eq!(pos.occupied().count(), 32);
        assert_eq!(pos.pieces_cp(Color::White, PieceType::Pawn).count(), 8);
        assert_eq!(pos.pieces_cp(Color::Black, PieceType::Rook).count(), 2);
        assert_eq!(pos.king_square(Color::White), parse_square("e1").unwrap());
        assert_eq!(pos.king_square(Color::Black), parse_square("e8").unwrap());
    }

    #[test]
    fn make_then_unmake_restores_everything() {
        let mut pos = Position::startpos();
        let before_fen = pos.to_fen();
        let before_hash = pos.hash();

        let e2 = parse_square("e2").unwrap();
        let e4 = parse_square("e4").unwrap();
        let mv = Move::new(e2, e4, flags::DOUBLE_PAWN);

        pos.make_move(mv);
        assert_ne!(pos.to_fen(), before_fen);
        assert_eq!(pos.ep_square(), parse_square("e3").unwrap());

        pos.unmake_move(mv);
        assert_eq!(pos.to_fen(), before_fen);
        assert_eq!(pos.hash(), before_hash);
    }

    #[test]
    fn capturing_a_rook_removes_that_castling_right() {
        // Black bishop on c3 takes the a1 rook along the c3-b2-a1 diagonal.
        let mut pos =
            Position::from_fen("r3k2r/8/8/8/8/2b5/8/R3K2R b KQkq - 0 1").unwrap();
        let c3 = parse_square("c3").unwrap();
        let a1 = parse_square("a1").unwrap();
        pos.make_move(Move::new(c3, a1, flags::CAPTURE));
        assert_eq!(pos.castling_rights() & castling::WHITE_QUEEN, 0);
        assert_ne!(pos.castling_rights() & castling::WHITE_KING, 0);
    }

    #[test]
    fn null_move_round_trips() {
        // A null move touches side, en passant, clocks and hash but no piece.
        // If any of that is restored wrongly the search corrupts its board.
        for fen in [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ] {
            let mut pos = Position::from_fen(fen).unwrap();
            let before_fen = pos.to_fen();
            let before_hash = pos.hash();

            pos.make_null_move();
            assert_ne!(pos.side_to_move(), Position::from_fen(fen).unwrap().side_to_move());
            assert_eq!(pos.ep_square(), SQ_NONE, "en passant must not survive a pass");

            pos.unmake_null_move();
            assert_eq!(pos.to_fen(), before_fen, "{fen}");
            assert_eq!(pos.hash(), before_hash, "{fen}");
        }
    }

    #[test]
    fn only_pawns_means_no_null_move() {
        // The zugzwang guard: with pieces it is allowed, without them it is not.
        let endgame = Position::from_fen("8/4k3/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        assert!(!endgame.has_non_pawn_material(Color::White));
        assert!(!endgame.has_non_pawn_material(Color::Black));

        let middlegame = Position::from_fen(STARTPOS_FEN).unwrap();
        assert!(middlegame.has_non_pawn_material(Color::White));
        assert!(middlegame.has_non_pawn_material(Color::Black));
    }

    #[test]
    fn detects_a_simple_check() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/4R3/4K3 b - - 0 1").unwrap();
        assert!(pos.in_check());
    }

    #[test]
    fn hash_is_order_independent() {
        // Reaching the same position by different move orders must hash alike.
        let mut a = Position::startpos();
        for (f, t, fl) in [
            ("g1", "f3", flags::QUIET),
            ("g8", "f6", flags::QUIET),
            ("b1", "c3", flags::QUIET),
            ("b8", "c6", flags::QUIET),
        ] {
            a.make_move(Move::new(
                parse_square(f).unwrap(),
                parse_square(t).unwrap(),
                fl,
            ));
        }

        let mut b = Position::startpos();
        for (f, t, fl) in [
            ("b1", "c3", flags::QUIET),
            ("b8", "c6", flags::QUIET),
            ("g1", "f3", flags::QUIET),
            ("g8", "f6", flags::QUIET),
        ] {
            b.make_move(Move::new(
                parse_square(f).unwrap(),
                parse_square(t).unwrap(),
                fl,
            ));
        }

        assert_eq!(a.hash(), b.hash());
    }
}
