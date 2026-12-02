//! Training data for the network, by self-play.
//!
//! Each game starts from a few random moves, so no two games are alike, and
//! is then played out by the engine against itself with a small, fixed
//! number of nodes per move. Every quiet position is written with the
//! search's score and the game's result:
//!
//! ```text
//!   <fen> | <score> | <result>
//! ```
//!
//! with the score in centipawns and the result (1.0, 0.5 or 0.0) both from
//! white's point of view. That is the text format the `bullet` trainer
//! reads. The network learns from a blend of the two: the score says what a
//! search thought of the position, the result what actually happened.
//!
//! "Quiet" means not in check, and the move the search chose is neither a
//! capture nor a promotion. A position in the middle of an exchange has a
//! static value that a moment's search would overturn, and teaching the
//! network to predict that would teach it noise.
//!
//! Run as `engine datagen <out file> [games] [threads] [nodes] [seed]`.
//! The file is appended to, so a run can be stopped and continued.

use crate::movegen::generate_legal;
use crate::position::Position;
use crate::search::{Limits, Search, MATE_THRESHOLD};
use crate::types::{Color, PieceType};
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Random moves at the start of every game: 8 or 9, so both sides get to be
/// the first to move after them.
const RANDOM_PLIES: u64 = 8;
/// An opening that a search already thinks is this lopsided is thrown away:
/// the game would teach little but "being a piece up wins".
const MAX_OPENING_SCORE: i32 = 1_000;
/// Win adjudication: both sides' searches agree one side is this far ahead,
/// for this many plies in a row. Playing it out would add hundreds of
/// positions that all say the same thing.
const WIN_SCORE: i32 = 2_500;
const WIN_PLIES: u32 = 4;
/// Draw adjudication: from this ply on, a score this close to zero for
/// this many plies in a row.
const DRAW_FROM_PLY: usize = 80;
const DRAW_SCORE: i32 = 10;
const DRAW_PLIES: u32 = 12;
/// Games still going after this many plies are called drawn.
const MAX_PLIES: usize = 400;

/// SplitMix64: small, fast, and good enough to pick random moves.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Neither side can possibly mate: bare kings, or a lone knight or bishop.
fn insufficient_material(pos: &Position) -> bool {
    let heavy = pos.pieces_of_type(PieceType::Pawn)
        | pos.pieces_of_type(PieceType::Rook)
        | pos.pieces_of_type(PieceType::Queen);
    let minors = pos.pieces_of_type(PieceType::Knight) | pos.pieces_of_type(PieceType::Bishop);
    !heavy.any() && minors.count() <= 1
}

/// A position after a few random moves that is still a game: not over, and
/// not already decided. Returns None if this attempt went wrong; the caller
/// just tries another.
fn random_opening(rng: &mut Rng, search: &mut Search, limits: &Limits) -> Option<Position> {
    let mut pos = Position::startpos();
    let plies = RANDOM_PLIES + rng.next() % 2;
    for _ in 0..plies {
        let moves = generate_legal(&pos);
        if moves.is_empty() {
            return None;
        }
        pos.make_move(moves[rng.below(moves.len())]);
    }
    if generate_legal(&pos).is_empty() {
        return None;
    }
    search.new_game();
    let (_, score) = search.think_with_score(&mut pos, limits);
    (score.abs() <= MAX_OPENING_SCORE).then_some(pos)
}

/// Play one game. Returns the result from white's point of view and the
/// quiet positions with their white-relative scores.
fn play_game(pos: &mut Position, search: &mut Search, limits: &Limits) -> (f32, Vec<(String, i32)>) {
    let mut positions = Vec::new();
    let (mut win_run, mut loss_run, mut draw_run) = (0u32, 0u32, 0u32);
    search.new_game();

    for ply in 0..MAX_PLIES {
        let moves = generate_legal(pos);
        if moves.is_empty() {
            // Checkmate loses for the side to move; stalemate is a draw.
            let result = if !pos.in_check() {
                0.5
            } else if pos.side_to_move() == Color::White {
                0.0
            } else {
                1.0
            };
            return (result, positions);
        }
        if pos.halfmove_clock() >= 100 || pos.is_repetition() || insufficient_material(pos) {
            return (0.5, positions);
        }

        let (mv, score) = search.think_with_score(pos, limits);
        let white_score = if pos.side_to_move() == Color::White { score } else { -score };

        // Adjudication, from the white-relative score so that the run
        // counts both sides' searches.
        win_run = if white_score >= WIN_SCORE { win_run + 1 } else { 0 };
        loss_run = if white_score <= -WIN_SCORE { loss_run + 1 } else { 0 };
        draw_run = if ply >= DRAW_FROM_PLY && white_score.abs() <= DRAW_SCORE { draw_run + 1 } else { 0 };
        if win_run >= WIN_PLIES {
            return (1.0, positions);
        }
        if loss_run >= WIN_PLIES {
            return (0.0, positions);
        }
        if draw_run >= DRAW_PLIES {
            return (0.5, positions);
        }

        if !pos.in_check() && !mv.is_capture() && !mv.is_promotion() && score.abs() < MATE_THRESHOLD {
            positions.push((pos.to_fen(), white_score));
        }
        pos.make_move(mv);
    }
    (0.5, positions)
}

pub fn run(args: &[String]) {
    let Some(out_path) = args.first() else {
        eprintln!("usage: engine datagen <out file> [games] [threads] [nodes] [seed]");
        return;
    };
    let games: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2).max(1);
    let nodes: u64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5_000);
    // By default a fresh seed every run, so that a second run does not
    // replay the first one's games.
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64)
    });

    let file = match OpenOptions::new().create(true).append(true).open(out_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("cannot open {out_path}: {e}");
            return;
        }
    };
    println!("{games} games, {threads} threads, {nodes} nodes a move, seed {seed} -> {out_path}");

    let out = Mutex::new(BufWriter::new(file));
    let next_game = AtomicU64::new(0);
    let stats = Mutex::new((0u64, 0u64, [0u64; 3])); // games, positions, [white wins, draws, black wins]
    let started = Instant::now();
    let limits = Limits {
        soft_nodes: Some(nodes),
        // A backstop, in case one iteration runs far past the soft limit.
        nodes: Some(nodes * 20),
        quiet: true,
        ..Default::default()
    };

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut search = Search::new(16);
                loop {
                    let game = next_game.fetch_add(1, Ordering::Relaxed);
                    if game >= games {
                        break;
                    }
                    let mut rng = Rng(seed ^ game.wrapping_mul(0xD6E8_FEB8_6659_FD93));
                    let mut pos = loop {
                        if let Some(p) = random_opening(&mut rng, &mut search, &limits) {
                            break p;
                        }
                    };
                    let (result, positions) = play_game(&mut pos, &mut search, &limits);

                    let result_str = match result {
                        r if r > 0.75 => "1.0",
                        r if r < 0.25 => "0.0",
                        _ => "0.5",
                    };
                    {
                        let mut out = out.lock().unwrap();
                        for (fen, score) in &positions {
                            let _ = writeln!(out, "{fen} | {score} | {result_str}");
                        }
                    }

                    let mut s = stats.lock().unwrap();
                    s.0 += 1;
                    s.1 += positions.len() as u64;
                    s.2[match result_str { "1.0" => 0, "0.5" => 1, _ => 2 }] += 1;
                    if s.0 % 100 == 0 {
                        let _ = out.lock().unwrap().flush();
                        let secs = started.elapsed().as_secs_f64();
                        println!(
                            "{:7} games  {:9} positions  {:6.0} positions/s  white +{} ={} -{}",
                            s.0,
                            s.1,
                            s.1 as f64 / secs,
                            s.2[0],
                            s.2[1],
                            s.2[2]
                        );
                    }
                }
            });
        }
    });

    let _ = out.lock().unwrap().flush();
    let s = stats.lock().unwrap();
    println!(
        "done: {} games, {} positions in {:.0}s -> {out_path}",
        s.0,
        s.1,
        started.elapsed().as_secs_f64()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insufficient_material_is_only_bare_kings_or_one_minor() {
        let draw = |fen: &str| insufficient_material(&Position::from_fen(fen).unwrap());
        assert!(draw("8/8/4k3/8/8/3K4/8/8 w - - 0 1"));
        assert!(draw("8/8/4k3/8/8/3K4/8/6N1 w - - 0 1"));
        assert!(draw("8/8/4k3/8/8/3K4/8/6b1 w - - 0 1"));
        assert!(!draw("8/8/4k3/8/8/3K4/8/5NN1 w - - 0 1"));
        assert!(!draw("8/8/4k3/8/8/3K4/4P3/8 w - - 0 1"));
        assert!(!draw("8/8/4k3/8/8/3K4/8/7R w - - 0 1"));
    }

    /// A couple of real games: every line must parse back into a position,
    /// with a sane score, and the side to move never in check.
    #[test]
    fn a_short_run_writes_well_formed_quiet_positions() {
        let limits = Limits { soft_nodes: Some(500), nodes: Some(10_000), quiet: true, ..Default::default() };
        let mut search = Search::new(1);
        let mut rng = Rng(42);
        let mut total = 0;
        for _ in 0..2 {
            let mut pos = loop {
                if let Some(p) = random_opening(&mut rng, &mut search, &limits) {
                    break p;
                }
            };
            let (result, positions) = play_game(&mut pos, &mut search, &limits);
            assert!([0.0, 0.5, 1.0].contains(&result));
            for (fen, score) in &positions {
                let p = Position::from_fen(fen).expect("written FEN parses");
                assert!(!p.in_check(), "{fen} is in check");
                assert!(score.abs() < MATE_THRESHOLD, "{fen} has a mate score");
            }
            total += positions.len();
        }
        assert!(total > 10, "two games should give more than {total} quiet positions");
    }

    #[test]
    fn a_node_limit_stops_the_search_near_it() {
        let mut pos = Position::startpos();
        let mut search = Search::new(1);
        let limits = Limits { nodes: Some(5_000), quiet: true, ..Default::default() };
        let mv = search.think(&mut pos, &limits);
        assert!(!mv.is_null());
        // Checked every 2048 nodes, so it may overrun by up to that.
        assert!(search.nodes() <= 5_000 + 2_048, "searched {} nodes", search.nodes());
    }
}
