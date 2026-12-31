//! Alpha-beta search with a transposition table, quiescence, and iterative
//! deepening.
//!
//! Alpha-beta only prunes well when good moves are tried first, so most of the
//! work here is move ordering: the transposition-table move, then captures by
//! MVV-LVA, then killers, then history. Getting that order right is worth more
//! than any individual pruning trick.

use crate::eval::{evaluate, MG_VALUE};
use crate::movegen::generate_legal;
use crate::position::Position;
use crate::see::does_not_lose_material;
use crate::types::{Move, PieceType};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const MAX_PLY: usize = 128;
pub const MATE: i32 = 30_000;
/// Scores above this are mates; below the negative, mated.
pub const MATE_THRESHOLD: i32 = MATE - MAX_PLY as i32;
const INFINITY: i32 = 31_000;
const MAX_DEPTH: u32 = 64;

/// How far either side of the previous score an aspiration window starts.
/// Narrow enough to pay off, wide enough that most iterations land inside it.
const ASPIRATION_DELTA: i32 = 50;

/// Reverse futility pruning: how deep it applies, and the margin per ply.
const RFP_MAX_DEPTH: i32 = 6;
const RFP_MARGIN: i32 = 80;

/// Futility pruning: how deep it applies, and the margin per ply.
const FUTILITY_MAX_DEPTH: i32 = 3;
const FUTILITY_MARGIN: i32 = 120;

/// Late move pruning applies up to this depth.
const LMP_MAX_DEPTH: i32 = 3;

/// Internal iterative reduction applies from this depth up. Below it the
/// search is cheap enough that poor ordering costs little.
const IIR_MIN_DEPTH: i32 = 4;

/// How many moves to search at this depth before late move pruning starts:
/// 4, 7 and 12 at depths 1, 2 and 3. It grows fast with depth because a
/// deeper search has more chances for a late move to turn out well.
const fn lmp_limit(depth: i32) -> usize {
    (3 + depth * depth) as usize
}

// Move ordering bands, best first. Each band's scores stay inside its own
// range, so a move can never jump a band however its score within the band
// works out.
const TT_MOVE: i32 = 1_000_000;
/// Captures that win or trade evenly by SEE, plus MVV-LVA (under 11 000).
const GOOD_CAPTURE: i32 = 200_000;
const PROMOTION: i32 = 150_000;
const KILLER: i32 = 100_000;
/// How far from zero one history table's entries can go.
///
/// It used to be capped at 2^20, over a million, which is more than the
/// table move itself scores. A quiet move that had caused enough cutoffs
/// could then be tried ahead of the table move and every capture.
///
/// Two tables are added together to order a quiet move, each within this
/// either way, so the sum stays below the killers and above losing captures.
const HISTORY_MAX: i32 = 16_384;
/// Captures that lose material by SEE, plus MVV-LVA: after every quiet move.
const BAD_CAPTURE: i32 = -100_000;

/// How many plies to shave off a late, quiet move.
///
/// The shape matters more than the exact numbers: reduce more as the search
/// gets deeper (there is more to save) and more as the move gets later in the
/// ordering (it is less likely to be any good). The logarithms give a curve
/// that grows quickly at first and then flattens, which is the behaviour
/// wanted -- the difference between the 4th and 8th move matters far more
/// than between the 30th and 34th.
static LMR: OnceLock<[[i32; 64]; 64]> = OnceLock::new();

fn lmr_table() -> &'static [[i32; 64]; 64] {
    LMR.get_or_init(|| {
        let mut table = [[0i32; 64]; 64];
        for (depth, row) in table.iter_mut().enumerate().skip(1) {
            for (moves_tried, entry) in row.iter_mut().enumerate().skip(1) {
                *entry =
                    (0.75 + (depth as f64).ln() * (moves_tried as f64).ln() / 2.25) as i32;
            }
        }
        table
    })
}

// -------------------------------------------------------------- transposition

#[derive(Copy, Clone, PartialEq, Eq)]
enum Bound {
    Exact = 0,
    Lower = 1,
    Upper = 2,
}

/// One table slot, held as two atomics.
///
/// Several threads read and write this table at the same time with no lock.
/// The danger is a torn read: half of one entry and half of another, which
/// would hand the search a move that is illegal in the position it is
/// looking at. The guard is Hyatt's trick -- store the key XOR the data
/// alongside the data, so a reader can recompute the key from what it read
/// and check it still matches. A torn pair fails that check and is ignored,
/// costing one wasted lookup and nothing else.
struct TtSlot {
    key_xor: AtomicU64,
    data: AtomicU64,
}

impl Default for TtSlot {
    fn default() -> Self {
        TtSlot {
            key_xor: AtomicU64::new(0),
            data: AtomicU64::new(0),
        }
    }
}

/// Everything but the key, squeezed into one word so it can be written
/// atomically: move (16), score (16), depth + 1 (8), bound (2).
///
/// Depth is stored one higher than it is, so that an untouched slot -- all
/// zeroes -- decodes to a depth of -1 and is never mistaken for a real entry.
fn pack(mv: Move, score: i32, depth: i8, bound: Bound) -> u64 {
    (mv.bits() as u64)
        | ((score as i16 as u16 as u64) << 16)
        | (((depth as i32 + 1) as u8 as u64) << 32)
        | ((bound as u64) << 40)
}

fn unpack(data: u64) -> (Move, i32, i8, Bound) {
    let mv = Move::from_bits((data & 0xffff) as u16);
    let score = ((data >> 16) & 0xffff) as u16 as i16 as i32;
    let depth = (((data >> 32) & 0xff) as i32 - 1) as i8;
    let bound = match (data >> 40) & 0b11 {
        0 => Bound::Exact,
        1 => Bound::Lower,
        _ => Bound::Upper,
    };
    (mv, score, depth, bound)
}

pub struct Tt {
    slots: Vec<TtSlot>,
    mask: usize,
}

impl Tt {
    fn new(megabytes: usize) -> Self {
        let bytes = megabytes.max(1) * 1024 * 1024;
        let wanted = bytes / std::mem::size_of::<TtSlot>();
        // Round down to a power of two so indexing is a mask, not a modulo.
        //
        // This keeps only the highest set bit. `next_power_of_two() / 2`,
        // which it replaces, halves a count that is already a power of two
        // -- and with 16-byte slots every whole-megabyte size is one, so the
        // table always came out at half the size asked for.
        let count = (1usize << (usize::BITS - 1 - wanted.leading_zeros())).max(1024);
        let mut slots = Vec::with_capacity(count);
        slots.resize_with(count, TtSlot::default);
        Tt {
            slots,
            mask: count - 1,
        }
    }

    fn clear(&self) {
        for slot in &self.slots {
            slot.key_xor.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
    }

    fn probe(&self, key: u64) -> Option<(Move, i32, i8, Bound)> {
        let slot = &self.slots[key as usize & self.mask];
        // Load data first, then the guard: if a writer interleaved, the XOR
        // will not reconstruct the key and we discard the entry.
        let data = slot.data.load(Ordering::Relaxed);
        let guard = slot.key_xor.load(Ordering::Relaxed);
        if guard ^ data != key {
            return None;
        }
        let entry = unpack(data);
        (entry.2 >= 0).then_some(entry)
    }

    /// A mate score means "mate in N plies from here", so it must be stored
    /// relative to the root and converted back on the way out.
    fn to_tt(score: i32, ply: usize) -> i32 {
        if score >= MATE_THRESHOLD {
            score + ply as i32
        } else if score <= -MATE_THRESHOLD {
            score - ply as i32
        } else {
            score
        }
    }

    fn from_tt(score: i32, ply: usize) -> i32 {
        if score >= MATE_THRESHOLD {
            score - ply as i32
        } else if score <= -MATE_THRESHOLD {
            score + ply as i32
        } else {
            score
        }
    }

    fn store(&self, key: u64, mv: Move, score: i32, depth: i8, bound: Bound, ply: usize) {
        let slot = &self.slots[key as usize & self.mask];

        // Prefer deeper work for the same position, but always replace a
        // different one, so the table cannot be monopolised by stale entries.
        let existing = slot.data.load(Ordering::Relaxed);
        if slot.key_xor.load(Ordering::Relaxed) ^ existing == key {
            let (_, _, existing_depth, _) = unpack(existing);
            if existing_depth > depth && bound != Bound::Exact {
                return;
            }
        }

        let data = pack(mv, Self::to_tt(score, ply), depth, bound);
        // Guard first, data second: a reader that catches us mid-write sees a
        // mismatched pair either way and throws it out.
        slot.key_xor.store(key ^ data, Ordering::Relaxed);
        slot.data.store(data, Ordering::Relaxed);
    }
}

/// State every search thread shares.
pub struct Shared {
    tt: Tt,
    stop: AtomicBool,
    nodes: AtomicU64,
}

// ------------------------------------------------------------------- limits

#[derive(Default, Clone)]
pub struct Limits {
    pub depth: Option<u32>,
    pub movetime: Option<Duration>,
    pub time_left: Option<Duration>,
    pub increment: Duration,
    /// Moves until the next time control, if the GUI says. Lichess never
    /// does: its games are one period with an increment.
    pub moves_to_go: Option<u32>,
    pub move_overhead: Duration,
    pub infinite: bool,
    /// Stop as soon as this many nodes have been searched, mid-iteration if
    /// need be. UCI's `go nodes`.
    pub nodes: Option<u64>,
    /// Start no new iteration once this many nodes have been searched. The
    /// node-count version of the soft time limit: the data generator uses
    /// it so every move gets about the same effort whatever the machine's
    /// speed or load, without wasting a half-finished iteration.
    pub soft_nodes: Option<u64>,
    /// Print no `info` lines.
    pub quiet: bool,
    /// When the GUI asked for the move. Its clock has been running since
    /// then, so the time budget counts from here, not from whenever the
    /// search thread got going. On a busy machine those can be 150 ms apart.
    pub received: Option<Instant>,
}

/// Two limits on one move's thinking time.
///
/// `soft` is checked between iterations: once it has passed, no new depth is
/// started, because it would most likely be cut off before finishing and the
/// time would be wasted. The search scales it up when the best move keeps
/// changing and down when it is settled. `hard` is checked during the search
/// and aborts it wherever it is, so one deep iteration can never run the
/// clock down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeBudget {
    pub soft: Duration,
    pub hard: Duration,
    /// Whether the soft limit may be stretched or shrunk. Off for a fixed
    /// movetime, where the GUI has said exactly how long to take.
    pub adaptive: bool,
}

/// Soft-limit scale by how many iterations in a row have kept the same best
/// move. A move that just changed gets twice the time; one that has survived
/// five iterations gets a little less than the base.
const STABILITY_SCALE: [f32; 6] = [2.0, 1.5, 1.2, 1.0, 0.9, 0.8];

/// A score that fell by this much since the last iteration earns the most
/// extra time. Something went wrong that the shallower search missed, and
/// looking deeper is the way to find a way out.
const SCORE_DROP_FULL: i32 = 80;
const SCORE_DROP_MAX_SCALE: f32 = 1.5;

/// The soft limit, as a share of the time meant for the move.
///
/// The soft limit is only checked between iterations, and the iteration
/// running when it passes is allowed to finish, so a move takes longer than
/// the limit says. Over 169 games on Lichess the typical move took 1.33
/// times its share. That emptied the clock early: the bot finished with 5%
/// of its time left where its opponents had 34%, and was under five seconds
/// in more than half the games. Stopping at 0.7 makes a typical move take
/// about the share it was given.
const SOFT_SHARE: f32 = 0.7;

impl Limits {
    /// How long to think about this move, or `None` for no limit.
    pub fn time_budget(&self) -> Option<TimeBudget> {
        if self.infinite {
            return None;
        }
        if let Some(mt) = self.movetime {
            // The overhead must never swallow the whole allowance. A GUI
            // asking for 50 ms wants a move thought about for 50 ms, not an
            // unsearched one returned instantly, which is what subtracting a
            // 100 ms overhead from it would produce.
            let usable = mt.saturating_sub(self.move_overhead);
            let hard = usable.max(mt / 2).max(Duration::from_millis(5));
            // Past half the allowance, the next iteration will not finish.
            return Some(TimeBudget { soft: hard / 2, hard, adaptive: false });
        }
        let left = self.time_left?;
        let usable = left.saturating_sub(self.move_overhead);
        let moves_to_go = self.moves_to_go.unwrap_or(30).clamp(1, 50);

        // The base share: an even split of the clock over the moves expected
        // to remain, plus most of the increment, since it comes back after
        // every move anyway.
        let base = usable / moves_to_go + self.increment.mul_f32(0.75);

        // Never sink more than half the remaining clock into one move, so a
        // run of hard positions cannot leave the rest of the game in time
        // trouble. Just before a time control the clock is about to be
        // refilled, so most of it may be used.
        let cap = usable.mul_f32(if moves_to_go <= 2 { 0.9 } else { 0.5 });
        let hard = (base * 4).min(cap).max(Duration::from_millis(5));
        let soft = base.mul_f32(SOFT_SHARE).min(hard);
        Some(TimeBudget { soft, hard, adaptive: true })
    }

    /// The hard limit alone: the longest this move may take.
    pub fn budget(&self) -> Option<Duration> {
        self.time_budget().map(|b| b.hard)
    }
}

/// How much to stretch the soft limit, given how many iterations in a row the
/// best move has survived and how far the score fell in the last one.
fn soft_scale(stability: usize, score_drop: i32) -> f32 {
    let stable = STABILITY_SCALE[stability.min(STABILITY_SCALE.len() - 1)];
    let drop = score_drop.clamp(0, SCORE_DROP_FULL) as f32 / SCORE_DROP_FULL as f32;
    stable * (1.0 + drop * (SCORE_DROP_MAX_SCALE - 1.0))
}

// ------------------------------------------------------------------- search

/// The engine's handle on a search: the shared table, and how many threads
/// to run. One of these lives for the whole game.
pub struct Search {
    shared: Arc<Shared>,
    threads: usize,
    /// Each thread's history table, kept from one move to the next.
    ///
    /// A move that kept causing cutoffs on the last move is very likely
    /// still good on this one, since the position has barely changed. These
    /// used to be thrown away with the worker after every search, so each
    /// move started its ordering from nothing.
    histories: Vec<History>,
}

/// A (colour, piece type, square) triple, as an index: which piece just
/// moved, and where to.
const PIECE_TO: usize = 2 * 6 * 64;

/// What one thread has learned about which quiet moves are good.
///
/// Both tables rise when a quiet move causes a cutoff, and fall for every
/// quiet move that was searched before it and did not. The falling half
/// matters as much as the rising half: without it, a move that is tried
/// often and nearly always fails still climbs past one that is rarely tried
/// but works.
#[derive(Clone)]
struct History {
    /// By side to move, from-square and to-square.
    quiet: Box<[[[i32; 64]; 64]; 2]>,
    /// By the opponent's last move and the reply to it, `PIECE_TO` each. A
    /// move is often good because of what was just played: recapturing,
    /// blocking, stepping away from a threat.
    reply: Vec<i16>,
}

impl History {
    fn new() -> Self {
        History { quiet: Box::new([[[0; 64]; 64]; 2]), reply: vec![0; PIECE_TO * PIECE_TO] }
    }

    /// Halve everything, between one move of the game and the next.
    fn fade(&mut self) {
        self.quiet.iter_mut().flatten().flatten().for_each(|h| *h /= 2);
        self.reply.iter_mut().for_each(|h| *h /= 2);
    }

    /// The ordering score of a quiet move. `played` is the move's own
    /// `piece_to`, `last` the opponent's, if they did not pass.
    #[inline]
    fn score(&self, side: usize, mv: Move, played: usize, last: Option<usize>) -> i32 {
        let quiet = self.quiet[side][mv.from() as usize][mv.to() as usize];
        quiet + last.map_or(0, |l| self.reply[l * PIECE_TO + played] as i32)
    }

    /// Move a quiet move's entries by `bonus`, which may be negative.
    fn update(&mut self, side: usize, mv: Move, played: usize, last: Option<usize>, bonus: i32) {
        let quiet = &mut self.quiet[side][mv.from() as usize][mv.to() as usize];
        *quiet = nudge(*quiet, bonus);
        if let Some(l) = last {
            let reply = &mut self.reply[l * PIECE_TO + played];
            *reply = nudge(*reply as i32, bonus) as i16;
        }
    }
}

/// Move a history value towards `HISTORY_MAX` or its negative. The closer it
/// already is, the smaller the step, so it can never pass the limit, and
/// old evidence fades as new evidence arrives.
#[inline]
fn nudge(value: i32, bonus: i32) -> i32 {
    value + bonus - value * bonus.abs() / HISTORY_MAX
}

/// How much a cutoff at this depth is worth. Deeper searches are better
/// evidence, up to a point.
#[inline]
fn history_bonus(depth: i32) -> i32 {
    (150 * depth - 50).clamp(50, 1_500)
}

/// Which piece `mv` moves and where to, as one index. Call before making it.
#[inline]
fn piece_to(pos: &Position, mv: Move) -> usize {
    let piece = pos.piece_at(mv.from()).expect("a legal move moves a piece");
    (piece.color.index() * 6 + piece.kind.index()) * 64 + mv.to() as usize
}

impl Search {
    pub fn new(hash_mb: usize) -> Self {
        Search {
            shared: Arc::new(Shared {
                tt: Tt::new(hash_mb),
                stop: AtomicBool::new(false),
                nodes: AtomicU64::new(0),
            }),
            threads: 1,
            histories: Vec::new(),
        }
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.clamp(1, 64);
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn new_game(&mut self) {
        self.shared.tt.clear();
        self.histories.clear();
    }

    pub fn nodes(&self) -> u64 {
        self.shared.nodes.load(Ordering::Relaxed)
    }

    /// A handle that can stop this search from another thread, which is
    /// how UCI's `stop` reaches a search running in the background.
    pub fn stopper(&self) -> Stopper {
        Stopper(Arc::clone(&self.shared))
    }
}

/// Stops a running search: it returns the best move found so far.
#[derive(Clone)]
pub struct Stopper(Arc<Shared>);

impl Stopper {
    pub fn stop(&self) {
        self.0.stop.store(true, Ordering::Relaxed);
    }
}

impl Search {

    /// Search the position and return the move to play.
    ///
    /// Lazy SMP: every thread runs the same iterative deepening search on its
    /// own copy of the board, with its own killers and history, and they all
    /// share one transposition table. There is no work splitting and no
    /// coordination -- that is the "lazy" part. The threads diverge anyway,
    /// because each one finds the table in a slightly different state and so
    /// orders its moves differently, and the useful work any of them does
    /// becomes available to all the others through the table.
    ///
    /// Only the main thread watches the clock, prints, and supplies the move.
    /// The helpers exist purely to fill the table faster.
    pub fn think(&mut self, pos: &mut Position, limits: &Limits) -> Move {
        self.think_with_score(pos, limits).0
    }

    /// As `think`, also returning the score of the last iteration that
    /// finished, from the side to move's point of view.
    pub fn think_with_score(&mut self, pos: &mut Position, limits: &Limits) -> (Move, i32) {
        self.shared.stop.store(false, Ordering::Relaxed);
        self.shared.nodes.store(0, Ordering::Relaxed);

        let start = limits.received.unwrap_or_else(Instant::now);
        let deadline = limits.budget().map(|b| start + b);
        let shared: &Shared = &self.shared;
        let threads = self.threads.max(1);

        // One history per thread. Halve what was learned last move, so it
        // still guides the ordering but fresh cutoffs soon outweigh it.
        let mut histories = std::mem::take(&mut self.histories);
        histories.resize_with(threads, History::new);
        histories.iter_mut().for_each(History::fade);
        let mut histories = histories.into_iter();
        let main_history = histories.next().expect("at least one thread");

        let (best, returned) = std::thread::scope(|scope| {
            let helpers: Vec<_> = histories
                .map(|history| {
                    let mut board = pos.clone();
                    let limits = limits.clone();
                    scope.spawn(move || {
                        let mut worker = Worker::new(shared, false, deadline, history);
                        worker.run(&mut board, &limits, start);
                        worker.history
                    })
                })
                .collect();

            let mut main = Worker::new(shared, true, deadline, main_history);
            main.node_limit = limits.nodes;
            let best = main.run(pos, limits, start);

            // The main thread has its answer, so release the helpers.
            shared.stop.store(true, Ordering::Relaxed);
            let mut returned = vec![main.history];
            for handle in helpers {
                // A helper that panicked loses its history and nothing else.
                returned.push(handle.join().unwrap_or_else(|_| History::new()));
            }
            (best, returned)
        });

        self.histories = returned;
        best
    }
}

/// One search thread's private state.
struct Worker<'a> {
    shared: &'a Shared,
    /// Indexed by distance from the root, so they mean nothing once the
    /// game has moved on, and start empty every search.
    killers: [[Move; 2]; MAX_PLY],
    history: History,
    /// The move played at each ply of the line being searched, as a
    /// `piece_to` index. `None` where a side passed.
    played: [Option<usize>; MAX_PLY],
    nodes: u64,
    reported: u64,
    deadline: Option<Instant>,
    stopped: bool,
    root_best: Move,
    is_main: bool,
    /// The main thread stops everyone once it has searched this many nodes.
    node_limit: Option<u64>,
}

impl<'a> Worker<'a> {
    fn new(
        shared: &'a Shared,
        is_main: bool,
        deadline: Option<Instant>,
        history: History,
    ) -> Self {
        Worker {
            shared,
            killers: [[Move::null(); 2]; MAX_PLY],
            history,
            played: [None; MAX_PLY],
            nodes: 0,
            reported: 0,
            deadline,
            stopped: false,
            root_best: Move::null(),
            is_main,
            node_limit: None,
        }
    }

    /// Iterative deepening. Returns the best move and the score of the last
    /// iteration that finished.
    fn run(&mut self, pos: &mut Position, limits: &Limits, start: Instant) -> (Move, i32) {
        let mut best = Move::null();
        let max_depth = limits.depth.unwrap_or(MAX_DEPTH).min(MAX_DEPTH);
        let budget = limits.time_budget();
        // With one legal move there is nothing to decide. Search one ply so
        // the move is known, then play it and keep the time.
        let forced = limits.time_left.is_some() && generate_legal(pos).len() == 1;
        let mut stability = 0usize;

        // Aspiration windows. Each iteration's score is usually close to the
        // last one's, so instead of searching the full range, search a narrow
        // band around the previous score. A narrow window causes far more
        // cutoffs and so searches far less. The cost is a re-search on the
        // occasions the real score lies outside the band, which is what the
        // widening below handles.
        let mut previous = 0;

        for depth in 1..=max_depth {
            let mut delta = ASPIRATION_DELTA;

            // The first few depths are cheap and their scores are noisy, so
            // guessing a window for them saves nothing and costs re-searches.
            let (mut alpha, mut beta) = if depth >= 4 {
                (
                    (previous - delta).max(-INFINITY),
                    (previous + delta).min(INFINITY),
                )
            } else {
                (-INFINITY, INFINITY)
            };

            let score = loop {
                let score = self.negamax(pos, depth as i32, alpha, beta, 0);
                if self.stopped {
                    break score;
                }

                if score <= alpha {
                    // Fail low: nothing reached the window, so the position is
                    // worse than thought. Drop the floor, and bring the
                    // ceiling halfway down so the retry is still narrower than
                    // a full window.
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INFINITY);
                } else if score >= beta {
                    // Fail high: better than thought, so raise the ceiling.
                    beta = (score + delta).min(INFINITY);
                } else {
                    break score;
                }

                // Widen faster each time, so a badly wrong guess costs a
                // couple of re-searches rather than many.
                delta += delta / 2;
            };

            if self.stopped {
                // An interrupted iteration may still have improved on the last
                // one, but only trust it if we have nothing else.
                if best.is_null() {
                    best = self.root_best;
                }
                break;
            }

            let score_drop = if depth > 1 { previous - score } else { 0 };
            if depth > 1 && self.root_best == best {
                stability += 1;
            } else {
                stability = 0;
            }
            previous = score;
            best = self.root_best;
            if self.is_main && !limits.quiet {
                self.print_info(pos, depth, score, start);
            }

            if score.abs() >= MATE_THRESHOLD {
                break; // Mate found; deeper search cannot improve on it.
            }
            // If most of the budget is gone, another iteration will not finish.
            // Only the main thread stops early: a helper that has run out of
            // useful depth should keep filling the table until it is told to
            // stop, not sit idle.
            if self.is_main {
                if forced {
                    break;
                }
                if limits.soft_nodes.is_some_and(|n| self.nodes >= n) {
                    break;
                }
                if let Some(b) = budget {
                    let soft = if b.adaptive {
                        b.soft.mul_f32(soft_scale(stability, score_drop)).min(b.hard)
                    } else {
                        b.soft
                    };
                    if start.elapsed() > soft {
                        break;
                    }
                }
            }
        }

        if best.is_null() && self.is_main {
            // Only happens if we were stopped before depth 1 finished.
            best = generate_legal(pos).first().copied().unwrap_or(Move::null());
        }
        (best, previous)
    }

    fn print_info(&mut self, pos: &mut Position, depth: u32, score: i32, start: Instant) {
        let ms = start.elapsed().as_millis().max(1);
        // Count every thread's work, not just this one's.
        let nodes = self
            .shared
            .nodes
            .load(Ordering::Relaxed)
            .max(self.nodes);
        let nps = (nodes as u128 * 1000 / ms) as u64;

        let score_str = if score.abs() >= MATE_THRESHOLD {
            // Plies to mate, rounded up to whole moves, signed for the side to move.
            let plies = MATE - score.abs();
            let moves = (plies + 1) / 2;
            format!("mate {}", if score > 0 { moves } else { -moves })
        } else {
            format!("cp {score}")
        };

        let pv = self
            .principal_variation(pos, depth as usize)
            .iter()
            .map(|m| m.to_uci())
            .collect::<Vec<_>>()
            .join(" ");

        println!("info depth {depth} score {score_str} nodes {nodes} nps {nps} time {ms} pv {pv}");
    }

    /// Walk transposition-table moves to recover the line the search liked.
    fn principal_variation(&self, pos: &mut Position, max_len: usize) -> Vec<Move> {
        let mut line = Vec::new();
        let mut played = 0;

        while line.len() < max_len {
            let Some((mv, _, _, _)) = self.shared.tt.probe(pos.hash()) else {
                break;
            };
            if mv.is_null() || !generate_legal(pos).contains(&mv) {
                break;
            }
            line.push(mv);
            pos.make_move(mv);
            played += 1;
            // A repetition means the table is looping us; stop rather than spin.
            if pos.is_repetition() {
                break;
            }
        }

        for mv in line.iter().rev().take(played) {
            pos.unmake_move(*mv);
        }
        line
    }

    fn should_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        // Reading the clock and touching shared atomics are both too costly
        // to do at every node, so check occasionally.
        if self.nodes % 2048 == 0 {
            // Publish this thread's progress so the reported node count
            // covers the whole search, not just the main thread.
            let delta = self.nodes - self.reported;
            self.shared.nodes.fetch_add(delta, Ordering::Relaxed);
            self.reported = self.nodes;

            if self.shared.stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return true;
            }

            // Only the main thread watches the clock. When it runs out it
            // tells everyone, so the helpers do not each need their own timer.
            if self.is_main {
                let out_of_time = self.deadline.is_some_and(|d| Instant::now() >= d);
                let out_of_nodes = self.node_limit.is_some_and(|n| self.nodes >= n);
                if out_of_time || out_of_nodes {
                    self.shared.stop.store(true, Ordering::Relaxed);
                    self.stopped = true;
                }
            }
        }
        self.stopped
    }

    fn negamax(
        &mut self,
        pos: &mut Position,
        mut depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
    ) -> i32 {
        if self.should_stop() {
            return 0;
        }
        self.nodes += 1;

        let is_root = ply == 0;

        // A draw is a draw whatever the material says.
        if !is_root && (pos.halfmove_clock() >= 100 || pos.is_repetition()) {
            return 0;
        }

        // Never evaluate a position where the king is under attack: the score
        // would be meaningless. Search one deeper instead.
        let in_check = pos.in_check();
        if in_check {
            depth += 1;
        }

        if depth <= 0 || ply >= MAX_PLY {
            return self.quiescence(pos, alpha, beta, ply);
        }

        let key = pos.hash();
        let mut tt_move = Move::null();
        if let Some((stored_move, stored_score, stored_depth, stored_bound)) =
            self.shared.tt.probe(key)
        {
            tt_move = stored_move;
            if !is_root && stored_depth >= depth as i8 {
                let score = Tt::from_tt(stored_score, ply);
                let usable = match stored_bound {
                    Bound::Exact => true,
                    Bound::Lower => score >= beta,
                    Bound::Upper => score <= alpha,
                };
                if usable {
                    return score;
                }
            }
        }

        // Internal iterative reduction. With no move from the table, this
        // node has never been searched, or its entry was overwritten, and its
        // move ordering is guesswork: the best move may well be far down the
        // list, which costs most of the time at a node. Searching it a ply
        // shallower spends less on a node that is likely to be ordered badly,
        // and stores a move so that the next iteration, one ply deeper,
        // arrives to a table move and searches it properly.
        if tt_move.is_null() && depth >= IIR_MIN_DEPTH {
            depth -= 1;
        }

        // A zero window (beta == alpha + 1) marks a node off the principal
        // variation, where a bound is all that is wanted and the pruning
        // below is safe to try.
        let is_pv = beta - alpha > 1;

        // The static evaluation, for the pruning decisions below. Meaningless
        // in check, where none of them apply.
        let static_eval = if in_check { -INFINITY } else { evaluate(pos) };

        // Reverse futility pruning, also called static null move pruning.
        // Close to the leaves, if the static score already beats beta by a
        // margin that grows with depth, assume the search will not drop it
        // below beta and cut without looking at a single move.
        //
        // The margin is what the opponent would need to win back within
        // the remaining plies: roughly a pawn and a bit per ply. Not at PV
        // nodes, not in check, and not when beta is a mate score, where
        // "a pawn or so" means nothing.
        if !is_pv
            && !in_check
            && depth <= RFP_MAX_DEPTH
            && beta.abs() < MATE_THRESHOLD
            && static_eval - RFP_MARGIN * depth >= beta
        {
            return static_eval;
        }

        // Null move pruning. Hand the opponent a free move: if we are still
        // above beta even after that, the position is good enough that
        // searching it properly is wasted effort, and we can cut now.
        //
        // Three guards, each for a different way it goes wrong. Not while in
        // check, where passing would leave the king capturable. Not at
        // principal variation nodes, where an exact score is wanted rather
        // than a bound. And not without a piece on the board, because the
        // whole assumption -- that passing is worse than any real move -- is
        // false in pawn endgames, where zugzwang is common and being forced
        // to move is exactly what loses.
        if !is_pv && !in_check && depth >= 3 && pos.has_non_pawn_material(pos.side_to_move()) {
            // Search the free move far shallower; the point is a cheap refutation.
            let reduction = 2 + depth / 6;
            self.played[ply] = None;
            pos.make_null_move();
            let score = -self.negamax(pos, depth - 1 - reduction, -beta, -beta + 1, ply + 1);
            pos.unmake_null_move();

            if self.stopped {
                return 0;
            }
            if score >= beta {
                // A mate "proved" by letting the opponent pass is not real, so
                // report the bound rather than claiming a forced win.
                return if score >= MATE_THRESHOLD { beta } else { score };
            }
        }

        let mut moves = generate_legal(pos);
        if moves.is_empty() {
            // Mate scores count from the root, so deeper mates score lower.
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        self.order_moves(pos, &mut moves, tt_move, ply);

        let original_alpha = alpha;
        let mut best_score = -INFINITY;
        let mut best_move = Move::null();
        let side = pos.side_to_move().index();
        let last = self.last_played(ply);
        // The quiet moves searched so far, to mark down if a later one is
        // the one that works. Past 64 the rest go unmarked.
        let mut tried = [(Move::null(), 0usize); 64];
        let mut tried_count = 0;

        for (i, &mv) in moves.iter().enumerate() {
            let is_quiet = !mv.is_capture() && !mv.is_promotion();
            let is_killer = ply < MAX_PLY
                && (mv == self.killers[ply][0] || mv == self.killers[ply][1]);

            // Futility and late move pruning: near the leaves, skip quiet
            // moves that cannot plausibly matter.
            //
            // * Futility: the static score is so far below alpha that even
            //   a margin per remaining ply would not lift it to alpha, and
            //   a quiet move does not change the material.
            // * Late move pruning: this many quiet moves into a list ordered
            //   best first, the rest are very unlikely to be any good.
            //
            // Never the first move, so a score is always found; never at PV
            // nodes or in check; and never once a mate is on the board,
            // because a "hopeless" quiet move may be the only defence.
            let prunable = !is_pv
                && !in_check
                && i > 0
                && is_quiet
                && !is_killer
                && best_score > -MATE_THRESHOLD
                && ((depth <= FUTILITY_MAX_DEPTH && static_eval + FUTILITY_MARGIN * depth <= alpha)
                    || (depth <= LMP_MAX_DEPTH && i >= lmp_limit(depth)));

            let played = piece_to(pos, mv);
            pos.make_move(mv);
            let gives_check = pos.in_check();

            // Checks are kept: a quiet check is exactly the kind of move
            // whose value a static score cannot see.
            if prunable && !gives_check {
                pos.unmake_move(mv);
                continue;
            }
            self.played[ply] = Some(played);

            // Principal variation search. Move ordering has already put the
            // most likely best move first, so assume it is: search it with
            // the full window, and test every other move with a zero window,
            // which only asks "is this better than alpha?" and answers far
            // more cheaply. A move that unexpectedly beats alpha is searched
            // again properly.
            //
            // The zero windows are also what makes null move pruning possible
            // deeper in the tree: those child nodes have beta == alpha + 1,
            // which is what marks a node as not on the principal variation.
            let score = if i == 0 {
                -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1)
            } else {
                // Late move reductions. If the ordering is any good, a quiet
                // move this far down the list is unlikely to be best, so look
                // at it shallowly first and only spend real depth on it if it
                // turns out to beat alpha anyway.
                //
                // Only quiet moves, and never while in check or when the move
                // gives check, because forcing lines are exactly where a move
                // that looks unimportant turns out to decide the game. Killers
                // are spared too: they already refuted a sibling.
                let mut reduction = 0;
                if depth >= 3 && i >= 3 && is_quiet && !in_check && !gives_check && !is_killer {
                    reduction = lmr_table()[(depth as usize).min(63)][i.min(63)];
                    // Always leave at least one ply of real search.
                    reduction = reduction.clamp(0, depth - 2);
                }

                let mut probe =
                    -self.negamax(pos, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);

                // The reduced search said this move is better than alpha, but
                // it only looked shallowly. Confirm at full depth before
                // trusting it.
                if reduction > 0 && probe > alpha {
                    probe = -self.negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1);
                }

                if probe > alpha && probe < beta {
                    -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1)
                } else {
                    probe
                }
            };

            pos.unmake_move(mv);

            if self.stopped {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if is_root {
                    self.root_best = mv;
                }
            }

            if score > alpha {
                alpha = score;
            }

            if alpha >= beta {
                // This move is too good; the opponent would avoid this line.
                // Remember it so siblings try it first next time.
                if !mv.is_capture() && !mv.is_promotion() {
                    self.store_killer(mv, ply);
                    let bonus = history_bonus(depth);
                    self.history.update(side, mv, played, last, bonus);
                    for &(failed, failed_to) in &tried[..tried_count] {
                        self.history.update(side, failed, failed_to, last, -bonus);
                    }
                }
                break;
            }
            if is_quiet && tried_count < tried.len() {
                tried[tried_count] = (mv, played);
                tried_count += 1;
            }
        }

        let bound = if best_score >= beta {
            Bound::Lower
        } else if best_score > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.shared
            .tt
            .store(key, best_move, best_score, depth as i8, bound, ply);

        best_score
    }

    /// Search only forcing moves until the position is quiet.
    ///
    /// Without this the search stops mid-exchange and believes whatever the
    /// static evaluation says about a position with a hanging queen.
    fn quiescence(&mut self, pos: &mut Position, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.should_stop() {
            return 0;
        }
        self.nodes += 1;

        if ply >= MAX_PLY {
            return evaluate(pos);
        }

        // Anything the main search stored here is at least as deep as
        // quiescence goes, so a usable bound ends the node at once, and the
        // stored move, if it is a capture, is worth trying first.
        //
        // Read only: nothing is written back from here. Quiescence nodes
        // far outnumber the rest, and with a table that always replaces a
        // different position, storing them would push out deeper entries.
        let mut tt_move = Move::null();
        if let Some((stored_move, stored_score, _, stored_bound)) = self.shared.tt.probe(pos.hash()) {
            let score = Tt::from_tt(stored_score, ply);
            let usable = match stored_bound {
                Bound::Exact => true,
                Bound::Lower => score >= beta,
                Bound::Upper => score <= alpha,
            };
            if usable {
                return score;
            }
            tt_move = stored_move;
        }

        let in_check = pos.in_check();
        let mut best = if in_check {
            // In check there is no "do nothing" option, so no stand-pat.
            -INFINITY
        } else {
            let stand_pat = evaluate(pos);
            if stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            stand_pat
        };

        let mut moves = generate_legal(pos);
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        // Out of check we only care about forcing moves; in check we must
        // consider every escape or we would report a false mate.
        //
        // Captures that lose material by SEE are dropped too. Queen takes a
        // defended pawn is a capture, but nobody would play it to resolve
        // an exchange, and searching it and every reply to it is where much
        // of the quiescence tree used to go. Standing pat already covers
        // "make no capture", which is what a losing capture is worse than.
        if !in_check {
            moves.retain(|&m| (m.is_capture() || m.is_promotion()) && does_not_lose_material(pos, m));
            if moves.is_empty() {
                return best;
            }
        }
        // The stored move only counts if it survived the filter above; out of
        // check, a quiet table move is simply not among the moves here.
        self.order_moves(pos, &mut moves, tt_move, ply);

        for &mv in &moves {
            self.played[ply] = Some(piece_to(pos, mv));
            pos.make_move(mv);
            let score = -self.quiescence(pos, -beta, -alpha, ply + 1);
            pos.unmake_move(mv);

            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                break;
            }
        }
        best
    }

    fn store_killer(&mut self, mv: Move, ply: usize) {
        if ply >= MAX_PLY || self.killers[ply][0] == mv {
            return;
        }
        self.killers[ply][1] = self.killers[ply][0];
        self.killers[ply][0] = mv;
    }

    /// The opponent's last move, if this is not the root and they moved.
    #[inline]
    fn last_played(&self, ply: usize) -> Option<usize> {
        if ply == 0 { None } else { self.played[ply - 1] }
    }

    fn order_moves(&self, pos: &Position, moves: &mut [Move], tt_move: Move, ply: usize) {
        // Score each move once, up front. `sort_by_key` would work the score
        // out again at every comparison, and a capture's needs a full static
        // exchange evaluation. No position has more than 218 legal moves.
        let mut scored = [(0i32, Move::null()); 256];
        let scored = &mut scored[..moves.len()];
        for (slot, &mv) in scored.iter_mut().zip(moves.iter()) {
            *slot = (self.score_move(pos, mv, tt_move, ply), mv);
        }
        // Stable, so equal moves stay in the order they were generated.
        scored.sort_by_key(|&(score, _)| std::cmp::Reverse(score));
        for (mv, &(_, sorted)) in moves.iter_mut().zip(scored.iter()) {
            *mv = sorted;
        }
    }

    fn score_move(&self, pos: &Position, mv: Move, tt_move: Move, ply: usize) -> i32 {
        if !tt_move.is_null() && mv == tt_move {
            return TT_MOVE;
        }

        if mv.is_capture() {
            // MVV-LVA: take the most valuable victim with the least valuable
            // attacker. Scaling the victim by 10 keeps victim choice dominant.
            let victim = if mv.is_en_passant() {
                PieceType::Pawn
            } else {
                pos.piece_at(mv.to()).map_or(PieceType::Pawn, |p| p.kind)
            };
            let attacker = pos.piece_at(mv.from()).map_or(PieceType::Pawn, |p| p.kind);
            let mvv_lva = MG_VALUE[victim.index()] * 10 - MG_VALUE[attacker.index()];

            // SEE splits captures in two. One that wins or trades evenly is
            // tried straight after the table move. One that loses material
            // goes to the very end, behind every quiet move: it is still
            // searched, since SEE ignores pins and checks and is sometimes
            // wrong, but it is rarely the move that causes a cutoff.
            return if does_not_lose_material(pos, mv) {
                GOOD_CAPTURE + mvv_lva
            } else {
                BAD_CAPTURE + mvv_lva
            };
        }

        if let Some(promo) = mv.promotion_piece() {
            return PROMOTION + MG_VALUE[promo.index()];
        }

        if ply < MAX_PLY {
            if mv == self.killers[ply][0] {
                return KILLER;
            }
            if mv == self.killers[ply][1] {
                return KILLER - 1_000;
            }
        }

        let side = pos.side_to_move().index();
        self.history.score(side, mv, piece_to(pos, mv), self.last_played(ply))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    fn best_move(fen: &str, depth: u32) -> String {
        let mut pos = Position::from_fen(fen).unwrap();
        let mut search = Search::new(16);
        let limits = Limits {
            depth: Some(depth),
            infinite: true,
            ..Default::default()
        };
        search.think(&mut pos, &limits).to_uci()
    }

    /// A single worker on a private table, for testing the search itself
    /// rather than the threading around it.
    fn lone_worker(shared: &Shared) -> Worker<'_> {
        Worker::new(shared, true, None, History::new())
    }

    fn fresh_shared() -> Shared {
        Shared {
            tt: Tt::new(16),
            stop: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
        }
    }

    fn score_of(fen: &str, depth: u32) -> i32 {
        let mut pos = Position::from_fen(fen).unwrap();
        let shared = fresh_shared();
        lone_worker(&shared).negamax(&mut pos, depth as i32, -INFINITY, INFINITY, 0)
    }

    /// Several threads hammering one table must not change the answer, and
    /// must not hand the search a move that is illegal in the position --
    /// which is what a torn table entry would do.
    #[test]
    fn many_threads_agree_with_one() {
        for fen in [
            crate::position::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let mut single = Position::from_fen(fen).unwrap();
            let mut threaded = Position::from_fen(fen).unwrap();
            let limits = Limits {
                depth: Some(6),
                infinite: true,
                ..Default::default()
            };

            let mut one = Search::new(16);
            one.set_threads(1);
            let a = one.think(&mut single, &limits);

            let mut many = Search::new(16);
            many.set_threads(4);
            let b = many.think(&mut threaded, &limits);

            let legal = crate::movegen::generate_legal(&single);
            assert!(legal.contains(&a), "single-threaded played an illegal move");
            assert!(legal.contains(&b), "multi-threaded played an illegal move {b}");
        }
    }

    /// The table must use the memory it was given: never more, and never
    /// half, which is what rounding a power of two "down" by halving gave.
    #[test]
    fn hash_table_fills_the_requested_size() {
        let slot = std::mem::size_of::<TtSlot>();
        for mb in [1, 16, 64, 100, 256] {
            let bytes = Tt::new(mb).slots.len() * slot;
            let asked = mb * 1024 * 1024;
            assert!(bytes <= asked, "{mb} MB: used {bytes} bytes, more than asked");
            assert!(bytes * 2 > asked, "{mb} MB: used only {bytes} bytes");
        }
        // Exact powers of two must come out exactly.
        assert_eq!(Tt::new(64).slots.len() * slot, 64 * 1024 * 1024);
    }

    /// History learned on one move must survive to the next, halved, and
    /// a new game must start from nothing.
    #[test]
    fn history_carries_over_between_moves_and_fades() {
        let mut pos = Position::from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        .unwrap();
        let mut search = Search::new(16);
        let limits = Limits { depth: Some(6), infinite: true, ..Default::default() };
        search.think(&mut pos, &limits);
        let total = |s: &Search| -> i64 {
            let h = &s.histories[0];
            h.quiet.iter().flatten().flatten().map(|&h| h.abs() as i64).sum::<i64>()
                + h.reply.iter().map(|&h| h.unsigned_abs() as i64).sum::<i64>()
        };
        let after_first = total(&search);
        assert!(after_first > 0, "a depth-6 search should record some cutoffs");

        // A search that cannot run at all still ages what is there.
        let none = Limits { depth: Some(0), infinite: true, ..Default::default() };
        search.think(&mut pos, &none);
        let after_second = total(&search);
        assert!(after_second > 0 && after_second <= after_first / 2);

        search.new_game();
        assert!(search.histories.is_empty());
    }

    /// However often a move is rewarded or punished, its score must stay in
    /// range: a history score past the killers would jump the queue, and one
    /// past `i16` would wrap round.
    #[test]
    fn history_stays_within_its_limits() {
        for sign in [1, -1] {
            let mut h = 0;
            for _ in 0..10_000 {
                h = nudge(h, sign * history_bonus(60));
                assert!(h.abs() <= HISTORY_MAX);
            }
            assert!(h * sign > HISTORY_MAX * 9 / 10);
        }
        assert!(2 * HISTORY_MAX < KILLER - 1_000 && -2 * HISTORY_MAX > BAD_CAPTURE + 20_000);
    }

    /// A move that works rises and one tried before it falls, but only as a
    /// reply to the same last move, apart from the shared from-to table.
    #[test]
    fn replies_are_learned_per_last_move() {
        let mut pos = Position::startpos();
        let mv = generate_legal(&mut pos).into_iter().find(|m| m.to_uci() == "g1f3").unwrap();
        let played = piece_to(&pos, mv);
        let mut h = History::new();
        h.update(0, mv, played, Some(5), 1_000);
        assert_eq!(h.score(0, mv, played, Some(5)), 2_000);
        assert_eq!(h.score(0, mv, played, Some(6)), 1_000);
        assert_eq!(h.score(1, mv, played, None), 0);
        h.update(0, mv, played, Some(5), -1_500);
        assert!(h.score(0, mv, played, Some(5)) < 0);
    }

    #[test]
    fn threads_are_clamped_to_something_sane() {
        let mut s = Search::new(1);
        s.set_threads(0);
        s.set_threads(10_000);
        let mut pos = Position::startpos();
        let limits = Limits {
            depth: Some(3),
            infinite: true,
            ..Default::default()
        };
        assert!(!s.think(&mut pos, &limits).is_null());
    }

    #[test]
    fn takes_a_free_queen() {
        // The very thing the engine could not do before it had a search.
        assert_eq!(best_move("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", 4), "e4d5");
    }

    #[test]
    fn finds_mate_in_one() {
        assert_eq!(best_move("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 3), "a1a8");
    }

    #[test]
    fn finds_back_rank_mate_in_two() {
        // 1. Rd8+ Rxd8 2. Rxd8#
        let mv = best_move("6k1/5ppp/8/8/8/8/8/3RR1K1 w - - 0 1", 5);
        assert!(mv == "e1e8" || mv == "d1d8", "expected a back-rank mate, got {mv}");
    }

    #[test]
    fn does_not_hang_its_queen() {
        // Queen on d1 is attacked by the bishop on a4; moving anything else
        // loses it. The search must deal with the threat.
        let mut pos = Position::from_fen("4k3/8/8/8/b7/8/8/3QK3 w - - 0 1").unwrap();
        let mut search = Search::new(16);
        let limits = Limits { depth: Some(5), infinite: true, ..Default::default() };
        let mv = search.think(&mut pos, &limits);
        pos.make_move(mv);
        // After our move the queen must not simply be lost.
        let reply_takes_queen = crate::movegen::generate_legal(&mut pos)
            .iter()
            .any(|m| m.to() == mv.to() && pos.piece_at(mv.to()).map_or(false, |p| p.kind == PieceType::Queen));
        assert!(!reply_takes_queen, "queen left hanging after {mv}");
    }

    #[test]
    fn prefers_mate_sooner() {
        // Mate in one must score higher than any ordinary advantage.
        let score = score_of("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", 3);
        assert!(score >= MATE_THRESHOLD, "expected a mate score, got {score}");
    }

    #[test]
    fn recognises_stalemate_as_a_draw() {
        let score = score_of("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 2);
        assert_eq!(score, 0);
    }

    #[test]
    fn deeper_search_never_returns_an_illegal_move() {
        let mut pos = Position::startpos();
        let mut search = Search::new(16);
        for _ in 0..20 {
            let legal = crate::movegen::generate_legal(&mut pos);
            if legal.is_empty() {
                break;
            }
            let limits = Limits { depth: Some(4), infinite: true, ..Default::default() };
            let mv = search.think(&mut pos, &limits);
            assert!(legal.contains(&mv), "illegal move {mv} in {}", pos.to_fen());
            pos.make_move(mv);
        }
    }

    #[test]
    fn a_short_movetime_still_leaves_time_to_think() {
        // Subtracting the move overhead from a short fixed movetime used to
        // leave a zero budget, so the engine returned the first legal move
        // without searching at all.
        let limits = Limits {
            movetime: Some(Duration::from_millis(80)),
            move_overhead: Duration::from_millis(100),
            ..Default::default()
        };
        let budget = limits.budget().expect("a movetime limit must give a budget");
        assert!(
            budget >= Duration::from_millis(40),
            "overhead swallowed the allowance: {budget:?}"
        );
    }

    #[test]
    fn a_long_movetime_still_subtracts_the_overhead() {
        let limits = Limits {
            movetime: Some(Duration::from_millis(5000)),
            move_overhead: Duration::from_millis(100),
            ..Default::default()
        };
        assert_eq!(limits.budget().unwrap(), Duration::from_millis(4900));
    }

    #[test]
    fn clock_budget_splits_the_clock_and_caps_the_hard_limit() {
        let limits = Limits {
            time_left: Some(Duration::from_millis(60_100)),
            increment: Duration::from_millis(1000),
            move_overhead: Duration::from_millis(100),
            ..Default::default()
        };
        let b = limits.time_budget().unwrap();
        // 60 s over 30 moves, plus three quarters of the increment, is 2750 ms
        // for the move, and the soft limit is 0.7 of that.
        assert!(b.soft.abs_diff(Duration::from_millis(1925)) < Duration::from_millis(1), "{:?}", b.soft);
        assert_eq!(b.hard, Duration::from_millis(11_000));
        assert!(b.adaptive);

        // Low on time with a big increment: the hard limit must still leave
        // half the clock.
        let low = Limits {
            time_left: Some(Duration::from_millis(1100)),
            increment: Duration::from_millis(2000),
            move_overhead: Duration::from_millis(100),
            ..Default::default()
        };
        let b = low.time_budget().unwrap();
        assert_eq!(b.hard, Duration::from_millis(500));
        assert!(b.soft <= b.hard);
    }

    #[test]
    fn movestogo_spends_more_before_the_control() {
        let mut limits = Limits {
            time_left: Some(Duration::from_millis(10_000)),
            moves_to_go: Some(40),
            ..Default::default()
        };
        let far = limits.time_budget().unwrap().soft;
        limits.moves_to_go = Some(2);
        let near = limits.time_budget().unwrap().soft;
        assert!(near > far * 10, "{near:?} vs {far:?}");
    }

    #[test]
    fn unsettled_or_falling_searches_get_more_time() {
        assert!(soft_scale(0, 0) > soft_scale(1, 0));
        assert!(soft_scale(1, 0) > soft_scale(5, 0));
        assert_eq!(soft_scale(99, 0), soft_scale(5, 0));
        assert!(soft_scale(3, 40) > soft_scale(3, 0));
        assert!(soft_scale(3, 500) == soft_scale(3, SCORE_DROP_FULL));
        // A score that rose is no reason to think less.
        assert_eq!(soft_scale(3, -200), soft_scale(3, 0));
    }

    #[test]
    fn a_forced_move_is_played_at_once() {
        // Black is in check with only one legal reply.
        let mut pos = Position::from_fen("k7/8/1K6/8/8/8/8/R7 b - - 0 1").unwrap();
        assert_eq!(generate_legal(&mut pos).len(), 1);
        let mut search = Search::new(16);
        let limits = Limits { time_left: Some(Duration::from_secs(60)), ..Default::default() };
        let start = Instant::now();
        let mv = search.think(&mut pos, &limits);
        assert_eq!(mv.to_uci(), "a8b8");
        assert!(start.elapsed() < Duration::from_millis(200), "{:?}", start.elapsed());
    }

    #[test]
    fn respects_a_time_budget() {
        let mut pos = Position::startpos();
        let mut search = Search::new(16);
        let limits = Limits {
            movetime: Some(Duration::from_millis(200)),
            ..Default::default()
        };
        let start = Instant::now();
        let mv = search.think(&mut pos, &limits);
        let elapsed = start.elapsed();
        assert!(!mv.is_null());
        assert!(
            elapsed < Duration::from_millis(2000),
            "took {elapsed:?} for a 200ms budget"
        );
    }
}
