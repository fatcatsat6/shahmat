// Several accessors and move flags exist for the search and evaluation that
// are not written yet. Remove this once they are in use.
#![allow(dead_code)]

mod attacks;
mod bitboard;
mod datagen;
mod eval;
mod magics;
mod movegen;
#[cfg(feature = "nnue")]
mod nnue;
mod perft;
mod position;
mod search;
mod see;
#[cfg(feature = "nnue")]
mod train;
#[cfg(feature = "positional-eval")]
mod tune;
mod types;

use movegen::generate_legal;
use position::Position;
use search::{Limits, Search, Stopper};
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use types::{Color, Move};

const ENGINE_NAME: &str = "Shahmat";
const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
const ENGINE_AUTHOR: &str = "Tanya";

/// UCI options a GUI may set.
///
/// A GUI is entitled to reject an engine that does not declare the options it
/// wants to set -- python-chess, which lichess-bot uses, raises outright.
/// `hash_mb` sizes the transposition table, `threads` is how many search
/// threads to run, and `move_overhead` is held back from every time budget.
struct Options {
    hash_mb: usize,
    threads: usize,
    move_overhead: u64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            hash_mb: 64,
            threads: 1,
            move_overhead: 100,
        }
    }
}

fn set_option(options: &mut Options, tokens: &[&str]) {
    // setoption name <name, which may contain spaces> value <value>
    let Some(name_start) = tokens.iter().position(|&t| t == "name").map(|i| i + 1) else {
        return;
    };
    let value_pos = tokens.iter().position(|&t| t == "value");
    let name_end = value_pos.unwrap_or(tokens.len());
    if name_start >= name_end {
        return;
    }

    let name = tokens[name_start..name_end].join(" ");
    let value = value_pos
        .map(|i| tokens[i + 1..].join(" "))
        .unwrap_or_default();

    match name.as_str() {
        "Hash" => {
            if let Ok(v) = value.parse() {
                options.hash_mb = v;
            }
        }
        "Threads" => {
            if let Ok(v) = value.parse() {
                options.threads = v;
            }
        }
        "Move Overhead" => {
            if let Ok(v) = value.parse() {
                options.move_overhead = v;
            }
        }
        _ => {}
    }
}

fn main() {
    attacks::init();
    eval::init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("perft") => run_perft(&args[1..]),
        Some("bench") => run_bench(),
        Some("datagen") => datagen::run(&args[1..]),
        #[cfg(feature = "nnue")]
        Some("train") => train::run(&args[1..]),
        #[cfg(feature = "positional-eval")]
        Some("tune") => tune::run(&args[1..]),
        _ => uci_loop(),
    }
}

/// `perft` runs the suite; `perft <depth> [fen]` runs one position with a
/// per-move breakdown, which is what you compare against another engine when
/// a count is wrong.
fn run_perft(args: &[String]) {
    let depth: u32 = match args.first().and_then(|s| s.parse().ok()) {
        Some(d) => d,
        None => return run_perft_suite(),
    };

    let fen = if args.len() > 1 {
        args[1..].join(" ")
    } else {
        position::STARTPOS_FEN.to_string()
    };

    let mut pos = match Position::from_fen(&fen) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("bad FEN: {e}");
            std::process::exit(1);
        }
    };

    println!("{pos}");
    let start = Instant::now();
    let mut total = 0u64;
    for (mv, nodes) in perft::divide(&mut pos, depth) {
        println!("{mv}: {nodes}");
        total += nodes;
    }
    let elapsed = start.elapsed();
    println!("\nnodes {total}");
    println!("time  {:.3}s", elapsed.as_secs_f64());
    if elapsed.as_secs_f64() > 0.0 {
        println!("nps   {:.0}", total as f64 / elapsed.as_secs_f64());
    }
}

fn run_perft_suite() {
    let mut all_passed = true;
    for (name, fen, counts) in perft::SUITE {
        let mut pos = Position::from_fen(fen).expect("suite FEN is valid");
        for (i, &expected) in counts.iter().enumerate() {
            let depth = i as u32 + 1;
            let start = Instant::now();
            let got = perft::perft(&mut pos, depth);
            let secs = start.elapsed().as_secs_f64();
            let status = if got == expected { "ok" } else { "FAILED" };
            if got != expected {
                all_passed = false;
            }
            println!(
                "{name:<12} depth {depth}  {got:>12}  expected {expected:>12}  {secs:>7.3}s  {status}"
            );
        }
    }
    if !all_passed {
        std::process::exit(1);
    }
}

fn run_bench() {
    let mut pos = Position::startpos();
    let start = Instant::now();
    let nodes = perft::perft(&mut pos, 5);
    let secs = start.elapsed().as_secs_f64();
    println!("{nodes} nodes in {secs:.3}s ({:.0} nps)", nodes as f64 / secs);
}

/// Work for the search thread.
enum Job {
    Go(Box<Position>, Limits),
    NewGame,
    /// Rebuild the search with a table of this many MB, and send back a
    /// stopper for the new one.
    Resize(usize, std::sync::mpsc::Sender<Stopper>),
    Threads(usize),
}

/// The command loop's side of the search thread.
///
/// The search lives on one thread for the engine's whole life, waiting for
/// jobs, so the command loop stays free to answer `isready` and act on
/// `stop` while it thinks. It is started once rather than per move: on a
/// busy machine Windows took up to 150 ms to get a brand-new thread
/// running, which lost games on time, while waking a waiting one is quick.
struct Searcher {
    jobs: std::sync::mpsc::Sender<Job>,
    stopper: Stopper,
    /// Set while a `go` is being answered, cleared once `bestmove` is out.
    busy: Arc<AtomicBool>,
    /// Set by `stop`. An infinite search must not answer before it, even
    /// if it has nothing left to search.
    stop_requested: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Searcher {
    fn new(hash_mb: usize, threads: usize) -> Self {
        let (jobs, inbox) = std::sync::mpsc::channel::<Job>();
        let busy = Arc::new(AtomicBool::new(false));
        let stop_requested = Arc::new(AtomicBool::new(false));
        let mut search = Search::new(hash_mb);
        search.set_threads(threads);
        let stopper = search.stopper();

        let (b, requested) = (Arc::clone(&busy), Arc::clone(&stop_requested));
        let thread = std::thread::spawn(move || {
            for job in inbox {
                match job {
                    Job::Go(mut board, limits) => {
                        let mv = search.think(&mut board, &limits);
                        while limits.infinite && !requested.load(Ordering::Relaxed) {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        if mv.is_null() {
                            println!("bestmove 0000");
                        } else {
                            println!("bestmove {mv}");
                        }
                        io::stdout().flush().ok();
                        b.store(false, Ordering::Release);
                    }
                    Job::NewGame => search.new_game(),
                    Job::Resize(mb, reply) => {
                        let threads = search.threads();
                        search = Search::new(mb);
                        search.set_threads(threads);
                        reply.send(search.stopper()).ok();
                    }
                    Job::Threads(n) => search.set_threads(n),
                }
            }
        });
        Searcher { jobs, stopper, busy, stop_requested, thread: Some(thread) }
    }

    fn go(&mut self, pos: &Position, limits: Limits) {
        self.finish();
        self.stop_requested.store(false, Ordering::Relaxed);
        self.busy.store(true, Ordering::Release);
        self.jobs.send(Job::Go(Box::new(pos.clone()), limits)).ok();
    }

    /// Stop any search and wait for its `bestmove`.
    fn finish(&self) {
        if !self.busy.load(Ordering::Acquire) {
            return;
        }
        self.stop_requested.store(true, Ordering::Relaxed);
        // The search clears its stop flag when it starts, so a `stop` that
        // arrives in the instant before that would be lost. Keep setting it
        // until the answer is out.
        while self.busy.load(Ordering::Acquire) {
            self.stopper.stop();
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Jobs other than `go` wait for any search to end first: GUIs should
    /// not send them mid-search, but if one does, the search ends with a
    /// move rather than the command being lost or applied half way.
    fn send(&mut self, job: Job) {
        self.finish();
        self.jobs.send(job).ok();
    }

    fn resize(&mut self, hash_mb: usize) {
        let (reply, answer) = std::sync::mpsc::channel();
        self.send(Job::Resize(hash_mb, reply));
        if let Ok(stopper) = answer.recv() {
            self.stopper = stopper;
        }
    }
}

impl Drop for Searcher {
    /// `quit`, or the GUI closed the pipe: stop any search, then let the
    /// thread run out of jobs and end.
    fn drop(&mut self) {
        self.finish();
        let (jobs, _) = std::sync::mpsc::channel();
        drop(std::mem::replace(&mut self.jobs, jobs));
        if let Some(t) = self.thread.take() {
            t.join().ok();
        }
    }
}

fn uci_loop() {
    let stdin = io::stdin();
    let mut pos = Position::startpos();
    let mut options = Options::default();
    let mut searcher = Searcher::new(options.hash_mb, options.threads);

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        // The GUI's clock started when it sent this line.
        let received = Instant::now();
        let tokens: Vec<&str> = line.split_whitespace().collect();

        match tokens.first().copied() {
            Some("uci") => {
                println!("id name {ENGINE_NAME} {ENGINE_VERSION}");
                println!("id author {ENGINE_AUTHOR}");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name Move Overhead type spin default 100 min 0 max 5000");
                println!("uciok");
            }
            Some("isready") => println!("readyok"),
            Some("setoption") => {
                let (old_hash, old_threads) = (options.hash_mb, options.threads);
                set_option(&mut options, &tokens);
                if options.hash_mb != old_hash {
                    searcher.resize(options.hash_mb);
                }
                if options.threads != old_threads {
                    searcher.send(Job::Threads(options.threads));
                }
            }
            Some("ucinewgame") => {
                searcher.send(Job::NewGame);
                pos = Position::startpos();
            }
            Some("position") => {
                if let Some(p) = parse_position(&tokens) {
                    pos = p;
                }
            }
            Some("go") => {
                let mut limits = parse_go(&tokens, pos.side_to_move(), &options);
                limits.received = Some(received);
                searcher.go(&pos, limits);
            }
            Some("stop") => searcher.finish(),
            Some("d") => print!("{pos}"),
            Some("quit") => break,
            _ => {}
        }
        io::stdout().flush().ok();
    }
}

fn parse_position(tokens: &[&str]) -> Option<Position> {
    let mut i = 1;
    let mut pos = match tokens.get(i).copied() {
        Some("startpos") => {
            i += 1;
            Position::startpos()
        }
        Some("fen") => {
            i += 1;
            let start = i;
            while i < tokens.len() && tokens[i] != "moves" {
                i += 1;
            }
            Position::from_fen(&tokens[start..i].join(" ")).ok()?
        }
        _ => return None,
    };

    if tokens.get(i).copied() == Some("moves") {
        for token in &tokens[i + 1..] {
            let mv = find_matching_move(&mut pos, token)?;
            pos.make_move(mv);
        }
    }
    Some(pos)
}

/// UCI sends moves as plain from/to squares, so match against generated moves
/// to recover the flags (capture, castle, en passant, promotion).
fn find_matching_move(pos: &mut Position, uci: &str) -> Option<Move> {
    generate_legal(pos).into_iter().find(|m| m.to_uci() == uci)
}

/// Turn a `go` command into search limits.
///
/// Only the clock for the side to move matters, so wtime/winc are read when
/// white is to move and btime/binc when black is.
fn parse_go(tokens: &[&str], side: Color, options: &Options) -> Limits {
    let mut limits = Limits {
        move_overhead: Duration::from_millis(options.move_overhead),
        ..Default::default()
    };

    let mut i = 1;
    while i < tokens.len() {
        let value = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok());
        match tokens[i] {
            "depth" => {
                limits.depth = value.map(|v| v as u32);
                i += 2;
            }
            "movetime" => {
                limits.movetime = value.map(Duration::from_millis);
                i += 2;
            }
            "nodes" => {
                limits.nodes = value;
                i += 2;
            }
            "wtime" => {
                if side == Color::White {
                    limits.time_left = value.map(Duration::from_millis);
                }
                i += 2;
            }
            "btime" => {
                if side == Color::Black {
                    limits.time_left = value.map(Duration::from_millis);
                }
                i += 2;
            }
            "winc" => {
                if side == Color::White {
                    limits.increment = value.map(Duration::from_millis).unwrap_or_default();
                }
                i += 2;
            }
            "binc" => {
                if side == Color::Black {
                    limits.increment = value.map(Duration::from_millis).unwrap_or_default();
                }
                i += 2;
            }
            "movestogo" => {
                limits.moves_to_go = value.map(|v| v as u32);
                i += 2;
            }
            "infinite" => {
                limits.infinite = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    // A bare `go`, with nothing to stop it, means search until `stop`.
    if limits.depth.is_none()
        && limits.movetime.is_none()
        && limits.time_left.is_none()
        && limits.nodes.is_none()
    {
        limits.infinite = true;
    }
    limits
}
