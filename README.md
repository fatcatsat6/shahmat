# Shahmat

A chess engine written from scratch in Rust. Version 0.2.0 is rated
[2894 on the CCRL Blitz list](https://computerchess.org.uk/ccrl/404/cgi/compare_engines.cgi?family=Shahmat)
(±24, December 2026); 0.3.0 is not rated yet. It plays on Lichess as
SHAHMATBOT.

## Running it

```
cargo test                      # unit tests + perft suite (debug, fast depths)
cargo run --release -- perft    # full perft suite with timings
cargo run --release -- bench    # raw movegen speed from the start position
cargo run --release             # UCI mode
cargo run --release -- datagen data.txt 10000 2 5000   # self-play training data
cargo run --release -- train data.txt net.nnue 40 2     # train a network
```

Since 0.2.0 the engine evaluates with the neural network in
`nets/default.nnue`, built into the executable. The hand-written evaluation
is still in the code, for comparison:

```
cargo build --release --no-default-features --features incremental-eval,positional-eval
```

In UCI mode the engine declares `Hash`, `Threads` and `Move Overhead`. Only
the options an engine advertises may be set: python-chess, which lichess-bot
uses, raises an error on any other and the bot dies at startup.

The search runs on its own thread, so the engine keeps reading commands while
it thinks: `isready` is answered at once, `stop` returns the best move so far
within a few milliseconds, `go infinite` searches until `stop`, and `quit`
mid-search exits. Tournament GUIs rely on all four. Before, the engine read
nothing until it had moved, so `go infinite` had to be capped at depth 8.

The first version started a new thread for every `go`, and lost 9 of 60
games on time against the old build. Logging inside the engine showed why:
with every core busy, Windows took up to 166 ms to get a new thread running,
and the clock was only started once it did, so a 60 ms budget was spent
before the search began. Two fixes, both needed: the budget now counts from
the moment `go` was read, and the search thread is started once and waits
for work, which Windows wakes far faster than it starts a thread. The same
games then had no time losses at all.

**Release builds** for other people's machines, such as rating lists, are
built per CPU level, since a build for one's own processor may not run on
another:

```
RUSTFLAGS="-C target-cpu=x86-64-v2" cargo build --release   # SSE4.2 + POPCNT, ~2009 on
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release      # any 64-bit CPU
```

Since 0.3.0 the two run at about the same speed: the network code checks for
AVX2 when it starts and uses it where the processor has it, whichever build
it is in. Either one depends only on Windows' own DLLs.

## What is here

| File | Purpose |
| --- | --- |
| `types.rs` | Squares, colours, pieces, packed 16-bit moves, castling rights |
| `bitboard.rs` | 64-bit board sets with the usual bit operations |
| `magics.rs` | Magic bitboards for sliding pieces, from stored magic numbers |
| `attacks.rs` | Attack tables, built once on first use |
| `position.rs` | Board state, FEN, Zobrist hashing, make/unmake, repetitions |
| `movegen.rs` | Move generation |
| `perft.rs` | Perft and the standard test suite |
| `eval.rs` | PeSTO evaluation: material and piece-square tables, tapered by phase, maintained incrementally |
| `search.rs` | Alpha-beta, quiescence, transposition table, time management |
| `see.rs` | Static exchange evaluation: what a capture wins once every recapture is played out |
| `tune.rs` | Texel tuning of the hand-written evaluation's weights |
| `nnue.rs` | The neural network evaluation, behind the `nnue` feature, on by default |
| `datagen.rs` | Self-play games that write training positions for the network |
| `train.rs` | Trains the network on the CPU, behind the `nnue` feature |

## Design notes

**Squares** are little-endian rank-file: A1 = 0, H8 = 63. So `file = sq & 7`
and `rank = sq >> 3`, and moving one rank up is `+8`.

**Magic numbers are stored, not searched for at startup.** They used to be
found at every launch with a fixed seed, which seemed free, until startup was
timed on the laptop with data generation running: 2.8 seconds before the
engine could answer `uci`, long enough for a GUI to think it had hung. The
128 numbers are now constants (0.14 s to start), and a test reruns the
original search and checks it finds exactly the stored numbers and builds
identical tables.

**Move generation produces legal moves directly.** Nothing is made and unmade
to discover whether it was allowed. Three things are worked out once per
position: the checkers, the squares the enemy attacks with our king lifted off
the board, and which of our pieces are pinned. Everything else follows from
masks -- a piece may land only on squares that answer the check, and a pinned
piece only on its pin ray.

The one exception is en passant, which removes two pawns from a rank at once
and can expose the king in a way no pin mask describes. Those few moves are
verified by building the resulting occupancy and asking whether the king is
attacked.

This replaced a pseudo-legal generator that filtered by make/unmake, and it is
roughly **6 to 8 times faster**:

| perft | filter | legal |
| --- | --- | --- |
| startpos depth 5 | 0.668 s | **0.116 s** |
| kiwipete depth 4 | 0.513 s | **0.074 s** |
| position-6 depth 4 | 0.488 s | **0.059 s** |

In search terms that is depth 7 from the start position in 165 ms rather than
394 ms, and depth 8 instead of depth 7 in a three second search.

**Castling rights** are updated with a per-square mask ANDed for both the
from- and to-square. That one line covers king moves, rook moves, and a rook
being captured on its home square.

## Correctness

Perft is the whole basis of trusting the move generator. The counts in
`perft.rs` are the published standard values. `cargo test` checks the first
three depths of six positions; `cargo run --release -- perft` goes deeper.

If a count is wrong, use `divide` to find the culprit:

```
cargo run --release -- perft 4 "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -"
```

Compare the per-move counts against a known-good engine, descend into the move
that disagrees, and repeat until you reach the broken position.

For a walkthrough of the search written for someone coming from Java rather
than Rust, see [SEARCH.md](SEARCH.md).

## How the evaluation works

`eval.rs` implements **PeSTO** (Piece-Square Tables Only), Ronald Friederich's
evaluation. It has two ideas in it.

**Tapered scoring.** Every piece has two values, one for the middlegame and one
for the endgame, and two tables saying where it wants to stand in each. A king
belongs behind a wall of pawns in the middlegame and in the centre once the
queens come off; one table says each. The final score interpolates between them
by how much material is left:

```
score = (mg * phase + eg * (24 - phase)) / 24
```

A full board is phase 24. As pieces come off, the endgame tables take over
smoothly, so there is no moment where the engine's judgement jumps.

**Material folded into the tables.** At startup, each piece's material value is
added into its own table, and both colours get their own copy with the rank
flip already applied. So scoring a piece is one array lookup, not a value plus
a table entry plus an XOR.

**The totals are incremental.** `Position` keeps running middlegame, endgame
and phase totals, updated by `put_piece` and `remove_piece`, so `evaluate` is a
subtraction rather than a walk over 32 pieces. (Since 0.3.0 only in builds
without the network, which never reads them.)

Whether that is actually faster turned out to depend entirely on something
else. While move generation filtered by make/unmake, `put_piece` ran about 35
times per node against one `evaluate` per leaf, and paying at make/unmake to
save at evaluate was the wrong way round. Measured at fixed depth, identical
node counts:

|  | from-scratch | incremental |
| --- | --- | --- |
| **with the old make/unmake filter** | | |
| startpos, depth 7 | **394 ms** | 444 ms |
| middlegame, depth 7 | **6394 ms** | 6848 ms |
| **with legal move generation** | | |
| startpos, depth 7 | 165 ms | **147 ms** |
| middlegame, depth 7 | 2915 ms | 2922 ms |

Once legal generation removed the make/unmake traffic it flipped, so it is on
by default. It also scales better as evaluation grows: anything added to it is
then paid once per move rather than once per node.

The lesson is worth keeping. The first measurement said this optimisation made
things 13% slower, which was true, and it was true because of a decision made
somewhere else entirely. Build it behind a flag and measure both ways:

```
cargo build --release --no-default-features    # from-scratch
cargo test  --release --no-default-features
```

The feature also brings a correctness test, `incremental_totals_never_drift`,
which checks the running totals against a full recount at every position
reachable in three plies from four different starting points.

### Beyond the tables

PeSTO scores each piece by where it stands, and nothing else. It cannot see a
relationship between two pieces, or that a pawn has no friends on either side,
or that a rook is staring down an empty file. Those terms are added on top, in
`positional()`, and each one exists because the tables structurally cannot
express it:

| Term | Why a piece-square table cannot say it |
| --- | --- |
| **Bishop pair** | A property of owning two bishops, not of either one's square |
| **Passed pawn** | Depends on where the *enemy* pawns are, scored by how far it has advanced |
| **Doubled / isolated pawns** | Depend on the rest of your own pawns |
| **Rook on an open file** | Depends on whether any pawn stands on that file |
| **Mobility** | Depends on what is blocking the piece right now |
| **King shelter** | Depends on the pawns around the king, not the king's square |

Mobility is scored as the *difference* from an average, not as a flat count,
or it would simply inflate every piece's value without expressing anything.
King shelter is middlegame-only, which costs nothing to arrange: the taper
already scales it away as pieces come off, which is exactly when a pawn wall
stops mattering and the king wants to walk out.

All of it is behind the `positional-eval` feature, so the engine can be played
against its own plain-PeSTO self rather than the change being assumed good.

### Proving a term is symmetric

An evaluation bug that favours one colour is invisible in ordinary tests and
permanent in games: no amount of search corrects a bias in the thing search is
maximising. `evaluation_is_colour_symmetric` takes a position, flips it top to
bottom, swaps every piece's colour, swaps the side to move, the castling
rights and the en passant square, and requires the identical score.

Writing that test immediately found a crash: a position with no kings made
`king_square` return 64 and index off the end of a table. That was a bug in
the test's own data, but it meant any malformed FEN would have killed the
engine mid-game, so `from_fen` now rejects a position without exactly one king
a side.

Still not known about: pawn chains and backward pawns, outposts, rooks on the
seventh, and king safety beyond the pawn shelter -- in particular, counting
how many enemy pieces bear down on the squares around the king, which is where
most of the remaining king-safety Elo lives.

### Measuring an evaluation change

Tests cannot tell you whether an evaluation change made the engine stronger.
Only games can, which is why the new terms sit behind `positional-eval`: the
engine can be built both ways and played against itself.

`tools/match.py` does that. Each opening is played twice with the colours
swapped, so an opening that simply favours white cannot skew the result, and
the output carries a confidence interval rather than a bare score. Treat a
result whose interval spans zero as "no evidence either way", not as a win.

The first run came back **120 games, 120 draws**, which is not a result any
two different engines produce. The games had a king wandering up the board in
the opening while the other side shuffled. The cause was not the evaluation at
all: at `movetime 80` the engine subtracted a 100 ms move overhead from an
80 ms allowance, got a zero budget, and returned the first legal move without
searching. Every game was two unsearched engines shuffling into a repetition.

That bug reached real games too, since lichess-bot sends `movetime` for
correspondence and whenever `go_commands: movetime` is set. The clock branch
of `Limits::budget` had a floor; the fixed-movetime branch did not. It now
does, with `a_short_movetime_still_leaves_time_to_think` to keep it there.

Worth remembering: a benchmark that produces an impossible result is telling
you something, and it is usually not about the thing you set out to measure.

## How the search works

`think` runs iterative deepening: depth 1, then 2, and so on until the time
budget runs out. That sounds wasteful, but each shallow pass fills the
transposition table with good moves, so the next pass orders its moves far
better and finishes faster than it would have cold. It also means there is
always a complete answer available when the clock runs out.

At each node, `negamax` does alpha-beta with:

- **Transposition table** lookups, with mate scores stored relative to the
  current ply so "mate in 3 from here" does not get reused as "mate in 3 from
  the root".
- **Move ordering** — the single most important part. Alpha-beta only prunes
  when the best move comes first, so moves are tried in this order: the table's
  move, captures by MVV-LVA, promotions, killers (quiet moves that caused a
  cutoff at the same ply elsewhere), then history (moves that have caused
  cutoffs elsewhere, decayed between searches; see "Better move history").
- **Check extension** — never evaluate a position where the king is attacked;
  search one ply deeper instead.
- **Principal variation search** — move ordering has already guessed the best
  move, so search it with the full window and test every other move with a
  zero window, which only asks "is this better than alpha?" and answers much
  more cheaply. A move that unexpectedly beats alpha is re-searched properly.
- **Null move pruning** — hand the opponent a free move. If the position still
  beats beta after that, it is good enough to cut without searching properly.
  Skipped while in check, on the principal variation, and when the side to
  move has only pawns, where zugzwang makes "passing is worse than moving" a
  lie.

- **Late move reductions** — if the ordering is any good, a quiet move far
  down the list is unlikely to be best, so search it shallower first and spend
  real depth on it only if it beats alpha anyway. Captures, promotions,
  killers, checks and positions in check are all spared, because forcing lines
  are exactly where a move that looks unimportant decides the game.

- **Aspiration windows** — each iteration's score is usually close to the
  last one's, so search a narrow band around it rather than the full range.
  A narrow window cuts far more; the cost is a re-search when the real score
  lies outside, which is why the band widens on each retry.

Those last three belong together. Null move only applies at nodes that are not
on the principal variation, and without the zero windows that PVS introduces,
no node is ever off it. Added alone, null move pruning changed the node count
of this search by two nodes out of half a million.

Measured one at a time, from the same starting point:

|  | plain alpha-beta | + PVS and null move | + late move reductions |
| --- | --- | --- | --- |
| startpos, depth 7 | 521 202 nodes / 147 ms | 175 555 / 49 ms | **25 180 / 12 ms** |
| middlegame, depth 7 | 6 745 733 / 2922 ms | 1 635 744 / 591 ms | **272 019 / 116 ms** |
| depth reached in 3 s | 8 | 9 | **13** |

Twenty times fewer nodes for the same depth, and four more plies in the same
three seconds. The reductions are the largest single gain in the engine, and
they only work because the move ordering in front of them is good: reducing
late moves is a disaster if the best move is often late.

Aspiration windows are the one addition that is not a clear win everywhere.
Node counts at fixed depth 7, which are deterministic and so immune to a busy
machine:

| window | startpos | middlegame |
| --- | --- | --- |
| off | **25 180** | 272 019 |
| ±25 | 34 199 | 123 462 |
| **±50** | 30 944 | **113 625** |
| ±80 | 30 944 | 116 263 |

It costs about a quarter more nodes in the opening and saves well over half in
the middlegame. The opening loss is real: this engine's score swings by more
than 25 centipawns between iterations there, so a narrow band fails and has to
be re-searched. ±50 is wide enough to usually land inside and narrow enough to
still pay. Middlegames are where the clock actually goes, so the trade is
worth taking — but it is a trade, not a free win.

Sanity check against the Win At Chess tactical suite, two seconds a position:
six of the first eight solved. Worth re-running after any change to search or
ordering, since the usual symptom of over-aggressive reductions is tactical
blindness rather than a crash.

`quiescence` then searches only captures and promotions until the position is
quiet. Without it the engine stops mid-exchange and trusts a static score for a
position with a hanging queen. When in check it searches every move instead,
otherwise it could stand pat in a position where it is being mated.

### Static exchange evaluation

MVV-LVA judges a capture by its first two pieces only. Queen takes pawn rates
as a poor capture but a capture, and gets tried early, even when the pawn is
defended and the queen is simply lost. `see.rs` plays the whole exchange out
on that one square without making any moves: each side recaptures with its
cheapest piece, a slider uncovered behind a piece that just captured joins in
(the x-ray), a king may only recapture onto an undefended square, and either
side may stop whenever carrying on would cost it. A backwards pass over the
sequence resolves those choices into one number.

It is used in two places:

- **Move ordering.** Captures that win or trade evenly still come straight
  after the table move. Captures that lose material go to the very end, behind
  every quiet move. They are still searched, because SEE ignores pins and
  checks and is sometimes wrong, but they rarely cause a cutoff.
- **Quiescence.** Losing captures are not searched at all. Standing pat already
  covers "make no capture", and a losing capture is worse than that.

Most captures never need the full exchange: taking a piece worth at least as
much as the capturer cannot lose, so `does_not_lose_material` answers those
from the two piece values and only plays the exchange out for the rest. A test
checks that shortcut against the full calculation on every capture in the
perft positions.

Node counts at fixed depth 9, which are deterministic:

| position | without SEE | with SEE |
| --- | --- | --- |
| startpos | 162 801 | **91 546** |
| kiwipete | 1 199 329 | **922 368** |
| position 6 | 505 158 | **348 932** |
| Sicilian | **189 751** | 193 752 |
| Queen's Gambit | 403 862 | **333 128** |
| endgame | 73 290 | **67 864** |
| total | 2 534 191 | **1 957 590** (−23%) |

Fewer nodes is not the same as stronger, since SEE costs time at each node and
pruning quiescence captures can miss a tactic, so the change was also played
against the previous build: 200 games at 80 ms a move, each opening played
with both colours.

| | wins | draws | losses | score | Elo |
| --- | --- | --- | --- | --- | --- |
| SEE vs no SEE | 73 | 70 | 57 | 54.0% | **+28 ± 39** |

That points the right way but does not prove it: the interval spans zero, so
by the rule above it is "no evidence either way" until more games narrow it.
It does rule out SEE having cost much strength, which is what the dropped
quiescence captures could have done. The match also ran while the bot was
playing on the same machine, which slows both builds equally but makes each
search shallower than usual.

The same change fixed an ordering bug. History scores were capped at 2^20,
over a million, which is more than the table move's own score, so a quiet move
with enough history could have been tried ahead of the table move and every
capture. Ordering now uses fixed bands (`TT_MOVE`, `GOOD_CAPTURE`,
`PROMOTION`, `KILLER`, history up to `HISTORY_MAX`, `BAD_CAPTURE`) that cannot
overlap. At depth 9 the cap was never reached, so none of the node savings
above come from this fix; the old cap gives identical counts.

### Pruning, tested by SPRT

Three cheap ways to skip work at nodes where the answer is already obvious:

- **Reverse futility pruning.** Near the leaves (depth 6 or less), outside the
  principal variation and not in check: if the static evaluation beats beta by
  80 centipawns per ply of depth remaining, return it. The opponent is unlikely
  to recover that much in so few plies.
- **Futility pruning.** At depth 3 or less, a quiet move cannot lift a position
  that is more than 120 centipawns per ply below alpha, so it is skipped.
- **Late move pruning.** At depth 3 or less, after the first `3 + depth²`
  moves, the remaining quiet moves are skipped. Ordering puts the good ones
  first, so the tail rarely matters.

None of these applies to captures, killers, promotions, moves that give
check, the first move, or any node in check or near a mate score.

Two smaller changes:

- **History kept between moves.** The history table used to start empty on
  every move. Now it carries over and every entry is halved before each search,
  so ordering knowledge from the last move helps straight away and fades out if
  it stops being useful.
- **Transposition table in quiescence.** Quiescence now reads the table (but
  does not write to it). A stored bound can end the node at once, and the
  stored move is tried first.

Node totals at depth 9 across the six positions in the SEE table, each row
adding to the one above:

| build | nodes |
| --- | --- |
| with SEE | 1 957 590 |
| + reverse futility pruning | 1 021 637 |
| + futility and late move pruning | 487 809 |
| + history kept between moves | 487 809 |
| + table in quiescence | 465 724 |

The history row does not change: at a fixed depth from a fresh start there is
no previous move to carry anything over from. Its gain only appears in real
games.

**Each change was then tested by SPRT** (sequential probability ratio test)
against the build just before it. A fixed 200-game match, as used for SEE,
often ends "no evidence either way". SPRT instead plays game pairs until the
evidence settles one of two hypotheses: H0, the change is worth 0 Elo, or
H1, it is worth 20. It stops as soon as the log-likelihood ratio crosses
±2.94, which fixes both error rates at 5%. Big gains are confirmed in a
couple of hundred games; small ones take longer.

`tools/match.py --sprt` does this. Openings come from the Polyglot book (1 425
distinct ones, 8 plies deep), each played once with each colour. The LLR uses
the pentanomial model, which scores each pair as a unit, because the two games
in a pair share an opening and are not independent. Before trusting it, the
test was simulated: a change worth 0 Elo was wrongly accepted 0.3% of the
time, and one worth +20 was accepted 97% of the time.

All four passed, at 80 ms a move with two games at once:

| change | games | W / D / L | score | Elo |
| --- | --- | --- | --- | --- |
| reverse futility pruning | 173 | 77 / 59 / 37 | 61.6% | **+82 ± 44** |
| futility and late move pruning | 239 | 97 / 81 / 61 | 57.5% | **+53 ± 37** |
| history kept between moves | 708 | 256 / 247 / 205 | 53.6% | **+25 ± 21** |
| table in quiescence | 1 347 | 451 / 515 / 381 | 52.6% | **+18 ± 15** |

The game counts show how SPRT adapts: reverse futility pruning was obvious
after 173 games, while the table in quiescence needed 1 347 to separate a
small real gain from zero. Elo across steps adds up only roughly, since each
build was measured against its predecessor and not against a fixed opponent.

### Better move history (0.3.0)

The history table only ever went up: a move that caused a cutoff gained
points, and one that was tried and failed lost nothing. So a move tried often
could climb past one that was tried rarely but worked. Three changes:

- **Penalties.** When a quiet move causes a cutoff, the quiet moves searched
  before it are marked down by the same amount. Each step shrinks as an entry
  nears its limit, so old evidence fades as new evidence arrives.
- **By side.** White and black no longer share entries.
- **Replies.** A second table is indexed by the opponent's last move and the
  answer to it, since a move is often good because of what was just played.

Moves are also scored once each before sorting. The sort used to work a
score out again at every comparison, and a capture's needs a full static
exchange.

At 40 000 nodes a move: **+23 =21 −4 in 48 games, +145 ± 83 Elo**. A match
that short tends to overstate the gain.

### Time management

The engine used to give each move one deadline, a twentieth of the clock plus
half the increment, and stop starting new depths once half of it had gone.
That treats every move the same, whether the best move has been obvious since
depth 3 or changes at every depth.

Now `Limits::time_budget` gives two limits:

- **Soft**: the clock split over 30 remaining moves (or `movestogo` if the GUI
  sends it), plus three quarters of the increment. Checked between
  iterations: once it has passed, no new depth is started.
- **Hard**: four times the soft limit, but never more than half the remaining
  clock. Checked inside the search, which it aborts wherever it is, so one
  deep iteration cannot sink the rest of the game.

The soft limit is then scaled after every iteration:

- **By stability.** If the best move just changed, the soft limit doubles.
  Each iteration it survives brings the factor down (1.5, 1.2, 1.0, 0.9) to
  0.8 after five. Time goes to positions where the engine is still making up
  its mind.
- **By a falling score.** A score that dropped since the last iteration
  means the shallower search missed something. A drop of up to 80
  centipawns stretches the soft limit by up to 1.5x more, to look for a way
  out.

With only one legal move the engine searches one ply and plays it, keeping the
time. A fixed `go movetime` behaves exactly as before.

None of this shows up at a fixed 80 ms a move, so `tools/match.py` gained
`--tc 10+0.1`: real clocks, the time each move takes measured and subtracted,
the increment added, and a side that runs out loses. It also counts losses on
time. Against the previous build at 10+0.1:

| change | games | W / D / L | score | Elo | lost on time |
| --- | --- | --- | --- | --- | --- |
| soft/hard limits with scaling | 327 | 111 / 143 / 73 | 55.8% | **+41 ± 29** | new 2, old 0 |

The two losses on time came from a harness that holds back only 20 ms for
itself on a machine also running the bot. On Lichess the engine keeps 100 ms
and lichess-bot another 2 seconds for the network.

**Clock fix (0.3.0).** On Lichess the bot kept ending games with far less time
than its opponent. The soft limit is checked only between iterations, and the
one running when it passes may finish, so a typical move took 1.33 times its
share. Stopping at 0.7 of the share makes a move take about what it was given.
At 10+0.1 that scored **+68 =171 −40 in 279 games, +35 ± 26 Elo**. On Lichess,
over 28 games against 427 before, the typical time left at the end went from
6% to 15%, and no game was lost on time.

### Lazy SMP

Every thread runs the same iterative deepening search on its own copy of the
board, with its own killers and history, and they all share one transposition
table. There is no work splitting and no coordination — that is the "lazy"
part. The threads diverge anyway, because each finds the table in a slightly
different state and so orders its moves differently, and whatever useful work
any of them does becomes available to the rest through the table.

Only the main thread watches the clock, prints, and supplies the move. The
helpers exist purely to fill the table faster.

**The table has to be lock-free.** A mutex around it would serialise exactly
the thing the threads are there to do in parallel. So each slot is two
atomics, and a torn read — half of one entry and half of another — is caught
by Hyatt's trick: store the key XOR the data alongside the data, and a reader
recomputes the key from what it read. A torn pair fails that check and is
discarded, costing one wasted lookup. Without it, a torn entry would hand the
search a move that is illegal in the position it is looking at.

**On this machine it does not help.** Depth reached in two seconds, three runs
each:

| threads | runs |
| --- | --- |
| 1 | 13, 12, 12 |
| 2 | 12, 12, 13 |
| 4 | 12, 12, 12 |

That is noise, not a gain. The reason is hardware: two physical cores, four
logical, already shared with the bot process itself. Node throughput does rise
(2.49M to 3.13M nodes in three seconds at four threads), but a 1.26x increase
in nodes searched across threads that duplicate much of each other's work is
nowhere near the 2x of nodes the main thread would need to gain a ply.

So `Threads` stays at 1 here. The implementation is correct and tested —
`many_threads_agree_with_one` checks that four threads on one table still
return a legal move in several positions, which is what a torn entry would
break — and it will pay off on a server with real cores. The usual figure is
about +70 Elo per doubling of threads, but that assumes the cores are there
and idle.

Single-threaded node counts are identical before and after the change (30 944
and 113 625 at depth 7), so the refactor cost nothing when the helpers are
switched off.

## Changes that failed their test

Kept here because a rejected change is a result too, and the reasons are
worth more than the code.

| change | games | W / D / L | Elo | what went wrong |
| --- | --- | --- | --- | --- |
| Texel-tuned evaluation weights | 141 | 34 / 48 / 59 | −62 ± 46 | Fitted on too few games, played at a shallow depth; the error on held-out positions fell only 2.2% |
| "Improving" heuristic (prune and reduce more when the position got worse) | 1035 | 314 / 402 / 319 | −2 ± 17 | Searched 40% fewer nodes but played no better: the extra pruning cost about what the extra depth gained |
| Countermove heuristic (order the move that last refuted the opponent's move just after the killers), tested on top of IIR | 861 | 220 / 422 / 219 | +0 ± 17 | Barely changed the tree (+1% nodes at depth 9); the killers and history already find most of those moves. Removed from the code |
| Smarter reductions (adjusted by history, by a worsening position and on the principal variation) | 151 | 26 / 86 / 39 | −30 ± 36 | Tested as one bundle, so one part alone might still work |
| Singular extensions (from depth 7) with multicut | 617 | 121 / 372 / 124 | −2 ± 17 | The extra searches cost about what they gained |
| Singular extensions, more selective (from depth 9) | 544 | 110 / 319 / 115 | −3 ± 19 | Cheaper, and still no gain |

## NNUE

The hand-written evaluation is a few dozen numbers chosen by people. NNUE
replaces it with a small neural network trained on the engine's own games,
and in every engine that has made the switch it has been the largest single
gain, typically 100 to 200 Elo for a first small network.

**The network** (`nnue.rs`) has 768 inputs, one per (colour, piece type,
square), a hidden layer of 256 (128 before 0.3.0) computed twice — once from each side's point
of view, with the board flipped for black — and one output, the score. The
activation is SCReLU, clipped to [0, 1] and squared. Weights are 16-bit
integers in the layout the `bullet` trainer saves, so a network trained
there would load as it is; the engine's own trainer writes the same layout.

**The incremental part** is what makes it fast enough. The hidden layer
before activation, the accumulator, is a sum of one weight column per piece
on the board, so moving a piece subtracts one column and adds another. How
that is done changed in 0.3.0; see "Faster network code" below.

It is tested before any training, because the bookkeeping must be right
whatever the weights are:

* 120 random 40-move lines through castling, en passant and promotions,
  then unmade again, with the incremental accumulator compared to one built
  from scratch after every step;
* a board flipped and its colours swapped must score the same, which
  catches any mistake in the "my pieces / their pieces" view;
* the integer forward pass agrees with a floating-point one within 1.5 cp;
* a saved network loads back identical.

The first run with random weights hung the search: the network returned
scores near ±100 000, past the values reserved for forced mates, and the
aspiration window could never contain them. The output is now clamped well
short of mate scores, so no network, however badly trained, can be read as
a mate.

**Training data** (`datagen.rs`, `engine datagen`). Self-play from 8 or 9
random moves, at about 5000 nodes a move, so a game takes a fraction of a
second. Every quiet position is written with the search's score and the
game's result, both from white's side: `<fen> | <score> | <result>`, the
text format `bullet` reads. Openings a search already scores beyond 10
pawns are thrown away, and games are adjudicated: a win once both sides
agree on 25 pawns for 4 plies, a draw after move 40 once the score has
stayed within 0.1 pawn for 12 plies.

The node limit is a soft one: no new iteration starts past it, so a move
costs the same effort whatever else the machine is doing, and no
half-finished iteration is wasted. `go nodes N` in UCI mode is the hard
version.

On this laptop it makes about 14 positions per CPU-second, so roughly
100 000 an hour with both cores free: a first set of ten million or so is a
few days of running. A trial of 3 750 positions came out 30% white wins,
47% draws, 23% black wins, with a mean score of 3.3 pawns.

In practice it runs at about 43 positions a second with both cores, about
87 positions a game: 150 000 an hour, so ten million takes under three
days. The first 290 000 came out 35% white wins, 31% draws, 34% black wins.
The laptop sleeping overnight pauses it, and Windows' sleep setting is the
only thing that stops that.

**Training** (`train.rs`, `engine train`). The usual trainer, `bullet`,
now needs an NVIDIA or AMD graphics card, and this laptop has neither. The
network is small enough not to need one — a position touches about 30 of
the 768 first-layer columns — so the engine has its own trainer, a few
hundred lines of plain Rust:

* float weights, in the engine's units with the scales taken off, each
  kept within ±1.98 so that it still fits a 16-bit integer once scaled;
* target `0.75 × sigmoid(score / 400) + 0.25 × result`, from the side to
  move's point of view, and the loss the squared difference from
  `sigmoid(output)`;
* Adam, batches of 16 384, the learning rate falling along a cosine;
* every 50th position held out, to see when it starts memorising;
* the batch split across threads, each with its own gradient buffer.

It has its own tests: the hand-derived gradients are checked against
numerical ones by nudging single weights; black's input indices against
the engine's own; the saved integer network against the float one it was
rounded from, to within 3 cp; and a short run on positions scored by
material must cut its loss by more than two thirds.

Rounding the output weights to steps of 1/64 moves the score by a few
centipawns. That is the usual price of the standard scaling, and why the
check compares against a float network with the same rounded weights.

A pilot on the first 290 000 positions trains at about 135 000 positions
a second on two threads, so one pass over ten million is about 80 seconds.
After 80 passes (3 minutes):

| Position | Score |
| --- | --- |
| Start position | +0.3 |
| White a queen up | +13.5 |
| Same, black to move | −13.0 |
| White a knight up | +4.9 |
| King and rook against king | +4.1 |

Validation loss was still falling at the end (0.0037, against 0.0027 on
the training positions), so more data, not a bigger network, is what it
needs next.

**In the engine.** The network in use is `nets/default.nnue`, built into
the executable with `include_bytes!`, so the bot still starts one file and
nothing can go missing at run time. Trying another network means copying it
over that file and rebuilding (under a minute). A test checks the built-in
network is a trained one — level at the start, a queen up worth more than
five pawns to whoever has it — and the search test that the engine takes a
hanging queen, skipped while the weights were random, runs again.

With the pilot network the engine searches about a third fewer nodes a
second (340 000 against 500 000 from the start position), the cost of the
output layer at every node; the incremental accumulator keeps the rest
cheap.

The pilot network lost its SPRT against the hand-written evaluation
heavily, as expected from 3% of the planned data: +3 =1 −23 in 27 games,
about −330 Elo, and stopped there. It was there to prove the pipeline:
27 games without a crash, an illegal move or a loss on time, so the next
match will be about the network and nothing else.

**The full network (0.2.0).** Self-play went on to 11 687 900 positions
(134 000 games, every line usable). Forty passes over them took 46 minutes
on two threads; the loss on the held-out positions fell for the whole run
and ended level with the training loss (0.00585 against 0.00570), so the
network learned the positions' value rather than memorising them.

| Position | Pilot | Full network |
| --- | --- | --- |
| Start position | +0.3 | +0.2 |
| White a queen up | +13.5 | +12.1 |
| Same, black to move | −13.0 | −11.7 |
| White a knight up | +4.9 | +4.9 |
| King and rook against king | +4.1 | +6.4 |

Against the hand-written evaluation (Shahmat 0.1.0), SPRT at 10+0.1:
**+30 =12 −5 in 47 games, +206 ± 114 Elo**, no losses on time. It is the
largest gain any single change has made, and settled in fewer games than any
other test up to then. The network became the default in 0.2.0.

**A bigger network (0.3.0).** The hidden layer doubled to 256, and 6.1 million
more positions came from games the 0.2.0 network played against itself, for
17.8 million in all. Forty passes took 83 minutes (loss 0.00596 on the
held-out positions, 0.00571 in training). Against 0.2.0 at 10+0.1:
**+181 =197 −135 in 513 games, +31 ± 24 Elo**, even though the wider layer
made it slower.

**Faster network code (0.3.0).** Four changes that do not alter a single
score, so the search visits exactly the same nodes:

* the accumulator is updated only when a position is actually evaluated:
  making a move just writes down what changed, and unmaking it drops the note;
* a move's additions and subtractions are applied in one pass, not one each;
* the output layer is summed in 16-bit arithmetic when the weights are small
  enough for that to be exact, and in 64-bit otherwise;
* AVX2 instructions are used when the processor has them, checked at run time.

On this laptop that took it from 396 000 to 739 000 nodes per CPU-second
(+87%), or +58% without AVX2. At 10+0.1: **+16 =31 −4 in 51 games,
+83 ± 62 Elo**.

## Roadmap

Done: alpha-beta, quiescence, iterative deepening, transposition table, move
ordering, PeSTO evaluation kept incrementally, adaptive time management, legal move
generation without make/unmake filtering, principal variation search, null move
pruning, late move reductions, aspiration windows, Lazy SMP, static exchange
evaluation, reverse futility pruning, futility and late move pruning, history
kept between moves, the table in quiescence, an NNUE evaluation trained on the
engine's own games (0.2.0), and a bigger network, better move history, a clock
fix and faster network code (0.3.0).

Next, roughly in order of Elo per hour of work:

1. **Correction history.** Remember how far the evaluation was from what the
   search found in similar positions, and adjust for it.
2. **A third network**, trained on games played by this version.
3. **More cores.** Lazy SMP is implemented but idle on a two-core machine.
   Running the bot on a server with four or more real cores is the cheapest
   remaining Elo, and needs no code at all — just `Threads` set higher.

Test every change with self-play at a fixed time control until SPRT settles
it: `python tools/match.py --new NEW.exe --old OLD.exe --sprt`. A change that
"looks better" over ten games is noise, and 20 Elo needs hundreds of games to
detect.
