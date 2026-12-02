# How the search works

A walkthrough of `src/search.rs`, written for someone who knows Java but not
Rust.

---

## Part 1: Rust for a Java programmer

Only the things that actually appear in this code.

### No classes. Data and behaviour are separate.

Java bundles fields and methods in a class. Rust splits them:

```rust
pub struct Search {        // just the fields
    tt: Tt,
    nodes: u64,
}

impl Search {              // the methods, in a separate block
    pub fn new(hash_mb: usize) -> Self { ... }
    fn negamax(&mut self, ...) -> i32 { ... }
}
```

`impl` means "implementation". `Self` (capital) is the type itself; `self`
(lowercase) is Java's `this`, except you write it out as the first parameter.

### `&` and `&mut`

This is the concept with no Java equivalent, and it is everywhere here.

In Java every object is a reference, and anyone holding one can modify it.
Rust makes you say which you want:

| Written | Means |
| --- | --- |
| `pos: Position` | Take ownership. The caller cannot use it afterwards. |
| `pos: &Position` | Borrow to read. Many readers allowed at once. |
| `pos: &mut Position` | Borrow to modify. **Exactly one** at a time. |

So `fn negamax(&mut self, pos: &mut Position, ...)` reads as: "I will modify
myself (node counts, killer moves) and I will modify the board."

Why `&mut Position` rather than a copy? The search makes millions of moves.
Copying a board at every node would be ruinously slow. Instead one board is
mutated in place, and every change is undone on the way back out:

```rust
pos.make_move(mv);
let score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1);
pos.unmake_move(mv);      // always, whatever happened
```

The compiler enforces the single-writer rule at compile time. That is what
people mean by "Rust prevents data races", and it is why adding Lazy SMP later
is a real design exercise rather than a quick hack.

### Variables are immutable unless you say otherwise

```rust
let x = 5;          // final int x = 5;
let mut y = 5;      // int y = 5;
```

Hence `let mut alpha` — alpha is raised during the loop — while `beta` is a
plain `let`, because it never changes.

### `Option<T>` instead of `null`

Rust has no null. A value that might be absent has type `Option<T>`, which is
either `Some(value)` or `None`. You cannot read it without handling both
cases, so there is no NullPointerException.

```rust
if let Some(entry) = self.tt.probe(key) {
    // entry exists here, guaranteed
}
```

And the `let ... else` form, which bails out early:

```rust
let Some(entry) = self.tt.probe(pos.hash()) else {
    break;        // nothing in the table, stop looking
};
```

### Fixed arrays vs `Vec`

| Rust | Java |
| --- | --- |
| `[i32; 64]` | `int[64]` — fixed size, lives on the stack |
| `Vec<Move>` | `ArrayList<Move>` — growable, heap |

`[[i32; 64]; 64]` is a 64x64 grid of ints: the history table, indexed
`[from][to]`.

### Integer types are explicit

`i32` is Java's `int`. `u8` is unsigned 8-bit (squares, 0-63). `u64` is
unsigned 64-bit (bitboards, Zobrist keys). `usize` is the type for indexing.

Java has no unsigned types, which is exactly why Java chess engines are
awkward: bitboards want unsigned 64-bit, and Java's `long` is signed.

Rust also makes overflow explicit. `wrapping_mul` says "I want wraparound,
that is the point" — magic bitboards depend on it. `saturating_sub` says "stop
at zero, do not wrap" — used on clocks, where a negative duration would be a
disaster.

### Shadowing

This is legal and deliberate:

```rust
let mut depth = depth;
if in_check {
    depth += 1;
}
```

Redefining a name in the same scope. Idiomatic Rust; a compile error in Java.

---

## Part 2: The algorithm

### Minimax, the starting idea

You want the move leading to the best position *assuming the opponent also
plays well*. Build a tree: your moves, their replies, your replies. At the
bottom, score positions with `evaluate()`. Coming back up, take the maximum at
your turns and the minimum at theirs.

### Negamax, the simplification

Chess is zero-sum: +3 for me is exactly -3 for you. So instead of alternating
maximum and minimum, always take the maximum and negate when crossing a level:

```rust
let score = -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1);
```

That leading minus is the whole trick. One function instead of two, and
`evaluate()` always scores from the side to move's point of view.

### Alpha-beta, where the speed comes from

Minimax examines every move. Most are not worth examining. Two numbers track
what is already known:

- **alpha** — the best score I have guaranteed myself so far
- **beta** — the best score the opponent has guaranteed themselves

Concretely. You are choosing between two moves.

Move A: you examine every reply, and it is worth **+2**. So alpha = 2: you can
always get at least +2.

Move B: you check the first reply and it loses your queen, **-7**.

Stop. Do not check the rest of move B's replies. You already know the opponent
has *a* reply making B worse than +2, and they only need one. Whatever else B
offers is irrelevant, because they will never let you have it.

```rust
if alpha >= beta {
    break;      // the opponent would never allow this line
}
```

This is exact, not approximate. Alpha-beta returns the same move minimax
would; it just skips branches that cannot change the answer.

### Why move ordering is the whole game

Alpha-beta prunes only when a good move comes early, because a high alpha
causes more cutoffs. Perfect ordering roughly doubles the depth reached for
the same work. Random ordering gains almost nothing. So most of `search.rs` is
really about ordering:

```rust
fn score_move(...) -> i32 {
    if mv == tt_move { return 1_000_000 }           // worked before
    if mv.is_capture() { return 100_000 + ... }     // MVV-LVA
    if mv == self.killers[ply][0] { return 80_000 } // cutoff nearby
    self.history[from][to]                          // cutoffs generally
}
```

**MVV-LVA** is Most Valuable Victim, Least Valuable Attacker: take the biggest
piece with the smallest one. Pawn takes queen is examined long before queen
takes pawn.

**Killers** are quiet moves that caused a cutoff at the same depth in a
*sibling* line. A move that refuted one variation often refutes its neighbours.

**History** counts cutoffs by from/to square anywhere in the search, and is
halved between moves so old information fades.

### Quiescence: the horizon problem

Suppose the search stops after 4 plies, and at ply 4 you have just captured a
pawn with your queen. `evaluate()` says "up a pawn, excellent". But the
opponent recaptures your queen at ply 5, which you never looked at.

This is the **horizon effect**, and without a fix it makes an engine useless.
The cure: at depth 0 do not evaluate. Keep searching, but only captures and
promotions, until nothing forcing remains.

```rust
let stand_pat = evaluate(pos);
if stand_pat >= beta { return stand_pat; }
```

`stand_pat` is "what if I simply stop here?" You are never forced to capture,
so your score is at least the static evaluation. One subtlety matters:

```rust
let mut best = if in_check {
    -INFINITY       // no stand-pat: you cannot decline to answer check
} else { ... };
```

When in check, every legal move must be searched, not just captures. Skip this
and the engine can stand pat in a position where it is being mated.

### Iterative deepening: searching repeatedly is faster

`think()` searches depth 1, then 2, then 3, until time runs out. This looks
wasteful. It is not, for three reasons.

**It is nearly free.** The tree grows exponentially, so depths 1 to 6 together
cost a fraction of depth 7 alone.

**It makes the deep search faster.** Each pass fills the transposition table
with good moves. The next pass tries those first, which is where all the
pruning comes from. Depth 7 preceded by depths 1-6 finishes sooner than depth
7 started cold.

**There is always an answer.** When the clock runs out mid-pass, a complete
result from the previous depth is still in hand:

```rust
if self.stopped {
    if best.is_null() { best = self.root_best; }
    break;      // discard the half-finished iteration
}
```

### The transposition table

Positions repeat. 1.e4 e5 2.Nf3 and 1.Nf3 e5 2.e4 reach the same board. The
table maps a Zobrist key to what was learned there.

Each entry stores a **bound**, not just a score, because of alpha-beta:

- **Exact** — fully searched, this is the true score
- **Lower** — caused a cutoff, the real score is *at least* this
- **Upper** — never beat alpha, the real score is *at most* this

**The mate-score subtlety**, which catches everyone: a mate score means "mate
in N plies *from here*". Store it raw, reuse it at a different depth, and the
engine believes it has a faster mate than it does, then throws away wins. So
scores are converted to root-relative going in and back on the way out:

```rust
fn to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_THRESHOLD { score + ply as i32 }
    ...
}
```

### Three ways to search less

Alpha-beta is exact: it finds the same move minimax would. Everything below is
a gamble. Each one skips work that is *probably* irrelevant, accepting a small
chance of missing something in exchange for a lot more depth. All three were
added after alpha-beta was working, and all three depend on the move ordering
being good.

**Principal variation search.** Ordering has already guessed the best move, so
search that one with the full window and test the rest with a *zero* window --
`-alpha - 1, -alpha`. That window cannot return a useful score, only "better
than alpha" or "not", but answering that is much cheaper. A move that
unexpectedly beats alpha is searched again properly.

```rust
let score = if i == 0 {
    -self.negamax(pos, depth - 1, -beta, -alpha, ply + 1)
} else {
    let probe = -self.negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1);
    if probe > alpha && probe < beta { /* re-search properly */ }
    else { probe }
};
```

**Null move pruning.** Give the opponent a free move. If the position still
beats beta even then, it is good enough to cut without searching properly --
because any real move would only improve on doing nothing.

That "because" is an assumption, and it has exceptions. In zugzwang, being
forced to move is exactly what loses, so passing would be *better* than any
legal move and the whole argument inverts. Zugzwang needs a position with few
pieces, so the guard is `has_non_pawn_material`.

**Late move reductions.** If the ordering is any good, the twentieth move in
the list is unlikely to be best. Search it two or three plies shallower, and
only spend full depth on it if it beats alpha anyway.

Captures, promotions, checks and killer moves are never reduced, because
forcing moves are exactly where a move that looks unimportant turns out to
decide the game.

### Why these three go together

Null move pruning only applies at nodes that are *not* on the principal
variation, which the code detects as `beta - alpha > 1`. Added on its own to a
search with no zero windows anywhere, no node is ever off the principal
variation, and it fires essentially never -- when it was added here first, it
changed the node count by two nodes out of half a million.

PVS is what creates those zero windows. And LMR only works because the move
ordering is good: reducing late moves is a disaster if the best move is often
late. Each one is standing on the one before it.

| | nodes for depth 7 | depth in 3 s |
| --- | --- | --- |
| plain alpha-beta | 521 202 | 8 |
| + PVS and null move | 175 555 | 9 |
| + late move reductions | **25 180** | **13** |

### Time management

```rust
let budget = usable / 20 + self.increment / 2;
```

A twentieth of the remaining clock plus half the increment. The twentieth
approximates "perhaps 40 moves remain, and half the clock should cover them".

```rust
if self.nodes % 2048 == 0 {
    if Instant::now() >= deadline { self.stopped = true }
}
```

Reading the clock costs real time, so it is read every 2048 nodes rather than
every one.

---

## Part 3: Reading the code

Follow this order:

1. **`think()`** — the iterative deepening loop, the outermost layer.
2. **`negamax()`** — draw check, table probe, generate and order moves, loop
   with recursion, store the result. One function doing six things in sequence.
3. **`quiescence()`** — the same shape, simpler, forcing moves only.
4. **`score_move()`** — small, and the most important function for strength.

### An experiment worth running

In `score_move`, change the capture bonus from `100_000` to `0`, so captures
sort alongside quiet moves. Rebuild and run:

```
cargo run --release -- bench
```

Then watch how much shallower the search gets in the same time. That single
constant is worth several hundred Elo, and it is the clearest demonstration
that ordering, not raw speed, is what makes alpha-beta work.
