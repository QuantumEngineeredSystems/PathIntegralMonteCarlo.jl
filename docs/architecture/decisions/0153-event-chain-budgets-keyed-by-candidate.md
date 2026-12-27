# 0153: The budgets of the event chain are keyed by candidate

Date: 2026-12-27
Status: Accepted
Related: #348, #322, #339, #351, #356, ADR 0108, ADR 0127, ADR 0128

## Context

`EventChainDisplace` finds the first event of a segment as the minimum over the factors (p, q, link,
term) of their first events, each from an Exp(1) budget. The budgets came from the sequential
generator of the system in the order in which the candidates were visited. That order differs between
the slab walk of the cell list (nearest slab first, stopping at the shrinking horizon), the scan of
1..N and the lanes of the workgroup kernel (each lane its own candidates and horizon, with lane
streams of their own). Each path was a valid chain but a different one: the chain depended on
whether a query took the cells, and so, with `CellPath.Auto`, on the cost constants of the cell
list; the workgroup kernel could not be compared with the host loop except statistically. Every other
move gives the same chain on every path (ADR 0127, `moves/cell_path_pinned`).

## Decision

Every segment draws one 64-bit key from the generator of the system (lane 1 in the kernel). Each level
below takes draw i of the SplitMix64 stream of the seed above it, mix64(seed + γ i), as its own seed:
term t of a sum takes draw t of the key, the pair (p, q) draw q of draw p of the term key, a link j
whose event is an exact inversion (harmonic, hard rod, primitive Aziz) draw j of the pair seed as its
single budget, and the thinning of link j and periodic image i of a table the stream of the seed at
draw 2(j - 1) + i + 1 of the pair (`EventKey`, `term_key`, `pair_seed`, `link_stream`, `link_budget`
in `src/event_chain.jl`, `mix64` and `SplitMixStream` in `src/random.jl`). `pair_event_distance` takes
the key in place of a generator. SplitMix64 (Steele, Lea and Flood, 2014) reaches any draw from its
seed and index with one mix of two 64-bit multiplications. Every index is a small consecutive integer,
so no particle number, slice count or draw count can overflow a field and no limit needs a check at
the boundary; two streams share a draw only if two seeds, each the output of a mix, differ by γ times
the difference of two indices in use, a chance of order (draws per segment)² 2⁻⁶⁴. The pair seed is
computed at the first link that can have an event, and the draw of a link is skipped where it cannot
have one, which keeps the cost of the keyed draws to the links that can have an event.

The event of a factor is made independent of the horizon at which the search of a candidate stops:
the thinning of the tables computes its steps and rate bounds on the active interval of the link and
lets the horizon only end the walk, and the Newton-bisection of the primitive Aziz action brackets the
root on the whole monotone piece. The derivation is in `docs/derivations.md` §27, "Budgets keyed by
candidate".

Consequences: the chain is bit-identical on the pinned cells, the scan and the cost decision
(tested); four lanes of the workgroup kernel draw the same budgets and find the same partners as
the host loop, and follow its chain to the rounding of the device's `exp` and `log` (tested over a
short horizon; the chains part over tens of steps); the slab walk keeps its early stop;
the per-lane counters of the kernel (`lane_ctr`) are gone. The golden references of the event chain
were re-recorded once for the new draw order.

A budget is the Exp(1) deviate `keyed_exponential(w)` of its word w (`src/random.jl`): the 256-layer
Marsaglia-Tsang ziggurat of e^{-x}, built by the same `ziggurat_tables` as the normal deviates. The fast
path, 98.9 % of words, is a table lookup and a multiply; a refused word continues on the SplitMix64
stream of seed w, so the budget remains a function of its key. The logarithm of -ln(1 - u) was 19.6 % of
an event-chain step of primitive Aziz N = 64 and the larger part of the cost of the keyed draws. Host
and 1-lane kernel chains of harmonic links now agree bit for bit over 640 steps (they parted in the
last bit within 20 before); chains whose action calls `exp` or `log` (primitive Aziz, the hard-core
wall) still part over a hundred or more steps.

The thinning of a table bounds the rate max(0, -dv/ds) of a step from the extreme node differences
along each axis, the derivative weights of the cubic stencil and the interval of the ray slope x/r
(`propagator_table_bound`, derivations §27 item 3): a receding link on a monotone table draws no
proposal, and the constants are those of the middle interval of the stencil unless it is clamped.

## Not adopted

- **Sort the candidates by label on both paths.** Path-independent, but the walk must then visit
  every candidate of the slabs before it knows the order, losing the early stop at the shrinking
  horizon: 6 to 19 % slower per attempt on the contact gas at N = 1024 to 8192 (#339, cluster tags
  `ec_contact_*`).
- **Keep the sequential stream and document the dependence.** Leaves the chain dependent on the cost
  constants of the cell list and the kernel without an exact comparison to the host loop.
- **A mutable counter per factor in the workspace.** The kernel needs a counter per lane in local
  memory and the host one per system; an immutable stream per link needs neither and runs
  unchanged on both.
- **Philox4x32-10, the counter generator of the package (ADR 0128).** A block costs twenty 32-bit
  multiplications, about twice a draw of the Xoshiro generator (13.4 against 6.9 ns per budget, the
  logarithm included). With one block per draw the event chain lost 5 to 16 % per attempt on the
  event-chain workloads (cluster tag `timing_1227133149_1299452`), with two uniforms per block still
  1 to 13 % (`timing2_1227142946_1409525`). The event chain draws a budget per link and per thinning
  step, as many draws as arithmetic, and the checkerboard and the kernels keep Philox, whose 32-bit
  multiplications suit a GPU.
- **A key per attempt with the event index in the counter words.** The four counter words are taken
  by the draw count, the link and the pair; a fresh key per segment costs one draw of the system
  generator per segment and leaves the words to the factor.
- **One SplitMix64 stream per pair with the factor packed into bit fields of the index** (term, link,
  image above the draw count). One mix fewer per factor, but the fields bound the slice count and the
  number of terms, which the boundary must then check, and the streams of the factors of a pair differ
  by structured offsets of the index.
- **Inverse transform -ln(1 - u) for the budgets.** Exact and short, but one logarithm per budget, and
  the device library of the kernel evaluates it to its own rounding.
- **Per-cell precomputed Lipschitz tables for the thinning (ADR 0112).** One bound per grid cell read
  in place of the scan of the stencil nodes; it doubles the memory of the table and its bound is the
  modulus of the derivative over the whole cell, without the sign of the ray slope that removes the
  proposals of a receding link.
