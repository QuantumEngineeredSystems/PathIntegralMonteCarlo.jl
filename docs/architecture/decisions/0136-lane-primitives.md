# 0136. Lane primitives: one move body for the host and the lanes of a workgroup

Date: 2026-12-23
Status: Accepted (primitives only; no move is ported yet)
Related: ADR 0103, ADR 0106, ADR 0128, ADR 0134, issue 322 (steps 3 to 5), issue 326

## Context

Every move exists twice. The host body in `src/moves.jl` (`propose!`, `commit!`, `release!` under
the driver `attempt!`, ADR 0134) loops over beads and partners, keeps a running sum, leaves it at
the first `-Inf`, jumps out with `@goto`, appends partners to a list and draws a categorical
choice serially. The multi-lane copy `attempt_wg!` in `ext/PIMCKernelAbstractionsExt/workgroup.jl`
(1881 lines, about 1265 of them move copies) restates each body so that the lanes of one
workgroup share the loops and the sums of one chain. The two must agree, and they do so by
hand: the parity tests compare energies at a relative 10⁻¹², not bits, because the host adds the
terms of a pair sum in the order of its loops and the kernel adds them in the order of its lane
split.

The goal is one body per move, written against a few calls that the executor implements: serially
for the host, across the lanes of a workgroup for the kernel. Three questions decide the design:
what the calls are, in which order a sum adds its terms so that every context returns the same
bits, and what the host pays for it (the host sweep may not become more than 3 % slower).

## Decision

A context is a value of a subtype of `Lanes`. `Solo(s)` is the host; the workgroup of the
KernelAbstractions extension (`WorkgroupScratch`) is the other. `step!`, `select_and_step!`,
`attempt!` and `propose!` take it. Four calls, all `public`, are reached by every lane of a
context with the same arguments in the same order, so that every barrier is unconditional.

| Call | Meaning |
|---|---|
| `lane_for(f, ctx, n)` | `f(i)` for `i` in `1:n`, independent iterations; `Solo` is a loop, lane `l` of `W` takes `l:W:n`; the writes of `f` are visible to every lane on return |
| `lane_sum(f, ctx, n)`, `lane_sum(f, ctx, m, n)` | the sum of `f(i)` over `1:n`, or over `1:m` × `1:n` in the order `(i - 1) n + k` with `f(i)(k)` (a prelude per link, then the term), in the fixed order below; the leading lane gets it, the other lanes only when the workgroup splits the sum |
| `once(f, ctx, init)`, `once(f, ctx)` | `f()` on the leading lane (a draw, a commit) without any barrier; the first form returns its value on that lane and `init` (fixing the type: `Int`, `Float64`, `Bool`, an `NTuple` of `Int` or of `Float64`, or a tuple of one of each) on the others |
| `share(ctx, value)` | the value of the leading lane to every lane, and its writes visible to all: one barrier |
| `barrier(ctx)` | all lanes arrive, all writes are visible |

Lane 1 is the leading lane. Consecutive `once` sections and the unsplit `lane_sum`s between them
are one single-lane region without a barrier; the other lanes wait at the next `share`,
`barrier` or split sum. A second `share` needs a barrier of any kind between it and the first
(the slots are reused), which the end of a step provides.

`Solo` costs nothing in control flow: `lane_for` is a loop, `once` calls `f`, `barrier` is empty,
and the closures are arguments of inlined functions, so they do not box (the allocation and
inference gates cover `attempt!` through them). `Solo` is no longer a singleton: it borrows
`Workspace.lane_partials`, 64 floats owned by the system, for `lane_sum`; callers write
`Solo(s)`. This amends ADR 0134, which called `Solo` a singleton.

`attempt!` and `step!` are generic in the context. The acceptance draw and the finishing of the proposal are one `once(ctx, false)` and the
statistics are `once(ctx)`, so the draws stay on one lane
and the host takes the same draws in the same order as before (ADR 0128: the generator and the
streams are those of the system, the successor of a value stream is never dropped, and `share`
broadcasts only the values it is given). `attempt!` returns the acceptance on the leading lane.

### The fixed order of `lane_sum`

For `T` terms let `V = 1` for `T ≤ 4` and otherwise the smallest power of two that holds `T/4`
terms, capped at 64, so that a partial sum adds up to four terms in a row. Term `t` is added to the partial sum `mod1(t, V)`, in increasing `t`, starting from
`0.0`. The `V` partial sums are then halved: `q[v] += q[v + k]` for `k = V/2, V/4, …, 1`. A
term of `-Inf` makes the sum `-Inf`; a lane or the host may then stop evaluating terms, which does
not change the value.

The result is the same bits for `Solo` and for a workgroup of any width `W ≤ 64`: lane `l`
computes the partial sums `v ≡ l (mod W)` into local memory, the halving levels with `k < W` are
the cross-lane levels and the levels with `k ≥ W` combine partial sums of the same lane in the
same pairs. Checked on the CPU backend of KernelAbstractions with a probe kernel for
`W` in 2, 4, 8, 16, 32, 64, `T` in 1 to 2056 (1-D and 2-D, with and without a `-Inf` term) and
terms of very different magnitude: 396 cases, all bit-identical to `Solo`. The 2-D form has
no division on the host, a running term counter does the indexing.

Why this order and not another:

- It does not depend on `W`, and its cost in a workgroup is `log2(W) + 2` barriers whatever `T`
  is: the halving levels `k ≥ W` pair partial sums of one lane. Four terms per partial sum keep
  `V` small; with `V` near `T` a sum of 20 terms cost a barrier-heavy kernel several times the
  copy it replaces on the CPU backend, where a barrier splits the kernel loop. The order of a per-lane strided sum (`l:W:n`, then the cross-lane
  tree) is that of the kernel today and changes with `W`, so a chain would differ between
  `lanes_per_chain` of 2 and 4 and from the host.
- It has a short serial chain on the host: four terms per partial sum up to `T = 256`, then 64
  independent chains. Measured on one core with a cheap term (`BenchmarkTools`, minimum, local
  desktop, indicative): serial against `lane_sum` for 4, 16, 64, 100, 300, 1000 terms is 3.0 against 7.0, 6.8 against
  15, 31 against 35, 54 against 49, 183 against 114 and 640 against 329 ns. The cost is 4 to 8 ns
  per reduction for a short sum and a gain for a long one. A tree with
  `V` capped at 16 or 8 costs the same on the host and leaves the lanes of a wide workgroup
  idle.
- The partial sums sit in a plain vector (`lane_partials` on the host, local memory in a
  workgroup). A recursive tree over the partial sums needs no buffer but costs 3 to 6 times more
  on the host, and device code may not recurse.

The order depends on the position of a term, not on the particle it belongs to. A sum over a
pruned partner list adds the same non-zero terms in other positions than the sum over the full
list, so the two differ in the last bit where they agreed before (`mark_within!` documents that
bit-identity). The log acceptance ratio of a ported move changes by units in the last place, and
an acceptance test flips with probability of that order per attempt. The golden records of the
Reshape port did not move.

### The unsplit sum, the threshold and one lane

The order is a function of `T` alone, so one lane can compute the whole sum in it and return the
same bits. A workgroup therefore splits a sum over its lanes only from `SPLIT_TERMS` terms
(a constant of the extension, `T` being the same on every lane because it comes from shared
state); below it the leading lane adds the sum alone, with its own 64 floats of local memory,
inside the enclosing single-lane region. A workgroup of one lane has no barrier in any
primitive: `lanes_per_chain = 1` launches the chain kernel that runs the host code with `Solo`.

The threshold was measured on the CPU backend (POCL, `thresh.jl` of the branch, minimum of five
timings, one core): a sum of `T` terms by one lane against the split sum on `W` lanes, for terms
of 1, 8 and 21 ns (an array read, an `exp`, an `exp` with a `log1p`, a `sqrt` and a `sin`). The
work items of a group run one after the other on one thread, so a split cannot gain anything and
costs the barriers: for `W` = 4 and 1 ns terms, 15 against 15 ns at `T` = 4, 19 against 39 at 16,
31 against 53 at 32 and 135 against 187 at 256; for 21 ns terms, 92 against 104 at 4, 352
against 375 at 16, 1369 against 1384 at 64 and 5410 against 5380 at 256. The split matches the
single lane only for terms of 20 ns and more at 128 terms and more, so `SPLIT_TERMS = 128`. This
is the barrier cost of one backend; a device backend, whose lanes run in parallel, has a smaller
break-even and needs its own value, which is not measured here.

## Alternatives not adopted

- **A nominal lane count for `Solo`** (the host emulating `W` lanes of a fixed width): the host
  would pay the partial sums of a width it does not use, and the kernel could not change `W`.
- **An ordered fold** (lanes fill a buffer of terms, one lane adds them in index order): it keeps
  the sequential order of the host, but the buffer has one entry per term and the add is serial
  on one lane. Rejected for the same reason as the per-link order above.
- **Atomic adds in local memory**: the order is whatever the scheduler gives.
- **An exactly rounded sum** (a long accumulator): independent of the order, and several times
  the cost of a double on the host.
- **`lane_for` as an iterator or a macro**: a closure argument is plain Julia and compiles to the
  loop.

## What was ported and what blocks it

No move is written against the primitives in this change. `Reshape` was ported twice, and the
port is on the branch `lp05-reshape-port` (`attempt_wg!` of `Reshape` deleted, host and
workgroup bit-identical for 1, 2 and 4 lanes on seven systems); it is not in the history of
this change because it misses the timing gate.

Barriers per attempt of `Reshape` on a workgroup of four lanes, interacting system, counted
from the code paths: the kernel copy 6 (the broadcast of the draws 1, the pair sum 4, the end
of the step 1); the first port 9 (the broadcast and its guard 2, the sum 4, the decision 2, the
statistics 1); the port with the single-lane region 2 (the `share` of the draws and the end of
the step) while the sum stays below `SPLIT_TERMS`, and 6 above it. One lane: none.

Measured on the cluster (paired median branch over base, 12 alternations, `u1host_1223212129_2792381`
and `u1kern_1223212127_2792176`; the first port, with its barriers, is `t6kern_1223194426_2631144`):

| | first port, 4 lanes | single-lane region, 4 lanes | single-lane region, 1 lane |
|---|---|---|---|
| contact, full / `Reshape` | 1.025 / 1.102 | **1.046 / 1.119** | **1.036 / 1.112** |
| grand canonical, full | 1.048 | 0.959 | 0.974 |
| helium, full / `Reshape` | 1.024 / 1.088 | 0.992 / 0.946 | 0.982 / 0.992 |
| worm, full / `Reshape` | 1.066 / 1.205 | 0.984 / 1.007 | 1.001 / **1.039** |

and on the host the full sweep is within 1.1 % on all four workloads (`Reshape` alone 1.018
on contact, 1.001 helium, 0.973 worm). The barriers were the cost at four lanes and are gone;
what remains is on the contact system and at one lane, where the kernel runs the host code.
It is the per-term evaluation: `pair_sum_trial!` computes the geometry of a link against all
its partners in one vectorised loop (`indexed_slice_pair_link_geometry!`) and then the actions,
while a `lane_sum` term takes the geometry of one (link, partner) pair at a time. On contact it
costs 1000 ns of 9700 per attempt at one lane (4000 ns of terms per attempt are the sum), on
worm 37 ns of 1040.

The alternative is two phases, which is also what `Displace` needs: a `lane_for` over links that
fills the geometry of every (link, partner) pair in a new scratch array of the system
(`N × M × 3` floats, owned like `pair_trial`) with the batched loops, and a `lane_sum` over cheap
terms that read it. It needs `pair_sum_trial!` split into the geometry and the terms (the other
moves share it), one more field of `Workspace`, and the barrier of the `lane_for` for the split
case only. It is the next change.

The other moves are not ported either. What each needs that the primitives do not give yet,
read from the code and not measured:

- `Displace`: the batched worldline geometry (`worldline_squared_distances!`,
  `displace_pair_cached!`) as the `lane_for` above, and the threaded `logratio` accumulator as a
  masked `lane_sum`.
- `OpenClose`, `AdvanceRecede`: the serial partner-list append and the `@goto evaluated`.
- `Swap`, `Permute`: the log-sum-exp over partners (`lane_logsumexp`, not written) and the early
  breaks over candidate links.
- `MultiTryDisplace`: the reservoir selection (`lane_argmin`, not written) and shared scratch
  (`w.point`, `pair_rr`) that parallel lanes would overwrite.
- `collect_partner_candidates!`: a running count that compacts the list in order; it is serial.

## Consequences

- `lane_sum`, `lane_for`, `once`, `share` and `barrier` exist on the host and in a workgroup, with
  the order above checked bit for bit between the two (`test/moves/lane_primitives.jl` on the
  host; the workgroup against `Solo` for 396 cases of width, length and `-Inf` position in a probe
  kernel, run once, not in the suite: a test needs a move written against the primitives, since
  the context of a workgroup is not public).
- `attempt!`, `step!` and `select_and_step!` take any `Lanes`; the `attempt_wg!` copies stay until
  a move is ported.
- Each move that follows is written once, with the geometry in a `lane_for` and the sums in
  `lane_sum`, and must show the barrier count above (two per attempt below the threshold) and
  the gate (every full-sweep row within 3 %, 1 lane and 4 lanes) before its copy is deleted.
  `lane_logsumexp` and `lane_argmin` are added with the first move that calls them.
