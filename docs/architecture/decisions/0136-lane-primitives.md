# 0136. Lane primitives: one move body for the host and the lanes of a workgroup

Date: 2026-12-23
Status: Accepted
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
| `lane_sum(f, ctx, n)`, `lane_sum(f, ctx, m, n)` | the sum of `f(i)` over `1:n`, or of `f(i, k)` over `1:m` × `1:n` in the order `(i - 1) n + k`, in the fixed order below; every lane gets it |
| `once(f, ctx, init)`, `once(f, ctx)` | `f()` on one lane (a draw, a commit); the first form returns its value to every lane, `init` fixing the type (`Int`, `Float64`, `Bool`, an `NTuple` of `Int` or of `Float64`, or a tuple of one of each); the other lanes wait |
| `barrier(ctx)` | all lanes arrive, all writes are visible |

`Solo` costs nothing in control flow: `lane_for` is a loop, `once` calls `f`, `barrier` is empty,
and the closures are arguments of inlined functions, so they do not box (the allocation and
inference gates cover `attempt!` through them). `Solo` is no longer a singleton: it borrows
`Workspace.lane_partials`, 64 floats owned by the system, for `lane_sum`; callers write
`Solo(s)`. This amends ADR 0134, which called `Solo` a singleton.

`attempt!` and `step!` are generic in the context. The acceptance draw is `once(ctx, false)`,
the finishing of the proposal and the statistics are `once(ctx)`, so the draws stay on one lane
and the host takes the same draws in the same order as before (ADR 0128: the generator and the
streams are those of the system, the successor of a value stream is never dropped, and `once`
broadcasts only the values it returns).

### The fixed order of `lane_sum`

For `T` terms let `V = 1` for `T ≤ 1` and otherwise the smallest power of two at least `T`,
capped at 64. Term `t` is added to the partial sum `mod1(t, V)`, in increasing `t`, starting from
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

- It does not depend on `W`. The order of a per-lane strided sum (`l:W:n`, then the cross-lane
  tree) is that of the kernel today and changes with `W`, so a chain would differ between
  `lanes_per_chain` of 2 and 4 and from the host.
- It has no serial chain on the host. For `T ≤ 64` the sum is a pairwise tree, for more terms 64
  independent chains. Measured on one core with a cheap term (`BenchmarkTools`, minimum, local
  desktop, indicative): serial against `lane_sum` for 4, 16, 64, 100, 300, 1000 terms is 3.0 against
  8.5, 6.8 against 21, 31 against 43, 54 against 54, 183 against 119 and 640 against 346 ns. The
  cost is 5 to 15 ns per reduction for a short sum and a gain for a long one. A tree with
  `V` capped at 16 or 8 costs the same on the host and leaves the lanes of a wide workgroup
  idle.
- The partial sums sit in a plain vector (`lane_partials` on the host, local memory in a
  workgroup). A recursive tree over the partial sums needs no buffer but costs 3 to 6 times more
  on the host, and device code may not recurse.

The order depends on the position of a term, not on the particle it belongs to. A sum over a
pruned partner list adds the same non-zero terms in other positions than the sum over the full
list, so the two will differ in the last bit where they agreed before (`mark_within!` documents
that bit-identity). When a move is ported its log acceptance ratio changes by units in the last
place, and an acceptance test flips with probability of that order per attempt, so chains are
expected to stay the same in practice; the port has to show it by comparing energies over seeds,
and the golden records are re-recorded only if they move.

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

## Consequences

- `lane_sum`, `lane_for`, `once` and `barrier` exist on the host and in a workgroup, with the
  order above checked bit for bit between the two.
- `attempt!`, `step!` and `select_and_step!` take any `Lanes`, so a move written against the
  primitives runs on the host as it is and in a workgroup through `step!`.
- The moves follow one at a time, each commit deleting the `attempt_wg!` copy of the move it
  ports. `lane_logsumexp` (the log-sum-exp reduction for the partner sums of `Permute` and
  `Swap`, with the same halving order over the maximum and the sum of exponentials) and
  `lane_argmin` (the reservoir selection of `MultiTryDisplace`, ties to the lowest index) are
  added with the first move that calls them.
