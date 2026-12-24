# 0136. Lane primitives: one move body for the host and the workgroup

Date: 2026-12-23
Status: Proposed (`Reshape` ported, with a residual cost at one lane and on the host that misses the 3 % gate; the other moves are not ported)
Related: ADR 0103, ADR 0106, ADR 0128, ADR 0134, issue 322 (steps 3 to 5), issue 326

## Context

Every move exists twice. The host body in `src/moves.jl` (`propose!`, `commit!`, `release!` under
the driver `attempt!`, ADR 0134) loops over beads and partners, keeps a running sum, leaves it at
the first `-Inf`, jumps out with `@goto`, appends partners to a list and draws serially. The copy
`attempt_wg!` in `ext/PIMCKernelAbstractionsExt/workgroup.jl` restates each body for the lanes of a
workgroup. The two agree by hand: the parity tests compare energies at a relative 10⁻¹², not
bits, because the host adds a pair sum in the order of its loops and the kernel in the order of
its lane split.

The goal is one body per move, written against a few calls that the executor implements. Three
questions decide the design: what the calls are, in which order a sum adds its terms so that
every context returns the same bits, and what each context pays (a sweep may not become more
than 3 % slower, on the host and in the kernel at one and at four lanes).

## Decision

A context is a value of a subtype of `Lanes`: `Solo(s)` is the host, the workgroup of the
KernelAbstractions extension (`WorkgroupScratch`) the other. `step!`, `select_and_step!`,
`attempt!` and `propose!` take it. `Solo` borrows `Workspace.lane_partials` (64 floats of the
system) for sums, which amends ADR 0134 (it was a singleton). Four calls are `public`, and every
lane reaches them in the same order:

| Call | Meaning |
|---|---|
| `once(f, ctx, init)`, `once(f, ctx)` | `f()` on the leading lane (lane 1), without a barrier; the first form returns its value on that lane and `init`, fixing the type, on the others |
| `share(ctx, value)` | the value of the leading lane to every lane, and its writes visible to all: one barrier |
| `barrier(ctx)` | all lanes arrive, all writes are visible |
| `lane_sum(f, ctx::Solo, n)` | the sum of `f(i)` over `1:n` in the fixed order below |

Consecutive `once` sections are one single-lane region with no barrier between them; the other
lanes skip it and wait at the next `share` or barrier. A second `share` needs a barrier of any
kind between it and the first (the slots are reused), which the end of a step provides. One
lane is `Solo`: with `lanes_per_chain = 1` the chain kernel runs the host code, and the
workgroup primitives of one lane have no barrier.

`attempt!` and `step!` are generic in the context. The acceptance draw and the finishing of the
proposal are one `once`, so the draws stay on one lane and take the same order as on the host
(ADR 0128). `attempt!` returns the acceptance on the leading lane.

### The fixed order of `lane_sum`

For `T` terms let `V = 1` for `T ≤ 4` and otherwise the smallest power of two that holds `T/4`
terms, capped at 64. Term `t` is added to the partial sum `mod1(t, V)`, in increasing `t`, from
`0.0`; the `V` partial sums are halved, `q[v] += q[v + k]` for `k = V/2, …, 1`. A term of `-Inf`
makes the sum `-Inf` and ends the evaluation. Up to four terms the sum is the plain running sum.
Written once, the order is that of every context, so a sum has the same bits wherever it runs
(`test/moves/lane_primitives.jl` checks it against an independent reference).

The order depends on the position of a term, not on the particle it belongs to, so a sum over a
pruned partner list differs from the sum over the full list in the last bit where they agreed
before. An acceptance test flips with probability of that order per attempt; the golden records
did not move.

### Where a sum runs, and why a workgroup does not split it

The terms of the moves ported so far write the scratch of the system (`pair_rr`, `pair_trial`,
`w.near`), so they cannot run on several lanes at once, and one term is the batched loop of a
whole link, not one (link, partner) pair. A move therefore adds its sum on the leading lane, in
a `once`, through `Solo(s)` built from its own system: `once(ctx, 0.0) do lane_sum(Solo(s), n) do i … end end`.
The terms are links against all their partners, in the one vectorised loop of the host
(`pair_sum_trial!`); the order across links is that of `lane_sum` and the order inside a link is
that loop, the same code on the host and in the kernel.

A workgroup that splits a sum over its lanes was built and measured on the CPU backend
(POCL), and is not in this change. The work items of a group run one after the other on one
thread there, so a split cannot gain anything and costs barriers: sums of 4 to 256 terms of 1,
8 and 21 ns on 4 lanes took 15 to 187 ns split against 15 to 135 ns on one lane for 1 ns terms,
and the same for 21 ns terms from 128 terms on (5410 against 5380 ns at 256). **The CPU backend
therefore always takes the leading lane.** A split is for a device backend, whose lanes run in
parallel; its break-even is not measured, and it needs a move whose terms do not share scratch.
It is not implemented, so no test of it exists; the prototype (`lane_for`, `lane_reduce`,
a threshold constant, bit-identical to `Solo` in 396 cases) is on the branch `lp05-reshape-port`.
This costs a device the parallelism of the old `Displace`, which is why `Displace` is not ported.

## Alternatives not adopted

- **A nominal lane count for `Solo`** (the host emulating `W` lanes): the host would pay the
  partial sums of a width it does not use.
- **An ordered fold, atomics, an exactly rounded sum**: serial on one lane, scheduler-dependent
  or several times the cost of a double.
- **A term per (link, partner) pair** (the first port): the host loses the batched geometry and
  `contact` costs 1000 ns of 9700 per attempt at one lane. The term is a link.
- **Barriers per sum** (the first port): `log2(W) + 2` per sum and two per `once` made `Reshape`
  9 barriers per attempt at four lanes against 6 in the copy, and the kernel 5 to 7 % slower.

## What was ported

`Reshape` is written once (`propose!(::Reshape, s, ::Lanes)`); its `attempt_wg!` copy of 54
lines is deleted. Barriers per attempt at four lanes, interacting system: the copy 6, the first
port 9, this one 2 (the `share` of the draws, the end of the step); one lane 0. Host and
workgroup take the same chain bit for bit at 1, 2 and 4 lanes (`test/gpu/warp_per_chain.jl`, seven
systems including a window above 128 terms).

Measured on the cluster, paired median branch over base, 12 and 16 alternations (`x1kern_1224000157_2973795`,
`x1host_1224000200_2973997` at the first form of this port; `c1kern_1224050643_3350265`,
`c1host_1224050643_3350468`, `c2kern_1224061038_3448895`, `c2host_1224061039_3449090` at the tip).
At four lanes `Reshape` alone is faster than the copy on worm (0.85) and contact (0.86) and
helium is 1.04 to 1.09; the full sweep is within 3 % there except grand canonical (1.02 to 1.04).
At one lane and on the host, which run the same code, the residual is a fixed cost per attempt of
the `once` closures and the tuple they return: `Reshape` alone helium 1.03 to 1.08, worm 1.03 to
1.06 (host), full sweep grand canonical 1.06 to 1.08 at one lane (its attempts are mostly
refused and cost 10 ns), helium 1.03. These rows miss the gate and are the open item of this
change; the numbers vary by a few per cent between nodes of the cluster, which the base and the
branch of one job share.

`Displace` was ported on the same pattern (the staged cycle and the sum over its members on the
leading lane, one member against its partners per term, `attempt_wg!` of 185 lines deleted; branch
`lp05-displace-port`). At four lanes on the CPU backend it is faster than the copy (worm 0.69 to
0.72, contact 0.82, helium 0.91, paired median over 12 alternations), because no barrier is left,
and at one lane equal. It misses the gate on the host on the grand-canonical workload
(full sweep 1.03 to 1.05 over three runs, about 20 ns per attempt of the closures and the
non-inlined `lane_sum` of a system with two particles): inlining `lane_sum` removes it on the
host and makes four lanes on helium 10 to 20 % slower, since the closures then enter the kernel.
It is the first move that cannot meet the gate and is not in this change.

The other moves are not ported. What each needs that the primitives do not give yet, read from
the code and not measured: `OpenClose`, `AdvanceRecede` (the serial partner-list append and the
`@goto evaluated`); `Swap`, `Permute` (the log-sum-exp over partners, `lane_logsumexp`, not
written, and early breaks over candidate links); `MultiTryDisplace` (the reservoir selection,
`lane_argmin`, not written, and shared scratch `w.point`, `pair_rr`).

## Consequences

- `once`, `share`, `barrier` and `lane_sum` exist on the host and in a workgroup; `Reshape` runs
  as one body in both.
- `attempt!`, `step!` and `select_and_step!` take any `Lanes`; the `attempt_wg!` copies of the
  other moves stay until they are ported.
- A move that follows is written once, adds its sums on the leading lane through `Solo(s)`, and
  shows the gate (every full-sweep row within 3 %, host and kernel at 1 and 4 lanes) before its
  copy is deleted. A split sum for a device backend, with `lane_for`, `lane_logsumexp` and
  `lane_argmin`, is added with the first move that needs it, with a test above its threshold.
