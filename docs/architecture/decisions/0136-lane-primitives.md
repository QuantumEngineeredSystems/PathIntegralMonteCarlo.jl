# 0136. Lane primitives: one move body for the host and the workgroup

Date: 2026-12-23
Status: On hold. Proposed (`Reshape` ported; the host rows are within 3 %, helium at one lane is 1.04 to 1.05 and accepted; `Displace` and the other moves are not ported; what is concurrent about the lanes has run only serially, on the CPU backend, and waits for the device runs of issue 350)
Related: ADR 0103, ADR 0106, ADR 0128, ADR 0134, issue 322 (steps 3 to 5), issue 326

## Status: on hold

Correct and neutral on the host, slower on the device at more than one lane; the lane design is to
be revised on device measurements. First timings on a GPU (issue 350, draft PR 357, jobs 1718044,
1718045, 1718163, 1718180), the rate of the head over the base `general-04-move-protocol`, below 1 is
slower, 2048 chains, paired:

| device | lanes | contact | grand canonical | helium | worm |
|---|---|---|---|---|---|
| L40S | 1 | 0.95 to 0.99 | 0.95 to 0.99 | 0.95 to 0.99 | 0.95 to 0.99 |
| L40S | 4 | 0.87 | 0.39 | 0.85 | 0.36 |
| L40S | 32 | 0.70 | 0.34 | 0.71 | 0.30 |
| 2080 Ti | 4 | 0.91 | 0.80 | 0.88 | 0.75 |

The leading-lane form, in which one lane adds every sum and the other lanes wait, loses on the device
that the executor exists for. The CPU backend runs the lanes of a group one after the other, so its
four-lane numbers below measure the code on a serial machine and decide nothing. What the code
below does and what the tests see are stated for the code as it is; the design of the lanes (a split
sum over the lanes among them) is reworked after the device numbers.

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
system) for sums, which amends ADR 0134 (it was a singleton). Two calls are `public`:

| Call | Meaning |
|---|---|
| `once(f, ctx, init)`, `once(f, ctx)` | `f()` on the leading lane (lane 1), without a barrier; the first form returns its value on that lane and `init`, fixing the type, on the others |
| `lane_sum(f, ctx, n)` | the sum of `f(i)` over `1:n` in the fixed order below |

Consecutive `once` sections are one single-lane region with no barrier between them. The other
lanes skip it and wait at the next barrier, the broadcast of the move draw that begins every step
of the workgroup kernel; what the leading lane wrote is visible to them after it. A value of
`once` is known to the leading lane only: the other lanes hold `init`, and the plan that a lane
other than the leading one returns from `propose!` is a placeholder (`refused`), which
`attempt!` turns into `false`. A kernel plan has stamp 0 (`next_stamp` of a workgroup), so the
check of `check_plan` is that of the host only: a known property of the lane contexts, not
changed here.

On a workgroup `lane_sum` adds into the `partials` that the lanes share, so only the leading lane,
inside `once`, may call it; a call by every lane races on a device. Nothing enforces it: type
enforcement (a leader context that `once` hands to its function, the only one with a `lane_sum`
method) was built, costs nothing on the host or at one lane and at four lanes on the CPU backend
(leader over the unenforced form 0.994 to 1.003 on `Reshape` at four lanes, 1.002 and 1.000 at one, `timing2_1224144847_3907338`), and is not adopted, since a
split of the sums over the lanes is expected to return and would call `lane_sum` from every lane.
The contract is in the docstring of `lane_sum`.

One lane is not a workgroup: `launch_moves!` with `lanes_per_chain = 1` runs the ordinary
per-chain kernel (`move_kernel!`, `Val(1)`), whose context is `Solo`. A workgroup has at least two
lanes, and the workgroup methods have no one-lane branch.

`attempt!` and `step!` are generic in the context. The acceptance draw and the finishing of the
proposal are one `once`, so the draws stay on one lane and take the same order as on the host
(ADR 0128). `attempt!` returns the acceptance on the leading lane.

### `share` and `barrier` are not adopted

The first port had `share(ctx, value)` (the value of the leading lane to every lane, one barrier)
and `barrier(ctx)`. In `Reshape` the other lanes use nothing of what the leading lane drew or
staged: after the one `share`, they skipped every `once` and returned a plan that `attempt!`
ignores. A mutant in which `share` returned the value of the own lane passed every test, and the
call cost a barrier per attempt at more than one lane. `Reshape` therefore has no `share`, and with
no caller `share`, `barrier` and the `broadcast_value` methods are deleted: an interface with no
caller is speculative. `share` also accepted any tuple while the scratch holds 4 floats and 8
integers, so its bound rested on the call sites. A move that needs a broadcast brings it back with
its own bounds argument (the `Displace` port, issue 354); the sizes of the scratch would then be
methods, so that a larger tuple is a `MethodError` at compile time.

### The fixed order of `lane_sum`

For `T` terms let `V = 1` for `T ≤ 4` and otherwise the smallest power of two that holds `T/4`
terms, capped at 64. Term `t` is added to the partial sum `mod1(t, V)`, in increasing `t`, from
`0.0`; the `V` partial sums are halved, `q[v] += q[v + k]` for `k = V/2, …, 1`. A term of `-Inf`
makes the sum `-Inf` and ends the evaluation. Up to four terms the sum is the plain running sum.
Written once, the order is that of every context, so a sum has the same bits wherever it runs
(`test/moves/lane_primitives.jl` checks the host sum against an independent reference, bit for bit,
for 0 to 1000 terms).

The order depends on the position of a term, not on the particle it belongs to, so a sum over a
pruned partner list differs from the sum over the full list in the last bit where they agreed
before. An acceptance test flips with probability of that order per attempt; the golden records
did not move.

### Where a sum runs, and why a workgroup does not split it

The terms of the moves ported so far write the scratch of the system (`pair_rr`, `pair_trial`,
`w.near`), so they cannot run on several lanes at once, and one term is the batched loop of a
whole link, not one (link, partner) pair. A move therefore adds its sum on the leading lane, in
a `once`: `once(ctx, 0.0) do lane_sum(ctx, n) do i … end end`. The host method adds on the `lane_partials` of
its `Solo`, the workgroup method on a buffer of its own, `Solo(wg.partials)`.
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
This costs a device the parallelism of the old `Displace`.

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
port 9, this one 0 of its own (only the broadcast of the move draw that every step begins with);
one lane 0. Host and workgroup take the same chain bit for bit at 1, 2 and 4 lanes
(`test/gpu/warp_per_chain.jl`: four systems, the last with windows of up to 10 links, whose sums use
2 and 4 partial sums; one lane is the per-chain kernel on `Solo`). `workgroup.jl` is 1873 lines (1881 on the base).

### What the tests see

- The order of `lane_sum` on the host: `test/moves/lane_primitives.jl` against `ordered_sum`, for
  0 to 1000 terms (up to 64 partial sums) of mixed magnitude, bit for bit; a term of `-Inf` at the
  first and the last place.
- The term count of a `Reshape` window: the same file compares the log acceptance of 50 or more
  windows of helium in the primitive approximation with the change of the brute-force pair weight
  (a sum over `m - 1` links fails it).
- The order of the workgroup sum is not tested. The workgroup method adds through the host method on
  its partial sums (`Solo(wg.partials)`), so it has the order of the host by construction, but
  a change of it (a reversed sum) is invisible to every public test: positions and permutations
  do not see a difference in the last bit of a log acceptance, and the public surface has no way to
  run user code in a workgroup context (moves are a closed set; `WorkgroupScratch` exists only
  inside `move_workgroup_kernel!`). A test needs a public entry that evaluates a function in the
  context of a workgroup; it is not added here.
- Parity of the chain: host, one, two and four lanes agree to the bit (`test/gpu/warp_per_chain.jl`).
  Lane count one is the per-chain kernel on the host context.
- Everything concurrent about the lanes has run only serially: the CPU backend runs the work items
  of a group one after the other on one thread. A race on the partial sums, a missing barrier or a
  wrong visibility of the writes of the leading lane cannot show there. The device runs of issue 350
  decide it.

### The cost of the first port, and its cause

The first port missed the gate on the host and at one lane (helium `Reshape` 1.03 to 1.08, worm
host 1.03 to 1.06, grand canonical full sweep 1.06 to 1.08, helium full 1.03). The cause was
isolated in the LLVM of `propose!(::Reshape)`: the term closure of `lane_sum(Solo(s), m) do i ... end`
captured the 536-byte `System` by value, and `lane_sum` was not inlined, so every entry built a
closure aggregate (75 words, a 536-byte `memcpy`) and a 66-slot GC frame (a 528-byte `memset`),
refused attempts included. A refused grand-canonical attempt cost 8 ns against 3 to 4 ns on the
base. With `lane_sum` inlined on the host the closure is optimised away (SROA): the frame has 7
slots and the closure 3 words. Allocations are 0 in both forms.

### The shape adopted

`lane_sum(f, ctx, n)` takes the context of the move. The host method (`Solo`) is `@inline` and adds
on the `lane_partials` of the system. The workgroup method is `@noinline`, adds on its own
`@localmem` buffer of `MAX_PARTIALS = 64` floats (`wg.partials`, a cap on the number of partial
sums that has no relation to the number of lanes) through `Solo(wg.partials)`, and runs on the
leading lane inside `once`. Inlining `lane_sum` in the kernel makes four lanes on
helium slower, since the closures then enter the kernel body; this is why the two methods differ.
Not adopted: passing the system as an argument to a non-inlined `lane_sum`, so that the closure
does not capture it. It fixes the host but makes `Reshape` on helium at four lanes 10 to 15 %
slower in the kernel (1228 to 1259 ns against 1104 to 1149 ns locally; base 1104); a `Vararg`
for the arguments copies the system again (320 ns per attempt).

### Measured at the tip

Cluster, paired median branch over base, alternating, round g at `068e3e25`
(`g1host_1224110026_3685580`, 12 alternations; `g1kernA_1224110027_3685780` and
`g1kernB_1224110028_3685975`, 6 each, merged: 12). The round before, at `62a2ba18` with `Displace`
ported (`e1host_1224090337_3575222`, `e1kernA_1224090338_3575423`, `e1kernB_1224090339_3575618`),
is the Displace comparison below.

| workload | host Displace | host Reshape | host full | 1 lane Displace | 1 lane Reshape | 1 lane full | 4 lanes Displace | 4 lanes Reshape | 4 lanes full |
|---|---|---|---|---|---|---|---|---|---|
| contact | 0.996 | 1.005 | 0.999 | 1.001 | 1.003 | 1.005 | 0.984 | 0.919 | 0.959 |
| grand canonical | | | 1.010 | | | 1.015 | | | 1.022 |
| helium | 0.997 | 1.011 | 1.003 | 0.978 | 1.048 | 1.006 | 1.002 | 0.957 | 1.033 |
| worm | 1.004 | 1.025 | 1.010 | 0.972 | 1.034 | 1.006 | 1.002 | 0.848 | 1.017 |

`Displace` is the code of the base in this tip, so its column measures only the layout of the
program around it. The helium four-lane full sweep varies by round with the same code, 1.012 to
1.033. Helium `Reshape` at one lane was 1.039 in the round before and is 1.048 here: this row misses
the 3 % gate and is accepted at about 1.04 to 1.05. On the host every `Reshape` row is within 1.03.

A fixed cost of 20 to 25 ns per attempt remains on moves with cheap terms (worm and helium on the
host, helium `Reshape` at one lane) and is not attributed. Measured and ruled out: allocations
(0); the order of the partial sums (a serial variant gives the same time within 1 %); the tuples
of `once` and `share` (a flat body without them, within the 2 % noise); the plumbing of
`attempt!` and `Solo` (the unported `Permute` is at 1.00 on helium); a sampling profile (no
resolution at this size).

### Measured after the review

Host, at the tip `3630c078` (`share` removed, `lane_sum` documented), against the base `c5865815`
and the head before the review (`068e3e25`), paired medians over 8 alternations in one job of the
cluster (`timing4_1224161226_3996733`, order rotated, one process per round, steps 2000, best of 5):

| workload | Reshape, tip / base | Reshape, before / base | full, tip / base | full, before / base |
|---|---|---|---|---|
| contact | 1.004 | 1.005 | 1.002 | 1.003 |
| grand canonical | | | 1.009 | 1.009 |
| helium | 1.010 | 1.008 | 1.005 | 1.006 |
| worm | 1.015 | 1.014 | 1.006 | 1.015 |

Every host row is within 1.03. An earlier job (`timing_1224135947_3863863`, at `c3e5b809`, the
type-enforced form) gave the same host rows within 1.018.

On the CPU backend, the
one-lane `Reshape` is 1.03 of the base in `timing3_1224154636_3961866` (the same code, 7 to 8
alternations, against `c5865815`, which equals the earlier base `f8ee806d` within 1.002) and 1.13 to
1.14 in `timing_1224135947_3863863`; the in-job ratios differ by node and the cause is not
attributed. The one-lane kernel is the per-chain kernel on `Solo`. The four-lane numbers of these jobs
(`Reshape` 0.83 to 0.99 of the base, helium full sweep 1.07) are on a serial backend and are not
used. Removing the barrier of `share` was within noise on that backend (`timing2_1224144847_3907338`,
helium 1.028, worm 0.966 at four lanes); on a device it removes a barrier per attempt.

### `Displace` is not ported here

`Displace` was ported on the same pattern (the cycle staged on the leading lane, one member
against its partners per term of `lane_sum(ctx, ncycle)`; `attempt_wg!` of 185 lines deleted,
`workgroup.jl` 1693 lines). On the host and at one lane it is within 1.025 of the base on every
row. At four lanes `Displace` alone is faster than the copy (contact 0.80, helium 0.94, worm 0.71),
but the helium full sweep is 1.060 (`e1kern*`). Stepping the ported moves out of line in the
kernel: `Displace` alone 1.035 and both moves 1.050 (`f1kernB_1224095923_3619417`,
`f1kernC_1224095925_3619625`, 6 alternations); only `Reshape` ported, `Displace` on its copy,
1.012 (`f1kernD_1224103501_3663127`, 8 alternations). That branch is `general-05-displace-port`.
The CPU backend runs the lanes of a group one after the other, so the four-lane rows measure the
kernel code on a serial machine; it is a correctness target and not the one the speed of
`Displace` is decided on.

The decision on `Displace` and on a lane-free host shape (the host calling the term functions as
plain loops, with the primitives compiled away by a lane-free executor) waits for the device
timings of issue 350 and is tracked in issue 354.

The other moves are not ported. What each needs that the primitives do not give yet, read from
the code and not measured: `OpenClose`, `AdvanceRecede` (the serial partner-list append and the
`@goto evaluated`); `Swap`, `Permute` (the log-sum-exp over partners, `lane_logsumexp`, not
written, and early breaks over candidate links); `MultiTryDisplace` (the reservoir selection,
`lane_argmin`, not written, and shared scratch `w.point`, `pair_rr`).

## Consequences

- `once` and `lane_sum` exist on the host and in a workgroup; `Reshape` runs as one body in both.
  `Plan(s, ...)` and `refused(s, ...)` are gone: every move builds its plan with the context.
- `attempt!`, `step!` and `select_and_step!` take any `Lanes`; the `attempt_wg!` copies of the
  other moves stay until they are ported.
- A term closure of a sum must not capture the `System` through a call that stays out of line on
  the host: check the frame of `propose!` in `code_llvm` (a `memcpy` of the system and a GC frame
  of tens of slots at entry).
- A move that follows is written once, adds its sums on the leading lane through the context
  of its own `once`, and shows the gate (host rows within 3 %, the kernel at 1 and 4 lanes) before
  its copy is deleted. A split sum for a device backend, with `lane_for`, `lane_logsumexp` and
  `lane_argmin`, is added with the first move that needs it, with a test above its threshold.
