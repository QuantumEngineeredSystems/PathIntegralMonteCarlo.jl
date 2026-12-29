# 0136. Lane primitives: one move body for the host and the workgroup

Date: 2026-12-24
Status: Proposed (`Reshape` ported; the lane sum is split over the lanes in a fixed order; on the device the form is within 0.93 to 1.00 of the base at 4 and 32 lanes, the goal of 1.00 is not reached; `Displace` and the other moves are not ported)
Related: ADR 0103, ADR 0106, ADR 0128, ADR 0134, issue 322 (steps 3 to 5), issue 326, issue 350

## Status

The port of the first version (the sum added on the leading lane, in a `noinline` call) lost 5 to
65 % on the device that the executor exists for. The device runs of issue 350 (draft PR 357) give
the rate of that head over the base `general-04-move-protocol`, 2048 chains, paired, below 1 is
slower:

| device | lanes | contact | grand canonical | helium | worm |
|---|---|---|---|---|---|
| L40S | 1 | 0.95 to 0.99 | 0.95 to 0.99 | 0.95 to 0.99 | 0.95 to 0.99 |
| L40S | 4 | 0.87 | 0.39 | 0.85 | 0.36 |
| L40S | 32 | 0.70 | 0.34 | 0.71 | 0.30 |
| 2080 Ti | 4 | 0.91 | 0.80 | 0.88 | 0.75 |

This version (`general-05b-lanes-device`) splits the sum of `lane_sum` over the lanes with an
order that does not depend on the lane count, and `share` returns for it. The numbers are in
"Measured on the device" below. The attribution that led to it is the next section.

### Where the device loss came from

Paired rate over the base, L40S, 2048 chains, 4 lanes, median of 6 alternations (job 1718516,
`paired/L05A2_1718516`, the order rotated each round). `h` is the head of the first port, `v1`
the head with the old `Reshape` copy restored and the rest of the port kept, `v2` the head with
`lane_sum` inlined (the sum still on the leading lane), `v4` the base with one more barrier per
step:

| variant | contact | grand canonical | helium | worm |
|---|---|---|---|---|
| h | 0.877 | 0.387 | 0.880 | 0.368 |
| v1 (old `Reshape`) | 1.018 | 0.969 | 0.993 | 0.999 |
| v2 (`lane_sum` inline, leader only) | 0.911 | 0.891 | 0.949 | 0.870 |
| v4 (base, one more barrier) | 1.000 | 0.974 | 1.002 | 1.005 |

- The loss is in the ported `Reshape` path and nowhere else: with the old copy of `Reshape`
  restored (`v1`) the rest of the port is within 0.97 to 1.02, and a move that was not ported
  runs at 1.0 of the base (job 1718460, `moves=rest`).
- An extra barrier costs 0 to 3 % (`v4`): the barriers are not the cause. The PTX of the kernels
  has the same `bar.sync` count in all variants (4 contact, 6 worm), no `malloc`, and the stack
  per thread rises from 5096 to 5656 B (contact) and from 5408 to 5968 B (worm), 560 B for the
  `System` copy of a closure, with 5 more calls (jobs 1718365, 1718590).
- The cause is the `@noinline` workgroup `lane_sum` with a term closure that captures the
  `System`: `Reshape` alone ran at 0.06 to 0.31 of the base at 4 and 32 lanes (job 1718460).
  Inlining it recovers most of the gap (`v2`), and the leader-only sum costs another 5 to 13 %
  that splitting the sum over the lanes recovers (jobs 1718429, 1718516, below).

The split sum, with links as terms, against the sum on the leading lane (`f2`, the same inlined
code), 4 and 32 lanes, job 1718429 (n = 3):

| lanes | variant | contact | grand canonical | helium | worm |
|---|---|---|---|---|---|
| 4 | split (`f1`) | 0.976 | 0.972 | 0.990 | 0.956 |
| 4 | leader only (`f2`) | 0.906 | 0.891 | 0.954 | 0.895 |
| 32 | split | 0.907 | 0.944 | 0.962 | 0.919 |
| 32 | leader only | 0.778 | 0.865 | 0.877 | 0.829 |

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
system) for sums, which amends ADR 0134 (it was a singleton). Four names are `public`:

| Call | Meaning |
|---|---|
| `once(f, ctx, init)`, `once(f, ctx)` | `f()` on the leading lane (lane 1), without a barrier; the first form returns its value on that lane and `init`, fixing the type, on the others |
| `share(ctx, (ints, floats))` | the value of the leading lane on every lane, two barriers on a workgroup (publish + read fence against consecutive shares), the identity on the host |
| `lane_sum(f, ctx, n)` | the sum of `f(i)` over `1:n` in the fixed order below, the terms spread over the lanes, returned on the leading lane (two barriers) |
| `in_workgroup(f, executor; lanes)` | runs `f(ctx)` on every lane of one workgroup and returns what the leading lane returns: the entry that makes the primitives testable |

`once` is the single-lane region: draws, writes of the configuration, the staging of a proposal.
`share` ends it for the lanes that need what it staged, `lane_sum` is the parallel region. It is
collective: every lane calls it with the same count, which the lanes know because the count comes
from a `shared` value or from the system, and it begins and ends with a barrier (the first makes
what the leading lane staged visible and frees the buffer of the partial sums, the second makes the
partial sums visible to the leading lane that halves them). A value
of `once` is known to the leading lane only, and the plan that a lane other than the leading
one returns from `propose!` is a placeholder; `attempt!` turns it into `false`. A kernel plan has
stamp 0 (`next_stamp` of a workgroup), so the check of `check_plan` is that of the host only.

One lane is not a workgroup: `launch_moves!` with `lanes_per_chain = 1` runs the ordinary
per-chain kernel (`move_kernel!`, `Val(1)`), whose context is `Solo`. A workgroup has at least two
lanes, and the workgroup methods have no one-lane branch.

`attempt!` and `step!` are generic in the context. The acceptance draw and the finishing of the
proposal are one `once`, so the draws stay on one lane and take the same order as on the host
(ADR 0128). `attempt!` returns the acceptance on the leading lane.

### The fixed order of `lane_sum`

For `T` terms let `V` be the smallest power of two with `V ≥ T`, capped at 64. Term `t` is added
to the partial sum `mod1(t, V)`, in increasing `t`, from `0.0`; the `V` partial sums are halved,
`q[v] += q[v + k]` for `k = V/2, …, 1`. A term of `-Inf` makes the sum `-Inf`; the other terms
may or may not be evaluated. Up to 64 terms every term has a partial sum of its own, so that
every term can run on a lane of its own; above 64 a partial sum adds `T/64` terms in a row.
The order depends on `T` alone, never on the number of lanes: the partial sum `v` of a workgroup
of `W` lanes is added by the lane `mod1(v, W)`, the leading lane halves, and the bits are those
of the host (`test/moves/lane_primitives.jl` against `ordered_sum` on the host, bit for bit, 0 to
1000 terms; `test/gpu/warp_per_chain.jl` in a workgroup of 2, 4, 8 and 16 lanes through
`in_workgroup`, and a reversed sum fails it). The partial sums above `T` are exact zeros and the
host leaves their additions out, which keeps every bit.

The order depends on the position of a term, not on the particle it belongs to, so a sum over a
pruned partner list differs from the sum over the full list in the last bit where they agreed
before. An acceptance test flips with probability of that order per attempt; the golden records
did not move.

### Second round: the residual against the old `Reshape` copy

Quiet paired alternations on the L40S (one GPU job at a time, `nvidia-smi` showing no other process
at the start of each pass; the `Reshape`-only rows set `moves=resh`, so `Reshape` is the whole
step). The ratio is the rate of the variant over the rate of the base, median of the rounds.

| Cause | Evidence | Effect |
|---|---|---|
| Parallelism of the terms | a term per link has `m` (2 to 5) terms, so at 32 lanes `m` lanes work, and the old copy spreads the `m n` items over all lanes | `Reshape`-only 0.65 to 0.83 at 32 lanes; a term per item (`t = (i - 1) n + k`, the same order rule) gives 0.99 to 1.03 on contact and helium |
| Nested loop of the partial sums | `for v ... for i in v:V:n` with a `-Inf` test costs about 20 % on helium and worm; one strided loop `q[v] = f(v)` when `n <= V` removes it | 0.80 to 0.82 to 0.97 on helium |
| `once`, `share`, `attempt!` | the machinery with the pair sums disabled (base and variant) | 0.97 to 1.04, noise |
| Halving of the partials by the lanes | leader serial against lanes with barriers | within the spread |
| `-Inf` scan, barrier count, partial storage | removed or varied one at a time | within the spread |
| Bounds checks per item | hoisted to one `checkbounds` per call | 1 to 3 % |

Not resolved: `Reshape` on worm (cheap harmonic terms) stays at 0.80 to 0.90 of the base
`Reshape`-only rate with a term per item, and the full step at 0.95 to 0.96 at 4 and 32 lanes
(2 rounds, spread 0.95 to 0.97). An earlier variant of the same design (the pair term in a function
of its own, no host fold) reached 0.94 to 0.98 on worm, so the cost is in how the item body is
compiled into the loop and not in the split of a sum with a fixed order. Moving the body out of line,
or a 32-bit division of `t`, made it worse (0.79 to 0.85, and helium 0.43 to 0.81 at 32 lanes).
The pair sums themselves are not the limit: the item body does the work of the old per-item loop.

Host: with a term per item the host folds the item into the batched `pair_sum_trial!` (a sink that
stores `u - pairs[q, p, j]` as the partial sum of the item) and keeps `pair_trial` as it was; the
`@code_llvm` frame of `propose!(Reshape, s, Solo)` stays at one `gcframe` of 5 to 10 slots without
a `memcpy`. The `Reshape`-only rows against the base are 1.02 to 1.06 (2 to 7 alternations, spread
0.93 to 1.15, so not resolved at 1.5 %).

### Who needs `share`

`propose!(::Reshape)` stages the window, the bridge, its potential, the near list and the bead
terms in a `once` on the leading lane and reads the sizes (`m`, the number of near partners, the
slot of the window) from it on every lane through `share`. The review's objection was that it was
unsafe and unused. It is used by this move, it has a size guard (`NI <= 7 && NF <= 3`, an
`ArgumentError` otherwise, checked where the call is compiled), and its order against `lane_sum`
(a second sum after the first, the buffer of the partial sums free again) is a test in
`test/gpu/warp_per_chain.jl`.

### Where a sum runs, and what each lane writes

`Reshape` is the one move written against the primitives. The leading lane draws and stages the
window in a `once` (the window, the bridge, its potential, the near list, the bead terms), `share`
hands the window to every lane, and `reshape_pairs` sums the change of the pair action. When the
pair cache is active and `1 <= m * n <= MAX_PARTIALS`, `reshape_item_sum` makes each `(i, k)` pair
item a term (`t = (i - 1) * n + k`) so that up to `MAX_PARTIALS` items run on separate lanes on a
workgroup while the host folds each item through the sink of the batched `pair_sum_trial!` into
`ctx.partials` and halves them in the exact same order. Otherwise (uncached pairs or `m * n >
MAX_PARTIALS`) each link of the window is one term of `lane_sum(ctx, m)`: `pair_sum_trial!` of the
new link against all its partners less `cached_pair_sum` of the old one. The geometry buffers of
the host loop (`pair_rr`, `pair_rr_next`, `pair_sep`) are shared by the partners of one link, so
the lanes take the per-partner loop of the same function (`can_batch_geometry(ctx)` is false there),
giving the same bits as the host, which the host against lanes test checks.

Every write that two lanes could make at once, and who owns it:

| Shared write | Owner | Why no other lane writes it |
|---|---|---|
| `pair_trial[q, i, 1]`, the trial actions of link `i` | the lane that evaluates item `(i, k)` (or link `i` when `m * n > MAX_PARTIALS` or uncached) | distinct `(i, k)` items index distinct `(near[k], i)` entries, and distinct links index distinct columns |
| `bridge_a[:, i + 1]` read by the links `i` and `i + 1` | the leading lane (`once`), before the first barrier of `lane_sum` | the lanes only read it |
| `wg.partials[v]` | the lane `mod1(v, W)` | each lane writes its own partial sums; the leading lane reads them after the second barrier, and the first barrier of the next `lane_sum` follows its reads |
| `iscratch`, `fscratch` of `share` | the leading lane | written before the first barrier of `share`, read before its trailing barrier |
| configuration, plan, `once` writes | the leading lane | the other lanes skip them and meet at the barrier that ends the step |

The terms read `s.r`, `s.pairs`, the bridge and the near list, which the leading lane has written
before `share` and no lane changes before the barrier at the end of the step. The CPU backend runs
the lanes of a group one after the other, so a race cannot show there; the argument above is what
the device relies on, and its test is that the device results are bit-identical at 1, 4 and 32
lanes (a race on the partial sums or on `pair_trial` would change the bits).

A closure that captures the `System` and is passed to a call that stays out of line made the first
port 3 to 16 times slower on the device, and the closures of `reshape_pairs` are inlined on both
contexts. A variable assigned in a branch of the enclosing function and captured by a `do` block
made the SPIR-V compiler fail (`ensure_indexable` uses a boxed constant); the sums sit in the
helper `reshape_pairs`, which takes the window as arguments.

## Alternatives not adopted

- **A nominal lane count for `Solo`** (the host emulating `W` lanes): the host would pay the
  partial sums of a width it does not use.
- **An ordered fold, atomics, an exactly rounded sum**: serial on one lane, scheduler-dependent
  or several times the cost of a double.
- **Barriers per sum** (the first port): `log2(W) + 2` per sum and two per `once` made `Reshape`
  9 barriers per attempt at four lanes against 6 in the copy. A sum now costs two, and the
  measured cost of one extra barrier per step on the device is 0 to 1 % (variant v4 below).
- **A noinline sum on the leading lane** (the head of this ADR before the device runs): the
  closure of the terms captures the `System`, 560 bytes more stack per thread (5448 to 6008 B in
  the PTX of the worm kernel) and a call that the device does not inline; `Reshape` alone ran at
  0.06 to 0.31 of the base (jobs 1718460). Inlining it and keeping the leader-only sum recovers
  to 0.87 to 0.95 (v2); splitting the sum over the lanes adds 0.07 to 0.13 (f1 against f2).
- **A term per (link, partner) pair for the lanes, with the links summed in `once`** (built as a
  variant, `lane_for` over `m n` items into `pair_trial`, then each link summing its stored
  items): the same bits and no faster on the device (0.84 to 0.97 of the base against 0.89 to
  0.98 for links as terms at 4 and 32 lanes, jobs 1718501 and 1718560), and 8 to 22 % slower on
  the host `Reshape` rows (jobs 1718562, 1718532) because the host cannot batch the geometry of
  a link there. The term is a link; `lane_for` and the item functions are deleted.
- **Chunked terms** (each partial sum adds `T/V` consecutive terms): the order would depend on the
  lane count unless `V` is fixed; with `V` = the smallest power of two that holds `T`, one term
  per partial sum is the finest split and the one that lets every term run on its own lane.
## What was ported

`Reshape` is written once (`propose!(::Reshape, s, ::Lanes)`); its `attempt_wg!` copy is deleted.
Barriers per attempt at four lanes, interacting system: the copy 6, this form 2 per `lane_sum`
and 2 per `share` besides the broadcast of the move draw that every step begins with. Host and
workgroup take the same chain bit for bit at 1, 2 and 4 lanes (`test/gpu/warp_per_chain.jl`: four
systems, the last with windows of up to 10 links, whose sums use up to 16 partial sums; one lane is
the per-chain kernel on `Solo`).

### What the tests see

- The order of `lane_sum` on the host: `test/moves/lane_primitives.jl` against `ordered_sum`, for
  0 to 1000 terms (up to 64 partial sums) of mixed magnitude, bit for bit; a term of `-Inf` at the
  first and the last place; `share` is the identity.
- The order of `lane_sum` in a workgroup: `test/gpu/warp_per_chain.jl` runs `lane_sum` through
  `in_workgroup` at 2, 4, 8 and 16 lanes on terms of mixed size and sign, many counts including
  more than the partial sums of one lane and `-Inf` terms, and requires the bits of `ordered_sum`.
  A summation in reverse order fails 18 of its tests (checked as a mutant). The terms use
  operations that every device rounds alike (a product added to a term is contracted to an fma on
  a GPU and would differ in the last bit).
- The term count of a `Reshape` window: the log acceptance of 50 or more windows of helium in the
  primitive approximation against the change of the brute-force pair weight.
- Parity of the chain: host, one, two and four lanes agree to the bit (`test/gpu/warp_per_chain.jl`
  on the CPU backend; four systems, the last with windows of up to 10 links against 23 partners).
- Concurrency: the CPU backend runs the work items of a group one after the other, so a race
  cannot show there. The device checks are bit identity of whole chains at 1, 4 and 32 lanes
  (`parity.jl`, 8 of 8 seeds on every workload) and the `test/gpu` files with the CUDA backend in
  place of the CPU backend (below).
### Measured on the device

Paired rate of this version over the base, median of 6 alternations (the range in brackets), one
process per variant and round, the order rotated each round. L40S, 2048 chains, `fin` is
`6e61e62b` (its `src` and `ext` equal those of `3b30821e`):

| lanes | contact | grand canonical | helium | worm | job |
|---|---|---|---|---|---|
| 1 | 1.049 [0.998, 1.095] | 0.997 [0.936, 1.057] | 1.056 [1.010, 1.169] | 1.027 [0.998, 1.106] | 1718678 |
| 4 | 1.003 [0.916, 1.038] | 0.973 [0.941, 1.236] | 0.976 [0.782, 1.098] | 0.957 [0.937, 0.977] | 1718608 |
| 32 | 0.985 [0.669, 1.051] | 0.938 [0.919, 0.959] | 0.958 [0.944, 0.996] | 0.928 [0.911, 0.950] | 1718608 |
| 4, 2080 Ti | 0.965 [0.879, 1.024] | 0.968 [0.939, 1.002] | 0.963 [0.921, 1.021] | 0.948 [0.915, 1.039] | 1718658 |

The head of the first port was 0.87, 0.39, 0.85, 0.36 at 4 lanes and 0.70, 0.34, 0.71, 0.30 at
32 lanes on the L40S, and 0.91, 0.80, 0.88, 0.75 at 4 lanes on the 2080 Ti. The goal of this
version, at least the rate of the base at 4 and 32 lanes, is reached only for contact at 4 lanes. The
other cells are 2 to 7 % below at 4 lanes and 4 to 8 % below at 32 lanes. Concurrent jobs of the
cluster on the same node widen the ranges (an outlier round of 0.67 and of 1.24 is in the table).

What remains is not the sum: with the old `Reshape` restored in the head (`v1`) the device is at
0.97 to 1.02, the kernel with this form has 560 B more stack per thread (the closure of the
`System`) and five more calls than the base, and the barriers are the same in number. Splitting the sum
gains 5 to 13 % over the leader-only sum on the same code (`f1` against `f2`), and the old copy
is still ahead by 0 to 7 %. The cause of that last gap is not attributed. A term per
(link, partner) pair spread over all the lanes was built and is not faster (see the alternatives).

Results of the device against the host: the chains at 1, 4 and 32 lanes are bit-identical on
every workload (8 of 8 seeds, `parity.jl`, job 1718619), and the device matches the host to 2 ·
10⁻¹⁶ in relative energy and 0 to 8 seeds in bits (the device and the host round `sin`, `exp`
and fused multiply-adds differently, as they do for the base).

### Measured on the host

Paired median over 8 alternations in one job (`host6_1224192845_4166250`, `3b30821e`, against the
base `f8ee806d`, steps 2000, best of 5, order rotated):

| workload | Reshape, new / base | full sweep, new / base | full sweep, port of ADR 0136 before / base |
|---|---|---|---|
| contact | 1.003 | 1.004 | 1.005 |
| grand canonical | | 1.008 | 0.995 |
| helium | 1.025 | 1.010 | 1.006 |
| worm | 1.032 | 1.005 | 1.003 |

Every full-sweep row is within 1.5 %. The `Reshape` alone is 2.5 and 3.2 % slower than the base on
helium and worm (the port before this version: 1.008 and 1.013); the cause is not attributed. An
earlier form of this version with terms per (link, partner) pair, deleted, measured 1.009, 1.018
and 1.051 on `contact`, `helium` and `worm` in `host4_1224184800_4131559`.

### The cost of the first port on the host, and its cause

The first port missed the gate on the host (helium `Reshape` 1.03 to 1.08, grand canonical full
sweep 1.06 to 1.08). The term closure of `lane_sum(Solo(s), m) do i ... end` captured the 536-byte
`System` by value and `lane_sum` was not inlined, so every entry built a closure aggregate (a
536-byte `memcpy`) and a 66-slot GC frame, refused attempts included. `lane_sum` is `@inline` on
the host and the closure is optimised away; allocations are 0.

### Tests on the device

The `test/gpu` files with the CUDA backend in place of the CPU backend (`gputest.jl`, L40S, job
1718622): this version passes `worm_warp_multitry` 54, `extras` 29, `smoke` 47, `event_chain` 27,
`centroid_virial_and_gr` 39, `worm` 23 and `chains` 14. In `warp_per_chain`, 166 of 214 pass,
including the order of `lane_sum` in a workgroup of 2, 4, 8 and 16 lanes (52 of 52) and the
comparison of workgroup and host energies; the 48 failures are the comparison of the host
positions with the device positions bit for bit (`Reshape: host, one, two and four lanes take the
same chain`), which the device cannot satisfy (rounding of libm and fma, the same for the base).
The base on the same job: `warp_per_chain` 54 of 54, `worm_warp_multitry`, `extras` and `smoke`
pass, and `event_chain` and `centroid_virial_and_gr` end in `ERROR_ILLEGAL_INSTRUCTION` at the
`W = 4` workgroup of `EventChainDisplace` (not investigated).

### Packing chains in a block

A workgroup of 4 lanes is a block of 4 threads, one warp with 4 active lanes, and the SM holds at
most 24 blocks. The rate of the base, L40S (142 SMs, so 3408 resident blocks of 4 threads),
`paired/L05R_1718677`, n = 2, contact and helium (1 000 sweeps s⁻¹ of the chains together):

| chains | contact 1 lane | 4 lanes | 32 lanes | helium 1 lane | 4 lanes | 32 lanes |
|---|---|---|---|---|---|---|
| 512 | 0.046 | 1.47 | 2.84 | 0.114 | 5.33 | 7.10 |
| 2048 | 0.135 | 1.67 | 3.44 | 0.454 | 6.52 | 9.40 |
| 8192 | 0.482 | 2.14 | 3.40 | 1.59 | 4.35 | 9.20 |

At 32 lanes the rate is flat from 2048 chains (the device is full). At 4 lanes it still rises on
contact at 8192 chains and falls on helium (4.35 against 6.52 at 2048): 8192 blocks are 2.4 waves of
the 3408 that fit, and each block holds one warp of which 4 lanes work. Eight chains per
32-thread block would keep the same threads per chain, raise the resident chains per SM from 24
to 192, and give the 4-lane workgroup the warp that the 32-lane one has. This is not built and not
measured; the table shows only that 4-lane blocks are capped by the block count, not by the
threads.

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

- `once`, `share` and `lane_sum` exist on the host and in a workgroup, and `in_workgroup` runs a
  function in one; `Reshape` runs as one body in both. `Plan(s, ...)` and `refused(s, ...)` are
  gone: every move builds its plan with the context.
- `attempt!`, `step!` and `select_and_step!` take any `Lanes`; the `attempt_wg!` copies of the
  other moves stay until they are ported.
- A term closure of a sum must not capture the `System` through a call that stays out of line:
  check the frame of `propose!` in `code_llvm` on the host and the stack (`local_depot`) in the
  PTX of the kernel.
- A move that follows is written once, adds its sums through `lane_sum` with the terms that own
  their writes (the table above), and shows the gate (host rows within 1.5 %, the kernel at 1, 4
  and 32 lanes against the base on a device) before its copy is deleted.
- Tests that sum on a device use terms whose operations no device fuses or approximates.
