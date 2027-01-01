# 0136. Lane primitives: one move body for the host and the workgroup

Date: 2026-12-24
Status: Proposed
Related: ADR 0103, ADR 0106, ADR 0122, ADR 0128, ADR 0134

## Context

A move runs on one thread (the host, and the kernel of a chain at one lane) or in a workgroup
whose lanes split its pair sums. With one body per context, every change of a move has to be made
twice, and the two add a pair sum in different orders, so their chains agree in energies to a
relative 10⁻¹² and not in bits. One body needs an answer to three questions: which calls differ
between the contexts, in which order a sum adds its terms so that every context returns the same
bits, and what each context pays for it.

## Decision

A context is a subtype of `Lanes`: `Solo(s)` is the host, `WorkgroupScratch` of the
KernelAbstractions extension is a workgroup of at least two lanes. `step!`, `select_and_step!`,
`attempt!` and `propose!` take it. `Solo` borrows `Workspace.lane_partials` (64 floats of the
system) for its sums. The primitives are `public`:

| Call | Meaning |
|---|---|
| `once(f, ctx, init)`, `once(f, ctx)` | `f()` on the leading lane (lane 1), without a barrier; the first form returns its value there and `init`, which fixes the type, on the others |
| `share(ctx, (ints, floats))` | the value of the leading lane on every lane; two barriers on a workgroup, the identity on the host |
| `lane_sum(f, ctx, n)` | the sum of `f(i)` over `1:n` in the fixed order below, its terms spread over the lanes, returned on the leading lane; two barriers |
| `lane_logsumexp!(ctx, lw, n)`, `lane_logsumexp(ctx, lw, n)` | the maximum of `lw[1:n]` and the sum of the weights relative to it, added in the order of `lane_sum`, the first form leaving the weights in `lw`; on the leading lane |
| `in_workgroup(f, executor; lanes)` | runs `f(ctx)` on every lane of one workgroup and returns the value of the leading lane, which makes the primitives testable |

`once` is the single-lane region: draws, writes of the configuration, the staging of a proposal.
All draws are in it, so a chain takes the same draws in the same order in every context (ADR 0128).
It has no barrier of its own on either side, so it must not write what another lane may still read,
and it must not call a collective primitive, whose barriers the other lanes would not reach.
`share` hands what the lanes need to all of them, with a second barrier so that a following `share`
cannot overwrite the scratch before every lane has read it. `lane_sum` is collective: every lane
calls it with the same count, and a term must not call a collective primitive itself: a nested sum
would overwrite the partial sums of the outer one. The contract forbids it and nothing checks it,
because a flag in the scratch would cost two writes per sum and stay set after an exception. The plan of a lane that is not leading is a placeholder, and
`attempt!` decides and finishes the proposal in one `once`. A workgroup plan has stamp 0: the check
that a plan is current belongs to the public `accept!` and `reject!` of the host.

At `lanes_per_chain = 1` the kernel of a chain runs with `Solo`, so the workgroup methods have no
one-lane branch.

### The fixed order of `lane_sum`

For `T` terms let `V` be the smallest power of two with `V ≥ T`, capped at 64. Term `t` goes to the
partial sum `mod1(t, V)`, in increasing `t`, and the partial sums are halved,
`q[v] += q[v + k]` for `k = V/2, …, 1`. The order depends on `T` alone. In a workgroup of `W` lanes
the partial sum `v` belongs to the lane `mod1(v, W)` and the leading lane halves. Up to 64 terms
every term has a partial sum of its own and can run on a lane of its own. A term of `-Inf` makes the
sum `-Inf` whatever the other terms are, `+Inf` included; whether those are evaluated is open.

The order counts positions and not particles, so a sum over a pruned partner list can differ from
the sum over all particles in the last bit.

### The set for the other moves and the observables

A body that is still written per context needs these primitives besides those above, and no
others. Each comes in with its first user.

| Call | Meaning | Used by |
|---|---|---|
| `lane_argmin(f, ctx, n)` | the smallest `(distance, key)`, ties to the smaller key, on every lane | `EventChainDisplace` |
| `lane_for(f, ctx, n)` | `f(i)` for every `i`, each writing only what belongs to `i` | `EventChainDisplace`, observables |
| `lane_hist!(fill!, flush!, ctx, nbins)` | integer histogram of the items of all lanes | pair observables |
| `lane_barrier(ctx)` | a barrier alone, for the writes of a `once` that the next read needs | observables |

`Displace` needs none of them. `MultiTryDisplace` evaluates its
trials one after the other, each with sums over beads and partners that all lanes share; a sum
within a trial that is itself a term of a sum over trials would be nested.

### `Reshape`, `Swap` and `Permute`

The leading lane stages the window, its bridge, its external potential and forces, the near list and
the bead terms in a `once`; `share` hands out the window, and `window_pair_delta` sums the change
of the pair action. A term is an item `(link, partner)`, at any number of items, so that a window of
few links occupies every lane. With the pair cache it is the new action less the cached one. Without
it the new and the old actions are separate terms, the new ones first. The lanes evaluate the terms
one by one, because the geometry buffers of a system serve one link at a time; the host evaluates a
link at once from the batched geometry and adds each item to its partial sum through the sink of
`pair_sum_trial!`.

`Swap` uses the same sum. `Permute` takes it once for each of the two exchanged chains, which skips
the other one, and the leading lane adds the actions between the two. Both first draw a partner: the
leading lane collects the candidates and their weights, the lanes normalise them
(`lane_logsumexp!`), the leading lane draws and puts the weights of the reverse move in their place,
and the lanes add those. `DelayedAcceptance` takes the same steps on one thread.

### `OpenClose` and `AdvanceRecede`

Each update of a worm places links where none are, or removes present ones, never both. The leading
lane draws and stages the update and hands out the sign, the first link and the count of the links,
with the rest of the log ratio. Placed links take the sum of `Reshape` without its old actions
(`window_pair_sum`); removed ones are read from the pair cache, or evaluated against the near list of
each of the at most two worldlines that the window meets. An update commits a change of the sector,
which every lane reads when the step begins, to see whether the move applies. The barriers of
`share` lie between that read and the commit, so every proposal passes them, also a refused one and
one of a system without an interaction.

In a workgroup the other moves keep bodies of their own.

Writes that two lanes could make at once, and their owners:

| Write | Owner |
|---|---|
| `pair_trial[q, i, slot]` | the lane that evaluates the item; distinct terms write distinct entries |
| `partials[v]` | the lane `mod1(v, W)`; the leading lane reads it after the second barrier, and the first barrier of the next sum follows that read |
| `logweights[k]` in `lane_logsumexp!` | the lane that adds term `k` |
| `iscratch`, `fscratch` | the leading lane, before the first barrier of `share`; read before the second |
| everything written in a `once` | the leading lane; the others read it after the next barrier |

The CPU backend runs the lanes of a group one after the other, so a race cannot show there: this
table is the argument, and bit identity of the chains at several lane counts on a device is its test.

## Cost

Rate relative to a workgroup body written for `Reshape` alone, on an L40S with 2048 chains
(median of six paired alternations; below 1 is slower):

| lanes | contact | grand canonical | helium | worm |
|---|---|---|---|---|
| 1 | 1.05 | 1.00 | 1.06 | 1.03 |
| 4 | 1.00 | 0.97 | 0.98 | 0.96 |
| 32 | 0.99 | 0.94 | 0.96 | 0.93 |

The device pays up to 7 % for the single body. The cause of the rest is not attributed: the count
of barriers is the same, and the closure of the terms adds 560 bytes of stack per thread. The
measurement was made with cubic periodic cells and with a link as the term of the sums that have no
cached pairs or more than 64 items.

On the host the fixed order has a price where the pair sum is most of a move: the terms go to the partial
sums and are halved, where a running sum would do. Time of a step relative to a worm move that adds its terms
one after the other (seven workloads of 4 to 20 particles, median of seven alternations):

| Steps | Relative time |
|---|---|
| `OpenClose` alone | 1.00 to 1.13 |
| `AdvanceRecede` alone | 1.00 to 1.17 |
| all moves of the workload | 1.00 to 1.03 |

With a running sum in the same code the loss is gone to within 1 % for the full set of moves, and without an
interaction there is none. The price is accepted: with it the host and the lanes of a workgroup take the same chain
to the bit, which is how the one body is tested.

## Alternatives not adopted

- **Adding the terms on the leading lane only**: 5 to 13 % slower on the device than splitting them.
- **A sum that is not inlined**: the closure of the terms captures the `System`, and `Reshape` alone
  falls to 0.06 to 0.31 of the rate on the device. `lane_sum` is `@inline` in both contexts.
- **A link as the term at every size**: a window has two to five links, so at 32 lanes most lanes
  are idle and `Reshape` alone runs at 0.65 to 0.83 of the rate.
- **Blocks of consecutive terms per lane**: the order would depend on the number of lanes.
- **An ordered fold, atomics or an exactly rounded sum**: serial on one lane, dependent on the
  scheduler, or several times the cost of a double.
- **A nominal lane count for the host**: the host would pay for partial sums it does not use.

## Consequences

- A term function reads what the leading lane staged and writes only what belongs to its term.
- A closure of terms is passed only to calls that are inlined, and it captures no variable that is
  assigned in a branch: such a variable is boxed, which the device compilers refuse.
- Host and workgroup chains of `Reshape`, `Swap`, `Permute`, `OpenClose` and `AdvanceRecede` agree to
  the bit on the CPU backend, which `test/gpu/lane_parity.jl` checks for rectangular and mixed
  periodic and open cells, bead terms, coupled forces, hard cores with spilled worldlines, both
  ensembles, and with and without the pair cache. Anisotropic tables are not in it. A device rounds `exp`,
  `sin` and fused multiply-adds differently from the host, so there the energies agree and the bits
  need not.
