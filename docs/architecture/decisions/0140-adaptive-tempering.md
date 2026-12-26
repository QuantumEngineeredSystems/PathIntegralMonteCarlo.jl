# 0140: An adaptive tempering schedule from the rejection rates, with round-trip diagnostics

Status: accepted

## Context

`Tempering` (ADR 0089, 0101) and `TemperingBatch` (ADR 0092) ladders were set by hand, and a poor ladder has a bottleneck pair that rejects almost every swap, so the round trips that make non-reversible tempering worthwhile stop. For the DEO schedule the round trip rate is 1 / (2 + 2 Σ r_i / (1 - r_i)) with r_i the rejection rates of the adjacent pairs, and it is largest when they are equal (Syed et al., arXiv:1905.02939, re-read for this record; derivation in docs/derivations.md §21). The rejection rates are what a swap already computes. The package has ladders in β, in an interaction strength (`ScaledInteraction`), in a potential depth and in μ, and the batched device ladder in β. #324 item 4.

## Decision

**One schedule map, independent of the coordinate.** `adapted_ladder(ladder, rejection)` (public) moves the interior points to equal rejection rates by inverting the cumulative barrier Λ_k = Σ_{i<k} r_i, interpolated linearly. It reads only the points and the rates, so it serves every ladder coordinate and both executors. The rates are `1 - mean(min(1, e^Δ))` over the attempts of each pair, which swaps already evaluate: no draw is added or reordered, so a run without adaptation is bit-identical to before.

**A ladder is a rung constructor and the end points.** `Tempering(build, moves, ladder; seed)` takes `build(x, seed) -> System` and the K coordinates. The first and last points and K are the user's; `thermalise!(t; adapt = A)` moves the interior. `build` is the user's own `System` call, so a coordinate is whatever that call takes (β, a coupling in `ScaledInteraction`, a trap or lattice depth, μ), with no per-coordinate code in the package. `build` is a type parameter of `Tempering`, not an abstract field. A ladder of given systems (`Tempering(systems, moves)`) has `FixedRungs` for its builder and refuses `adapt`. `TemperingBatch` adapts its β ladder the same way, with the interior chains rebuilt at the new β by `reseeded`.

**Adaptation is in `thermalise!` only and the API enforces it.** `adapt = A` runs A stages of doubling length in the first half of the steps, each ended by `adapt_ladder!` (the one writer of the points), and the second half on the final ladder. `measure!` sets a frozen flag and `thermalise!(...; adapt > 0)` after it throws. The reason is in §21: a chain whose kernel depends on its own earlier samples has no stationary distribution π.

**Diagnostics are functions of the ladder.** `rejection_rates`, `communication_barrier` (Σ r_i), `round_trips` and `replica_round_trips` (per configuration, tracked by a walker index swapped with the direction label), `round_trip_rate` (per swap round, per ladder for the batch), `predicted_round_trip_rate`, `ladder`, all exported and defined for both types. They describe the ladder as it is now, since construction or since the last move of the points (the statistics are zeroed with each move, and the Philox swap counters of the batch are not).

## Not adopted

- **A per-coordinate retuner** (`with_temperature`-style views for β, scale, depth, μ). Each coordinate needs its caches refreshed differently, and the set is open. The rung constructor gives all of them with the checks of `System`.
- **Adapting during `measure!`** with the samples kept. Not a Markov chain on π.
- **Counting accepted swaps for the rates.** Higher variance at no saving, and `swap_rates` keeps them.
- **A monotone cubic interpolation of Λ** (the paper's choice). Equal rates are a fixed point of the linear map too, and the doubling stages converge it. A change of the interpolation changes no interface.
- **Cheaper swaps** (the second half of #324 item 4): not done, owned by #374.

## Consequences

- An adapted ladder replaces the `System` objects of its interior rungs: `t[i]` and observables are read after `thermalise!`.
- `MPIEx` runs a ladder but does not adapt it (each rank owns one rung); its extension carries the new diagnostics, untested (#375). `TemperingBatch` adapts β only, the one coordinate it has, on the host loop and the KernelAbstractions backends through the same swap code; other coordinates on the device are #376.
- `build` errors for an interior coordinate (box too small, an interaction prepared for another τ) surface from `thermalise!`; the end points are checked at construction.
