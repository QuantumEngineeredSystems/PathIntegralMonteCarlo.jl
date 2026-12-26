# 0143: An opt-in tempering schedule from the rejection rates, with round-trip diagnostics

Status: accepted

## Context

`Tempering` (ADR 0089, 0101) and `TemperingBatch` (ADR 0092) ladders were set by hand, and a poor ladder has a bottleneck pair that rejects almost every swap, so the round trips that make non-reversible tempering worthwhile stop. For the DEO schedule the round trip rate is 1 / (2 + 2 Σ r_i / (1 - r_i)) with r_i the rejection rates of the adjacent pairs, and it is largest when they are equal (Syed et al., arXiv:1905.02939; derivation in docs/derivations.md §21). The rejection rates are what a swap already computes. The package has ladders in β, in an interaction strength (`ScaledInteraction`), in a potential depth and in μ, and the batched device ladder in β. #324 item 4.

## Decision

**The schedule is opt-in and says what it optimises.** `thermalise!(...; adapt = A)` moves the interior points to equal rejection rates. The default `adapt = 0` leaves the points where the user put them and changes nothing. The schedule maximises the DEO round trip rate, and that rate assumes the rung at the end of the ladder draws independent exact samples between swap rounds. A PIMC rung is a Markov chain, so its hot end does not, and the round trips need not limit the error of the cold rung. @@TABLE@@ The docstring of `thermalise!`, §21 and this record state the assumption. What a user should minimise is the cost of the cold rung (#387, open); until that is settled the schedule is a tool to compare against equal spacing, not a default.

**One schedule map, independent of the coordinate.** `adapted_ladder(points, rejection)` (public) moves the interior points to equal rejection rates by inverting the cumulative barrier Λ_k = Σ_{i<k} r_i, interpolated linearly in the coordinate it is given (a ladder in β and in ln β give different iterates and one fixed point). It reads only the points and the rates, validates at the boundary (finite, strictly monotone points, rates in [0, 1]), and serves every ladder coordinate and both executors. The rates are `1 - mean(min(1, e^Δ))` over the attempts of each pair, which swaps already evaluate: no draw is added or reordered, so a run without adaptation is bit-identical to before.

**A ladder is a rung constructor and the end points.** `Tempering(build, moves, points; seed)` takes `build(x, seed) -> System` and the K coordinates; the first and last points and K are the user's. `build` is the user's own `System` call, so a coordinate is whatever that call takes (β, a coupling in `ScaledInteraction`, a depth, μ), with no per-coordinate code in the package. A ladder of given systems (`Tempering(systems, moves)`) carries a `FixedRungs` and refuses `adapt` and `ladder_points`; one built from a constructor carries `BuiltRungs(build, points, seed)`. Absence of a coordinate is the type, not an empty field. `seed` is the seed of the ladder in both forms and is optional in both (a built ladder defaults to 0, a ladder of systems to the seeds of its systems). `TemperingBatch` adapts its β ladder the same way.

**One adaptation for both ladders.** `SwapStatistics` holds the counts, the acceptance probabilities, the direction labels, the names of the configurations and the round trips of K rungs and L side-by-side ladders (L = 1 for `Tempering`), and `record_swap!` is the one function that records a swap, called by the host swap round and by the device kernel. The accumulation, the reset, the diagnostics, `thermalise_adapting!` (the stage loop) and `adapt_ladder!` (public) are written once for `AbstractLadder`. The two ladders supply only `rebuilt_rungs` (how a rung is built at a new coordinate: `build` on the host, `reseeded` on the batch, which has no constructor), `install_rungs!` and the stage runner (host executors against the device loop). Every rebuilt rung keeps one thing from the rung it replaces, by one function `carry_over!`: the configuration (`copy_configuration!`, which refreshes the caches), the generator state and the sampling interval; the tuned move sizes live in the ladder's move tuples and are not touched. `adapt_ladder!` builds and checks every rung before it installs any, so a failure leaves the ladder as it was. What stays executor-specific: the swap itself (the host ladder swaps `System` objects with its `Xoshiro`, the batch swaps chains with Philox counters that adaptation does not reset), and `MPIEx`, whose ranks each own one rung and keep their direction labels per rank (distributed memory), so it carries its own end-of-round bookkeeping and refuses `adapt` (#375).

**Adaptation is in `thermalise!` only and the API enforces it.** `adapt = A` runs A stages of doubling length in the first half of the steps, each ended by `adapt_ladder!`, and the second half on the final ladder, which leaves the diagnostics of the ladder that `measure!` uses. `measure!` sets a frozen flag, and `adapt_ladder!` and `thermalise!(...; adapt > 0)` after it throw. The reason is in §21: a chain whose kernel depends on its own earlier samples has no stationary distribution π.

**Diagnostics are functions of the ladder, over the period since the last move of the points.** The counts, the direction labels and the names of the configurations are all reset with each move, so that `swap_rates`, `rejection_rates`, `round_trips`, `replica_round_trips` (per configuration, named by the rung it sat on when the period began) and `round_trip_rate` describe the ladder as it is. The Philox counters of the batch are not reset. A round trip is credited at swap time to the configuration, not to the rung.

**The public surface, each name against "export only what a user types".**
- Exported, read by a user to judge a run: `swap_rates`, `rejection_rates`, `communication_barrier`, `round_trips`, `replica_round_trips`, `round_trip_rate`, `ladder_points` (the adapted result the user reuses; renamed from `ladder`, which collided with the locals of every caller).
- `public`, not exported: `adapted_ladder` (the extension and testing interface of the schedule), `adapt_ladder!` (the one writer of the points, called by `thermalise!`, needed by tests of the rebuild), `predicted_round_trip_rate` (a comparison for the ladder's developer, not something a user types to run a simulation), `swap_rounds` and `swap_attempts` (the period and the counts that the other diagnostics divide by).

## Not adopted

- **Making the schedule the default.** The cases below show it can cost more than it saves.
- **A per-coordinate retuner** (`with_temperature`-style views for β, scale, depth, μ). Each coordinate needs its caches refreshed differently, and the set is open. The rung constructor gives all of them with the checks of `System`.
- **Adapting during `measure!`** with the samples kept. Not a Markov chain on π.
- **Counting accepted swaps for the rates.** Higher variance at no saving, and `swap_rates` keeps them.
- **A monotone cubic interpolation of Λ** (the paper's choice). Equal rates are a fixed point of the linear map too, and the doubling stages converge it.
- **Cheaper swaps** (the second half of #324 item 4): #374.

## Consequences

- An adapted ladder replaces the `System` objects of its interior rungs: `t[i]` and observables are read after `thermalise!`.
- `Tempering` and `TemperingBatch` have no checkpoint support, so a frozen adapted ladder (the points, the swap generator, the diagnostics) is not persisted and a restart adapts again: #386.
- `MPIEx` runs a ladder and its diagnostics are tested on four ranks (`test/system/mpi_ext.jl`), but it does not adapt (#375). `TemperingBatch` adapts β only, the one coordinate it has, on the host loop and the KernelAbstractions backends through the same swap code; other coordinates on the device are #376.
- `build` errors for an interior coordinate (box too small, an interaction prepared for another τ) surface from `thermalise!` and leave the ladder unchanged; the end points are checked at construction.
- The schedule for the cold-rung efficiency, its objective and the choice of the hot end and K are #387.
