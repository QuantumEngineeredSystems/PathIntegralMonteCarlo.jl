# 0143: An opt-in tempering schedule from the rejection rates, with round-trip diagnostics

Status: accepted

## Context

`Tempering` (ADR 0089, 0101) and `TemperingBatch` (ADR 0092) ladders were set by hand, and a poor ladder has a bottleneck pair that rejects almost every swap, so the round trips that make non-reversible tempering worthwhile stop. For the DEO schedule the round trip rate is 1 / (2 + 2 Σ r_i / (1 - r_i)) with r_i the rejection rates of the adjacent pairs, and it is largest when they are equal (Syed et al., arXiv:1905.02939; derivation in docs/derivations.md §21). The rejection rates are what a swap already computes. The package has ladders in β, in an interaction strength (`ScaledInteraction`), in a potential depth and in μ, and the batched device ladder in β. #324 item 4.

## Decision

**The schedule is opt-in and says what it optimises.** `thermalise!(...; adapt = A)` moves the interior points to equal rejection rates. The default `adapt = 0` leaves the points where the user put them and changes nothing. The schedule maximises the DEO round trip rate, and that rate assumes the rung at the end of the ladder draws independent exact samples between swap rounds. A PIMC rung is a Markov chain, so its hot end does not, and the round trips need not limit the error of the cold rung. 

Measured (`julia --project=test benchmark/tempering_ladder.jl cold 32 T M`, one particle in `StandingWaves([V0 => [π], 2.0 => [π/4]])`, L = 4, M = 32, 32 seeds, T thermalisation and M measurement steps, K rungs with fixed end points, error σ the scatter of the cold-rung energy over seeds, cost σ²·wall of thermalisation plus measurement in units of 10⁻³ (energy² · s); the scatter of a σ² from 32 seeds is about 25 %):

| ladder (hand-set) | T, M | σ²·wall hand-set | σ²·wall adapted | adapted / hand-set | round trips hand-set → adapted |
|---|---|---|---|---|---|
| depth V0 0 to 40, K = 8, equal | 8k, 40k | 1.9 | 2.5 | 1.33 | 256 → 245 |
| | 40k, 100k | 1.6 | 2.2 | 1.32 | 767 → 682 |
| | 40k, 400k | 1.95 | 1.5 | 0.77 | 2417 → 2381 |
| β 0.1 to 1, K = 6, equal | 8k, 40k | 10.8 | 3.9 | 0.36 | 4.5 → 63 |
| | 40k, 100k | 14.0 | 3.2 | 0.23 | 21 → 180 |
| | 40k, 400k | 9.6 | 3.8 | 0.40 | 73 → 637 |
| β 0.05 to 2, K = 10, equal | 8k, 40k | 25.5 | 12.3 | 0.48 | 0 → 40 |
| | 40k, 100k | 21.9 | 6.5 | 0.30 | 0 → 116 |
| | 40k, 400k | 24.8 | 5.4 | 0.22 | 0 → 430 |
| β 0.05 to 2, K = 10, geometric | 8k, 40k | 46.1 | 136 | 2.94 | 43 → 39 |
| | 40k, 100k | 26.5 | 129 | 4.87 | 139 → 120 |
| | 40k, 400k | 7.8 | 53.1 | 6.81 | 447 → 436 |

The depth ladder range (V0 from 0 to 40 at β = 1) and the fourth, geometric case are choices of this record, the budgets are not the review's, and the loss of a factor eight that the review measured on the equally spaced β 0.05 to 2 ladder did not reproduce here: the schedule gained a factor two to five there, because the equal ladder has a bottleneck pair and makes no full round trip. What did reproduce is a loss. Started from the geometric ladder, which already makes 40 to 450 round trips, the schedule makes no more round trips and the cost is three to seven times worse, although its final ladder (β = 0.05, 0.07, 0.10, 0.14, 0.20, 0.30, 0.46, 0.70, 1.13, 2.0 at the longest budget) is within about 10 % of the geometric one in every rung. That small a move in the rung placement cannot account for it by the round trips, which are the same, so the cost of the cold rung is set by something the rejection rates do not measure, and we do not know what. The schedule gains where the hand-set ladder is poor (no round trips), is neutral or loses where it is not, and the rates it equalises do not tell the cases apart. This is the open question of #387.

 The docstring of `thermalise!`, §21 and this record state the assumption. What a user should minimise is the cost of the cold rung (#387, open); until that is settled the schedule is a tool to compare against equal spacing, not a default.

**One schedule map, independent of the coordinate.** `adapted_ladder(points, rejection)` (public) moves the interior points to equal rejection rates by inverting the cumulative barrier Λ_k = Σ_{i<k} r_i, interpolated linearly in the coordinate it is given (a ladder in β and in ln β give different iterates and one fixed point). It reads only the points and the rates, validates at the boundary (finite, strictly monotone points, rates in [0, 1]), and serves every ladder coordinate and both executors. The rates are `1 - mean(min(1, e^Δ))` over the attempts of each pair, which swaps already evaluate: no draw is added or reordered, so a run without adaptation is bit-identical to before.

**A ladder is a rung constructor and the end points.** `Tempering(build, moves, points; seed)` takes `build(x, seed) -> System` and the K coordinates; the first and last points and K are the user's. `build` is the user's own `System` call, so a coordinate is whatever that call takes (β, a coupling in `ScaledInteraction`, a depth, μ), with no per-coordinate code in the package. A ladder of given systems (`Tempering(systems, moves)`) carries a `FixedRungs` and refuses `adapt` and `ladder_points`; one built from a constructor carries `BuiltRungs(build, points, seed)`. Absence of a coordinate is the type, not an empty field. `seed` is the seed of the ladder in both forms and is optional in both (a built ladder defaults to 0, a ladder of systems to the seeds of its systems). `TemperingBatch` adapts its β ladder the same way.

**One adaptation for both ladders.** `SwapStatistics` holds the counts, the acceptance probabilities, the direction labels, the names of the configurations and the round trips of K rungs and L side-by-side ladders (L = 1 for `Tempering`), and `record_swap!` is the one function that records a swap, called by the host swap round and by the device kernel. The accumulation, the reset, the diagnostics, `thermalise_adapting!` (the stage loop) and `adapt_ladder!` (public) are written once for `AbstractLadder`. The two ladders supply only `rebuilt_rungs` (how a rung is built at a new coordinate: `build` on the host, `reseeded` on the batch, which has no constructor), `install_rungs!` and the stage runner (host executors against the device loop). Every rebuilt rung keeps two things from the rung it replaces, by one function `carry_over!`: the configuration (`copy_configuration!`, which refreshes the caches) and the generator state (the sampling interval is not carried: a ladder's own thermalisation never tunes it and `measure!` of a ladder takes `every` explicitly); the tuned move sizes live in the ladder's move tuples and are not touched. `adapt_ladder!` builds and checks every rung before it installs any, so a failure leaves the ladder as it was. What stays executor-specific: the swap itself (the host ladder swaps `System` objects, the batch swaps chains; both draw from Philox counters that adaptation does not reset). `MPIEx` records its swaps through the same `record_swap!` and sums the statistics over the ranks at the end of each call (ADR 0150), so every rank adapts to the same points and rebuilds every interior rung, and an adapted ladder under `MPIEx` is the `SerialEx` one to the bit (#375).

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
- `Tempering` and `TemperingBatch` are checkpointed whole by `write_state`, `read_state!` and `run_checkpointed!` (the points, the frozen flag, the swap counters and parity, the diagnostics), and a restart of a frozen ladder does not adapt again (#386).
- `MPIEx` runs and adapts a ladder; `test/system/mpi_ext.jl` compares the adapted ladder, its diagnostics and its estimates with `SerialEx` to the bit on 4, 2 and 1 ranks (#375). `TemperingBatch` adapts β only, the one coordinate it has, on the host loop and the KernelAbstractions backends through the same swap code; other coordinates on the device are #376.
- `build` errors for an interior coordinate (box too small, an interaction prepared for another τ) surface from `thermalise!` and leave the ladder unchanged; the end points are checked at construction.
- The schedule for the cold-rung efficiency, its objective and the choice of the hot end and K are #387.
