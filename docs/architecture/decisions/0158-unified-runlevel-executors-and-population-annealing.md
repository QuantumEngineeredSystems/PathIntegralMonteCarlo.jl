# 0158: Unified run-level executors and grand-canonical / tabulated population annealing

Status: accepted

## Context

The composition matrix (`test/helpers/matrix.jl`, `DECLARED_RUNLEVEL`) recorded four run-level debt items across issues #322 and #324 (item 11):

1. `anneal!` refused `GrandCanonical` systems and worm moves (`OpenClose`, `AdvanceRecede`, `Swap`).
2. `anneal!` and the run-level matrix refused interactions whose prepared propagator is tabulated for a single time step `τ` (`ContactInteraction`, `PairPotentialInteraction`), because `System` holds the prepared table for `β₀ / M` and `prepare_interaction` rejects a prepared table asked for another `τ`.
3. `anneal!` refused `CheckerboardEx`.
4. `Tempering` and adaptive `Tempering` refused `KernelEx` and `CheckerboardEx`, leaving `Tempering` restricted to `SerialEx`, `ThreadedEx`, and `MPIEx`.

At the same time, ADR 0156 introduced per-rung `RungSlot` packing in `Chains.setup` and general-coordinate DEO swaps (`deo_swap_pair!`, `TemperingState`, `tempering_loop!`) for `TemperingBatch`, and `CheckerboardEx` already runs on `Chains` via `sweep_checkerboard!`.

## Decision

**Grand-canonical and worm-move population annealing with exact Z-sector projection.** `anneal!` accepts `Canonical` and `GrandCanonical` systems with canonical or worm moves on every supported executor.

- Reweighting uses the exact extended-space finite-M importance log-weight ratio `pa_log_weight(s, τ_new, U_new)` (`cached_log_weight_ratio`, which `log_weight_ratio` and the batched swaps of `Tempering` evaluate too; derived in `docs/derivations.md` §37), which adds the chemical-potential term `(β_new - β_old) μ N` and, in `Sector.G`, the `(τ_old / τ_new)^(d/2)` scaling of the open-worm sector constant `C(n) = w (4πλ m̄ τ)^(-d/2) / (n M m̄)` alongside the `(τ_old / τ_new)^(d L_present / 2)` link normalisation of the `L_present = N M - g` present links.
- Resampling copies full configuration state `(r, next, prev, count, head, slice, gap, limit)` from each parent replica while preserving the child's observer stream state, then refreshes all caches for `(β_k, τ_k, U_k)`.
- When `OpenClose` is present and `thermalise_initial > 0`, the first half tunes move sizes and sector weights, a single common sector weight `w₀` is pooled across all `R` replicas (with settled status evaluated from the pooled cycle count), and the second half equilibrates at frozen `w₀` so every replica enters stage 1 from the same extended distribution `π_ext(β₀, w₀)`.
- Because extended-space reweighting estimates `Z_ext(β_k, w₀) / Z_ext(β_{k-1}, w₀)` rather than the physical Z-sector ratio `Ξ_M(β_k, μ) / Ξ_M(β_{k-1}, μ)`, an internal `SectorCounter` observable (`kernel_observable = true`) tracks the equilibrium Z-sector fraction `p_Z(k)` across the frozen-step equilibration sweeps of each stage. Setting `stage_log_Q[k] = log_Q_ext[k] + log(p_Z[k]) - log(p_Z[k-1])` gives exact telescoping: intermediate `p_Z(1..K-1)` cancel identically and `sum(stage_log_Q)` estimates `ln(Ξ_M(β_K, μ) / Ξ_M(β₀, μ))` (or `ln(Z_M(β_K) / Z_M(β₀))` for canonical worm runs). When no `OpenClose` move is present, `anneal!` uses `obs = ()` and takes the exact zero-overhead canonical path.

**Per-τ prepared interactions in `anneal!` via `interaction` keyword.** `anneal!` accepts an optional keyword `interaction::AbstractInteraction = first(r.systems).interaction`. When an unprepared interaction (`ContactInteraction`, `PairPotentialInteraction`, or a `ScaledInteraction` / `InteractionSum` containing one) is passed, `check_anneal` validates that `prepare_interaction(interaction, dim, β₀/M, λ, L)` matches `first(r.systems).interaction` via `same_model`, prepares and validates the concrete table vector `tables::Vector{U}` across all stages before mutating `r`, and updates each stage via `with_stage(s, β_k, τ_k, U_k)` (and `to_device(executor, U_k)` on device `KernelEx` backends). Passing a `ContactPropagator` or `PairPotentialPropagator` without `interaction` continues to throw `"was tabulated for"` as before.

**`anneal!` on `CheckerboardEx`.** `check_anneal` accepts `CheckerboardEx`, validating `check_checkerboard` across the schedule, and `anneal_replicas!` dispatches initial thermalisation and per-stage equilibration through `thermalise_replicas!` and `measure_replicas!`, supporting both `HostLoop` and `KernelAbstractions` backends with zero duplicated checkerboard code.

**`Tempering` and adaptive `Tempering` on `KernelEx` and `CheckerboardEx`.**
- On `SingleDeviceKernelEx`, `run_tempering_thermalise!` and `run_tempering_measure!` reuse `pack_setup`, `build_chains`, `TemperingState` (`L = 1`, `swap_key = ladder_key(t.seed)` matching `swap_stream`), and `tempering_loop!` directly, validating that all rungs share compatible static move parameters and writing back updated configurations, moves, swap statistics, swap counters, parity, round count, and observables. Adaptive `thermalise!(t; adapt = A)` and `write_state` / `read_state!` / `run_checkpointed!` work without modification.
- On `CheckerboardEx`, `run_tempering_thermalise!` and `run_tempering_measure!` share the extracted single-sweep checkerboard step (`cb_sweep_step_host!` / `cb_sweep_step_backend!`), `CheckerboardState` sized from the maximum cutoff and time step across rungs, and `deo_swap_host!` / `deo_swap_kernel!`. The batch is built with `keep_pair_cache = false` (empty `s.pairs`), because checkerboard passes do not update `s.pairs`; this ensures `deo_swap_pair!` always evaluates exact pair actions directly from `s.r` and avoids allocating unused `O(N² M)` device memory.

## Considered and not adopted

- **Storing the unprepared interaction specification inside `ContactPropagator` and `PairPotentialPropagator`.** `PairPotentialInteraction{P}` is parameterised by the pair potential type `P` (including array-bearing `TabulatedPairPotential`). Storing it inside `PairPotentialPropagator` would add a type parameter `P`, splitting Aziz and HardCore propagators into distinct types, breaking `test/trim/public_calls.jl` type sharing and complicating GPU `Adapt` and `RungSlot` packing. Passing `interaction` to `anneal!` matches `log_weight(s; τ, U)` and keeps prepared propagators lean, uniform table types.
- **Closing worms with `to_sector!(..., Sector.Z)` before each annealing reweighting step.** Stopping at the first hit of `Sector.Z` samples the hitting distribution proportional to incoming flux from `Sector.G`, not the equilibrium Z-sector distribution `π_Z`, biasing both resampling and `Δ(βΩ)`.
- **Discarding `Sector.G` replicas during resampling.** Giving open worms weight zero discards roughly half the population at every stage, introduces a factor `p_Z(β_{k-1})` per stage that does not cancel, and risks total extinction when `R` is small.
- **Host-side chunk loop for `Tempering` on `CheckerboardEx`.** Rebuilding `Chains` and `CheckerboardState` every `swap_every` sweeps would discard the `CB_TUNE_WINDOW = 64` step-tuning window whenever `swap_every` is small, misalign `sw % every == 0` when `every` does not divide `swap_every`, and cause excessive host-device transfers on GPU backends.

## Consequences

- All four run-level driver debt rows are removed from `DECLARED_RUNLEVEL` in `test/helpers/matrix.jl`. The only remaining rows in `DECLARED_RUNLEVEL` are the underlying `CheckerboardEx` constraints (`GrandCanonical`, non-`Primitive` actions, and infinite-range interactions), shared with `DECLARED_EXECUTORS`.
- `anneal!` supports `Canonical` and `GrandCanonical` ensembles, canonical and worm moves, per-τ tabulated pair propagators, and `SerialEx`, `ThreadedEx`, `KernelEx` (`HostLoop` and `KernelAbstractions` backends), and `CheckerboardEx` (`HostLoop` and `KernelAbstractions` backends).
- `Tempering`, adaptive `Tempering`, and checkpointed `Tempering` run on `SerialEx`, `ThreadedEx`, `MPIEx`, `KernelEx` (`HostLoop` and `KernelAbstractions` backends), and `CheckerboardEx` (`HostLoop` and `KernelAbstractions` backends).
- Canonical non-worm `anneal!` and `SerialEx`/`ThreadedEx` `Tempering` keep identical random-draw order, golden results, and warm throughput.
