# 0156: General-coordinate TemperingBatch and per-rung setup in Chains

Status: accepted

## Context

`TemperingBatch` (ADR 0092) ran `L` independent parallel-tempering ladders of `K` rungs side by side in a single `Chains` batch, with per-chain `β` and `τ` vectors in `Chains.setup`. The potential, interaction, action, and ensemble were shared across every chain of the batch, and `check_tempering_setup` required a canonical closed system with `(Displace, Reshape, Permute)` and an interaction valid at every `β_k / M`.

As a result, four classes of device-side tempering ladders could not be opened on `TemperingBatch` even though host `Tempering` supported all of them through its rung constructor `Tempering(build, moves, points; seed)` (ADR 0143, issue #376):

1. Inverse-temperature ladders with a tabulated pair propagator prepared for one time step (`ContactInteraction`, `PairPotentialInteraction`).
2. Interaction-strength ladders (`HarmonicInteraction(κ)`, `ScaledInteraction(U, α)`).
3. External-potential-depth ladders (`HarmonicTrap(k)`, `OpticalLattice(V0, ...)`, `StandingWaves`).
4. Grand-canonical chemical-potential ladders (`GrandCanonical(μ)` with worm moves).

The adaptive schedule (`adapted_ladder`, `thermalise_adapting!`) and the checkpoint format (version 8, ADR 0091) were already coordinate-free.

## Decision

**Matching rung constructor for `TemperingBatch`.** `TemperingBatch` gains a third type parameter `R` (`BetaRungs` for the existing template-system `TemperingBatch(s, moves, betas; ladders)` form, `BuiltRungs{B}` for the new `TemperingBatch(build, moves, points; ladders, seed)` form), mirroring `Tempering{S, M, R}`. In the built form, `build(x, seed)` is called once per rung `k in 1:K`, validated for concrete type identity, shared `(dim, M, L, λ, capacity, cache_pairs)`, and consistent array shapes across rungs, and replicated across ladders `l = 2:L` via `reseeded` so immutable setup tables are never rebuilt per ladder. `rebuilt_rungs` during `adapt_ladder!` follows the same rule: `build` runs once per interior rung and validates every rung before any is installed.

**Grand-canonical and worm support across both forms.** `check_tempering_moves` accepts every batchable move (`is_batchable_move`, the same set `Replicas` accepts on `KernelEx`), `run_tempering!` calls `resume_all!` and `settle_all!` for `OpenClose` sector-weight tuning during `thermalise!`, and `check_tempering_observables` checks `check_tuned_all` across all `L * K` chains before `measure!`. The composition-matrix debt row refusing `TemperingBatch` on `GrandCanonical` is removed.

**Per-rung model storage in `Chains.setup` without `Union` types or device heap pointers.** A `Chains` batch for `Replicas` keeps plain values in `setup` (`chain_entry(x, c) = x`, zero overhead). A `BetaRungs` batch keeps per-chain `β` and `τ` vectors and shared model values, preserving bit-identical code generation and warm runtime on the existing β-ladder path. A `BuiltRungs` batch packs each non-singleton field of `setup` (`β`, `τ`, `potential`, `interaction`, `action`, `ensemble`) over the `K` rungs (not `L * K` chains) into `RungSlot(K, data)`, indexed by `mod1(c, K)` once per kernel launch inside `chain(b, c)`:

- Singleton types (`NoPotential`, `NoInteraction`, `Primitive`, `TakahashiImada`, `Canonical`) are stored directly with no wrapper.
- Non-singleton `isbitstype` values (`Float64`, `HarmonicTrap`, `HarmonicInteraction`, `Chin`, `InverseSquarePropagator`, `ScaledInteraction` of an `isbitstype` interaction, and any user-defined `isbitstype` potential or interaction) are stored in `RungValues`, a flat vector of length `K` that `Adapt` transfers directly to device memory.
- Array fields inside non-isbits models (`ContactPropagator`, `PairPotentialPropagator`, `OpticalLattice`, `StandingWaves`, `EwaldCoulomb`, `EwaldDipolar`, `TabulatedPairPotential`, `GrandCanonical`) are stacked along the last axis in `RungArray(data, shared)` with `ChainLast` ordering so each rung's table is contiguous. When all `K` rungs hold bit-identical arrays (`same_array_bits`), only one slice is stored (`shared = true`). Then `rung_at(ra, k)` returns the identical `SubArray` view (`===`) on every rung, avoiding `K`-fold table duplication and preserving `same_potential`, `same_interaction`, `same_hamiltonian` (the O(1) fast path for μ ladders), and the `ScaledInteraction` cached-sum fast path in `pair_action_ratio`.
- Composite non-isbits structs and tuples are unpacked recursively into `RungStruct(build, parts)` and `RungTuple(parts)` with zero-size top-level reconstruction functions and `Unchecked` internal constructors for `ScaledInteraction` and `InteractionSum`, so reconstruction inside GPU kernels allocates nothing, has no throw branches or string interpolation, and passes `Adapt.@adapt_structure`, `CheckConcreteStructs`, JET, and `juliac --trim=safe`.

**One swap formula.** `deo_swap_pair!` retains the `cached_log_weight_ratio` fast path when a pair is canonical, closed, and shares identical `potential`, `interaction`, and `action` (compile-time constant for `BetaRungs`, leaving recorded references and warm runtime unchanged). All other pairs evaluate `log_weight_ratio(s1, m1, s2, m2) + log_weight_ratio(s2, m2, s1, m1)` (short-circuiting on `-Inf`, docs/derivations.md §21) and exchange via `swap_configurations!(s1, m1, s2, m2)`. Both functions are already allocation-free and device-safe.

**State files stay at version 8.** `write_ladder` and `read_ladder!` for `TemperingBatch` already store `LADDER_BATCH`, `K`, `L`, `swap_key`, the `K` coordinate points, parity, round count, frozen flag, and swap counters, followed by per-chain system payloads with `hamiltonian_hash`, moves, and observables. Replacing `tb.betas` with `tb.rungs.points` checkpoints general-coordinate and adapted batches with no format bump.

## Considered and not adopted

- **Per-chain duplication (`R = L * K` copies of every model table).** With `L = 10^3` ladders and a multi-megabyte `PairPotentialPropagator`, duplicating tables per chain would exhaust device memory and thrash L2 cache. Rung-indexed storage (`K` slices, or 1 slice when `shared = true`) keeps table memory independent of `L` and lets all `L` ladders at rung `k` share one contiguous cache footprint.
- **Runtime branching on `allequal` to omit `RungSlot` for constant fields of `BuiltRungs`.** Returning different `Chains` types from `tempering_chains` depending on runtime values introduces a type instability / `Union` return type, failing JET `@test_opt` and `--trim=safe`. Holding `shared::Bool` inside the single concrete type `RungArray` achieves both zero duplication and `===` view identity without any `Union` type.
- **Loosening array-rank constraints on model structs (e.g. allowing 3D arrays in `ContactPropagator.R`).** That would weaken the type contracts of core physics types and duplicate batching logic across every model. Wrapping array fields externally in `RungArray` leaves every model struct's type parameters untouched.
- **Host-side swaps for non-β coordinates.** Copying the batch to the host every `swap_every` steps would destroy GPU residency and diverge from the `HostLoop` / `KernelAbstractions` architecture of ADR 0092.
- **Array of non-isbits model structs (`Vector{ContactPropagator}`).** GPU arrays cannot hold non-isbits elements containing host heap pointers; `Adapt` rejects them on CUDA, ROCm, and oneAPI backends.

## Consequences

- `TemperingBatch(build, moves, points; ladders, seed)` runs on `KernelEx(HostLoop())` and every `KernelAbstractions` backend for β ladders with per-τ tables, interaction-strength ladders, potential-depth ladders, and grand-canonical μ ladders, with adaptive `thermalise!(tb; adapt = A)`, observer streams, histogram error estimation, and state checkpointing.
- Existing `TemperingBatch(s, moves, betas; ladders)` retains identical code generation, warm performance, and golden records, and additionally supports `GrandCanonical` and all batchable moves.
- All rungs of a `TemperingBatch` must share one concrete `System` type, `(dim, M, L, λ, capacity, cache_pairs)`, and equal array shapes for any array-bearing potential or interaction; mismatches throw `ArgumentError` at construction and roll back cleanly on `adapt_ladder!`.
