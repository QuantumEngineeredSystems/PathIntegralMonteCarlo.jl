# 0182: Unified observables on lane primitives and throw-free lane histograms

Date: 2026-12-30
Status: Accepted
Related: #322 (step 7), #444, ADR 0136, ADR 0152, ADR 0163

## Context

After moves were unified onto the `Lanes` primitives (`once`, `share`, `lane_sum`,
`lane_logsumexp`, `lane_logsumexp!`, `lane_argmin`, `lane_for`; ADR 0136), three workgroup
observable kernels remained duplicated in `ext/PIMCKernelAbstractionsExt/workgroup.jl`:
`observe_energy_workgroup_kernel!`, `observe_centroid_virial_workgroup_kernel!`, and
`observe_pair_correlation_workgroup_kernel!` (~350 lines of parallel observable logic, plus
`wg_zero_hist_tile!`, `wg_hist_add!`, `wg_flush_hist_tile!`, and `wg_bin_observed_slices!`).
Every other kernel observable dispatched to the 1-lane `observe_kernel!` instead of running on
the workgroup.

Separately, issue #444 reported an out-of-memory crash on NVIDIA L40S when
`test/gpu/pair_correlation_worm.jl` ran after `centroid_virial_helium.jl` and
`pair_correlation_contact.jl` in a single process. Inspecting the compiled PTX of
`observe_pair_correlation_workgroup_kernel!` (`W = 4`, `GrandCanonical`, `ContactInteraction`,
`CellList`) revealed 54,984 B/thread of local-memory stack spill (`__local_depot0`), over 170
throw sites (`julia_throw_boundserror` from ~45 unchecked `chain_view` calls in `chain(b, c)`
and ~108 `chain_view` calls across the 13 `BinningAccumulator`s of `HistogramAccumulator`, plus
2 `throw_complex_domainerror` calls from `sqrt(rr)`), and forced inlining of `@noinline`
histogram finalisation (`read_sample!`, `project_sample!`, `complete_block!`) by
`GPUCompiler.inline_unreachable_control_flow!` (ADR 0163), alongside by-value `System`
materialisation in cell-list helpers.

## Decision

1. **Unified observable protocol on `Lanes`.**
   Extend `observe!` with a 3-argument lane-aware method defaulting to single-lane execution:

   ```julia
   @inline observe!(o, s::System, ctx::Lanes) = once(() -> observe!(o, s), ctx)
   ```

   `sample!(o, v::System, p::Int, ctx::Lanes)` runs the observer-stream setup and teardown in
   `once(ctx)` blocks around `observe!(o, v, ctx)`, with a workgroup `lane_barrier(ctx)`
   fencing lane 1's writes to `v.state` (`set_observer_position!`, `set_observer_next!`) before
   all lanes read `v.state` (such as `nparticles(v)`) inside `observe!`. The 3-argument host
   entry `sample!(o, v, p)` forwards to `Solo(v)`. Every kernel observable now dispatches
   through a single thin `observe_workgroup_kernel!` in
   `ext/PIMCKernelAbstractionsExt/workgroup.jl`, and all three duplicate observable kernels are
   deleted in the same change.

2. **`lane_hist!` primitive (`public` in `src/lanes.jl`).**
   Add `lane_hist!` in two forms:
   - Tiled form `lane_hist!(fill!, flush!, ctx::Lanes, nbins::Int)`: on a workgroup, tiles
     `1:nbins` in chunks of `B = size(wg.hist, 2)` using a bank-conflict-free `(W, B)`
     `@localmem Int32` tile (`B = 4096 ÷ W`, 16 KB total when `uses_lane_hist(obs)` holds,
     `Val(1)` otherwise so non-histogram kernels keep shared memory tiny). Each lane increments
     only its own row through a `WorkgroupHist` handle (`record!(b)`), requiring zero atomics;
     after a barrier, lanes reduce disjoint bins across `1:W` and invoke `flush!(b, count)` for
     nonzero counts, followed by a barrier. On `Solo`, `SoloHist` calls `flush!(b, 1)` directly
     in one pass with zero allocation.
   - Flat-item shorthand `lane_hist!(bin_of, flush!, ctx::Lanes, n::Int, nbins::Int)`: fills the
     histogram over `1:n` via `lane_for` and `record!(bin_of(i))`.

3. **Single canonical `Lanes` implementations for `ThermodynamicEnergy`,
   `CentroidVirialEnergy`, and `PairCorrelation`.**
   - `ThermodynamicEnergy` and `CentroidVirialEnergy` evaluate bead kinetic/potential sums and
     pair-action / pair-virial sums through `lane_sum` (and `share` for cell-list candidate
     counts), using per-lane `@localmem` gradient scratch (`lane_gradient`, `dim <= 3`) under
     `TakahashiImada`, `Chin`, and `Primitive` centroid virial.
   - `PairCorrelation` declares `uses_lane_hist(::PairCorrelation) = true` and uses `lane_hist!`
     (5-argument flat-item form for the `Primitive` scan, 4-argument tiled form with staged
     `share` + `lane_for` for the `Primitive` `CellList` sweep and shifted `TakahashiImada` /
     `Chin` slices), counting cell-list queries only on `first_tile(record!)` so multi-tile runs
     preserve exact `query_paths(s).pairs` counts.

4. **Uniform barrier discipline across lane primitives.**
   `lane_sum` executes both its entry and exit `@synchronize()` barriers unconditionally for
   every `n` (including `n < 1`), matching `lane_for`, `lane_argmin`, and `lane_hist!`. This
   eliminates split barrier CFG paths that caused PoCL's `WorkitemLoops` pass to miscompile
   kernels ending after `lane_sum`. `observe_workgroup_kernel!` ends with `lane_barrier(wg)`.

5. **Throw-free observable and chain-view device hot paths (#444).**
   - Annotate `chain_view`, `chain`, `chain_moves`, `chain_observables`, and `chain_observable`
     with `Base.@propagate_inbounds` and one `@boundscheck` per struct (plus `c % UInt64` for
     Philox stream labels), eliminating ~148 redundant per-field `throw_boundserror` sites at
     kernel entry under `--check-bounds=auto` while keeping full checking under
     `--check-bounds=yes`.
   - Keep `BinningAccumulator` (`push!`, `projection_sign`) and `HistogramAccumulator`
     (`add_numerator!`, `add_denominator!`, `end_sample!`, `read_sample!`, `project_sample!`,
     `complete_block!`, `merge_blocks!`, `merge_histogram_array!`) throw-free under
     `--check-bounds=auto`, so GPUCompiler preserves `@noinline` on `read_sample!`,
     `project_sample!`, and `complete_block!`.
   - Guard `sqrt(ifelse(rr > 0.0, rr, 0.0))` and use `clamped_floor` in `radial_bin` and cell
     pruning, and add `divrem_1` / `pow_float` to avoid `DivideError` and `DomainError` control
     flow.
   - Extract lightweight array/scalar fields in `Primitive` `PairCorrelation` and factor
     non-`System` overloads for `pair_histogram_uses_cells`, `collect_pair_histogram_candidates!`,
     `collect_pairs_within_cells!`, `window_choice`, `query_window`, and `fold_neighbor_cells`
     so `System` is dead before the first barrier.

## Alternatives not adopted

- **Separate `items`/`term` trait types per observable.** `ThermodynamicEnergy` (coupled
  kinetic + potential + cell-list pair loops), `CentroidVirialEnergy` (cycle unwrapping +
  windowed/full centroid deviations + pair virials + coupled force virials), and
  `PairCorrelation` (cell-list per-particle staged scans and `Chin` odd/even parity passes) do
  not reduce cleanly to a single flat `(items, term)` pair without losing zero-overhead `Solo`
  execution or adding single-use wrapper structs. Dispatching `observe!(o, s, ctx::Lanes)`
  directly onto `lane_sum`, `lane_for`, `lane_hist!`, `once`, and `share` keeps one canonical
  implementation per observable with zero abstraction overhead.
- **Global-memory atomic histograms for `lane_hist!`.** Floating-point atomics break
  bit-identical lane-count invariance and contend heavily on narrow radial peaks. Exact `Int32`
  per-lane shared-memory tiling avoids atomics and produces bit-identical counts across all `W`.

## Consequences

- `ext/PIMCKernelAbstractionsExt/workgroup.jl` shrinks by 278 net lines (712 to 434 lines) with
  all duplicate observable kernels deleted; every kernel observable (including user observables
  implementing only 2-argument `observe!(o, s)`) works automatically on workgroups via `once`.
- On NVIDIA L40S (`diag_pcw_ptx.jl`, `PairCorrelation` `W = 4`, `GrandCanonical`,
  `ContactInteraction`, `CellList`), `observe_workgroup_kernel!` PTX drops from 54,984 B/thread
  local-memory spill and 170+ throw sites to 8,904 B/thread (6.2x reduction), 3,334 PTX lines,
  8 calls, and 0 traps. Running `centroid_virial_helium`, `pair_correlation_contact`,
  `pair_correlation_worm`, and `warp_per_chain_observables` sequentially in one process on L40S
  completes without OOM.
- `test/gpu/warp_per_chain_observables.jl` verifies `lane_hist!` via `in_workgroup` for
  `W = 2, 4, 8, 16, 32` (including multi-tile `nbins = 200`), `W = 1, 4, 8` parity for
  `ThermodynamicEnergy`, `CentroidVirialEnergy`, and `PairCorrelation` across `Primitive`,
  `TakahashiImada`, `Chin`, `CellList`, worm, and small-box link images, and `Solo` fallback
  for `Density`, `ParticleNumber`, and `StructureFactor`.
