# 0163: Throw-free event-chain hot paths and outlined kernel solvers

Date: 2026-12-29
Status: Accepted
Related: #365, ADR 0144, ADR 0153, ADR 0157, ADR 0161

## Context

Issue #365 recorded that the first `measure!` of a small batch with `EventChainDisplace` on
`KernelEx(KernelAbstractions.CPU(); lanes_per_chain = 1)` compiled for minutes (305 s in the
original report, and > 240 s timeout for `ContactInteraction` under `Chin`), whereas
`HostLoop()` took a few seconds and `lanes_per_chain = 4` took 12 to 64 s. Because of this
compile-time blowup, `(KERNEL_CPU, "*", "*", "*", "*", "event chain")` remained the last
`skip = true` debt row in `DECLARED_EXECUTORS` (`test/helpers/matrix.jl`).

Profiling the Julia 1.13.5 / KernelAbstractions v0.10.10 (`POCLBackend`) / GPUCompiler v2.33.2
compilation pipeline on `EventChainDisplace` workloads separated Julia inference/IR generation
from PoCL's LLVM optimisation of the SPIR-V module (`pocl_cpu_create_host_kernel`) and
identified two compounding mechanisms:

1. **Unconditional force-inlining of throwing callees by GPUCompiler.**
   `GPUCompiler.inline_unreachable_control_flow!` (`GPUCompiler/src/irgen.jl`) walks the call
   graph in a fixpoint loop and removes `:noinline`, replacing it with `:alwaysinline`, on
   every function that contains an `unreachable` or `llvm.trap` instruction, and transitively
   on every caller. Under `--check-bounds=auto`, SPIR-V device overrides handle `sqrt`, `log`,
   `log1p`, and `exp` without `unreachable`, so only four constructs inside the event-chain
   call tree emitted `unreachable`:
   - Checked integer conversions `UInt64(i)` in `splitmix_draw` and `UInt64(...)`/`Int(...)` in
     `Base.rand(::PhiloxStream, ::UnitRange)` (`throw_inexacterror`).
   - Checked `floor(Int, x)` in `table_cell`, `cubic_stencil`, `cubic_stencil_and_derivative`,
     `cubic_stencil_and_deriv`, `propagator_table_bound`, `contact_rg_lipschitz`, `cell_coord`,
     `window_choice`, and `ec_rand_int` (`throw_inexacterror`).
   - Integer division `÷` in `cell_slots(cl)` (`DivideError`) and integer exponentiation
     `^s.dim` in `window_choice` (`DomainError`).
   - Unconditional `checkbounds`, `eachindex(x, y)`, `shared_axis`, and non-`@inbounds`
     indexing/calls inside `interpolate_table`, `interpolate_link`, `squared_distance`,
     `slice_squared_distances!`, `max_distance`, `cell_index`, `worldline_bound`,
     `sort_labels!`, `fold_neighbor_cells`, `thinning_step(::ContactPropagator, ...)`,
     `pair_event_distance(::HardRodInteraction, ...)`, `ewald_kmax`/`ewald_recip_deriv`/
     `ewald_k23max`, and `ec_zero_old_pairs!`/`ec_fill_new_pairs!`.

   A single `unreachable` in a leaf helper caused GPUCompiler to strip `:noinline` from every
   event-chain solver and force-inline the entire call tree into the single kernel entry
   function (`attempt!(EventChainDisplace, ...)` grew to 68,869 LLVM instructions on
   `ContactInteraction` + `Primitive`, and 88,100+ instructions under `Chin`).

2. **Barrier-free loop unswitching at 1 lane.**
   In the multi-lane workgroup kernel (`move_workgroup_kernel!`, `lanes_per_chain >= 2`),
   convergent `@synchronize()` barriers prevent LLVM's `SimpleLoopUnswitchPass` and
   `LoopUnrollPass` from cloning outer loops around force-inlined bodies. The 1-lane kernel
   (`move_kernel!`) has no barriers, so LLVM unswitched loop-invariant booleans (`slabs`,
   `is_pruned`, `cached`, `has_pairs`, action flags) and cloned force-inlined bodies 4x to 6x
   (e.g. `contact_energy_at` expanded from 2,640 to 10,560 instructions and
   `invert_monotone_prim` from 768 to 4,608). PoCL's `ModuleInlinerWrapperPass` and
   `InstCombinePass` then spent minutes optimising the resulting monolithic function.

## Decision

1. **Keep the event-chain hot path throw-free under `--check-bounds=auto` while preserving full
   bounds checking under `--check-bounds=yes`.**
   - Add `clamped_floor(x, lo, hi)` and `pow_dim(base, dim)` in `src/geometry.jl` using
     `clamp` + `unsafe_trunc(Int, floor(...))` and an explicit small-dimension loop so neither
     emits `InexactError` or `DomainError` control flow.
   - Replace checked `UInt64(i)` / `Int(x)` on already-ranged values with `% UInt64` / `% Int`
     in `splitmix_draw` and `Base.rand(::PhiloxStream, ::UnitRange)`.
   - Compute `cell_slots(cl)` via `unsafe_trunc(Int, Float64(length(cl.label)) / Float64(nc))`
     after guarding `nc <= 0`, which is exact for all integer multiples up to `2^53` without
     `DivideError` control flow or non-public intrinsics.
   - Annotate internal indexing helpers (`squared_distance`, `slice_squared_distances!`,
     `max_distance`, `interpolate_table`, `interpolate_link`, `cell_index`, `worldline_bound`,
     `sort_labels!`, `fold_neighbor_cells`) with `Base.@propagate_inbounds` and `@boundscheck`
     so callers with constructor-guaranteed or checked shapes elide bounds checks under
     `--check-bounds=auto` while keeping full checks under `--check-bounds=yes`.
   - Use `@inbounds` with explicit `# bounds:` proofs on `successor` calls, table lookups, and
     `eachindex(U.wk)` in Ewald event-chain helpers where `prepare_interaction` constructs
     `kx`, `ky`, `kz`, `wk` with identical axes.

2. **Place explicit `@noinline` boundaries on non-trivial event-chain and pruning helpers.**
   Mark `attempt!(::EventChainDisplace, ::System, ::Solo)`, `ec_advance_cycle!`,
   `mark_within!`, `refresh_bounds!`, and the non-trivial `pair_event_distance`,
   `external_event_distance`, `uncoupled_force_event`, and `uncoupled_periodic_force_event`
   methods `@noinline`. With zero `unreachable` instructions in their bodies under
   `--check-bounds=auto`, GPUCompiler preserves `DontInline` in SPIR-V across every interaction
   and potential family (`unreach = 0` verified across all 15 event-chain solver paths),
   preventing monolithic kernel bloat and barrier-free loop unswitching at 1 lane.

3. **Enable `EventChainDisplace` on `KernelEx(CPU())` in the composition matrix.**
   Remove the `#365` `skip = true` debt row from `DECLARED_EXECUTORS` and add both
   `(EXECUTOR_SYSTEMS[2], "event chain")` (`HarmonicInteraction` + `HarmonicTrap` +
   `TakahashiImada`) and `(EXECUTOR_SYSTEMS[3], "event chain")` (`ContactInteraction` +
   `NoPotential` + `Primitive`) to `KERNEL_CELLS` in `test/helpers/matrix.jl`.

## Consequences

Cold first-call compile times and peak RSS (cold `POCL_CACHE_DIR`, `--check-bounds=auto`,
`JULIA_NUM_THREADS=1`, `POCL_MAX_PTHREAD_COUNT=1`):

- Local workstation (Julia 1.13.5, PoCL):
  - `ContactInteraction` + `Primitive`, 1 lane: `134.0 s` (`1641 MB`) -> `14.1 s` (`923 MB`),
    9.5x faster (PoCL stage `129.1 s` -> `9.1 s`, 14.2x faster); `attempt!` IR shrunk from
    `68,869` to `5,452` instructions.
  - `ContactInteraction` + `Primitive`, 4 lanes: `64.1 s` (`924 MB`) -> `9.8 s` (`821 MB`),
    6.6x faster.
  - `ContactInteraction` + `Chin`, 1 lane: `> 240 s` timeout -> `16.4 s` (`911 MB`), > 15x
    faster.
  - `ContactInteraction` + `Chin`, 4 lanes: `63.0 s` (`970 MB`) -> `9.8 s` (`854 MB`), 6.5x
    faster.
  - `AzizPotential` + `Primitive` (3D), 1 lane: `31.4 s` (`1170 MB`) -> `16.3 s` (`949 MB`),
    1.9x faster.
  - `AzizPotential` + `TakahashiImada` (3D), 1 lane: `127.9 s` (`1811 MB`) -> `60.2 s`
    (`1429 MB`), 2.1x faster; 4 lanes: `60.9 s` (`1031 MB`) -> `19.1 s` (`948 MB`), 3.2x
    faster. (The remaining compile cost in `AzizPotential` + `TakahashiImada` is the
    fourth-order `Reshape` + `Permute` bridge force evaluation, outside `EventChainDisplace`.)

- Same-node paired benchmark on `scc185` (base `a1356d44` vs fix, 400 steps x 4 replicas):
  - `ContactInteraction` + `Primitive` (N = 16, `CellList`), 1 lane: cold `66.9 s` (`1099 MB`)
    -> `19.9 s` (`879 MB`), warm `-2.1%`; 4 lanes: cold `27.1 s` (`936 MB`) -> `15.7 s`
    (`844 MB`), warm `-7.0%`; `HostLoop()`: warm `-4.2%`.
  - `AzizPotential` + `Primitive` (3D): warm `0.0%` (`HostLoop`), `-0.1%` (1 lane), `-1.3%`
    (4 lanes); 1-lane cold `28.8 s` -> `21.5 s`.
  - `HarmonicInteraction` + `HarmonicTrap` + `TakahashiImada`: warm `-0.6%` (`HostLoop`),
    `+0.3%` (1 lane), `-1.8%` (4 lanes); 1-lane cold `20.0 s` -> `18.3 s`.
  - `ContactInteraction` + `Chin`: `HostLoop()` warm `-4.7%`; 1-lane cold `20.0 s` (`881 MB`).
  - Zero allocation regressions; all 62 golden workloads remain bit-identical.

## Not adopted

- **Routing `lanes_per_chain = 1` through `move_workgroup_kernel!(..., Val(1))`.** Would mask
  only the barrier-free unswitching effect while leaving GPUCompiler force-inlining intact
  (so 4-lane `ContactInteraction` would still compile for 64 s), would discard `CellList`
  slab acceleration at 1 lane, and would add `@synchronize()` overhead to single-lane chains.
- **Disabling bounds checks globally or removing `@boundscheck` assertions.** Would weaken
  `--check-bounds=yes` verification (including `test/gpu/bounds_checked_moves.jl`). Using
  `Base.@propagate_inbounds` with `@boundscheck` preserves full safety under
  `--check-bounds=yes` while keeping `--check-bounds=auto` kernels throw-free.
- **Duplicating event-chain solvers for GPU vs host.** Violates the single canonical
  implementation rule; keeping the shared solvers throw-free and outlined benefits host
  compilation, 1-lane kernels, and multi-lane workgroup kernels alike.
