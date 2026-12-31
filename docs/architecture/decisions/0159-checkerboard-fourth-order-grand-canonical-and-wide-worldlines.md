# 0159: Fourth-order actions, grand-canonical worms, and wide-worldline fallback on CheckerboardEx

Status: accepted

## Context

`CheckerboardEx` (ADR 0109, ADR 0110) accelerated large-`N` bosonic simulations by parallelising bead, whole-worldline, and 2-particle permutation updates across `2^d` spatial colours on `HostLoop` and `KernelAbstractions` backends. Three limitations left four debt rows in the composition matrix (`test/helpers/matrix.jl`, issue #322 steps 9 to 11) and one user-visible sampling defect (issue #408):

1. **Wide-worldline `Displace` drop (#408):** When `L / (r_cut + 2 * max_radius) < 4` (for example 3D bulk He-4 Aziz with `L = 20`, `r_cut = 4.5`), the worldline grid had no cells and the worldline pass silently performed zero attempts (`attempts(Displace) == 0`). The same happened if every particle lay in a multi-particle exchange cycle.
2. **Fourth-order actions (`TakahashiImada` and `Chin`, #322):** `check_checkerboard` refused any action other than `Primitive`, because coupled pair forces in `|F_j|^2` extend spatial coupling beyond `r_cut`, `bead_potential` wrote to the shared `s.work.gradient` buffer (which would data-race across concurrent cells), and `Chin` introduces alternating slice weights `(c_j, d_j)`.
3. **`GrandCanonical` ensemble and worm moves (#322):** `check_checkerboard` refused `GrandCanonical` and any move outside `(Displace, Reshape, Permute)`, and `CheckerboardState` sized per-particle buffers to `nparticles(s)` rather than `capacity(s)` without gating open-worm beads or sector-specific observables.

## Decision

**1. Effective cutoff `2 * r_cut` for coupled fourth-order actions on the existing `2^d`-colour grid.**
Under `TakahashiImada` and `Chin`, `cb_effective_cutoff(s)` returns `2 * r_cut` when `coupled_forces(s)` holds and `r_cut` otherwise. On the stride-2 `2^d`-colour checkerboard, cell width `h = L / nc > 2 * r_cut` (`L > 8 * r_cut` for `nc >= 4` even) ensures by the triangle inequality that distinct same-colour cells share no force-coupled neighbour within `r_cut` (`docs/derivations.md` §38.1). Both single-bead updates (`cb_bead_force_delta`, `cb_bead_force_commit!`) and 2-particle permutation updates (`cb_permute_force_delta`, `cb_permute_force_commit_slice!`) update `s.force_cache.forces` in place with zero data races. Built-in potentials (`NoPotential`, `HarmonicTrap`, `OpticalLattice`, `StandingWaves`) evaluate `(V, ∇V)` in registers via `cb_potential_and_gradient`, while custom `AbstractPotential` implementations use a per-`(cell, slice, chain)` `grad_buf` in `CheckerboardState` (0-sized for `Primitive` and built-in potentials). `ThermodynamicEnergy` evaluates the exact fourth-order slice weights and force-squared energy term in `cb_energy_cell!`; `CentroidVirialEnergy`, `PairCorrelation`, and `DensityITCF` use their parallel checkerboard kernels under `Primitive` and fall back to the canonical `sample!` / `observe_kernel!` path under fourth-order actions (where shifted-bead and Hessian estimators apply).

**2. Per-chain canonical worm pass and open-worm-aware checkerboard passes.**
`CheckerboardState` sizes per-particle arrays to `capacity(s)`. Slice cell lists index present beads `1:nparticles(s)` (`bead_present(s, p, j)`), `cb_update_bead_cell!` skips the worm head and tail, and `cb_bead_pair_delta` applies the exact half-weight `0.5 * (link_present(q, j) + link_present(q_prev, j_prev))` to primitive pair potentials at the worm head and tail (`docs/derivations.md` §38.2), matching `log_weight.jl`. `cb_update_permute_cell!` is a no-op in `Sector.G` or when `nparticles(s) < 2`. When worm moves (`OpenClose`, `AdvanceRecede`, `Swap`) are present, each checkerboard sweep runs `cb_worm_steps(s) = max(4, min(capacity(s), 16))` state-independent steps of the canonical `select_and_step!` per chain (parallel across chains `1:R` on both `HostLoop` and device backends) after synchronising caches via `cb_sync_system_caches!`, with zero duplicated worm physics. All parallel observable kernels and host-loop observation gate on `observes(o, sector(s))` and read `nparticles(s)` dynamically per chain, enabling all `GRAND_CANONICAL_ESTIMATORS` on `CheckerboardEx`. `check_checkerboard_moves` accepts worm moves and requires `Permute` in the move tuple if and only if `permute_sweeps > 0` (so `worm_moves(s)` pairs with `permute_sweeps = 0`, or with `Permute` included alongside worm moves when `permute_sweeps > 0`).

**3. Invariant mode-switched `Displace` fallback for wide worldlines (#408).**
Before the worldline pass, each chain computes `wl_mode[c] = cb_chain_wl_mode(s, cb, max_rad, has_one_cycle)`:
- `1`: cell-parallel 1-cycle rigid shifts (when `N > 0`, `!coupled_forces(s)`, `!worm_open(s)`, `has_one_cycle`, and the worldline grid holds at least four cells per axis), preserving bit-identical trajectories and warm runtime on all existing canonical `Primitive` benchmarks and golden records.
- `0`: per-chain whole-cycle `Displace` pass running `worldline_sweeps * N` calls to the canonical `attempt!(d_move, s, Solo(s))` (parallel across chains `1:R`), counting into `Displace` and tuning the step against `cb_wl_step_bounds(0, L, nc) = (5e-4 * L, 0.5 * L)`.
- `-1`: empty chain (`N == 0`).

Because `Displace` leaves `N`, `next`, `max_radius`, `sector`, and `coupled_forces` strictly invariant, `wl_mode[c]` is unchanged by every proposal in the pass and exact detailed balance holds (`docs/derivations.md` §38.3).

## Considered and not adopted

- **Stride-3 (`3^d`-colour) checkerboard for coupled fourth-order forces.** Using `3^d` colours with `h > r_cut` would allow boxes down to `L > 6 * r_cut` instead of `L > 8 * r_cut`, but increases kernel launches per slice group from 8 to 27 in 3D (a 3.375x launch overhead) and complicates cell indexing. Stride-2 with `h > 2 * r_cut` reuses the existing `2^d`-colour grid, kernels, and cell layout with zero overhead on `Primitive`.
- **Re-implementing worm moves (`OpenClose`, `AdvanceRecede`, `Swap`) inside checkerboard kernels.** Worm moves touch at most one open worldline per chain and are O(M) per step, not O(N M); re-implementing them would duplicate intricate grand-canonical acceptance logic and risk physics drift. Calling the canonical `select_and_step!` per chain in parallel across `1:R` reuses one implementation with zero physics duplication.
- **Scaling worm steps per sweep by instantaneous `nparticles(s)`.** Because `OpenClose` changes `nparticles(s)`, a step count depending on `nparticles(s)` would violate detailed balance between `N` and `N +/- 1`. Fixing `cb_worm_steps(s) = max(4, min(capacity(s), 16))` is state-independent and preserves exact detailed balance.
- **Falling back to `SerialEx` for the entire sweep when worldlines are wide (#408).** That would forfeit checkerboard parallelism on the dominant O(N M) bead and permutation passes simply because worldlines are wide relative to `L / 4`. Switching only the worldline pass per chain keeps bead and permutation passes fully cell-parallel while guaranteeing `attempts(Displace) > 0`.

## Consequences

- Four composition-matrix debt rows are removed from `test/helpers/matrix.jl` (`GrandCanonical`, `NOT_PRIMITIVE`, and `worm` on `CheckerboardEx` in `DECLARED_EXECUTORS`, plus `GRAND_CANONICAL_ESTIMATORS` on `CheckerboardEx` in `DECLARED_OBSERVABLE_EXECUTORS`). Only `#353` (`MultiTryDisplace` and `EventChainDisplace` on a cell region) remains as `CheckerboardEx` debt.
- Issue #408 is resolved: `Displace` always acts on `CheckerboardEx` when `worldline_sweeps > 0` and `nparticles(s) > 0`, with exact `HostLoop` == `KernelAbstractions.CPU()` parity.
- Existing canonical `Primitive` runs with `wl_mode == 1` take the identical code path and RNG draw sequence, keeping golden records bit-identical and warm throughput unchanged.
- Coupled fourth-order `CheckerboardEx` runs require `L > 8 * r_cut` (enforced at the boundary by `check_checkerboard`).
