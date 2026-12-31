# ADR 0175: Rectangular/Open Checkerboard Decomposition and Orthorhombic 3D Ewald Sums

- **Status:** Accepted
- **Date:** 2026-12-29
- **Context:** `#318`, completing ADR 0164 and ADR 0170

## Context

ADR 0164 introduced `Box`, `Periodic(L)`, and `Open()` with rectangular
all-periodic cells, and ADR 0170 enabled open and mixed periodic/open cells
with a clamped open-axis `CellList`. Two subsystems still assumed a cubic box via the scalar helper
`box_side(s.cell)`:

1. **`CheckerboardEx` (`src/checkerboard.jl`, `ext/PIMCKernelAbstractionsExt/checkerboard.jl`).**
   `CheckerboardState` and `CheckerboardGrid` stored scalar `ncells::Int`, `L::Float64`, and
   `cell_width::Float64`, and `check_checkerboard` refused every non-cubic cell.
2. **3D Ewald sums (`src/ewald.jl`, `src/event_chain.jl`).**
   `EwaldCoulomb` and `EwaldDipolar` stored scalar `L::Float64` and `nmax::Int`, built a cubic
   reciprocal grid `k = (2π/L) m`, and refused rectangular all-periodic 3D cells even though the
   Ewald decomposition extends directly to arbitrary orthorhombic cells `(Lx, Ly, Lz)`.

Lifting both restrictions leaves the side length of a cubic box without a use, both as
`box_side` and as an argument `L` in place of the cell.

## Decision

### 1. Per-axis `CheckerboardState` and `CheckerboardGrid` for rectangular and open/mixed cells

`GridAxes` holds the geometry of one grid as `isbits` 3-tuples. `checkerboard_axes` builds the bead
grid for the boundary checks, the state and population annealing alike, and `cb_wl_axes` coarsens it
once per sweep and chain to the worldline grid:

- `ncells::NTuple{3, Int}`: even integer `>= 4` on every active axis `d <= D`, `1` on inactive axes.
- `half::NTuple{3, Float64}`: `L_d / 2` on periodic axes (`periodic[d] == true`), or
  `open_half = max(6.0 * σ_max, 2.5 * eff_cut, (ncells + 1) * eff_cut / 2)` on open axes (`periodic[d] == false`), where
  `σ_max` is the maximum `cloud_size(s.potential, s.λ, s.β)` across chains/rungs and `eff_cut` is
  the effective interaction cutoff (`2 * r_cut` for coupled fourth-order actions, `r_cut` otherwise).
- `width::NTuple{3, Float64}` and `inv_cell::NTuple{3, Float64}`: `width[d] = 2 * half[d] / ncells[d]`.
- `periodic::NTuple{3, Bool}`.

`GridAxes` (`src/grid.jl`) is also the grid of the `CellList`. It owns the cell of a coordinate, with and without a
shift, the neighbour range (`axis_span`, `axis_runs`), wrapping and the distances to cell borders. The two uses
differ in the arguments of the builder alone: the checkerboard asks for an even count of at least four cells per
axis, the cell list for any count.

**Per-axis cell-count selection (`ncells == 0`).** `grid_counts` takes a target number of cells, `max(4^D, N)` for the
checkerboard, and fills it with cells that are as close to cubic as the axes allow: `target^(1/D)` cells on an axis
times its span over the geometric mean of the spans, rounded down to the parity, at least the minimum, and capped so
that `width[d] > eff_cut`. A tube or a slab can
exceed the target, since its short axes keep their minimum: the long axes give cells up only above the limit, `MAX_CELLS`
for the checkerboard and the target itself for the cell list, whose cells cost a visit each. On a
cubic cell the ratio of spans is exactly 1. An explicit positive `ncells` sets `nc[d] = ncells` on every active axis
and validates `width[d] > eff_cut`; the span of an open axis is widened to hold them.

**One neighbour loop.** `fold_neighbors` folds a function over the particles of the cells around a cell, for every pass
and observable on the host and in the kernels, and ends at a hard overlap (`-Inf`). It is the counterpart of
`fold_neighbor_cells`, which also needs the distance from a point to each cell. The forces of a moved bead and of an
exchanged pair of beads are one fold over the change of every force in range (`fold_force_changes`), from which the
acceptance reads the change of the squares and the commit the new forces.

**Clamped open-axis semantics and exact balance.** On an open axis (`periodic[d] == false`):
- Cell indexing clamps coordinates to `0:(nc[d] - 1)`: cell `0` covers `(-Inf, -half[d] + w + ξ]`,
  interior cells `1:(nc[d] - 2)` cover width `w`, and cell `nc[d] - 1` covers
  `[-half[d] + (nc[d] - 1) * w + ξ, +Inf)`.
- The per-sweep random grid shift is centered: `ξ = (u - 0.5) * width[d]` with `u ∈ [0, 1)`, so
  the interior window shifts within `±w/2` without drifting across the cloud.
- Neighbor stencils clamp to `0:(nc[d] - 1)` without wrapping across opposite ends (`0` and
  `nc[d] - 1` are never neighbors).
- Because two distinct cells of the same parity colour satisfy `|c_1 - c_2| >= 2` and do not wrap,
  any two particles in different active cells are separated by strictly more than `width[d] > eff_cut`
  even when one or both are outliers arbitrarily far inside edge bins `0` or `nc[d] - 1`.
- Slice-level bead updates (`cb_update_bead_cell_inner!`), parallel permutations
  (`cb_propose_perm_bridge!`), and worldline displacements (`Displace`, `MultiTryDisplace`,
  `EventChainDisplace`) use open-space Gaussian bridges and unwrapped arithmetic on open axes.
- For cell-parallel `EventChainDisplace`, edge cell `0` has no left wall (`s_wall = Inf` when
  `dir < 0`) and edge cell `nc[d] - 1` has no right wall (`s_wall = Inf` when `dir > 0`), matching
  their semi-infinite domain. Global balance holds because the confining external potential ensures
  zero probability current at `±Inf`.
- Worldline checkerboard `wl_ncells` is computed per axis (`most_cells`) against
  `r_cut + 2 * R_max`; if any active axis cannot hold at least 4 cells, the chain switches cleanly
  to the mode-invariant whole-cycle fallback (`wl_mode == 0`).
- Parallel observable kernels (`ThermodynamicEnergy`, `WindingNumber`, `WindingSuperfluidFraction`,
  `CentroidVirialEnergy`, `PairCorrelation`, `DensityITCF`) operate natively on rectangular/open
  cells (respecting each observable's own cell validation). In particular, `cb_itcf_rho_kernel!`
  and `cb_itcf_phase` use per-axis `cell.inverse` instead of a scalar box side.

### 2. Orthorhombic 3D Ewald sums (`EwaldCoulomb`, `EwaldDipolar`)

Lift the `is_cubic(cell)` gate in `prepare_interaction` for `EwaldCoulombInteraction`,
`EwaldCoulomb`, `EwaldDipolarInteraction`, and `EwaldDipolar` to accept every 3D all-periodic
orthorhombic cell `Box(Periodic(Lx), Periodic(Ly), Periodic(Lz))`, while continuing to refuse any
non-3D or non-all-periodic cell with `ArgumentError` (identically across `System` and
`system_facts`).

- **Concrete fields:** Replace `L::Float64` and `nmax::Int` with `L::NTuple{3, Float64}` and
  `nmax::NTuple{3, Int}` on both `EwaldCoulomb` and `EwaldDipolar`.
- **Splitting parameter and cutoffs:** Set `V = Lx * Ly * Lz` and
  `L_eff = (Lx == Ly && Ly == Lz) ? Lx : cbrt(V)` so cubic cells remain bit-identical (avoiding
  1-ULP drift from `cbrt(L^3)`). Default `α = 2.5 / L_eff`. Compute `rcut` and `kcut` from `tol`
  and `α`, per-axis real-space image bounds `nmax[d] = ceil(Int, rcut / L_d + 0.5)`, and per-axis
  reciprocal wavevectors `k = (2π m_x / Lx, 2π m_y / Ly, 2π m_z / Lz)` with
  `mmax[d] = ceil(Int, kcut * L_d / (2π))`.
- **Exact orthorhombic self-energy `v_self`:** Compute `v_self` directly from the Ewald lattice sum
  at `r -> 0` using the orthorhombic real-space lattice vectors `(n_x Lx, n_y Ly, n_z Lz)` and
  orthorhombic reciprocal vectors `k`, plus the exact neutralising background `-g π / (α^2 V)`
  (Coulomb) and spherical-shell surface term `D (4π / (3V))` (Dipolar). By 3D Poisson summation
  (derivations §50), `v_self` is strictly independent of `α` on every orthorhombic cell. For
  `EwaldDipolar`, `v_self` vanishes on cubic cells by symmetry, is non-zero on anisotropic cells,
  and obeys exact tracelessness `v_self(x̂) + v_self(ŷ) + v_self(ẑ) = 0`.
- **Hard-core dipolar validation:** Require `2 * rcore < min(Lx, Ly, Lz)` so the core never
  overlaps its own periodic image along the shortest axis.
- **Event-chain and virial/pressure support:** `pair_event_distance` in `src/event_chain.jl` uses
  per-axis `(Lx, Ly, Lz)` and `(nmax_x, nmax_y, nmax_z)` for both Ewald types. Under isotropic cell
  scaling `(Lx, Ly, Lz) -> (s Lx, s Ly, s Lz)`, both pair terms and `v_self` remain strictly
  homogeneous of degree `-1` (Coulomb) and `-3` (Dipolar), so `Pressure` and `log_weight` scaling
  derivatives hold identically on orthorhombic cells.

### 3. The cell is the only argument for the geometry

`box_side(b::Box)` is deleted, and so are the methods of `prepare_interaction`, `levy_bridge!`,
`torus_log_propagator` and `sum_pair_squared_distances!` that took a side length `L`.

## Alternatives Considered

- **Refuse open/mixed cells in `CheckerboardEx`.** Simpler initially, but leaves trapped open and
  slab/tube systems unable to use `CheckerboardEx` on host or GPU even though the clamped open-axis
  grid from ADR 0170 guarantees exact colour independence (`|c_1 - c_2| >= 2` implies separation
  `> width[d] > eff_cut` unconditionally, including for outliers) with modest per-axis logic.
- **Approximate orthorhombic Madelung self-energy by `-2.837297 / V^(1/3)` or restrict Ewald to
  `nmax = 0` by forcing `α` large on thin slabs.** Approximating `v_self` by the cubic Madelung
  constant is physically wrong on non-cubic cells (breaks `α`-invariance and grand-canonical
  one-particle energies). Forcing `α` large enough for single-image real space explodes the k-space
  table on high-aspect-ratio cells, whereas per-axis `nmax = ceil(Int, rcut / L_d + 0.5)` balances
  real-space and reciprocal-space work automatically using `L_eff = cbrt(V)`.

## Consequences

- `box_side` no longer exists anywhere in `src/` or `ext/`; every subsystem in the package reads
  per-axis `Box` geometry directly.
- `CheckerboardEx` runs on cubic, rectangular periodic, open, and mixed periodic/open cells on both
  `HostLoop` and `KernelAbstractions` backends, with zero `Union` types and zero throw paths in
  device kernels.
- `EwaldCoulomb` and `EwaldDipolar` run on arbitrary 3D orthorhombic periodic boxes across
  `Primitive`, `TakahashiImada`, and `Chin` actions, `InteractionSum`, `EventChainDisplace`,
  `GrandCanonical`, `Pressure`, and all parameter/thermodynamic derivatives.
- The golden reference records of cubic boxes are unchanged. Rounding differs in the phase of the
  device `DensityITCF` kernel and in the volume factors of the Ewald self-energies.
