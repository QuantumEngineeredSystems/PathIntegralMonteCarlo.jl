# ADR 0176: Winding Superfluid Tensor and Local Energy/Pressure Spatial Profiles

- **Status:** Accepted
- **Date:** 2026-12-30
- **Context:** Epic B item 7 (`#323`), extending `WindingSuperfluidFraction`, `Pressure`, and `Cells` across rectangular, slab, tube, and open `Box` geometries (ADRs 0164, 0170, 0175)

## Context

`WindingSuperfluidFraction` reports either the isotropic average over all periodic axes (`axis = 0`)
or one diagonal component (`axis = a`). Anisotropic cells, tilted optical lattices, and mixed
periodic/open geometries (slabs and tubes) require the full `dim × dim` superfluid tensor
`ρ_s^{αβ} = L_α L_β ⟨W_α W_β⟩ / (2 λ β N)`, including off-diagonal components and exact zeros
along `Open` axes, in both the `Canonical` and `GrandCanonical` ensembles.

Similarly, `ThermodynamicEnergy` and `Pressure` report global scalars only (and `Pressure`
refuses external potentials, grand canonical ensembles, and open axes). Spatially inhomogeneous
systems such as trapped gases, optical lattices, and droplets need spatially resolved energy
density `e(r)` and local internal pressure `P(r)` binned onto a `Cells` grid, constructed
directly from the action, potential, and interaction interfaces so that they work uniformly
across `Primitive`, `TakahashiImada`, and `Chin`, and satisfy exact spatial sum rules on every
single configuration.

## Decision

### 1. `SuperfluidTensor(s)`

Export `SuperfluidTensor` holding a `(dim, dim)` `HistogramAccumulator` with one shared
denominator (`2 λ β N`) and three concrete `dim`-element scratch vectors (`total`, `mean`,
`square`), plus `dim::Int`, `cell::Box`, and `canonical::Bool` (zero `Union` types, `isbits`
scalars, `kernel_observable = true` with `Adapt.@adapt_structure`).

- **Conditional link-image expectation.** Because the free torus propagator factorises across
  coordinates and links, given the stored bead coordinates `X`, the periodic image integers of
  distinct axes `α != β` are conditionally independent. Therefore each sample records
  `L_α^2 E[W_α^2 | X]` on the diagonal (reusing `coordinate_mean_square_winding`, matching
  `WindingSuperfluidFraction(s; axis = α)` bit for bit) and
  `L_α L_β E[W_α | X] E[W_β | X]` off the diagonal for periodic axes, and `0.0` whenever `α` or
  `β` is `Open`.
- **Confinement validation.** Confining potentials are refused along any `Periodic` axis
  (`is_periodic(cell, d) && confining_axes[d]`), while all-open cells (such as `HarmonicTrap` in
  `Box(Open(); dim = d)`) and mixed slabs/tubes with confinement restricted to `Open` axes are
  accepted.
- **Ensemble read-out.** `estimate(t)` returns `(; mean, error, slow_excess, chains, plateau)`
  with `mean` and `error` as `dim × dim` matrices. In `Canonical` (constant denominator `2 λ β N`),
  `estimate(t)` reads `estimate(t.acc)` over all samples so diagonal entries match per-axis
  `WindingSuperfluidFraction` and the trace divided by `dim` matches isotropic
  `WindingSuperfluidFraction` to machine precision for any run length. In `GrandCanonical`,
  `estimate(t)` evaluates the delete-one-block `jackknife` of `R -> reshape(R, dim, dim)` over
  complete blocks, capturing numerator-denominator covariance and removing `O(1/k)` ratio bias.
  `covariance(t; points)` exposes the full tensor-entry batch-means covariance in both ensembles.

### 2. `LocalEnergyProfile(s, cells::Cells)` and `LocalPressureProfile(s, cells::Cells)`

Export `LocalEnergyProfile` and `LocalPressureProfile` as dedicated concrete types constructed
with `(s, cells::Cells)` (matching `WindingSuperfluidFraction(s, Cells(nbins))` and
`RegionDensityMatrix(s, moves, Cells(nbins))`). Each holds a `nbins^dim` `HistogramAccumulator`
for the spatial profile, a `BinningAccumulator` for the global scalar summary, and an
`M × capacity` `Matrix{Int}` buffer `bin` for the observed bead cell indices (zero allocations
in `observe!`, `kernel_observable = true` with `Adapt.@adapt_structure`).

- **Grid span on periodic and open axes.** Periodic axes span `[-L_d/2, L_d/2)`. Open axes span
  `[-6 cloud_size, 6 cloud_size]` (matching `OPEN_GRID_SIGMAS` of the clamped `CellList` in ADR
  0170), clamping outliers into edge bins `0` and `nbins - 1` via branch-free `clamped_floor`.
  Because every bead maps into a valid cell, spatial sum rules hold identically on periodic,
  rectangular, slab, tube, and open cells.
- **Symmetric local energy decomposition (`LocalEnergyProfile`).** Every term of
  `ThermodynamicEnergy` is assigned spatially to the observed bead positions (`observed_slice`):
  link kinetic energy split equally (`1/2`, `1/2`) between the link endpoints; external
  potential, self-energy, and fourth-order gradient/force terms at each bead `(p, j)`; bead-term
  pair interactions split equally (`1/2`, `1/2`) between `(p, j)` and `(q, j)`; exact pair
  propagators and mixed sums split in quarters (`1/4` each) across the four link endpoints. On
  every single configuration, `sum(distribution(e).mean) * cell_vol == estimate(e).mean == E_th`
  to machine precision.
- **Symmetric local internal pressure decomposition (`LocalPressureProfile`).** Decomposes the
  internal (kinetic + pair virial + self-energy scaling + coupled pair-force scaling) part of the
  finite-`M` scaling derivative: ideal kinetic `(d - ⟨|X|^2⟩/(2λτ)) / (d β)` split equally
  between link endpoints; primitive pair virial, homogeneous Ewald scaling, and coupled
  pair-force scaling split equally between `(p, j)` and `(q, j)`; exact pair-propagator scaling
  split in quarters across the four link endpoints; homogeneous self-energy scaling per bead.
  External trap forces are intentionally excluded from `P(r)` so that `P(r)` is the physical
  local internal pressure:
  - On all-periodic cells with `NoPotential`, `sum(P) * cell_vol / volume(cell) == Pressure` to
    machine precision on every single configuration.
  - In traps that confine along every axis, with an interaction independent of the cell, `⟨sum(P) * cell_vol⟩` equals the exact finite-`M`
    hydrostatic virial integral `(1/(d M)) ⟨Σ_{j,p} (c_j x·∇V + 2 d_j τ^2 λ x·H_V F)⟩`.
- **Uniform read-out.** Both profiles implement `estimate`, `distribution` (returning
  `(; axes, mean, error, slow_excess, chains, plateau)` with `prod(step.(axes)) == cell_vol`
  for all `nbins >= 1`), `covariance`, `sample_count`, and `replica_error`.

## Consequences

- Full anisotropic superfluid tensors and spatially resolved energy and pressure profiles work
  across every action, potential, compatible interaction, ensemble, `Box` geometry, and executor
  (including GPU `KernelEx` batches and `Replicas` pooling).
- Existing `ThermodynamicEnergy`, `Pressure`, and `WindingSuperfluidFraction` types and their
  specialised `CheckerboardEx` / `workgroup.jl` paths remain untouched and bit-identical.

## Alternatives Not Adopted

- **Overloading `ThermodynamicEnergy(s, Cells(nbins))` and `Pressure(s, Cells(nbins))`:**
  `Pressure` refuses external potentials, grand-canonical ensembles, and open cells, whereas
  `LocalPressureProfile` supports all three. Parameterising `ThermodynamicEnergy` would also
  complicate its 1-field specialised device kernels. Dedicated exported types keep contracts
  explicit and orthogonal.
- **Including `-x·∇V` inside `LocalPressureProfile`:** By the virial theorem in a trap,
  integrating `P(r) - (1/d) n(r) x·∇V(x)` over space cancels to zero rather than measuring the
  positive local pressure balancing hydrostatic confinement.
- **Dropping outlier beads outside `±6 cloud_size` on open axes:** Would break the exact
  single-configuration sum rule whenever a thermal fluctuation reaches the edge of the grid.
  Clamping into edge cells preserves exact conservation identically to ADR 0170.
