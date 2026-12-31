# ADR 0170: Open Axes, Mixed Periodic/Open Cells, and Clamped Open-Axis Cell Grid

- **Status:** Accepted
- **Date:** 2026-12-29
- **Context:** Epic D Part A, Steps A4, A5, and A6 (`#318`), extending ADR 0164

## Context

ADR 0164 introduced `Box`, `Periodic(L)`, and `Open()`, and Steps A2 and A3 enabled arbitrary
rectangular all-periodic cells. Remaining steps A4, A5, and A6 lift the `!is_all_periodic(cell)`
gate so simulations run natively on fully open cells (`Box(Open(); dim = d)`) and mixed
periodic/open geometries such as 2D strips (`Box(Periodic(L), Open())`), 3D slabs
(`Box(Periodic(Lx), Periodic(Ly), Open())`), and 3D tubes (`Box(Open(), Open(), Periodic(Lz))`),
with an O(N) cell list on open and mixed axes.

Four concrete design decisions arise when moving from all-periodic boxes to open and mixed cells:

1. **Per-axis confinement validation.** An open axis has no periodic boundary, so an unconfined
   particle escapes to infinity and the partition function diverges. However, on a mixed slab or
   tube, the potential confines along the open axis (for example `V(x, y, z) = 0.5 * k * z^2`)
   while leaving the periodic axes translationally invariant so paths can wind around them.
   Global `is_confining(V)` is `false` for such a slab potential (so `VirialEnergy`, which
   requires confinement on every axis, continues to refuse it), yet `System` must accept the
   potential on the open axis and `WindingSuperfluidFraction` must accept winding on the
   unconfined periodic axes.
2. **Grand-canonical tail proposal on open and mixed cells.** `OpenClose` Insert/Remove draws a
   tail position from a normalised density `q(x)` on the cell. Previously, any potential other
   than `HarmonicTrap` fell back to `UniformTail`, which draws on `[-L/2, L/2)` and evaluates
   `-log(volume(cell))`. Both produce `NaN` or `-Inf` when any axis is `Open()`.
3. **Observables on open and mixed cells.** Several observables rely on finite box volume or
   discrete reciprocal-lattice wavevectors on every axis, while others (energy, virial,
   per-axis winding on periodic axes, radial histograms, shells, oscillator basis) remain
   well-defined on open or mixed cells.
4. **Clamped open-axis `CellList` geometry and outlier safety.** A finite-range pair interaction
   on an open axis still needs an O(N) spatial grid without wrapping across opposite ends and
   without missing rare outlier worldlines that wander beyond the nominal thermal cloud.

## Decision

### 1. Per-axis confinement trait `is_confining(V, d)`

Extend the existing `public` function `is_confining` with a two-argument method:

```julia
is_confining(V::AbstractPotential, d::Integer) = is_confining(V)
```

Potentials confining on all axes (`HarmonicTrap(k)` with `k > 0`) inherit `true` on every axis
without extra code. Slab and tube potentials keep `is_confining(V) = false` and define
`is_confining(V, d)` to return `true` on their confined open axes and `false` on free periodic
axes, together with a finite positive `cloud_size(V, λ, β)`.

At the boundary (`check_system`, shared identically by `System` and `system_facts`):
- Every open axis `d` must satisfy `is_confining(V, d) == true`.
- When any axis is open, `cloud_size(V, λ, β)` must be positive and finite.
- An attractive `HarmonicInteraction` (κ < 0) requires a `HarmonicTrap(k)` with `k + Nκ > 0` up to
  the largest particle number, since the relative motion has that spring constant.
- `initial_extent` must be positive, finite, and at most `min_periodic_half(cell)`.
- `SystemFacts` stores `confining_axes::NTuple{3, Bool}` alongside `confining::Bool`.

### 2. Per-axis tail proposal `CellTail`

Replace `UniformTail` with `CellTail(σ::Float64)` (`tail_density(V, s) = CellTail(cloud_size(V, s.λ, s.β))`).
On each periodic axis `d`, `draw_tail!` draws uniformly on `[-L_d/2, L_d/2)` with log-density
`-log(L_d)`. On each open axis `d`, it draws from `N(0, σ^2)` with log-density
`-0.5 * log(2π * σ^2) - x_d^2 / (2 * σ^2)`. On all-periodic cells `log_tail_density` evaluates
the exact same expression as before, preserving bit-identity with existing golden records and
requiring no `Union` types. `HarmonicTrap` continues to use `GaussianTail`, whose width is capped at
the side of each periodic axis.

### 3. Moves and observables on open and mixed cells

- **Moves:**
  - `Wind` refuses cells with zero periodic axes (`check_move`), and on mixed cells draws an
    axis uniformly from the `n_periodic_axes(cell)` periodic axes only (bit-identical RNG stream
    on all-periodic cells).
  - `Displace` and `MultiTryDisplace` bound tuned steps by `[1e-3 * h, h]` on cells with at
    least one periodic axis (`h = min_periodic_half(cell)`), and by `[1e-3 * s, 100 * s]` with
    `s = max(cloud_size, sqrt(2λβ))` on all-open cells.
  - `EventChainDisplace` drops periodic wraparound horizons and second-image loops on open axes
    while keeping the finite ray length `ℓ_rem` and finite thinning chunks for fourth-order
    coupled forces.
- **Observables accepted on open and mixed cells:**
  - `ThermodynamicEnergy`, `VirialEnergy` (with `check_cloud_in_box` automatically satisfied on
    open axes), `CentroidVirialEnergy` (with `LinkImages(Inf, c)` returning exact `(Δ, 0.0)` and
    no periodic snapping on open axes), `SpecificHeat`, `PermutationCycles`, `ParticleNumber`,
    `FreeEnergyDerivative`, `ParameterDerivative`.
  - `PairDistance`, `RotationalSuperfluidFraction`, `OneBodyDensityMatrix`: default `rmax`
    falls back to `CLOUD_MARGIN * cloud_size` on all-open cells, with `0 < rmax < Inf`.
  - `RegionDensityMatrix` with disjoint finite `Shell`s (`isfinite(rmax)`) or `OscillatorBasis`
    (whose 1D overlap matrix on an open axis is the exact identity matrix without quadrature).
  - `WindingNumber` and global `WindingSuperfluidFraction` on mixed cells: refuse all-open cells
    and open `axis = d`, skip open axes in sums and histograms, divide `WindingSuperfluidFraction`
    by `n_periodic_axes(cell)` when `axis == 0`. `WindingSuperfluidFraction` checks
    `!confining_axes[d]` on each selected periodic axis; the winding number of a trapped axis is
    well defined.
- **Observables refused on non-all-periodic cells (explicit `ArgumentError`):**
  - `Density`, `PairCorrelation`, `StructureFactor`, `DensityITCF`, `GreensFunction`,
    `CondensateFraction`, `Compressibility`, `Pressure`, `RegionDensityMatrix(..., Cells)`, and
    `WindingSuperfluidFraction(..., Cells)`. Slab/windowed extensions are deferred to follow-up
    work (`#318`).

### 4. Clamped open-axis `CellList`

`CellList` stores the half-span of the grid on each axis, `half::NTuple{3, Float64}`. The cell
width `2 * half[d] / ncells[d]` follows from it, and whether an axis wraps is read from the
`Box` of the system. For a periodic axis `d`, `half[d] = L_d / 2` (preserving cubic and
rectangular grids bit for bit). For an open axis `d`, `half[d] = OPEN_GRID_SIGMAS * σ_cloud`
(`6.0 * σ_cloud`).

Bin indexing clamps every coordinate to `0:(ncells[d] - 1)`:
- Cell `0` covers `(-Inf, -half[d] + w)`.
- Interior cell `c` (`1 <= c <= nc - 2`) covers `[-half[d] + c * w, -half[d] + (c + 1) * w)`.
- Cell `nc - 1` covers `[-half[d] + (nc - 1) * w, +Inf)`.

On open axes:
- `axis_runs`, `axis_span`, and `slab_range` clamp to `0:(nc - 1)` without wrapping across `0` and
  `nc - 1`.
- `axis_gap` computes `max(|c - c0| - 1, 0) * w` without periodic wrap.

Because edge cells `0` and `nc - 1` extend to `-Inf` and `+Inf` away from the interior, any two
points `x ∈ cell(c0)` and `y ∈ cell(c)` with `|c - c0| >= 2` satisfy `|y - x| > (|c - c0| - 1) * w`
even when `|x|` or `|y|` lies arbitrarily far outside `[-half[d], half[d]]`. Likewise, for event-chain
slab traversal along an open axis with `m = step_sign * (c - c0) >= 2`,
`step_sign * (y - x) > (m - 1) * w` holds unconditionally for all outliers. Therefore
`cell_halfwidths`, `axis_gap`, and `slab_beyond` remain strictly exact with zero missed
candidates, matching `CellPath.Scan` bit for bit.

`copy_system!` and `moved_caches` compare the grids (`cells.grid`, which holds the half-spans and the counts) and
`length(cells.label)` so tempering exchanges between rungs at different inverse temperatures
(and thus different open-axis grid spans) rebuild cell indices instead of copying incompatible
bins.

## Consequences

- Trapped 1D, 2D, and 3D systems can run in `Box(Open(); dim = d)` with zero periodic-image bias
  and no artificial box-size tuning.
- Strips, slabs, and tubes run natively with exact winding superfluid fractions on periodic axes
  and exact O(N) clamped cell lists on open axes.
- Existing cubic and rectangular periodic simulations remain bit-identical.

## Alternatives Not Adopted

- **Requiring `is_confining(V) == true` on mixed cells:** would force slab/tube potentials to
  declare global confinement, breaking `WindingSuperfluidFraction` on their free periodic axes
  and falsely admitting `VirialEnergy`.
- **Dynamic bounding-box resizing of the open-axis `CellList` during steps:** would allocate or
  rebuild inside hot Monte Carlo loops and complicate GPU/tempering batch layouts. Clamping into
  edge bins `0` and `nc - 1` keeps the grid static, allocation-free, trim-safe, and exact even
  for arbitrary outliers.
- **Accepting `Density` / `PairCorrelation` / `StructureFactor` with implicit cutoffs on open
  axes:** silently changing normalization or wavevector definitions would hide geometry
  assumptions. Explicit refusal keeps the API unambiguous until dedicated windowed or
  in-plane slab forms are designed.
