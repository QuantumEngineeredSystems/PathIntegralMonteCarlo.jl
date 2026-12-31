# 0173: Bond-orientational and Steinhardt structural order observables

Date: 2026-12-29
Status: Accepted
Related: ADR 0091, ADR 0142, ADR 0164

## Context

Studying crystallization, hexatic melting, supersolid order, and local crystalline coordination
in 2D and 3D continuous-space bosonic systems requires structural observables beyond the radial
pair distribution function `g(r)` (`PairCorrelation`) and static structure factor `S(q)`
(`StructureFactor`). Two canonical order parameters serve this role across the soft-matter and
quantum-solid literature:

1. The two-dimensional `m`-fold bond-orientational order parameter `ψ_m` (Halperin and Nelson,
   1978), its global magnitude `|Ψ_m|`, its squared magnitude `|Ψ_m|²`, the mean local magnitude
   `⟨|ψ_m|⟩`, and the radial bond-orientational correlation function `g_m(r)`.
2. The three-dimensional Steinhardt bond-orientational order parameters `Q_l` and `q_l`
   (Steinhardt, Nelson, and Ronchetti, 1983) for `l = 4` and `l = 6`, which distinguish simple
   cubic, BCC, FCC, and disordered fluid local environments.

These observables must preserve all package invariants: concrete fields with no `Union` types,
zero hot-path allocations, no new dependencies (pure Base arithmetic), trimmability under
`juliac --trim=safe`, exact finite-`M` evaluation under `Primitive`, `TakahashiImada`, and
`Chin` actions, `Sector.Z`-only sampling in `GrandCanonical`, full compatibility with `pool!`,
`Replicas`, `state_io`, and every executor.

## Decision

1. **Two exported concrete observables (`src/observables.jl`).**
   - `BondOrientationalOrder(s; rmax, order = 6, nbins = 50, rmax_corr = L / 2)` for 2D
     systems (`dim == 2`, `capacity >= 2`). Validates `order >= 1`, `nbins >= 1`, and
     `0 < rmax, rmax_corr <= min_periodic_half(cell)`.
     - Evaluates `e^{i m θ_{pq}} = ((Δx + i Δy) / r_{pq})^m` by exact binary exponentiation of
       the unit bond vector without trigonometric functions. Exploits `e^{i m (θ + π)} = (-1)^m
       e^{i m θ}` so each unordered pair `p < q` is evaluated once.
     - Accumulates per-slice `|Ψ_m|`, `|Ψ_m|²`, and mean local `|ψ_m|` in three
       `BinningAccumulator`s, and `g_m(r)` in a `HistogramAccumulator(nbins; denominators = nbins)`
       with per-bin denominators. A radial bin no pair reached has no value and returns `NaN`.
     - `estimate(o)` returns the primary `BinningAccumulator` named tuple for `⟨|Ψ_m|⟩` augmented
       with `squared`, `squared_error`, `local_mean`, and `local_error`. `distribution(o)` returns
       `g_m(r)` with bin centres and blocked ratio errors; `covariance(o; points)` delegates to
       the histogram.
   - `SteinhardtOrder(s; rmax, l = 6)` for 3D systems (`dim == 3`, `capacity >= 2`).
     Validates `l in (4, 6)` and `0 < rmax <= min_periodic_half(cell)`.
     - Evaluates Racah-normalized spherical harmonics `Ỹ_{lm}(r̂) = √(4π / (2l + 1)) Y_{lm}(r̂)`
       for `m = 0..l` directly in closed Cartesian Horner polynomial form (derived in
       `docs/derivations.md` §48), with zero trigonometric calls and zero external dependencies.
     - Exploits even parity `Ỹ_{lm}(-r̂) = Ỹ_{lm}(r̂)` and conjugate symmetry `|Ỹ_{l,-m}|² =
       |Ỹ_{lm}|²` so each unordered pair `p < q` is evaluated once for `m = 0..l` only, keeping
       global bond sums in scalar registers and per-particle sums in preallocated `(l + 1) ×
       capacity` scratch arrays.
     - `estimate(o)` returns the primary `BinningAccumulator` named tuple for global `⟨Q_l⟩`
       augmented with `local_mean` and `local_error` for average local `⟨q̄_l⟩`.

2. **Fourth-order action and cell compatibility.**
   Both observables read bead positions through `observed_slice(s, j)` with slice weight
   `slice_position_weight(s, j)` and compute minimum-image displacements with `min_image_axis`
   using `s.cell.fold` and `s.cell.inverse`, so they inherit fourth-order accuracy under
   `TakahashiImada` and `Chin` and hold in rectangular, mixed and open `Box` cells. Without a
   periodic axis `rmax_corr` defaults to six cloud sizes of the potential. On `OpenTime` systems
   only the middle slice is read (`middle_observed_slice(s)`), because the other slices carry the
   trial wavefunction.

3. **Executor dispatch via host `ChainCopies`.**
   Following `Pressure` and `SpecificHeat`, both observables keep the default
   `kernel_observable(o) = false`, running via per-chain host copies (`ChainCopies`) on
   `KernelEx` and `CheckerboardEx` while automatically supporting `fresh`, `pool!`, `state_io`,
   `SerialEx`, `ThreadedEx`, `DistributedEx`, `MPIEx`, `Tempering`, and `TemperingBatch` through
   generic fieldwise traversal. `pool!` refuses observables whose order, cutoffs or cell differ.

4. **Normalisation and cutoff.**
   `Ψ_m`, `g_m(r)` and the mean local orders average over all `N` particles, one without neighbours
   counting with zero, the convention of the literature on two-dimensional melting. The global `Q_l`
   stays the average over bonds of Steinhardt, Nelson and Ronchetti. The neighbour cutoff `rmax`
   defines the observable and is a required keyword. In a disordered fluid the magnitudes have a
   finite-size floor, of order `1 / √N` for `|Ψ_m|` and one over the square root of the number of
   bonds for `Q_l`, which the docstrings state.

## Alternatives not adopted

- **Averaging over the particles with neighbours only.** Isolated particles then drop out, a dilute
  gas of a few pairs reads as ordered, and `|Ψ_m|²` is no longer the volume average of `g_m(r)`.
- **A default neighbour cutoff.** `L / 2` counts nearly every particle as a neighbour, so the value
  depends on the box and not on the local order.

- **Adding a spherical-harmonics dependency (e.g., `SphericalHarmonics.jl`).**
  Violates the hot-path Base-and-stdlib-only rule, increases load time and binary size, and
  risks trim incompatibility. Closed Cartesian polynomials for `l = 4, 6` require fewer than
  100 lines of pure register arithmetic, avoid trigonometric overhead, and are verified to
  machine precision against exact analytical crystal values and SO(3) rotations.
- **Making `l` or `order` a type parameter, or making `g_m(r)` toggleable via `nbins = 0` with
  a `Union` or type-unstable constructor.**
  Problem data stays runtime data; `Union` fields and type-unstable constructors are forbidden.
  Branching once on `o.l == 4` outside the pair loop compiles the one loop for the harmonics of
  either `l`, with one concrete `SteinhardtOrder` type. Keeping `HistogramAccumulator(nbins; denominators = nbins)`
  with default `nbins = 50` (~50 KB) matches `PairDistance` and `RotationalSuperfluidFraction`
  and guarantees a single concrete `BondOrientationalOrder` type.
- **Adding dedicated device kernels (`kernel_observable = true`) immediately.**
  Structural order parameters are sampled at coarse intervals during post-thermalisation
  measurement, and `ChainCopies` provides exact bit-identical host evaluation across every
  executor without duplicating kernel code or increasing PoCL compile time. Device kernels can
  be added later if benchmarking shows a bottleneck.

## Consequences

- `BondOrientationalOrder` and `SteinhardtOrder` are exported, documented, covered by shared
  workloads, the composition matrix, `test/trim/public_calls.jl`, and exact crystal plus
  finite-`M` statistical tests in `test/observables/structure_order.jl`.
- Zero new package dependencies and zero changes to existing golden files.
