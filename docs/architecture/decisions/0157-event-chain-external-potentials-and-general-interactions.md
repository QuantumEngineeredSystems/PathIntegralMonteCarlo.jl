# 0157: Event-chain moves in external potentials and general Primitive interactions

Date: 2026-12-28
Status: Accepted
Related: #324, ADR 0108, ADR 0153

## Context

`EventChainDisplace` previously required `NoPotential()` and covered only harmonic, hard-rod,
contact, tabulated `PairPotentialPropagator`, and `PrimitivePairInteraction{AzizPotential}`
interactions under `Primitive()`. Every other external potential (`HarmonicTrap`,
`OpticalLattice`, `StandingWaves`) and the remaining `Primitive` interactions
(`LiebLinigerInteraction`, `InverseSquareInteraction`,
`PrimitivePairInteraction{TabulatedPairPotential}`, `EwaldCoulombInteraction`,
`EwaldDipolarInteraction`, and `InteractionSum` compositions thereof) were declared as
unsupported debt in `DECLARED_MOVES` and `DECLARED_EXECUTORS` (#324 item 6).

Two architectural questions arise when closing these two debt rows:
1. How to handle single-particle external potentials, which break translation invariance and
   have no partner cycle to lift activity to, without sacrificing global balance, zero-allocation
   hot loops, or bit-identical RNG streams for existing `NoPotential()` chains.
2. How to structure the keyed budget streams (ADR 0153) and event solvers for the remaining
   `Primitive` interactions so that every solver is exact (zero discretisation error),
   horizon-independent, concrete and trim-safe, and compatible with both host and workgroup
   (`KernelEx`) execution.

## Decision

### 1. Velocity reflection for external potentials and `external_event_distance`

Extend the lifted state space from `(R, P, C_a)` to `(R, P, C_a, σ)` with direction sign
`σ ∈ {-1, +1}` along the chosen axis `α` and uniform lifted stationary distribution
`π̃(R, P, C_a, σ) = π(R, P) / (2 N_c(P))` (derivation in `docs/derivations.md` §27). Pair
interactions lift `(C_a, σ) → (C_b, σ)` as before; external potentials generate an independent
event stream that reflects `(C_a, σ) → (C_a, -σ)` while keeping the active cycle `C_a`
unchanged. Because `λ_ext(+σ) - λ_ext(-σ) = ∂_{C_a, σ e_α} E_ext`, global balance holds
identically for any `N ≥ 1` (including `N = 1` and single-cycle configurations) and any
permutation `P`.

Each external potential implements `event_chain_supported(V)` (recorded in
`SystemFacts.event_chain_potential` at `System` construction) and `external_event_distance`
(declared `public` alongside `pair_event_distance`):
- `NoPotential`: returns `Inf` with zero RNG draws. `attempt!` and `attempt_wg!` test
  `has_ext = !(s.potential isa NoPotential)` at compile time, preserving the exact shortcut,
  performance, and golden RNG sequence of `NoPotential` chains.
- `HarmonicTrap`: exact piecewise quadratic inversion (handling periodic wrap at `±L/2` and
  both signs of `k`).
- `StandingWaves`: factorised per-bead, per-wave exact closed-form cosine inversion.
- `OpticalLattice`: allocation-free scalar derivative (`optical_lattice_deriv`) with exact
  constant-bound Lewis-Shedler thinning using the global derivative bound precomputed in
  `external_ec_context` (supporting both paired and unpaired lattices).
- Custom `AbstractPotential` subtypes without an `event_chain_supported` method are rejected at
  the boundary by `check_move` with an `ArgumentError`.

### 2. Key space extension (ADR 0153)

External factors of particle `p` take domain `0` of the segment key,
`external_seed(k, p) = splitmix_draw(splitmix_draw(k.key, 0), p)` (documented in `src/random.jl`).
Because pair and `InteractionSum` term keys use indices `≥ 1`, domain `0` is strictly disjoint
from all pair/term budgets. Within `EwaldCoulomb` and `EwaldDipolar`, each bead's sub-seed
`splitmix_draw(seed, j)` uses index `0` for the reciprocal-space thinning stream and indices
`≥ 1` for the real-space lattice images `(nx, ny, nz)`.

### 3. Exact event solvers for remaining `Primitive` interactions

All remaining `Primitive` interactions implement `event_chain_supported`, `ec_context` (when
precomputed scalar bounds are needed), and horizon-independent `pair_event_distance`:
- `LiebLinigerInteraction` and 1D `InverseSquarePropagator`: exact safeguarded Newton-bisection
  on the unique monotone increasing midpoint segment `m ∈ [-L/2, -d]` (with exact hard-wall
  handling at `m = -d` for 1D `InverseSquarePropagator`).
- 2D and 3D `InverseSquarePropagator`: exact partitioning of `[0, L/2]` into up to 6 smooth
  `joint_link` sub-intervals (independent of horizon) with upward jump checks at switching
  points, exact Newton-bisection on Region I, zero events on Region III, and rigorous
  local-bound Lewis-Shedler thinning on Region II using an exponent-free Local Souplet-Zhang
  (2006) + Gronwall parabolic gradient bound (hybridised with the Bessel-ratio
  Jacobi-Anger/Rayleigh bound at small `spread` and moderate `F`).
- `PrimitivePairInteraction{TabulatedPairPotential}`: exact piecewise-monotone cubic spline
  inversion using the analytic roots of each knot interval's quadratic derivative, linear inner
  extrapolation below `rmin`, and exact `Hard` entry/exit jumps at `min(rmax, V.rmax)`.
- `EwaldCoulomb` and `EwaldDipolar`: factorised reciprocal-space constant-bound thinning
  (precomputed `Kmax = Σ |w_m k_{m,α}|` in `ec_context`), exact hard-core collision at `rcore`
  (with defensive `prevfloat` rounding) for `EwaldDipolar`, exact real-space entry/exit jumps
  and monotone inversion for Coulomb, and rigorous local-bound real-space thinning for dipolar
  interactions using the sharp gradient norm `D (P(R) - 3 Q(R))`.
- `InteractionSum` composes all of the above automatically term-by-term via existing dispatch.

### 4. Executor parity

`attempt_wg!` in `ext/PIMCKernelAbstractionsExt/workgroup.jl` mirrors `attempt!` with parallel
evaluation of `external_event_distance` across lanes (`winner < 0` flips `dir = -dir`), so
`KernelEx` and `HostLoop` agree across external potentials and interactions. Fourth-order
actions (`TakahashiImada`, `Chin`) remain declared in `DECLARED_MOVES` and `DECLARED_EXECUTORS`
under `#324` item 6 for a dedicated follow-up because the force-squared term couples triples of
particles.

## Not adopted

- **Accept/reject wrapper for external potentials (Metropolis check at end of chain).** Breaks
  rejection-free sampling, requires re-evaluating the external potential after every chain, and
  degrades efficiency in stiff traps or deep optical lattices where chain lengths exceed the
  trap width.
- **Resampling the velocity direction uniformly over all `2d` axes on an external event.** Also
  valid, but reflection `(C_a, σ) → (C_a, -σ)` stays on the current axis `α`, requires no extra
  RNG draw, preserves the existing segment loop structure on both host and workgroup kernels,
  and mixes axes cleanly across moves.
- **Discretised fixed-step integration for `OpticalLattice`, 2D/3D `InverseSquarePropagator`, or
  Ewald potentials.** Introduces finite step-size bias and violates exact finite-M stationarity;
  exact inversion and provable-bound Lewis-Shedler thinning have zero discretisation error.
- **Including fourth-order actions (`TakahashiImada`, `Chin`) in this change.** The `|F_p|^2`
  force-squared term couples three-body configurations (`(p, q, r)`), requiring a three-body
  lifting structure distinct from single-particle reflection and pairwise lifting.
