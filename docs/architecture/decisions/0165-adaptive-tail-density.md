# 0165: Adaptive grid tail density for grand-canonical OpenClose

Date: 2026-12-29
Status: Accepted
Related: ADR 0030, ADR 0046, ADR 0164

## Context

In the grand-canonical worm algorithm (ADR 0030, ADR 0046, docs/derivations.md §12.8),
`OpenClose` inserts a new worldline by drawing its tail position `x` from a proposal density
`q(x)` on the simulation cell and growing the remaining `M - g` links as a free random walk.
Under ADR 0046, `q(x)` was selected purely from the potential type: a wrapped one-particle
thermal Gaussian in a `HarmonicTrap`, and uniform `q(x) = V^{-1}` for every other potential.

For structured external potentials such as deep `OpticalLattice` or `StandingWaves` fields,
quasicrystals, or user-defined custom potentials (such as periodic double wells or anharmonic
confining landscapes), the particles localize sharply around the potential minima while
leaving most of the cell volume at high potential energy. Uniform insertion proposes most
tails inside high-potential barriers where `exp(-tau * sum(V))` is exponentially small,
causing both `Insert` and `Remove` acceptances to collapse and slowing grand-canonical mixing.

We need a general tail proposal density that adapts automatically to the equilibrium bead
density of any external potential during thermalisation, remains strictly positive everywhere
for ergodicity, freezes during measurement to preserve exact detailed balance, allocates
nothing on the hot path, and works with the executors, `Replicas`, `Tempering`,
`TemperingBatch`, state checkpointing, and `juliac --trim=safe`.

## Decision

1. **Concrete tail-density policy types (`src/moves.jl`).**
   Introduce an abstract policy root and two concrete exported policy types, with zero
   `Union` types anywhere:
   - `public AbstractTailDensity` (non-exported abstract root).
   - `export AnalyticTail <: AbstractTailDensity`: zero-size singleton for the densities of
     ADR 0046 and ADR 0170 (wrapped thermal Gaussian for `HarmonicTrap`, uniform for all other
     potentials on an all-periodic cell, and on an open axis the Gaussian of the cloud). Default for `OpenClose(slices; ...)` and `worm_moves(s; ...)`, so all
     existing chains and golden reference files remain bit-identical.
   - `export AdaptiveTail{A <: AbstractArray{Float64}} <: AbstractTailDensity`: holds
     runtime grid parameters (`dim::Int`, `nbins::Int`, `floor::Float64`,
     `smoothing::Float64`) and three pre-allocated concrete arrays of
     length `K = nbins^dim` (`counts`, `cdf`, `logp`).
   - Parameterise `OpenClose{F, L, B, S, T <: AbstractTailDensity}` on `tail::T` and accept
     `tail = AnalyticTail()` in `OpenClose` and `worm_moves`, duplicating `tail` on
     construction so every move owns its mutable buffers.
   - Provide `public tail_density(move::OpenClose, s::System, x::AbstractVector{Float64})`
     to inspect `q(x)` without exposing internal struct fields.

2. **Grid layout, periodic smoothing, and strict positivity floor (docs/derivations.md §43).**
   Partition the periodic `Box` into `nbins` equal bins per axis (column-major linear index
   matching `Density` and `Cells`; defaults `32` in 1D, `16` in 2D, `8` in 3D; hard cap
   `MAX_TAIL_BINS = 65_536` cells to prevent accidental memory blow-up).
   At each rebuild from accumulated bead weights `counts`:
   - Apply single-pass periodic nearest-neighbour smoothing with weight `smoothing in [0, 1]`
     (default `0.25`):
     `c_smooth[k] = (1 - s) * c[k] + (s / (2 * dim)) * sum(c[nbr])`.
     Because `counts` is read without overwriting, smoothing requires zero scratch memory and
     exact mass conservation holds by periodicity.
   - Mix with the uniform distribution at weight `floor in (0, 1]` (default `0.05`):
     `p[k] = (1 - floor) * p_hat[k] + floor / K`.
     This guarantees `q(x) = p[k(x)] / V_cell >= floor / volume(cell) > 0` everywhere on the
     cell for ergodicity and caps the worst-case `Remove` log-density penalty at
     `log(floor / volume(cell))`.
     The constructor refuses a floor below `1e-9` per cell, which the rounding of the
     cumulative sum could swallow.
   - Jointly normalise `cdf` and `logp` by `sum(p)` so `cdf[K] == 1.0` and
     `sum(exp.(logp)) == 1.0` to machine precision.
   - Before any bead samples are accumulated (`sum(counts) == 0`), `q(x)` stays exact
     uniform `1 / volume(cell)`.
   - Sampling draws a cell index via O(log K) binary search on `cdf` followed by uniform
     intra-cell coordinates; evaluation is a single O(1) lookup of `logp[k(x)]`.

3. **Window-driven accumulation, epoch decay, and strict freezing.**
   - During thermalisation (`tune == true`), `tune!(move::OpenClose, s)` bins one closed-sector
     slice `j = mod1(attempts(move), s.M)` per `OpenClose` attempt of a grand-canonical system
     (the canonical ensemble inserts no worldline and counts nothing) (O(N) work, zero RNG
     draws, weighted by `first(slice_weights(s.action, j))` for `Chin` compatibility).
   - `cdf` and `logp` are rebuilt strictly at `window_full` (every `TUNE_EVERY = 100`
     `OpenClose` attempts). When `SectorLedger` rolls an epoch (every `16, 32, 64, ...`
     windows), `counts` is halved after the rebuild to downweight early burn-in transients.
   - Every system owns its grid. `Replicas`, the rungs of a `Tempering` ladder and the chains of a
     batch start from copies and learn their own. Swaps exchange configurations and leave the
     moves with the rung, and the resampling of population annealing copies configurations only,
     so grids are never mixed.
   - `settle!` and `resume!` do not modify `AdaptiveTail`. Therefore splitting `thermalise!`
     into multiple calls of the same total step count produces bit-identical chains, matching
     `Displace`, `Reshape`, and `OpenClose` sector-weight tuning.
   - During `measure!` (`tune == false`), `tune!` is never called: `counts`, `cdf`, and `logp`
     are strictly frozen, so `q(x)` is configuration-independent and `Insert`/`Remove` satisfy
     exact detailed balance identically.

4. **Boundary checks, executors, device adaptation, and `STATE_VERSION = 11`.**
   - `check_move(move::OpenClose, f::SystemFacts)` validates `tail.dim == f.dim` and
     `is_all_periodic(f.cell)`, next to its refusal of `OpenTime`, at the API boundary (`thermalise!`, `measure!`, `to_sector!`).
   - `batched` and `chain_view` in `src/chains.jl` pack `(counts, cdf, logp)` per chain under
     both `ChainFirst` and `ChainLast`; `copy_move!` copies them back; `same_static_move` in
     `src/gpu_tempering.jl` compares `(dim, nbins, floor, smoothing)`;
     `Adapt.@adapt_structure AdaptiveTail` in `ext/PIMCKernelAbstractionsExt.jl` adapts the
     arrays to device backends; `workgroup.jl` calls `resolve_tail(move, s)` and `draw_tail!`
     with `s.cell`. `CheckerboardEx` reuses `select_and_step!` directly.
   - Tested with `AdaptiveTail`: `Replicas` on `SerialEx`, `ThreadedEx`, `KernelEx(HostLoop())` in
     both layouts and `CheckerboardEx(HostLoop())`; `KernelEx` on `KernelAbstractions.CPU()` against
     `HostLoop`; `Tempering` on `SerialEx` and `TemperingBatch` on `KernelEx(HostLoop())` against
     exact finite-M values. Not tested: `DistributedEx`, `MPIEx` and GPU hardware.
   - Bump `STATE_VERSION` in `src/state_io.jl` from `UInt32(10)` to `UInt32(11)`. Append a
     1-byte tail tag (`TAIL_ANALYTIC = 1`, `TAIL_ADAPTIVE = 2`) to `OpenClose` records, and
     for `AdaptiveTail` store `(dim, nbins, floor, smoothing, counts, cdf, logp)` with full
     validation into temporaries before mutating the move.

## Alternatives not adopted

- **A grid on open axes.** The cell has no finite side there, so a grid needs a cut and a density
  beyond it that stays positive. `AdaptiveTail` refuses a cell with an open axis with an
  `ArgumentError`, and `AnalyticTail` covers it with the Gaussian of the cloud.

- **Replacing `AnalyticTail` globally as the default of `OpenClose`.**
  For `HarmonicTrap`, the analytic wrapped Gaussian already achieves 61 to 69 % insertion
  acceptance without thermalisation lag or grid discretization (ADR 0046), and changing the
  default draw order of `OpenClose` would invalidate all grand-canonical golden reference
  files and add per-chain memory to canonical or free-box runs that do not need a grid.
- **Configuration-dependent kernel density estimation around current beads.**
  As noted in ADR 0046, evaluating a KDE over all `N * M` beads costs O(NM) per insert and
  remove, requires careful exclusion of the removed worldline on the reverse move, and
  collapses to uniform whenever `N = 0`. A frozen grid costs O(1) to evaluate, O(log K) to
  sample, and remembers potential wells even at `N = 0`.
- **Static pre-computed classical Boltzmann grid `exp(-beta * V(x))`.**
  Does not account for quantum zero-point broadening (which strongly widens peaks in steep
  optical lattices compared to classical `exp(-beta * V)`), fourth-order force terms, or
  repulsive pair interactions that broaden or reshape the equilibrium density profile.
- **Rebuilding `cdf`/`logp` inside `settle!` at the end of `thermalise!`.**
  Would cause `thermalise!(s, m; steps = a); thermalise!(s, m; steps = b)` to diverge from
  `thermalise!(s, m; steps = a + b)` whenever `a` falls mid-window, violating the
  split-thermalisation invariance of `thermalise!`.
- **Storing a `Union{AnalyticTail, AdaptiveTail}` field in `OpenClose`.**
  Violates the zero-`Union` rule, boxes or branches on every insert/remove, and breaks
  GPU kernel specialization and trimmability.

## Consequences

- Grand-canonical `OpenClose` can now learn the spatial density of any periodic external
  potential (including `OpticalLattice`, `StandingWaves`, and arbitrary user-defined
  `AbstractPotential` types) during thermalisation and sample insertions with exact detailed
  balance during measurement.
- Wall time to a target error of `<N>`: a factor 1.30 ± 0.05 less than with `AnalyticTail` (error
  1.14 times smaller at equal time). Measured for ideal bosons in the lattice
  `OpticalLattice(-16.0, lattice_angles(1); scale = 0.25)` on a 4 × 4 cell (λ = 0.5, β = 1, M = 8,
  μ = -10.8, <N> = 2.9) with the default `worm_moves`, 32 chains of 5·10⁶ steps per density in
  turn on one core. A step costs 411 ns against 406 ns. The gain is much smaller than that of the
  insert acceptance, and the time of the thermalisation, equal for both, is left out.
- Existing `OpenClose(slices)` calls remain bit-identical with zero extra memory or runtime
  overhead.
- `AdaptiveTail` adds `3 * 8 * nbins^dim` bytes per chain (768 B in 1D, 6 KB in 2D, 12 KB
  in 3D at defaults) and zero hot-path allocations during both thermalisation and measurement.
- Binary state files written before `STATE_VERSION = 11` are rejected with a clear version
  mismatch error.
