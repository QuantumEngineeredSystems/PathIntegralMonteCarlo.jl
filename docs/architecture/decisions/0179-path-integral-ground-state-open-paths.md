# 0179: Path integral ground state (PIGS) with open imaginary-time paths

Date: 2026-12-30
Status: Accepted
Related: ADR 0130, ADR 0134, ADR 0146, ADR 0164

## Context

Finite-temperature PIMC samples the thermal trace $Z(\beta) = \mathrm{Tr}(e^{-\beta H})$ over
closed imaginary-time worldlines with $M$ links and $\beta = M \tau$, summing over bosonic
permutations. At zero temperature ($T = 0$), the bosonic ground state is nodeless and
coincides with the distinguishable-particle ground state. Path Integral Ground State (PIGS;
Sarsa, Schmidt and Magro, J. Chem. Phys. 113, 1366 (2000)) projects a symmetric trial
wavefunction $\psi_T$ over finite imaginary time $\beta$ via open worldlines:

$$Z_{\mathrm{PIGS}}(\beta) = \langle \psi_T | e^{-\beta H} | \psi_T \rangle.$$

Open paths remove the need for permutation or worm exchange sampling, give exact
ground-state energies at any projection length $\beta$ via the mixed local-energy estimator
at the path ends when $\psi_T$ approaches the ground state, and provide the foundation for
zero-temperature one-body density matrices and Renyi entanglement entropy estimators.

## Decision

1. **Imaginary-time boundary condition as a concrete type (`src/trial_wavefunction.jl`).**
   Introduce a closed boundary hierarchy and parameterise `System` on `T <: AbstractTimeBoundary`:
   - `abstract type AbstractTimeBoundary end` (`public`).
   - `struct PeriodicTime <: AbstractTimeBoundary end` (`export`, default of `System(...; time = PeriodicTime())`).
   - `struct OpenTime{W <: AbstractTrialWavefunction} <: AbstractTimeBoundary; trial::W; end` (`export`).

   `PeriodicTime` is a zero-size singleton type. Every `OpenTime` branch in `System`, moves,
   and observables is resolved at compile time via `is_open_time(s::System) = s.time isa OpenTime`
   (or direct dispatch on `s.time`). Existing `PeriodicTime()` chains compile to identical code,
   add zero bytes to `sizeof(System)`, incur zero runtime overhead, and remain bit-identical to
   all recorded golden chains.

   For `juliac --trim=safe`, `System` gains one type parameter `T <: AbstractTimeBoundary` (from
   15 to 16). Existing periodic workloads instantiate only `PeriodicTime` and add no new
   specializations; PIGS workloads instantiate `OpenTime{W}` only for the concrete trial
   wavefunctions exercised. Boundary validation in `check_move` and `check_observable` reads a
   plain `open_time::Bool` field on `SystemFacts` (ADR 0146), avoiding specialization of
   validation code on `OpenTime{W}`.

2. **Bead count, link count, projection time, and action endpoint weights.**
   An `OpenTime` system holds $M \ge 3$ beads ($j = 1, \dots, M$) and $M - 1$ links
   ($j \to j + 1$ for $j = 1, \dots, M - 1$, with link $M$ absent and `next[p] == p` fixed to
   the identity permutation). Total imaginary time is $\beta = (M - 1) \tau$, so specifying
   `τ` yields `M = round(Int, β / τ) + 1` and `τ = β / (M - 1)`.

   With symmetric factorisations of one time step (or two steps for `Chin`), the end beads
   $j = 1$ and $j = M$ carry half the slice potential and force weights (`endpoint_factor` equal
   to $1/2$ at $j \in \{1, M\}$ and $1$ at $2 \le j \le M - 1$):
   - `Primitive()`: $c_1 = c_M = 1/2$, interior $c_j = 1$, $d_j = 0$ for any $M \ge 3$.
   - `TakahashiImada()`: $c_1 = c_M = 1/2, d_1 = d_M = 1/24$, interior $(1, 1/12)$ for any $M \ge 3$.
     Note that while the eigenvalues of the Takahashi-Imada transfer operator are fourth order,
     its eigenvectors carry an $O(\tau^2)$ similarity shift, so `MixedEnergy` is $O(\tau^2)$
     under `TakahashiImada` whereas `Chin` is fourth order as an operator.
   - `Chin(; α)`: requires odd $M = 2P + 1 \ge 3$ on `OpenTime` (whereas `PeriodicTime`
     requires even $M$), yielding $P$ symmetric two-step blocks with end weights
     $(c_1, d_1) = (c_M, d_M) = (1/3, \alpha/9)$, interior odd $(2/3, 2\alpha/9)$, and even
     $(4/3, 2(1 - \alpha)/9)$.
   Pair links $j = 1, \dots, M - 1$ automatically accumulate half endpoint weights at $j = 1$
   and $j = M$ for every primitive and `Chin`-weighted pair potential without special-casing.

3. **Public trial wavefunction extension interface.**
   Declare `public AbstractTrialWavefunction, log_trial, trial_gradient, trial_gradient!,
   trial_laplacian, local_energy`. A slice configuration is passed as an `AbstractMatrix{Float64}`
   of shape `dim × N` (`view(s.r, :, j, 1:N)`), which is allocation-free.
   - `log_trial(ψ, R, cell)` returns $\ln \psi_T(R)$ (or `-Inf` where $\psi_T = 0$).
   - `trial_gradient!(g, ψ, R, cell)` writes $\nabla_p \ln \psi_T(R)$ into `g[:, p]` in place
     (`trial_gradient` is a convenience allocating wrapper).
   - `trial_laplacian(ψ, R, cell)` returns $\sum_{p=1}^N \nabla_p^2 \ln \psi_T(R)$, keeping
     log-derivatives additive under products of trial factors.
   - `local_energy` evaluates $E_L(R) = -\lambda (\nabla^2 \ln \psi_T + |\nabla \ln \psi_T|^2) + V(R)$
     using `s.work.slice` as scratch space (zero allocations).
   Export three concrete trial wavefunctions: `ConstantTrial()`, `GaussianTrial(α)`, and
   `JastrowTrial(b; power = 5.0, rcut = Inf)` (McMillan pair Jastrow with $C^1$ shifted-force
   truncation at `rcut`). `MixedEnergy` enforces periodic boundary regularity ($\psi_T \in H^2(\mathbb{T}^{dN})$):
   `rcut <= L / 2` for `JastrowTrial` and $\alpha (L / 2)^2 \ge 18$ or a confining box margin
   for `GaussianTrial`.
   Built-in trial wavefunctions specialize incremental single-particle `log_trial_diff`; custom
   subtypes fall back to an allocation-free full evaluation using `s.work.slice`.

4. **Open-path moves and dedicated `EndReshape`.**
   - `Displace` and `MultiTryDisplace` skip link $M$ and add
     $\Delta \ln \psi_T(R_1) + \Delta \ln \psi_T(R_M)$ on `OpenTime`.
   - `Reshape` draws $j_0 \in 1:(M - m)$ uniformly on `OpenTime` so every bridge stays strictly
     interior ($1 \le j_0 < j_0 + m \le M$), never wrapping across $M \to 1$ and never touching
     the end beads.
   - Export `EndReshape(slices; weight = 1, target = (0.6, 0.8), scale = 1.0)` to regrow either
     the left end ($j = 1 \dots m$, anchored at $m + 1$) or right end ($j = (M - m + 1) \dots M$,
     anchored at $M - m$) by a free-particle random walk (`free_walk!`) with length
     $m \in 1 \dots \mathrm{clamp}(\mathrm{slices}, 1, M - 1)$. Separating `EndReshape` from
     `Reshape` allows single-link end moves ($m = 1$) and independent acceptance tuning of the
     unpinned free walk versus pinned interior bridges.
   - `canonical_moves(s)` returns `(Displace, Reshape, EndReshape)` on `OpenTime` and
     `(Displace, Reshape, Permute)` on `PeriodicTime`. `worm_moves(s)` throws `ArgumentError`
     on `OpenTime`.
   - `log_weight` and `log_ratios` cover `OpenTime` and `EndReshape` so every move's acceptance
     is checked against the brute-force oracle (ADR 0130, ADR 0134).

5. **PIGS observables and middle-slice convention.**
   - Export `MixedEnergy(s)`: evaluates $\frac{1}{2}(E_L(R_1) + E_L(R_M))$ on `OpenTime` for
     smooth pointwise pair potentials (refused for exact pair propagators and hard cores whose
     Hamiltonian includes singular boundary conditions not captured by pointwise $V(r)$).
   - Export `PotentialEnergy(s)`: diagonal potential energy $V_{\mathrm{ext}} + V_{\mathrm{pair}} + N v_{\mathrm{self}}$,
     evaluated at `j_mid = cld(M, 2)` on `OpenTime` (exact midpoint $(M + 1)/2$ at projection
     time $\beta / 2$ from both ends when $M$ is odd) and averaged across all slices on
     `PeriodicTime`.
   - `Density`, `PairDistance`, and `PairCorrelation` sample only the middle slice
     `j_mid = cld(M, 2)` on `OpenTime`, with single-slice normalization, while remaining
     unchanged on `PeriodicTime`. Under `Chin(; α)`, middle-slice diagonal observables
     (`Density`, `PairDistance`, `PairCorrelation`, `PotentialEnergy`) use the single-slice
     fourth-order operator similarity shift of `docs/derivations.md` §31 (unshifted for odd
     `j_mid`, `(τ²λ/3) F` for even `j_mid`) rather than the periodic-trace `(2d/c) τ²λ F` shift,
     eliminating the $O(\tau^2 \alpha)$ single-slice bias.
   - `ThermodynamicEnergy` evaluates the exact finite-$M$ open-path derivative
     $-\partial \ln Z_{\mathrm{PIGS}} / \partial \beta = -\frac{1}{M - 1} \partial \ln W / \partial \tau$
     on `OpenTime` (supporting exact pair propagators and powering the `thermalise!` sampling
     interval probe).
   - Export `projection_convergence(betas, observables; sigma = 2.0)` to test agreement between
     the two largest projection times within `sigma` combined standard errors (requiring finite
     means, positive finite errors, and binning plateaus on both of the last two estimates) and
     report the differences, pulls, and binning plateau flags.
   - `OperatorITCF` reads lag $k$ on the pairs of slices nearest the middle, one rule for every correlator
     (`lag_starts`, next to `middle_slice`; `docs/derivations.md` §54.5).
   - `FidelitySusceptibility` cuts the path once, at the middle slice, whose action is shared equally, and is the covariance
     of the two sides without the factor 1/2 of the ring (§54.6). It needs odd `M`, and `M = 4k + 1` under `Chin`.
   - `ParameterDerivative` takes `ThermodynamicEnergy` and custom observables.

6. **Explicit boundary refusals.**
   Every incompatible combination throws `ArgumentError` at construction or entry:
   - `GrandCanonical` ensemble on `OpenTime`.
   - Even `M` with `Chin` on `OpenTime`.
   - `Permute`, `Wind`, `OpenClose`, `AdvanceRecede`, `Swap`, `EventChainDisplace` on `OpenTime`;
     `EndReshape` on `PeriodicTime`.
   - Observables of closed paths, of finite temperature or of a fluctuating particle number, which an open path does not
     define: `PermutationCycles`, `WindingNumber`, `WindingSuperfluidFraction`, `SuperfluidTensor`,
     `RotationalSuperfluidFraction`, `SpecificHeat`, `ParticleNumber`, `Compressibility`, and `frequency_moments`.
   - Estimators that move the path ends in the trial wavefunction: `VirialEnergy`, `CentroidVirialEnergy`, `Pressure`.
   - `FreeEnergyDerivative`: $\ln Z_{\mathrm{PIGS}}$ is no free energy, and its derivative reaches $\partial_\theta E_0$ only as
     $1/\beta$. The mean of `ParameterOperator` at the middle slices reaches it exponentially and covers the same parameters,
     those of exact propagators included.
   - Observables that are open for lack of an implementation, not for a physical reason: `OneBodyDensityMatrix`,
     `RegionDensityMatrix`, `CondensateFraction` and `GreensFunction` need a worldline cut at the middle slice;
     `StructureFactor`, `DensityITCF` and `ParameterDerivative` of `PairDistance` need the middle slices instead of a ring
     average; `LocalEnergyProfile` and `LocalPressureProfile` likewise.
   - `MixedEnergy` on `PeriodicTime`.
   - `CheckerboardEx`, `anneal!`, mixed `OpenTime`/`PeriodicTime` `Tempering` ladders, and
     `KernelEx` with `lanes_per_chain > 1` (deferred to #322) on `OpenTime`.

## Alternatives not adopted

- **Runtime boolean flag `open_time::Bool` with `Union{Nothing, AbstractTrialWavefunction}` on `System`.**
  Violates the zero-`Union` and concrete-field rules, boxes custom trial wavefunctions, and
  breaks `juliac --trim=safe`.
- **Folding open-end regrowth into `Reshape` instead of `EndReshape`.**
  Interior bridges require $m \ge 2$ and have higher acceptance than unpinned free walks of
  the same length; a single shared `slices` parameter cannot tune both independently or step
  the end bead by $m = 1$ link when $\psi_T$ or $V$ is steep.
- **Defining $\beta = M \tau$ on `OpenTime`.**
  With $M$ beads there are $M - 1$ kinetic links and total potential weight
  $1/2 + (M - 2) + 1/2 = M - 1$, so the true projection operator is $G_\tau^{M - 1} \approx e^{-(M - 1)\tau H}$.
  Setting $\beta = (M - 1)\tau$ ensures $\beta$ is the actual projection time and matches the
  exact midpoint $\beta / 2$ at `j_mid = (M + 1) ÷ 2` for odd $M$.
- **Returning $\nabla^2 \psi_T / \psi_T$ from `trial_laplacian` instead of $\nabla^2 \ln \psi_T$.**
  Log-derivatives $\ln \psi_T$, $\nabla \ln \psi_T$, and $\nabla^2 \ln \psi_T$ are additive
  under products $\psi_1 \psi_2$, simplifying composite trial wavefunctions while
  `local_energy` combines them once via $\nabla^2 \psi_T / \psi_T = \nabla^2 \ln \psi_T + |\nabla \ln \psi_T|^2$.

## Consequences

- Finite-temperature `PeriodicTime()` chains, observables, and golden records are bit-identical
  with zero overhead.
- `OpenTime` works across `SerialEx`, `ThreadedEx`, `KernelEx(HostLoop())`, `Tempering`,
  `TemperingBatch`, state checkpointing (`state_io.jl`, `STATE_VERSION = 10`, `hamiltonian_hash`),
  `log_weight`, and `log_ratios`.
- Open point: the energy for hard cores and exact propagators. `MixedEnergy` needs a pair potential to evaluate, which an
  exact propagator does not have, so `ThermodynamicEnergy` is the only estimator, and its variance grows with `M`. A virial
  estimator with the gradients of the trial wavefunction at the path ends would remove that growth.
- Future work (zero-temperature open-path one-body density matrix by cutting at the middle slice, Renyi swap entanglement
  entropy, and `EventChainDisplace` with endpoint trial events) builds directly on `OpenTime` without breaking its API.
