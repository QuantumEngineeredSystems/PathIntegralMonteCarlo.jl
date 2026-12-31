# 0180: Anisotropic pair propagator table, analytical tail correction, and multi-τ tables

Date: 2026-12-30
Status: Accepted
Related: ADR 0091, ADR 0118, ADR 0157, ADR 0164

## Context

Previously, exact two-body pair propagators in `PathIntegralMonteCarlo.jl` were limited to
isotropic radial potentials (`PairPotentialInteraction` / `PairPotentialPropagator`,
`ContactInteraction`, `InverseSquareInteraction`, `LiebLinigerInteraction`,
`HardRodInteraction`) at a single time step `τ`, while anisotropic interactions were
limited to primitive bead-term Ewald sums in 3D (`EwaldCoulombInteraction`,
`EwaldDipolarInteraction`). Three capabilities are needed for Epic C (`#324`):

1. **Anisotropic pair propagator tables** for short-range or regularised anisotropic
   interactions in 2D (such as tilted dipolar gases, anisotropic cores, or ellipsoidal
   interactions) and uniaxial 3D systems (such as aligned dipoles or cylindrically symmetric
   potentials), supporting exact thermodynamic, virial, centroid-virial, pressure, specific
   heat, parameter derivative, and `EventChainDisplace` evaluation.
2. **Analytical long-range tail corrections** beyond the interaction cutoff `r_cut` in
   periodic cells, eliminating the slow $O(r_{\mathrm{cut}}^{d - p})$ truncation bias of
   dispersion tails (such as `AzizPotential` $-C_6 / r^6$) in energy and pressure while
   preserving exact finite-$M$ detailed balance in canonical and grand-canonical ensembles.
3. **Multi-`τ` propagator tables** storing several time-step levels (for example dyadic
   multiples `2^k τ` for multilevel/coarse-step evaluation or fractional `Chin` substeps
   `t_1 τ`, `t_2 τ`) in one concrete struct without re-squaring or dynamic dispatch.

## Decision

### 1. Anisotropic pair propagator (`AnisotropicPairInteraction` / `AnisotropicPairPropagator`)

We introduce the specification type `AnisotropicPairInteraction{P <: AbstractAnisotropicPairPotential}`
and the prepared propagator type `AnisotropicPairPropagator{A3 <: AbstractArray{Float64, 3}, A1 <: AbstractArray{Float64, 1}}`
(matching `PairPotentialInteraction` / `PairPotentialPropagator`), together with the
`public` extension interface `AbstractAnisotropicPairPotential` and
`anisotropic_pair_potential(V, rx, ry, rz) -> Float64` for inversion-symmetric potentials
$V(-\mathbf{r}) = V(\mathbf{r})$.

- **Coordinate representation and $C^2$ bicubic B-spline interpolation.**
  The pair action $u(\mathbf{r}, \mathbf{r}'; \tau)$ is decomposed into an end-point
  averaged diagonal term plus an off-diagonal quadratic correction in the relative
  displacement $\mathbf{s} = \mathbf{r}' - \mathbf{r}$:
  $$u(\mathbf{r}, \mathbf{r}'; \tau) = \frac{1}{2}\big[u_0(\mathbf{r}) + u_0(\mathbf{r}')\big] + s_a^2\,u_{2a}(\bar{\mathbf{r}}) + s_b^2\,u_{2b}(\bar{\mathbf{r}}),$$
  with $\bar{\mathbf{r}} = \frac{1}{2}(\mathbf{r} + \mathbf{r}')$, where $(s_a^2, s_b^2) = (s_x^2, s_y^2)$
  in 2D and $(s_a^2, s_b^2) = (s_{\parallel}^2, s_{\perp}^2)$ relative to the fixed
  uniaxial symmetry axis $\hat{\mathbf{n}}$ in 3D ($s_{\parallel} = \mathbf{s}\cdot\hat{\mathbf{n}}$,
  $s_{\perp}^2 = |\mathbf{s}|^2 - s_{\parallel}^2$), and the matching $\tau$ and $\tau^2$
  derivatives tabulated alongside $u$.
  - In **2D**, tables live on a uniform Cartesian grid $(x, y) \in [-r_{\max}, r_{\max}]^2$
    and are built by exact parity-split 2D Sine-DVR diagonalisation of the two-body
    relative Hamiltonian $H_{\mathrm{rel}} = -2\lambda\nabla^2 + V(x, y)$.
  - In **3D** (cylindrically symmetric about a unit axis $\hat{\mathbf{n}}$), tables live
    on $(r, w) \in [a, r_{\max}] \times [0, 1]$ where $w = (\hat{\mathbf{r}} \cdot \hat{\mathbf{n}})^2 = \cos^2\theta$,
    and are built by coupled partial-wave Sine-DVR $\otimes$ associated-Legendre
    diagonalisation for each conserved azimuthal quantum number $m \ge 0$ and parity
    $(-1)^{\ell}$. Using $w = \cos^2\theta$ enforces inversion symmetry automatically, keeps
    the angular coordinate scale-invariant ($\mathbf{r} \cdot \nabla w = 0$), and avoids
    polar coordinate singularities. For hard cores $a > 0$, the smooth residual is stored
    after factoring out the 3D image-wall term $\ln W_{\mathrm{wall}} = \ln(1 - e^{-(r-a)(r'-a)/\sigma})$,
    which is recombined before any cutoff taper.
  - Every tabulated field is fitted with globally $C^2$ tensor-product cubic B-splines
    using natural ($S'' = 0$) boundary conditions. All spatial gradients $\nabla_{\mathbf{r}} u$,
    $\nabla_{\mathbf{r}'} u$, scaling derivatives $(\mathbf{r}\cdot\nabla_{\mathbf{r}} + \mathbf{r}'\cdot\nabla_{\mathbf{r}'}) u$,
    virials, and `EventChainDisplace` convex-hull derivative bounds are exact analytical
    derivatives of the spline.
  - Under `CutoffMode.ShiftedForce`, a smooth $C^2$ radial quintic taper $W(r) W(r')$
    multiplies the complete pair action (including $\ln W_{\mathrm{wall}}$ for 3D hard cores)
    so it vanishes on the true circle/sphere $r = r_{\max}$ with zero value and zero first
    and second derivatives, avoiding Cartesian grid staircasing and eliminating boundary
    virial jumps.
  - Direct user-supplied constructors `AnisotropicPairPropagator(u0, du0; ...)` accept
    precomputed single-`τ` (`Matrix`) or multi-`τ` (`Array{Float64, 3}`) tables without
    running spectral diagonalisation.

- **Exact vector-link interface.**
  `AnisotropicPairPropagator` sets `is_anisotropic = true`, `is_exact_propagator = true`,
  `has_bead_terms = false`, `has_pair_action_second_derivative = true`, and
  `has_strength_parameter = true`, with `has_virial`, `has_pair_action_virial`, and
  `has_pair_action_gradients` enabled for smooth 2D and all 3D tables (and refused for 2D
  hard cores `core > 0`, where the Cartesian grid has no circular Dirichlet wall factor and
  virial/pressure estimators would omit the hard-disk surface term). Because
  `vector_link(U) = is_anisotropic(U) && !has_bead_terms(U)` is `true`, `link_geometry`
  returns the 11-tuple carrying both end separation vectors in 2D or 3D, so every move
  (`Displace`, `MultiTryDisplace`, `EventChainDisplace`, `Reshape`, `Permute`, `Wind`,
  `OpenClose`, `AdvanceRecede`, `Swap`), action (`Primitive`, `TakahashiImada`, `Chin`),
  and observable (`ThermodynamicEnergy`, `VirialEnergy`, `CentroidVirialEnergy`, `Pressure`,
  `SpecificHeat`, `FreeEnergyDerivative`, `ParameterDerivative`) works without dynamic
  dispatch or allocations.

### 2. Analytical tail correction (`CutoffMode.TailCorrected`)

We extend `@enumx CutoffMode Hard ShiftedForce TailCorrected` (zero `Union`, enum-based)
across `PrimitivePairInteraction`, `PairPotentialInteraction`, and
`AnisotropicPairInteraction`.

- **Exact homogeneous integrals.**
  At preparation time, adaptive Gauss-Kronrod quadrature (`QuadGK.quadgk` under $t = r_{\max}/r \in [0, 1]$)
  evaluates the per-pair volume-integrated energy and virial tails beyond $r_{\max}$:
  $$I_U = \int_{r > r_{\max}} V(\mathbf{r})\,\mathrm{d}^d\mathbf{r}, \qquad I_W = \int_{r > r_{\max}} (\mathbf{r}\cdot\nabla V(\mathbf{r}))\,\mathrm{d}^d\mathbf{r},$$
  verifying convergence ($r^d V(r) \to 0$ as $r \to \infty$) and using the exact integration-by-parts
  identity $I_W = -d\,I_U - r_{\max}^d \oint V(r_{\max}\hat{\mathbf{r}})\,\mathrm{d}\Omega$
  whenever an analytic radial derivative is not supplied. For a finite periodic cell of
  volume $V = L^d$, the prepared interaction stores `tail_energy = I_U / V` and
  `tail_virial = I_W / V` exposed via `public` `interaction_tail_energy` and
  `interaction_tail_virial`.
- **Action, detailed balance, and estimators.**
  Unlike `interaction_self_energy` (which scales linearly with $N$), the homogeneous tail
  scales with the number of distinct pairs $N(N - 1)/2$. Each pair of present links on a
  slice carries the uniform action contribution $-\tau u_{\mathrm{tail}}$ where
  $u_{\mathrm{tail}} = I_U / V$, giving total tail action
  $-\tau N_{\mathrm{pairs}}^{\mathrm{links}} u_{\mathrm{tail}}$ (equal to
  $-\beta \frac{N(N-1)}{2 V} I_U$ in `Sector.Z`, and tracked exactly per open/closed link
  in `Sector.G` across `OpenClose`, `AdvanceRecede`, `Tempering`, and population annealing).
  In `ThermodynamicEnergy`, `VirialEnergy`, and `CentroidVirialEnergy`, the energy receives
  $+\frac{N(N-1)}{2} u_{\mathrm{tail}}$; in `Pressure`, the pressure receives
  $$\Delta P_{\mathrm{tail}} = -\frac{N(N - 1)}{2 d V^2}\,I_W,$$
  which equals $\frac{1}{\beta}\partial_V \ln W_{\mathrm{tail}}$ under simultaneous box
  and cutoff scaling ($r_{\max} / L = \mathrm{const}$).
- **Refusal on open / infinite-volume cells.**
  In an open box (`Open`, $V = \infty$), a homogeneous bulk density $N(N - 1) / (2 V)$ is
  ill-defined for a finite trapped cloud. `prepare_interaction` refuses
  `CutoffMode.TailCorrected` when `L` is infinite or not supplied with an `ArgumentError`,
  rather than silently returning zero.

### 3. Multi-`τ` propagator tables

Both `PairPotentialInteraction` and `AnisotropicPairInteraction` accept a keyword
`tau_factors = (1.0,)` specifying positive multipliers of the system's base time step `τ`
(for example `(1.0, 2.0, 4.0)` or Chin substeps `(2/3, 1.0, 4/3, 2.0)`).

- Both `PairPotentialPropagator` and `AnisotropicPairPropagator` store all sorted `τ`
  levels in one concrete struct with a `taus::Vector{Float64}` field and level-indexed
  arrays (`level_action`, `level_derivative`, `level_second_derivative` for isotropic;
  3D B-spline coefficient arrays indexed by `level` for anisotropic).
- For `PairPotentialPropagator`, `dyadic_tau_chains` partitions requested `τ` levels into
  chains linked by powers of 2 and extracts every `2^k` snapshot from a single matrix
  squaring run without re-squaring. For `AnisotropicPairPropagator`, all `τ` levels reuse
  the single two-body spectral eigendecomposition.
- The `public` query interface `propagator_taus(U)`, `tau_level(U, τ)`,
  `pair_action_at_tau(U, ...)`, and `pair_action_derivative_at_tau(U, ...)` serves any
  tabulated level directly with zero allocations. Calling `prepare_interaction(U, dim, τ_k, λ, cell)`
  at another tabulated level switches the active level without re-squaring or
  re-diagonalisation: `AnisotropicPairPropagator` shares all B-spline arrays by updating its
  scalar `default_level` index, while `PairPotentialPropagator` slices the active 3D table
  from its shared 4D multi-`τ` storage so the returned propagator keeps the exact same
  concrete array type `Array{Float64, 3}` for `System`, `RungSlot`, and `Tempering`.

## Alternatives not adopted

- **Returning `0.0` for `CutoffMode.TailCorrected` in an `Open` cell.**
  Silently dropping the tail correction when a user explicitly requests
  `CutoffMode.TailCorrected` hides a modelling mismatch (bulk homogeneous tail in a trapped
  open cloud). Throwing `ArgumentError` at preparation time enforces errors at the boundary.
- **Full 4D `(rx, ry, rx', ry')` or 6D `(r, r')` dense tables for `AnisotropicPairPropagator`.**
  A 4D table with 40 points per coordinate would require $40^4 \times 8 \approx 20\text{ MB}$
  per field and break GPU cache locality and fast setup. The end-point averaged diagonal
  plus quadratic off-diagonal expansion $(u_0, u_{2a}, u_{2b})$ captures the exact diagonal
  pair action, the exact second-order off-diagonal curvature along the coordinate/symmetry
  axes, and the exact short-time Laplacian trace (so the isotropically averaged off-diagonal
  error vanishes at $O(\tau^2)$, while omitting non-separable off-diagonal shear cross terms
  at $O(\tau s^2) = O(\tau^2)$ pointwise) with compact 2D B-spline tables (~100 KB) and
  matches exact spectral matrix elements across practical PIMC time steps.
- **Parametrising `AnisotropicPairPropagator` on dimension (`AnisotropicPairPropagator{D}`)
  or using `Union` fields for optional off-diagonal tables.**
  Violates the design rule that problem data stays data and the zero-`Union` rule. Using
  a concrete `has_offdiag::Bool` flag with empty `0 x 0 x 0` arrays for diagonal-only
  user tables keeps one concrete type per array backend, zero `Union`s, full `Adapt`
  compatibility, and `juliac --trim=safe` compliance.
- **Using `interaction_self_energy` to carry the tail correction.**
  `interaction_self_energy` scales linearly with $N$ (as required for Ewald Madelung
  self-energies), whereas the homogeneous pair tail scales as $N(N - 1)/2$. Keeping
  `interaction_tail_energy` separate preserves exact $N$-dependence in `GrandCanonical`
  worm proposals and pressure estimators.
