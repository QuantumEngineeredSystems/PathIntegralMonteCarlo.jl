# ADR 0181: 2D+1D Slab Ewald Summation and Natoli-Ceperley Optimised Breakup

- **Status:** Accepted
- **Date:** 2026-12-30
- **Context:** extends ADR 0115 and ADR 0175

## Context

ADR 0175 generalised `EwaldCoulombInteraction` and `EwaldDipolarInteraction` to arbitrary 3D
all-periodic orthorhombic cells `Box(Periodic(Lx), Periodic(Ly), Periodic(Lz))`. Two long-range
capabilities remained missing:

1. **2D+1D slab geometry (`Box(Periodic, Periodic, Open)` and axis permutations).**
   Quasi-2D Coulomb and dipolar bosonic gases confined along one open axis by a harmonic trap or
   optical plane wave cannot be modelled without spurious z-periodic images unless Ewald summation
   is performed over the two periodic axes only (Parry 1975; Mazars 2011).
2. **Natoli-Ceperley optimised breakup (`OptimisedBreakup`, `optimised_breakup`).**
   Gaussian Ewald splitting (`erfc(αr)/r` plus Gaussian-damped reciprocal sum) has an infinite
   real-space tail truncated at `rcut` and requires a relatively large `(r_c, k_c)` product for
   high accuracy. Natoli and Ceperley (1995) showed that splitting `1/r = φ_s(r) + φ_ℓ(r)` with a
   smooth finite-range polynomial on `[0, r_c]` minimizing the `|k| > k_c` Fourier tail in L₂
   achieves orders-of-magnitude smaller RMS error at the same `(r_c, k_c)`, while giving a
   strictly finite-range short-range potential `v_s(r) = 0` for `r >= r_c` that can be fed
   directly into the exact matrix-squaring `PairPotentialInteraction` (with `CellList` pruning
   when used standalone and O(1) range skips when combined with the long-range tail inside an
   `InteractionSum`).

## Decision

### 1. Concrete breakup policy parameter on `EwaldCoulomb` and `EwaldDipolar`

Parameterise `EwaldCoulombInteraction{B <: AbstractEwaldBreakup}`,
`EwaldDipolarInteraction{B <: AbstractEwaldBreakup}`, `EwaldCoulomb{V, B}`, and
`EwaldDipolar{V, B}` on a concrete breakup policy type:

- `GaussianBreakup <: AbstractEwaldBreakup` (the zero-field default);
- `OptimisedBreakup(; rcut = 0.0, kcut = 0.0, order = 6, smoothness = 0) <: AbstractEwaldBreakup`.

Zero `Union` types appear in fields, signatures, or return types: `prepare_interaction` returns
one concrete type `EwaldCoulomb{Vector{Float64}, B}` (or `EwaldDipolar{Vector{Float64}, B}`) for
both 3D all-periodic (`open_axis == 0`) and 2D+1D slab (`open_axis ∈ {1, 2, 3}`) cells, matching
the runtime-boundary design of `Box` (ADR 0164).

### 2. Overflow-free 2D+1D slab Ewald (`open_axis ∈ {1, 2, 3}`)

For any 3D cell with exactly two `Periodic` axes `(Lu, Lv)` (area `A = Lu * Lv`) and one `Open()`
axis `open_axis ∈ {1, 2, 3}`, `EwaldCoulombInteraction` and `EwaldDipolarInteraction` with
`GaussianBreakup()` evaluate the exact Parry/Mazars 2D+1D slab sum (`docs/derivations.md` §56.1):

- **Overflow-free `erfcx` kernel.** Every reciprocal factor `e^{±k z} erfc(k/(2α) ± α z)` is
  evaluated for `z_a = |z| >= 0` strictly through `erfcx` at non-negative arguments and
  non-positive exponentials:
  - `e^{k z_a} erfc(k/(2α) + α z_a) = exp(-E) * erfcx(k/(2α) + α z_a)` with
    `E = k²/(4α²) + α² z_a²`;
  - `e^{-k z_a} erfc(k/(2α) - α z_a) = exp(-E) * erfcx(u_-)` when `u_- = k/(2α) - α z_a >= 0`,
    and `2 * exp(-k z_a) - exp(-E) * erfcx(-u_-)` when `u_- < 0`.
  All `exp` arguments are `<= 0` and guarded against `0 * Inf = NaN` when `E > 745`, so values,
  gradients, and Hessians remain finite and accurate for arbitrarily large `|Δz|`.
- **Pure-Base `ewald_erf` and `ewald_erfcx`.** Both special functions are implemented in pure
  Base (Taylor series for `|u| <= 0.5`, Chebyshev/asymptotic `erfcx` beyond), keeping hot paths
  free of C library calls, GPU-compatible, and trim-safe under `juliac --trim=safe`.
- **Exact dipolar slab kernel.** Obtained by applying `-D (n̂ · ∇)²` to the slab Coulomb sum,
  including the `2 k_n n_z F₀'(k, z) sin(k_∥ · r_∥)` cross term for tilted dipoles and the
  `k_∥ = 0` Gaussian sheet term `(4 α √π D n_z² / A) exp(-α² z²)`. The 2D dipolar sum is
  absolutely convergent and identically traceless for both pair potentials and self-energies.
- **Axis-permutation symmetry.** Coordinates, dipole axes, gradients, and symmetric Hessians map
  between `(x, y, z)` and `(u, v, w)` via branchless helpers for `open_axis ∈ {1, 2, 3}`, while
  `canonical_halfspace` preserves bit-identical `V(r) === V(-r)` and `∇V(-r) === -∇V(r)`.

### 3. Natoli-Ceperley optimised breakup (`OptimisedBreakup` and `optimised_breakup`)

For 3D all-periodic cells (`open_axis == 0`), `OptimisedBreakup` splits `1/r = φ_s(r) + φ_ℓ(r)`
on `[0, r_c]` using an even polynomial in `u = 1 - (r / r_c)²` (`docs/derivations.md` §56.2):

    φ_ℓ(r) = (1 / r_c) [ Σ_{j=0}^p β_j u^j + Σ_{n=1}^K t_n u^{p + n} ]   (r <= r_c),
    φ_ℓ(r) = 1 / r                                                       (r >= r_c),

where `β_j = (2j - 1)!! / (2j)!!` are the exact Taylor coefficients of `(1 - u)^{-1/2}` at `u = 0`.
This basis has four decisive properties:

1. **Exact `C^p` smoothness at `r_c` and `C^∞` at `r = 0`.** Every radial derivative of
   `φ_s(r) = 1/r - φ_ℓ(r)` up to order `p` vanishes identically at `r = r_c` for all `t_n`.
   Default `p = 2` (Coulomb) and `p = 4` (Dipolar) make pair potentials, gradients, and Hessians
   strictly continuous at `r_c` with zero cutoff jump.
2. **Closed-form zero-cancellation 3D Fourier transform.** Using Sonine's spherical-Bessel
   integral, `φ̃_ℓ(k) = 4π r_c² [ (2p + 1)!! j_p(q)/q^{p+2} + Σ t_n 2^{p+n}(p+n)! j_{p+n+1}(q)/q^{p+n+1} ]`
   at `q = k r_c`, evaluated during `prepare_interaction` via Taylor series (`q <= 1.5`) or
   unconditionally stable downward Miller recurrence (`q > 1.5`).
3. **Scale-covariant L₂ minimization.** Minimizing the continuum tail integral
   `∫_{q_c}^∞ q^{2 + 2γ} |φ̃_ℓ(q)|² dq` (`γ = 0` Coulomb, `γ = 2` Dipolar) via composite 8-point
   Gauss-Legendre quadrature and pure-Julia column-equilibrated, column-pivoted Householder QR
   makes the optimal coefficients depend solely on `(q_c, p, K, γ)`. With auto-defaults
   `r_c = 0.45 * L_min` and `k_c = q_c(tol, γ) / r_c`, `q_c = k_c r_c` is strictly invariant
   under isotropic scaling `L -> s L`, preserving exact Euler homogeneity for `Pressure` (whereas
   explicit fixed `rcut > 0` or `kcut > 0` breaks box-scaling invariance and is refused by
   `Pressure`).
4. **Direct use inside the matrix-squaring pair action.** `optimised_breakup(U, cell; ...)`
   returns `(short, long, rcut, kcut, rms_error)`, where `short::BreakupShortRangePotential`
   implements `AbstractPairPotential` (`has_gradient = true`, `has_hessian = true`, exact zero
   for `r >= r_c`) and `long::EwaldCoulomb` holds only the smooth `|k| <= k_c` reciprocal table,
   background, and self-energy (`rcut = 0`). Combining `PairPotentialInteraction(short; rmax = rcut)`
   and `long` via `InteractionSum` puts the entire singular `1/r` short-range interaction into the
   exact pair-action table with O(1) short-range cutoff skips (while standalone
   `PairPotentialInteraction(short; rmax = rcut)` also activates `CellList` pruning).

### 4. Explicitly refused cells

- **`OptimisedBreakup` on 2D+1D slab cells:** refused with `ArgumentError` (identical in `System`
  and `system_facts`), because a spherical cutoff `r <= r_c` does not separate into `(r_∥, z)`
  factors in the 2D slab Fourier transform. Use `GaussianBreakup()` on slabs.
- **Slab `EwaldCoulomb` in the `GrandCanonical` ensemble:** refused by `System`, also as a term of an `InteractionSum`
  or inside a `ScaledInteraction`. The energy of `N` charges without a sheet of the opposite charge falls faster than
  linearly in `N`, so the sum over `N` diverges for every `μ` (`docs/derivations.md` §56.1) and `capacity` would set the
  answer. The sheet that neutralises `N` charges depends on `N`, which an external potential does not receive. Dipoles
  with a hard core have no such term and are accepted.
- **`EventChainDisplace` on slab Ewald and `OptimisedBreakup`:** `event_chain_supported` returns
  `false` for `open_axis != 0` or `OptimisedBreakup` (throwing `ArgumentError`): its
  event bounds hold for the 3D all-periodic Gaussian splitting only.
- **`Pressure` on slab cells, bare reciprocal-only `long` interactions, and fixed-cutoff
  `OptimisedBreakup`:** refused. A cell with an open axis has no volume, and `System` demands a confining potential
  on it, which `Pressure` refuses; `has_cell_scaling` is also `false` on a slab, for `long` (`rcut = 0`) and for a
  breakup with a cutoff that does not scale with the cell.

## Alternatives Considered

- **Separate `SlabEwaldCoulomb` type returned from `prepare_interaction`.** Rejected because `Box`
  encodes per-axis periodicity as runtime data, so returning a different struct type from
  `prepare_interaction(U, dim, τ, λ, cell::Box)` would introduce a `Union` return type, violating
  type stability and trimmability.
- **LPQ piecewise Hermite splines on `[0, r_c]` instead of constrained even polynomials in
  `u = 1 - (r/r_c)²`.** Piecewise splines require knot-interval binary search and 4-coefficient
  table indirection per hot-loop call, whereas the constrained `(1 - x²)^m` basis satisfies `C^∞`
  at `r = 0` and exact `C^p` at `r = r_c` automatically, has a single closed-form spherical-Bessel
  Fourier transform without cancellation, and evaluates value plus four derivatives in one
  branchless Horner pass with zero transcendental calls.

## Consequences

- `EwaldCoulombInteraction` and `EwaldDipolarInteraction` support all 3D orthorhombic cells and
  all three 2D+1D slab orientations across `Primitive`, `TakahashiImada`, `Chin`, `VirialEnergy`,
  `CentroidVirialEnergy`, `SpecificHeat`, `FreeEnergyDerivative` and `ParameterDerivative`. In the
  `GrandCanonical` ensemble the slab holds dipoles only.
- `OptimisedBreakup` and `optimised_breakup` provide orders-of-magnitude lower truncation error
  at fixed `(r_c, k_c)` and enable exact pair-action matrix squaring of the finite-range Coulomb
  short-range interaction inside `InteractionSum`.
- The error of an optimised breakup falls as a power of `k_c`, while that of the Gaussian splitting falls exponentially, so
  `tol` selects `k_c` by a fixed rule and does not bound the error. A calculation that needs an error near `1e-12` uses
  `GaussianBreakup()`.
- The slab Coulomb sum holds the interaction of the particles alone, without the field of a neutralising sheet: a sheet at
  `z0` is the external potential `2π g N |z - z0| / A`, which the user adds at fixed `N`. Without it the charges separate
  into layers.
