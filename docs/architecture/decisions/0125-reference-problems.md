# 0125. Reference problems: exact solver, test, script and results, and the Lieb-Liniger gas as the first

Date: 2026-12-23
Status: Accepted
Related: #14, #314, ADR 0036 (combined pull), ADR 0111 (pair-propagator centroid virial)

## Context

The claim that the package is a correct and efficient general PIMC solver is checkable only
against problems whose answer is exact or published and which a reader can rerun. The exact
finite-M dataset of #14 fixes a discretised action, so it validates the sampler for that
action; it says nothing about the continuum value. A reference problem is the complement: a
physical model with a known exact answer, the Trotter error of the action measured against it,
and a table anyone can regenerate. Hard spheres and He-4 are next, so the layout must not be
specific to the Lieb-Liniger gas.

The Lieb-Liniger gas on a ring has an exact answer at finite N from the Bethe ansatz, and the
package has its exact pair propagator, `LiebLinigerInteraction`. The pair-product action is
exact for N = 2 and has a three-body error for N > 2.

## Decision

**Layout, for every reference problem `<name>`.**

1. The exact solver is `test/helpers/<name>.jl`, in Base and standard libraries only. It
   returns the quantity the sampler estimates at the sampler's inputs (finite N, finite β,
   the package's units), never a thermodynamic-limit surrogate. It refuses input outside its
   domain with an `ArgumentError`.
2. One test file `test/scenarios/<name>_reference.jl` checks the solver against independent
   results (limits, a second solver, a closed form, a method that shares no equation with it)
   and runs one or two chains of seconds against it. It includes a test that fails if the
   mapping of units is wrong by a factor.
3. One script `benchmark/reference_problems/<name>.jl` reproduces the full table from the
   public API: `key=value` arguments, `mode=table|trotter|winding|single|summary|exact`,
   `case=k` selects the k-th entry so that a cluster array job runs one each, fixed seeds, one
   TSV line per chain, `out=file` appends. A README in that directory lists the problems.
4. The recorded output of the script is `benchmark/reference_problems/results/<name>_<mode>.tsv`,
   with the exact value and the pull in every line. Every number in an ADR is either in such a
   file, asserted by the test, or marked as computed by the solver. Rows run below the table's
   steps are marked as local in the header and replaced by the cluster rerun.
5. A time-step ladder is part of the problem whenever the action is not exact: the table is
   run at several M and `mode=summary` fits E(τ) = E∞ + a τ² with its χ² and the pull of E∞.
   A single-M row is a comparison at that M, not a claim of agreement with the continuum or of
   a bias below its error. The claim of the table is the fit over its ladder, and the committed
   local rows contain no complete ladder, so they make no such claim.
6. The ADR of a problem states the unit mapping, how each exact value was cross-checked, and
   the findings about the package.

**The Lieb-Liniger reference.**

*Units.* H = -λ Σ ∂² + g Σ_{i<j} δ(xᵢ - xⱼ), the convention of `System` and
`LiebLinigerInteraction(g)`. With H_LL = -Σ∂² + 2c Σδ of Lieb and Liniger, H = λ H_LL with
c = g/(2λ), γ = c/ρ = g/(2λρ), and every energy is λ times its Lieb-Liniger value. Check
independent of the Bethe equations: the first-order energy of the uniform state is
g N(N - 1)/(2L), tested at weak coupling with a failure if c is taken as g/λ or g/(4λ).

*Exact N-body energy.* `ring_gas_ground_energy` solves the Bethe equations
L kⱼ + Σₗ 2 atan((kⱼ - kₗ)/c) = 2π Iⱼ by damped Newton on the convex Yang-Yang function, from
the free-fermion rapidities; `g = Inf` is the Tonks-Girardeau gas. The solver is for g > 0 and
throws an `ArgumentError` otherwise (an attractive g has bound states that the quantum numbers
Iⱼ do not label).

*Finite temperature, option (a).* `ring_gas` sums e^{-βE} over every Bethe state with
E ≤ E₀ + 40/β, found by enumerating the quantum numbers Iⱼ under the rigorous bound
E ≥ λ(2π/L)² Σ max(0, |Iⱼ| - (N - 1)/2)² (each of the N - 1 phases shifts a rapidity by less
than π). The reference is the canonical E(β) of that N, not E₀. States above the window
weigh below e⁻⁴⁰ each; the energy of N = 4, γ = 3 differs between windows of 40/β and 50/β by
less than 10⁻¹³ (asserted in the test; windows of 30/β and 40/β differ by 6·10⁻¹², computed by the solver). Option (b), a β
with the excited weight below a fraction of the error, was rejected: `results/lieb_liniger_exact.tsv`
lists the ground energy, the first gap and E(β = 2) of every table case; at N = 8, γ = 0.1
the gap is 0.39 and E(2) - E₀ = 0.93, so the excited weight, which falls as e^{-β gap}, needs
β of order 20 to 30, and τ must stay at 1/16 or below, so M would grow to 400 or more.

*Winding sectors.* Adding a twist θ to the boundary condition of every particle shifts Iⱼ to
Iⱼ + θ/2π, and Z(θ) = Σ_W e^{iθW} Z_W with W the total winding of the worldlines round the
ring. `ring_gas_sectors` Fourier-transforms Z(θ) and Σ E e^{-βE} over 16 values of θ, which
gives the probability of every W, ⟨W²⟩ and the energy of the chain confined to each W.

*The table.* ρ = 1 (L = N), λ = 1/2, β = 2, γ ∈ {0.1, 1, 10, 100}, N ∈ {2, 4, 8}; N = 2 at
M = 32, N > 2 at M = 32, 64, 128. L ≥ 8√(2λτ) is the requirement of `System`; for N = 2 it
fixes τ ≤ 1/16.

## Measured

*Cross-checks of the exact value* (test/scenarios/lieb_liniger_reference.jl, all asserted):
- N = 2: `ring_gas` against `ring_pair`, a separate solver of the relative-momentum equation,
  in E and in Z, for four (g, β, L, λ): 10⁻¹².
- N = 3, finite coupling: exact diagonalisation in a plane-wave basis
  (`test/helpers/lieb_liniger_ed.jl`), which shares no equation with the Bethe solver,
  Richardson-extrapolated in the cutoff from nmax = 10, 20, 40, at L = 3, β = 2: relative
  difference 1.4·10⁻⁶ at g = 1 and 1.6·10⁻⁵ at g = 10 (asserted at 5·10⁻⁵). A review with its own
  code found 10⁻⁶ to 10⁻⁸ for N = 2 and 3.
- Tonks-Girardeau: E₀ = λ(2π/L)² N(N² - 1)/12 for N = 2 to 8 to 10⁻¹³; the canonical energy at
  β = 2 against the free-fermion cycle recursion Zₙ = (1/n) Σⱼ (-1)ʲ⁺¹ z(jβ) Zₙ₋ⱼ in 256-bit
  arithmetic, for N = 3, 4, 6, 8, to 10⁻¹¹.
- Thermodynamic limit: Richardson extrapolation of E₀/(N λ ρ²) from N = 100 and 200 agrees with
  e(γ) of the Lieb-Liniger integral equation (`lieb_liniger_bethe`) to 10⁻⁶ at γ = 0.1, 1, 10,
  100, and the error of N = 100 over that of N = 200 is 4 within 1 %: the finite-N correction is
  O(1/N²).
- Weak coupling: E₀ → g N(N - 1)/(2L), the correction being O(g²).

*Statistical efficiency.* `CentroidVirialEnergy` has a smaller error than
`ThermodynamicEnergy` for the same chain; the `@info` of the N = 2 test prints both (0.0037
against 0.017 at 10⁶ steps). The thermodynamic error grows with M, the centroid-virial one does
not. It needed `pair_action_gradients` for `LiebLinigerInteraction` (finding 1).

*Time step, N = 4, γ = 10, β = 2, L = 4* (`results/lieb_liniger_trotter.tsv`, mixed canonical
and worm chains, two to four per M, exact 4.33445). Pooled energy by M: 8: 4.1980 ± 0.0050;
12: 4.2730 ± 0.0062; 16: 4.3066 ± 0.0062; 24: 4.3312 ± 0.0077; 32: 4.3152 ± 0.0082;
48: 4.2898 ± 0.021; 64: 4.3366 ± 0.022.
- Measured at τ = 1/16 (M = 32): -0.019 ± 0.008 against exact. The fit below gives -0.0086
  there, which is fitted, not measured.
- Fit E∞ + a τ² with E∞ free: E∞ = 4.3354 ± 0.0045 (pull +0.2), a = -2.19, χ² = 9.1 for 5 dof;
  with E∞ fixed at the exact value χ² = 9.1 for 6 dof. Linear in τ is excluded (χ² = 27.5 for 5
  dof, E∞ 6.7 σ off), as is τ³ with E∞ free (E∞ 3.6 σ off). The τ² law is supported by this one
  case; it is not derived, and the three-body error of the pair product has not been shown to
  be O(τ²) in general.
- The bias is not the images neglected on the ring: their weight e^{-L²/(8σ)} would fall by
  3·10⁻⁴ per halving of τ, the measured bias by about 3.4.
- At τ = 1/4 (M = 8, same β and N, one worm chain of 8·10⁶ steps each): γ = 1 gives
  1.2591 ± 0.0035 against 1.2662 (-0.0071); γ = 0.1 gives 0.3556 ± 0.0030 against 0.3560.

*The table, local rows* (`results/lieb_liniger_table.tsv`, worm moves, 3 to 6 million steps,
single chains, errors by blocking): 16 comparisons with pulls between -1.95 and +1.94 and
Σ pull² = 17.4 for 16. They are single-M comparisons, each at the accuracy of its error (0.2 %
to 0.8 % of E, larger than the fitted bias of N = 4, γ = 10 at M = 32); they test the sampler
and the exact value, not the continuum. The ladders of N = 4 (M = 128) and N = 8 (M = 64, 128)
are the cluster's.

## Findings about the package

1. **`CentroidVirialEnergy` was unavailable for `LiebLinigerInteraction`** (no
   `pair_action_gradients`). Fixed in this branch: A = E w h/(F √σ |x|), B likewise in |x′|,
   C = E Q/(F σ) for a link on one side of contact and 0 for a crossing one (derivations §18),
   A = B = 0 at a bead exactly at contact, where the gradient jumps and its mean is the finite
   choice. Verified by finite differences on both sides and across contact
   (test/observables/propagator_virial.jl) and by agreement with the exact energy at N = 2, 3.
   `VirialEnergy` still needs a confining potential, so on a ring only `CentroidVirialEnergy`
   and `ThermodynamicEnergy` apply.
2. **`canonical_moves` cannot change the winding number of a one-dimensional ring with a
   repulsive core, from N = 3 on (#314).** `Permute` exchanges two particles, and in one
   dimension every permutation between the identity and the N-cycle has crossing worldlines. At
   a hard core a crossing link has zero weight, so the chain stays in W = 0 for any N ≥ 3 and
   samples the energy of that sector. Exactly (`ring_gas_sectors`, β = 2, ρ = 1, hard core or
   γ = 100, values computed by the solver unless marked): N = 3, E = 4.3865 for the full ensemble against 4.6366 confined to W = 0; N = 6,
   γ = 100: P(W = ±1) = 0.307, ⟨W²⟩ = 0.3206, confined 9.4867 against 9.2439 (asserted in the
   test), and the excesses 0.2428, 0.2324, 0.2174 for N = 6, 7, 8 (computed by the solver). With a
   finite coupling the exchange has a weight that falls with γ and the chain winds slowly:
   `results/lieb_liniger_winding.tsv` (γ = 100, 2·10⁶ steps) has N = 3 and 4 winding with the exact
   ⟨W²⟩ (0.657 ± 0.014 against 0.667; 0.522 ± 0.036 against 0.499), N = 6 partly (0.22 ± 0.07 against
   0.32) and N = 8 never (⟨W²⟩ = 0 in every sample, E = 12.733 ± 0.060 against 12.531, pull 3.4,
   the excess 0.20 against the exact 0.217). With `worm_moves` the same cases give ⟨W²⟩ = 0.638,
   0.449, 0.303, 0.244 (errors 0.02) and pulls of the energy between -0.8 and +0.2. The test
   pins the limit at three hard-core bosons: `canonical_moves` have ⟨W²⟩ = 0 and an energy
   of the W = 0 sector, `worm_moves` ⟨W²⟩ and an energy of the full ensemble. The error bar of
   a canonical chain does not show the problem, because the chain never leaves the sector;
   at N = 5 it hops rarely and its n_eff for the winding is small.
   **Decision (#314):** the worm is the tool for the winding sectors; no cyclic N-particle
   move is added. Not adopted: a move that proposes the N-cycle, since its acceptance falls
   exponentially with N, the same sectors are reached by `worm_moves`, and a move for one
   dimension alone is not general; a runtime diagnostic for W ≡ 0. Done instead: the docstrings of
   `canonical_moves`, `Permute` and `LiebLinigerInteraction` state the limit, and the reference table uses
   `worm_moves`, whose errors are about twice those of canonical chains for the same steps.
3. **The pair-product bias grows with N and γ and is not small at coarse τ:** 3.2 % of E at
   τ = 1/4 for N = 4, γ = 10. A table of N-body results at a single M of the usual size would
   not be exact; the ladder and its fit are part of the problem.

## Not adopted

- A reference value from the thermodynamic limit e(γ) at finite N: O(1/N²) deviation, larger
  than the errors of the table.
- A large β in place of the sum over states (option (b), above).
- Static tables of Bethe results copied from the literature: the value is computed from the
  equations, so a change of conventions cannot go unnoticed.
- `canonical_moves` for the table, because of finding 2.
- Adding the N-body ring values to `benchmark/reference_dataset/v1.tsv` in this change: they are
  not finite-M values of the sampled action (schema `continuum`); deferred.
- A second implementation of the Bethe ansatz for the script: it includes the test helper.

## Consequences

- The next reference problems (3D hard spheres, He-4, hard rods) add the same files and a
  README row; none changes the layout.
- The cluster runs the table (one array task per `case`, `out=` per task, then `mode=summary`
  pools them) and the τ ladder; a rerun replaces the local rows of results/.
- `CentroidVirialEnergy` is the energy estimator of the table; its variance does not grow with M.
- Any reference or application with a repulsive core in one dimension on a ring uses `worm_moves`.
