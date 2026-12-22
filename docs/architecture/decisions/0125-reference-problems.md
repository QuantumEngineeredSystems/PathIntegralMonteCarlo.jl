# 0125. Reference problems: exact solver, test, script and results, and the Lieb-Liniger gas as the first

Date: 2026-12-23
Status: Accepted
Related: #14, ADR 0036 (combined pull), ADR 0111 (pair-propagator centroid virial)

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
   the package's units), never a thermodynamic-limit surrogate.
2. One test file `test/scenarios/<name>_reference.jl` checks the solver against independent
   results (limits, a second solver, a closed form) and runs one or two chains of seconds
   against it. It includes a test that fails if the mapping of units is wrong by a factor.
3. One script `benchmark/reference_problems/<name>.jl` reproduces the full table from the
   public API: `key=value` arguments, `mode=table|trotter|single|summary`, `case=k` selects the
   k-th entry so that a cluster array job runs one each, fixed seeds, one TSV line per chain,
   `out=file` appends. A README in that directory lists the problems.
4. The recorded output of the script is `benchmark/reference_problems/results/<name>_<mode>.tsv`,
   with the exact value and the pull in every line. Rows run below the table's steps are
   marked as such in the header and replaced by the cluster rerun.
5. A time-step ladder is part of the problem whenever the action is not exact: the table is
   run at several M and `mode=summary` fits E(τ) = E∞ + a τ² with its χ² and the pull of E∞.
   No agreement is claimed at a single M.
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
the free-fermion rapidities; `g = Inf` is the Tonks-Girardeau gas.

*Finite temperature, option (a).* `ring_gas` sums e^{-βE} over every Bethe state with
E ≤ E₀ + 40/β, found by enumerating the quantum numbers Iⱼ under the rigorous bound
E ≥ λ(2π/L)² Σ max(0, |Iⱼ| - (N - 1)/2)² (each of the N - 1 phases shifts a rapidity by less
than π). The reference is the canonical E(β) of that N, not E₀. States above the window
weigh below e⁻⁴⁰ each; the energy changes by 6·10⁻¹² between windows of 30/β and 40/β and
by 10⁻¹⁵ between 40/β and 50/β. Option (b), a β with the excited weight below a fraction of
the error, was rejected: at ρ = 1 the thermal shift E(β) - E₀ falls below 10⁻³ only at
β = 4 (N = 4, γ ≥ 10; N = 8, γ = 100), 8 (N = 4, γ ≤ 1; N = 8, γ = 10), 16 and 32 (N = 8,
γ = 1 and 0.1; each the first β of a doubling from 2), and τ must stay at 1/16 or below, so M would grow to 512.

*The table.* ρ = 1 (L = N), λ = 1/2, β = 2, γ ∈ {0.1, 1, 10, 100}, N ∈ {2, 4, 8}; N = 2 at
M = 32, N > 2 at M = 32, 64, 128. L ≥ 8√(2λτ) is the requirement of `System`; for N = 2 it
fixes τ ≤ 1/16.

## Measured

*Cross-checks of the exact value* (test/scenarios/lieb_liniger_reference.jl):
- N = 2: `ring_gas` against `ring_pair`, a separate solver of the relative-momentum equation,
  in E and in Z, for four (g, β, L, λ): agreement 10⁻¹⁵.
- Tonks-Girardeau: E₀ = λ(2π/L)² N(N² - 1)/12 for N = 2 to 8 to 10⁻¹³; the canonical energy at
  β = 2 against the free-fermion cycle recursion Zₙ = (1/n) Σⱼ (-1)ʲ⁺¹ z(jβ) Zₙ₋ⱼ in 256-bit
  arithmetic, for N = 3, 4, 6, 8, to 10⁻¹¹ (in double precision the recursion itself is wrong by
  3·10⁻³ of E at N = 8, which is why the test uses 256 bits).
- Thermodynamic limit: E₀/(N λ ρ²) at N = 25, 50, 100, 200 differs from e(γ) of the Lieb-Liniger
  integral equation (`lieb_liniger_bethe`) by -1.6·10⁻³, -4.0·10⁻⁴, -1.0·10⁻⁴, -2.5·10⁻⁵
  at γ = 100: a factor 4 per doubling, O(1/N²). Richardson from N = 100 and 200 reproduces
  e(γ) to 4·10⁻⁸ (γ = 0.1), 1.5·10⁻⁹ (1), 3·10⁻¹¹ (10), 7·10⁻¹⁴ (100).
- Weak coupling: E₀ → g N(N - 1)/(2L) with (E₀ - E₁)/g² = -0.4996 at N = 4, L = 6, g = 10⁻³.

*Statistical efficiency of the estimator.* `CentroidVirialEnergy` has errors 3 to 4 times
smaller than `ThermodynamicEnergy` at N = 4, M = 16 (0.0075 against 0.025 in 4·10⁶ steps),
that is 10 to 16 times fewer steps for the same error, and the thermodynamic error grows with
M. It needed `pair_action_gradients` for `LiebLinigerInteraction` (below).

*Time step, N = 4, γ = 10, β = 2, L = 4* (results/lieb_liniger_trotter.tsv; exact 4.33445).
Energy by M: 8: 4.1980 ± 0.0050; 12: 4.2730 ± 0.0062; 16: 4.3066 ± 0.0062; 24: 4.3312 ± 0.0077;
32: 4.3152 ± 0.0082; 48: 4.2898 ± 0.021; 64: 4.3366 ± 0.022 (two to four chains each, six
million steps or fewer). The fit E∞ + a τ² gives E∞ = 4.3354 ± 0.0045 (pull +0.2 against
exact), a = -2.19, χ²/dof = 9.1/5. At the table's τ = 1/16 the bias is -2.19/256 = -0.0086
(0.2 % of E), at τ = 1/32 -0.0021. The bias is the three-body error of the pair product, not
the images neglected on the ring (weight e^{-L²/(8σ)} would drop by 3·10⁻⁴ per halving of τ,
the measured bias by 3.4). It is of either sign: N = 4 is low, but see the finding below for N ≥ 6.
At τ = 1/4 (M = 8, β = 2) the same N = 4 gives -0.0075 ± 0.0021 at γ = 1 (0.6 % of E, one chain
of 8·10⁶ steps) and -0.0006 ± 0.0016 at γ = 0.1.

*The table, local rows* (results/lieb_liniger_table.tsv, worm moves, 3 to 6 million steps,
single chains, errors by blocking): 16 comparisons with pulls between -1.95 and +1.94, Σ pull²
= 17.4 for 16. The fitted bias at M = 32, N = 4, γ = 10 (-0.0086) is below the error of that
row (0.0235); the cluster rows are for resolving it.

## Findings about the package

1. **`CentroidVirialEnergy` was unavailable for `LiebLinigerInteraction`** (no
   `pair_action_gradients`). Fixed here: A = E w h/(F √σ |x|), B likewise in |x′|,
   C = E Q/(F σ) for a link on one side of contact and 0 for a crossing one (derivations §18),
   verified by finite differences on both sides and across contact (test/observables/propagator_virial.jl)
   and by exact agreement at N = 2, 3, 4, 6. `VirialEnergy` still needs a confining potential,
   so on a ring only `CentroidVirialEnergy` and `ThermodynamicEnergy` apply.
2. **`canonical_moves` do not sample the cyclic-permutation sector of strongly coupled bosons
   on a ring for N ≥ 6.** At γ = 100, β = 2, M = 32, L = N, 1.5·10⁶ to 3·10⁶ steps and several
   seeds, N = 6, 7, 8 give E = 9.51 ± 0.04, 11.09 ± 0.05, 12.77 ± 0.05 against exact
   9.244, 10.887, 12.531 (pulls 6.3, 4.1, 5.0), unchanged between M = 32 and 64 (so not the
   action), the same with `ThermodynamicEnergy` and, with it, for `HardRodInteraction(0)` at N = 8
   (13.20 ± 0.06 against 13.027). `WindingNumber` is exactly 0 in every sample for N = 6 and 8, while at
   N = 4 and 5 it fluctuates (mean 0.5 and 0.27) and `PermutationCycles` shows 48 % and 34 %
   of the particles in cycles. In the cyclic sector every particle moves to its neighbour's
   place, the centre of mass shifts by L/N, and the sector has the relative weight
   e^{-a}, a = L²/(4λβN) = N/(4λβ) at ρ = 1; the mean excess of a chain stuck in the identity sector,
   (a/β) Σₖ k² e^{-ak²}/Σₖ e^{-ak²}, is 0.23, 0.23, 0.21 for N = 6, 7, 8, against the measured
   0.27 ± 0.04, 0.20 ± 0.05, 0.25 ± 0.05. With `worm_moves` the same cases give 9.264 ± 0.080,
   and 12.452 ± 0.089 and 12.513 ± 0.093 (pulls +0.25, -0.88, -0.18), and `WindingNumber`
   fluctuates (0.31 and 0.23). The mechanism is the evidence of the measurements, not a
   proof: transpositions of neighbouring particles have a weight that vanishes with the coupling, and
   the full N-cycle is reached only through them. The error of a canonical chain does not show it
   (n_eff 7000 to 11000), because the chain never leaves the sector. A move that proposes the
   cyclic permutation, or a collective shift, is needed; not done here. The reference table uses
   `worm_moves`, whose errors are about twice as large for the same steps.
3. **A chain that hops rarely between sectors has an error that is too small:** N = 5, γ = 100
   canonical, `PermutationCycles` and `WindingNumber` have n_eff of 74 and 61 in 1.5·10⁶ steps.
   The energy error there is probably calibrated by the blocking, but it is a lower bound on
   what such a chain resolves.
4. **The pair-product bias grows with N and γ and is not small at coarse τ:** 3.2 % of E at
   τ = 1/4 for N = 4, γ = 10. A table of N-body results at a single M of the usual size would
   not be exact; the ladder and its fit are part of the problem.

## Not adopted

- A reference value from the thermodynamic limit e(γ) at finite N: O(1/N²) deviation of 10⁻⁴ to 10⁻³,
  larger than the errors of the table.
- A large β in place of the sum over states (option (b), above).
- Static tables of Bethe results copied from the literature: the value is computed from the
  equations, so a change of conventions cannot go unnoticed.
- `canonical_moves` for the table, because of finding 2.
- Adding the N-body ring values to `benchmark/reference_dataset/v1.tsv` in this change: they are
  not finite-M values of the sampled action (schema `continuum`), so they would sit beside the
  N = 2 rows already there; deferred.
- A parallel implementation of the Bethe ansatz for the test and for the script: the script
  includes the test helper.

## Consequences

- The next reference problems (3D hard spheres, He-4, hard rods) add the same four files and a
  README row; none changes the layout.
- The cluster runs the table: one array task per `case`, `out=` per task, then
  `mode=summary` pools them. A rerun replaces the local rows of results/.
- `CentroidVirialEnergy` is the energy estimator of the table; its variance does not grow with M.
- Finding 2 needs an issue and a move or a diagnostic (a warning when `WindingNumber` of a
  canonical run on a ring is identically zero at a thermal weight of the cyclic sector above 10⁻²).
