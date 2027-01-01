# 0124. Pressure and specific heat at finite M

Date: 2026-12-23
Status: Accepted
Related: `docs/derivations.md` §35

## Context

A general path integral Monte Carlo code is expected to measure the pressure and the heat
capacity. Neither existed. Both are derivatives of $\ln Z_M$ of the discretised action that the
chain samples: the pressure with respect to the volume at fixed $M$, the heat capacity twice with
respect to $\beta$ at fixed $M$. A continuum estimator evaluated on a Trotter-discretised chain
carries an $O(\tau^2)$ bias that the other estimators of the package do not (§1, §9, §17), so
the derivation must be for the sampled weight. The pressure needs the scaling derivative of every
term of the action; the heat capacity needs the second $\tau$ derivative of every term and a
nonlinear estimate from fluctuations, whose error bar must include autocorrelation.

## Decision

1. **Two exported observables, built like the energy estimators.** `Pressure(s)` accumulates the
   per-sample pressure in a `BinningAccumulator`. `SpecificHeat(s)` accumulates the joint series
   $\varepsilon^2 - \partial_\beta\varepsilon$ and $\varepsilon$ in a `RatioAccumulator` and reads
   $C = \beta^2(\bar a - \bar b^2)$ through `delta_method`, the mechanism of `Compressibility`, so
   the error is the blocked error of the linearised series with the cross correlation of the two
   series. Both implement `estimate`, `replica_error` and `sample_count`, are batchable in
   `Chains`, and are CPU-only on `KernelEx` (`HostLoop`).

2. **Pressure: scaling derivative of the sampled action.** The kinetic part is the image-averaged
   squared link, so it is exact in a box that one link can cross; the pair part is
   $\tau\sum_j c_j\, r^2 U'/r$ at the minimum-image separation; the force part of
   `TakahashiImada` and `Chin` is $2\tau^3\lambda\sum_j d_j Q_j$ with the $Q_j$ that the virial
   energy already computes. Supported: `NoPotential` in a periodic box, canonical ensemble, no
   interaction or a primitive pair potential with `pair_gradient` (and `pair_hessian` under the
   force-corrected actions), for `Primitive`, `TakahashiImada` and `Chin`.

3. **Specific heat: second $\beta$ derivative of the sampled action.** The sample is the pair
   ($\varepsilon$, $\partial_\beta\varepsilon$), with $\varepsilon$ the existing
   `thermodynamic_energy`. The kinetic second derivative needs the variance of the squared link
   over the periodic images, computed locally with the images of the box, so it is exact for coarse
   links. The potential second derivative is $\tau\lambda|F|^2/2$ (`TakahashiImada`) or
   $6 d_j\tau\lambda|F|^2$ (`Chin`); a primitive pair potential is linear in $\tau$ and adds
   nothing. Supported: traps and periodic boxes, canonical ensemble, no interaction or a primitive
   pair potential (not an anisotropic Ewald interaction).

4. **Refusals at construction with an `ArgumentError`.** Pressure: external potentials (their
   volume derivative depends on how they scale), exact pair propagators and hard cores,
   anisotropic Ewald interactions, primitive potentials cut with a jump. In the grand-canonical
   ensemble it is the derivative of ln Ξ at fixed μ, the same estimator averaged over N. Specific heat: exact pair propagators, anisotropic Ewald interactions (accepted by
   the bead-term test but not validated against anything exact), and the grand-canonical
   ensemble.

5. **Continuity of the cut potential is enforced at the interaction.** `has_gradient` says that
   `pair_gradient` exists, not that the cut potential is continuous. A `TabulatedPairPotential`
   is zero above its last point, so `PrimitivePairInteraction(table; rmax)` with
   `CutoffMode.ShiftedForce` and `rmax` beyond the table, where the table is nonzero, shifts at a
   point where the potential has already been set to zero and the cut potential jumps at the
   end of the table. A check `check_shifted_force_support` in the constructors of `PrimitivePairInteraction` and
   `PairPotentialInteraction`, dispatched on the potential type (a no-op except for a table), refuses that case unless `V` and `V′` vanish at the extent. Every
   consumer is then correct, including `Pressure` and the force term of `TakahashiImada` and
   `Chin`, whose gradient would carry the same moving discontinuity. The actions themselves
   accepted such a table silently before; that is fixed here at the source, not in `Pressure`.

6. **No guard in `delta_method`.** The refusal of a zero denominator mean moved from
   `delta_method` into `ratio_terms` (the function a ratio passes) and `compressibility_terms`,
   so that the energy series of `SpecificHeat`, which is not a denominator, may have mean zero.

7. **One implementation of the link sums.** `link_sums` (sum of squared minimum-image links,
   their reach, and an optional per-bead sum taken in the same loop) serves `thermodynamic_energy`, `Pressure` and `SpecificHeat`; the image sums
   `image_moments`/`link_image_sums` carry the fourth moment that the specific heat needs.

## Measured

Every test compares with an exact finite-$M$ value; the pull is (estimate - exact)/error.

| Estimator | System | Exact | Estimate | Pull |
|---|---|---|---|---|
| $C$, `Primitive` | 3 bosons, 2D trap, $M = 6$ | 5.4736 | 5.675 ± 0.301 | 0.67 |
| $C$, `TakahashiImada` | 2 bosons, 1D trap, $\kappa = 2$, $M = 4$, $\beta = 2$ | 0.8033 | 0.7816 ± 0.0450 | -0.48 |
| $C$, `Chin` | same | 0.7538 | 0.7945 ± 0.0404 | 1.01 |
| $C$, `Primitive` | 2 free bosons, torus $L = 2$, $M = 3$ (images) | 0.7293 | 0.6984 ± 0.0333 | -0.92 |
| $P$, `Primitive` | 3 free bosons, 2D torus, $M = 8$ | 0.14288 | 0.14758 ± 0.00572 | 0.82 |
| $P$, `Primitive` | same, $M = 3$ (images) | 0.09683 | 0.09854 ± 0.00334 | 0.51 |
| $P$, `Primitive` | 2 distinguishable, ring, $\kappa = 3$ | -0.40241 | -0.40046 ± 0.00246 | 0.79 |
| $P$, `Primitive` | 2 bosons, same | -0.40267 | -0.40666 ± 0.00239 | -1.67 |
| $P$, `TakahashiImada` | 2 bosons, same | -0.44088 | -0.43747 ± 0.00253 | 1.35 |
| $P$, `Chin` | 2 bosons, same | -0.44135 | -0.43708 ± 0.00270 | 1.58 |
| $P$, `Chin` | 2 bosons, ring, $\kappa = 3$, $\beta = 4$, $L = 2.5$ | -0.35816 | -0.35885 ± 0.00213 | -0.33 |
| $C$, `TakahashiImada` | 2 bosons, 1D trap, no interaction, $\beta = 4$, $M = 4$ | 0.4076 | 0.4655 ± 0.0382 | 1.52 |
| $C$, `Chin` | same | 0.3405 | 0.3605 ± 0.0380 | 0.53 |

Mutation checks: removing the slice weight $c_j$ from the pair scaling moves the $\beta = 4$ Chin pressure to a pull of -12.2 (it was -2.6 at $\beta = 2$, which passed); setting the per-bead force curvature of `TakahashiImada` and `Chin` to zero moves the two trap heat capacities to pulls of 23.7 and 27.4 (the interacting cases never reach that code, since coupled forces go through the force sum).

The pair settings are chosen so that the force term separates the actions: the exact pressures
of `Primitive` and `TakahashiImada` differ by 0.038, 15 standard errors, and the exact heat
capacities by 0.45, about 10. The specific-heat references are central differences in $\beta$ of
the exact energies at fixed $M$; the pressure references are central differences in $L$ of the
exact $\ln Z$ (free bosons: closed form, and the transfer matrix of the pair on the ring, grid
sums extrapolated in $h^2$).

`observe!` of both observables allocates 0 bytes in the free, harmonic-pair `Primitive`,
`TakahashiImada` and `Chin` boxes and the trapped `Chin` case (`@allocated`), is proven
allocation-free statically by the allocation gate on the touched workloads, and is clean under
JET `@test_opt` and `@test_call`. The recorded goldens of every existing workload to which an
observable was added (`free_N4_M16`, `images_N3_M4`, `pair_N2_M10`, `takahashi_trap_N2_M8`,
`chin_trap_N2_M8`, `takahashi_pair_N3_M8`) are bit-identical, since observables draw no random
numbers. Two new workloads, `takahashi_box_N4_M10` and `chin_box_N3_M8`, carry the periodic
force-corrected cases, with new goldens.

## Not adopted

- **Pressure of exact pair propagators** from `pair_action_gradients`
  ($r\cdot\nabla_r u + r'\cdot\nabla_{r'}u$ per link). The scaling is formally the same, but the
  joint reading of a link across images and the moving wall of a hard core have no exact finite-$M$
  reference in the repository to test it against, so it is refused until one exists.
- **Pressure with an external potential.** A fixed potential has no volume derivative without a
  rule for how it scales with the box.
- **A centroid-virial pressure and specific heat.** They would lower the variance that grows with
  $M$, but neither is derived or tested here. Left to a follow-up when the variance is a measured
  problem.
- **Finite difference of $E$ over $\beta$ for $C$**, and of $\ln Z$ over $L$ for $P$, across
  independent runs, which amplify the noise as $1/\Delta$.
- **A second-derivative table for exact pair propagators.** The heat capacity needs
  $\partial_\tau^2 u$; no propagator implements it.

## Consequences

- The package has the two estimators every general PIMC code ships, exact at finite $M$ for the
  supported systems, with errors that include autocorrelation and the correlation of the series.
- $C$ is a fluctuation estimator whose variance grows with $M$ through the thermodynamic kinetic
  sum, so it needs a longer run than $E$ for the same relative error. Its bias is of order
  $1/n_{\text{eff}}$.
- `Pressure` and `SpecificHeat` are measured on the host on every batch executor, one copy per
  chain (ADR 0152).
- A new potential or interaction that wants these estimators needs `pair_gradient` (and
  `pair_hessian` for the force-corrected actions); no new extension point was added.
