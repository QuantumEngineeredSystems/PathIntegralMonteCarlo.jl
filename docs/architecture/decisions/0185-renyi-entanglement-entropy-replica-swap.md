# 0185: Second Renyi entanglement entropy by the swap of two replicas

Date: 2026-12-30
Status: Accepted
Related: ADR 0130, ADR 0134, ADR 0142, ADR 0179

## Context

The second Renyi entanglement entropy of a subsystem $A$ in a state $\rho$ is

$$S_2(A) = -\ln \mathrm{Tr}(\rho_A^2) = -\ln \langle \widehat{\mathrm{SWAP}}_A \rangle_{\rho \otimes \rho},$$

where $\widehat{\mathrm{SWAP}}_A$ swaps the degrees of freedom of subsystem $A$ between two
independent replicas of the system (Hastings et al., PRL 104, 157201 (2010); Herdman, Inglis,
Roy, Melko and Del Maestro, PRL 113, 187201 / PRE 90, 013308 (2014)). With open imaginary-time
paths (`OpenTime`, ADR 0179), swapping at the middle time slice $j_{\mathrm{mid}} = (M + 1)/2$
gives the exact zero-temperature ground-state entanglement entropy $S_2(A)$; with periodic paths
(`PeriodicTime`), swapping at slice $j = 1$ gives the finite-temperature second Renyi entropy
$S_2(A, \beta)$, reducing to the thermal Renyi entropy $-\ln(Z_{2M}(2\beta)/Z_M(\beta)^2)$ when
$A$ is the whole system.

Two physical difficulties shape the design:

1. **Variance divergence of naive link-cut direct estimators.** Reconnecting a single kinetic
   link $j_s \to j_s + 1$ across two uncoupled replicas multiplies the weight by
   $\exp(-(r_{p,j_s}^{(1)} - r_{p,j_s}^{(2)})(r_{p,j_s+1}^{(1)} - r_{p,j_s+1}^{(2)}) / (2\lambda\tau))$.
   Whenever $2\lambda\tau$ is smaller than the spatial variance of the worldline (all small-$\tau$
   continuum regimes), the second moment of this ratio diverges mathematically.
2. **Overlap decay at large $S_2$.** $\mathrm{Tr}(\rho_A^2) = e^{-S_2(A)}$ falls exponentially with the
   subsystem or the entanglement. A sampler that swaps all of $A$ at once then needs a rare fluctuation in which
   every particle of $A$ fits into the other replica, and returns from it through the same bottleneck. Its error
   bar cannot be trusted either: with 8 bosons in a trap, half the space in $A$ and 4 million steps, 11 of 64
   independent runs of such a sampler lay more than 3 error bars from the exact entropy, 4 of them among the
   34 whose blocked error had a plateau. A chain showed about 8000 passages between the two
   ensembles but only 180 to 380 effective samples.

## Decision

1. **Concrete partition and spatial region types (`src/renyi.jl`, `src/geometry.jl`).**
   - Declare `public AbstractPartition`, `public AbstractSpatialRegion`, `public in_region`.
   - Export `ParticlePartition(n)` (particles `1:n` in $A$, `(n+1):N` in $B$; `n = 0` is the
     empty subsystem, `n = N` on `PeriodicTime` is the whole-system thermal entropy).
   - Export `SpatialPartition(region)` parameterised on `R <: AbstractSpatialRegion` (zero
     `Union`s), accepting `HalfSpace(axis = 1; position = 0.0, above = true)`,
     `BoxRegion(lower, upper)`, the existing `Shell` (now `<: AbstractSpatialRegion`), or any
     user-defined subtype of `AbstractSpatialRegion` implementing `in_region(region, x, cell)`.

2. **Exact finite-$M$ swap weight representation (`swap_log_weight`, `public`).**
   - **On `OpenTime` (odd $M = 2P + 1$, $j_{\mathrm{mid}} = P + 1$):** use the exact right
     half-worldline swap across slices $j_{\mathrm{mid}} \dots M$. By changing dummy integration
     variables $r_{p, j}^{(1)} \leftrightarrow r_{q, j}^{(2)}$ for $j > j_{\mathrm{mid}}$ on
     swapped pairs, every kinetic link and every single-particle external potential cancels
     identically ($\Delta \ln W_{\mathrm{kin}} \equiv 0$). Only $A$-$B$ cross-pair links on
     $j_{\mathrm{mid}} \dots M - 1$, coupled fourth-order force terms on $j_{\mathrm{mid}} \dots M$
     (with half-weights at $j_{\mathrm{mid}}$ and $M$), and non-factorizable trial wavefunctions
     at slice $M$ contribute. The resulting log-weight is strictly independent of the bijection
     between $I_A^{(1)}$ and $I_A^{(2)}$ and evaluates to exact zero for non-interacting product
     states.
   - **On `PeriodicTime` (slice $j_s = 1$, link $1 \to 2$):** reconnect link $1 \to 2$ (kinetic
     propagator via `torus_log_propagator`, pair action via `pair_link` for all pairs touching
     $A$, and right half-slice coupled fourth-order force at slice $1$). Placing the cut on link
     $1 \to 2$ leaves the closing permutation link $M \to 1$ (`next`) completely untouched, so
     arbitrary bosonic permutations enter with no special cases.
   - Require odd $M$ on `OpenTime` so the left and right projections have equal length $\beta/2$, and
     $M = 4k + 1$ under `Chin`, whose order four needs the cut at an odd slice.
   - Refuse two replicas of one seed, which would be one chain, and a region edge outside a
     periodic axis, where no bead is stored.

3. **Direct estimator (`SwapEstimator`).** `SwapEstimator(s, partition; stream = 0)` with `record_swap!(est, s1, s2)`
   (`public`) and `measure!(s1, m1, s2, m2, est; steps, every = 10)` averages `exp(swap_log_weight)` over two
   independent replicas. On `OpenTime` a product state has no variance and a spatial partition of non-interacting
   particles gives samples 0 or 1. It has no `observe!(o, s::System)` method, as it reads a pair of replicas.

4. **One sampler of partial swaps (`RenyiSwap`, docs/derivations.md §58.3).** The ensemble holds two replicas and a
   bijection between $m$ of their particles, with $0 \le m \le m_{\max}$, at the weight
   $W(R^{(1)}) W(R^{(2)}) e^{\Delta} w(m, K)$, $K$ being the number of particles that may be swapped in both replicas.
   - One pair is swapped or swapped back at a time. The partner is drawn by the free propagators of the exchange, and
     both worldlines are redrawn over $l \ge 2$ links behind the swap slice, so that the acceptance does not vanish as
     $\tau \to 0$.
   - $w$ depends on $m$ and on $K$, at $m = 0$ too. `thermalise!` tunes it and freezes it; any frozen $w$
     gives the same $S_2$. Half-way it gives every $m$ time in proportion to the part of the purity that is reached through it. `swap_log_weights(rs)` and the keyword `log_weights` carry it to the runs of a pool.
   - On both boundaries the swap exchanges the start of one link. On `OpenTime` the half-worldline form of point 2 would
     let the stored right halves of a replica overlap without cost, and the huge actions of the overlap would have to
     cancel between the replica and the swap.
   - A run for `ParticlePartition(n)` holds the entropy of every `ParticlePartition(j)`, $j \le n$.
   - The moves of a replica run through the move protocol (`propose!`, `accept_staged!`, `reject_staged!`, ADR 0134) and
     are decided by one Metropolis test that includes the change of $\Delta$ and of $\ln w$. The proposed beads are read
     through `place_proposed!`, which each move defines in `src/moves.jl`.
   - The samples are counts of one $w$: a sampler that holds samples refuses to tune, and pooling refuses other
     weights. A state file holds the whole sampler, so that a resumed run continues bit for bit.

5. **Error and convergence.** $S_2$ and its error come from the delete-one-block jackknife of the ratio. The result is
   marked converged (`plateau`) only if the blocked error has a plateau, the run made at least 100 round trips between $m = 0$ and
   the samples that count, its relative error is not below 0.7 of their inverse square root, and nothing was missed: every $m$ that counts was seen up
   to the largest, which carries less than the error, and the samples at $m = 0$ cover their $K$ in the same way at both ends.
   `round_trips` is an upper estimate of the independent passages and is not used for the error.

## Measurements

Sampling with 64 independent seeds per case against exact entropies, at about 39 s of wall time per chain, of which 30 %
of the steps of the measurement are the thermalisation that tunes the weights, for this sampler and for the one that swaps all of
$A$ at once, in one job on one node. The trap holds 8 bosons (`HarmonicInteraction(0.1)`, $M = 16$, $\beta = 2$, 3D), the
periodic box 4 ideal bosons ($L = 4$, $M = 8$, $\beta = 0.5$, 3D). The scatter is the root mean square distance from the
exact value, and $\chi^2 / n$ the mean squared distance in units of the quoted error.

| Case | Exact $S_2$ | Sampler | Scatter | Quoted error | $\chi^2 / n$ | Converged | their $\chi^2 / n$ | beyond $2\sigma$ | beyond $3\sigma$ |
|---|---|---|---|---|---|---|---|---|---|
| Trap, half space | 2.1855 | partial swaps | 0.024 | 0.023 | 1.17 | 63 | 1.18 | 2 | 1 |
| | | all at once | 0.252 | 0.157 | 2.49 | 33 | 2.96 | 11 | 3 |
| Box, half space | 4.7453 | partial swaps | 0.017 | 0.017 | 1.21 | 61 | 1.24 | 7 | 0 |
| | | all at once | 0.021 | 0.020 | 0.97 | 64 | 0.97 | 3 | 0 |
| Trap, `ParticlePartition(4)` | 0.5031 | partial swaps | 0.010 | 0.011 | 0.79 | 64 | 0.79 | 2 | 0 |
| | | all at once | 0.347 | 0.241 | 2.18 | 0 | | | |

At equal wall time the scatter is 11 times smaller in the trap and 34 times smaller for `ParticlePartition(4)`. In the box,
where 93 % of the purity comes from at most one swapped pair, the two samplers are close: the ratio is 1.2 with an
uncertainty of 0.15. Over 256 further runs in the box 238 are marked converged, and their
$\chi^2 / n$ is $1.29 \pm 0.09$, so the quoted errors there are about 12 % too small. The 61 blocks of the jackknife explain 1.03 of it, the
mean of $t^2$ at 60 degrees of freedom. The correlation between neighbouring blocks is $0.033 \pm 0.008$ above that of independent ones, which
explains another 7 %, and none is seen at lags 2 to 8. The rest is two standard deviations and not explained. The 18 runs that are not marked converged
have a correlation of 0.36 between neighbouring blocks and $\chi^2 / n = 2.3$. Merging the blocks 2, 4 and 8 times gives
1.26, 1.37 and 1.78 for the converged runs, where the few blocks left explain 1.07, 1.17 and 1.5. The error of a `BinningAccumulator` rests on
levels of at least 32 blocks, which here are the unmerged blocks alone, so that rule changes nothing. The largest error of the
first two levels would be 5 % larger and leave $\chi^2 / n = 1.17$, at the price of a second rule, and was not adopted.
The converged counts were taken with the bound on the relative error at the inverse square root of the
round trips itself, without the factor 0.7, so they are lower limits.

Time shares and tuning were separated in the box, with 64 seeds at equal measurement time. With equal shares for every
$m$ the scatter is 0.046 with tuned weights and 0.029 with the weights of one long run. With shares in proportion to
$\max(C_m, 0.05)$ (docs/derivations.md §58.3) it is 0.017 with both, so the shares give the gain that the model predicts
(0.37 in the variance, predicted 0.39) and also make the tuning shorter.

Windows up to slice $M$ beat shorter ones (1070 round trips against 250 with $l = 2$ in the trap, and no difference for
$M \le 6$), so the longest window is not tuned. Equal shares for every $K$ at fixed $m$ gave more round trips than shares that favour
$K = 2m$ (1510 against 1070). Larger steps of the weight tuning, with or without averaging the weights, left noisier
weights or changed nothing. A move that redraws the beads next to the swapped link changed the error at equal wall time
by less than its uncertainty and was removed.

## Alternatives not adopted

- **Swapping all of $A$ at once, with one weight for the swapped ensemble.** This was the first implementation. It
  is exact, but its error bars are unreliable at the run lengths above and its passages are rare.
- **A telescoping ladder of partitions (`ParticlePartition(k - 1)` to `ParticlePartition(k)`).** It needs one run per
  step, gives the last entropy only as a sum of all steps, and at equal cost scattered by 0.082 around the exact entropy
  while it quoted 0.024. It has no counterpart for a region.
- **A weight that depends on $m$ alone.** The samples with all of a region swapped are then taken at the occupation of
  two independent replicas, which misses the small occupations that carry $\mathrm{Tr}(\rho_A^2)$.
- **Ratios of nested regions $A_0 \subset A_1 \subset \dots \subset A$.** The known method for large regions, where the
  number of $(m, K)$ makes the partial swaps expensive. It is not built; partial swaps serve few tens of particles in
  $A$.
- **The single-link cut in `SwapEstimator` on `OpenTime`.** Its variance diverges as $\tau \to 0$ and it depends on the
  bijection, whereas the half-worldline form of point 2 has neither defect.
- **Modifying `System` and `moves.jl` to hold a second replica or cross-replica link pointers.**
  Would bloat `System` type parameters, risk regressions on single-system hot paths and GPU
  kernels, and violate locality of change. Reweighting staged `Plan` proposals from `propose!`
  needs one accessor of the proposed beads in `moves.jl` and leaves `System` as it is.
- **Reading the scratch of each move in `src/renyi.jl`.** Every change of a move would need the
  matching change there, so the moves own `place_proposed!`.
- **Including `GrandCanonical`, `MultiTryDisplace`, `EventChainDisplace`, or impenetrable hard-core interactions inside `RenyiSwap` / `SwapEstimator`.**
  Multi-try weights and lifted event rates depend on the weight of the replica inside the proposal and cannot be
  reweighted afterwards. Grand-canonical moves of a swapped particle would need worms across both replicas. With an
  impenetrable core the swapped ensemble contains configurations that have no weight unswapped, which the moves never
  propose, so that $Z_A / Z_0$ would come out low. `swap_log_weight` remains available pointwise.

## Consequences

- `src/renyi.jl` is concrete-typed, allocation-free on the hot path and trimmable under `juliac --trim=safe`.
- Runs of a single system do not change.
- The weight ratio is tested to $10^{-12}$ against `log_weight`, and the entropies against exact finite-$M$ values: two
  interacting bosons on both boundaries, ideal bosons at finite temperature for both partitions up to $N = 4$, regions
  on `OpenTime`, and the grand canonical half line. One run with tilted weights fails if a move that changes $K$ drops the
  ratio of $w$.
