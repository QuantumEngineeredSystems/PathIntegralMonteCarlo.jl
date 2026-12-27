# 0147. Histograms and the jackknife report the tests of `estimate`, read from their blocks, and keep their chains; the floor of a pool reads the blocks

Date: 2026-12-27
Status: Accepted
Related: ADR 0139, ADR 0141, issue 368, issue 382, issue 390, issue 391, issue 407

## Context

`estimate` of a `BinningAccumulator` or `RatioAccumulator` returns `slow_excess`, `chains` and `plateau` (ADR 0139, ADR 0141).
`estimate` of a `HistogramAccumulator`, the `distribution` of every histogram observable, `ParameterDerivative` and every
`jackknife` (`occupations`, `coherence`, `luttinger_parameter`, the structure factor) returned `(; mean, error)` only, so code
reading `e.plateau` generically failed, `Until` had no condition for them, and pooled histograms had no chains: `pool!` added
blocks index by index and `measure!` of `Replicas` pooled each call into the observables, so neither the scatter of the chain
means nor a test between chains existed for them. An error estimate that only scalars have is debt (issue 368).

A histogram keeps 32 to 63 block sums per point, no level below the block length and no sum of squares per sample, and holds
up to 10⁶ points. The tests of a scalar need, per chain, its sum, its first block at every level and its blocks about its own
mean; per chain and point that is 40 levels or 64 blocks, R times the memory of the histogram.

## Decision

- **One test of blocks for every block estimate** (`block_tests`). For a component (a point of a histogram, an element of a
  jackknifed f) the block series is that of its linearised series: the residual sums A_il - Rᵢ B_jl of a point, or the
  pseudo-values k θ - (k - 1) θ₍ₗ₎ of f. Its k complete blocks are read as the samples of one chain: merged in groups of
  2^(m-1) they give the levels of 2 to 31 blocks, tested against the blocked error by `level_excess`, the rule of one chain
  (ADR 0139), unchanged. Pooled blocks are added index by index, so block l holds the l-th stretch of every chain and a drift
  or transient they share is a slow mode of the added blocks.
- **Chains.** A `HistogramAccumulator` keeps, for every chain beyond the first, the sums of the numerators and denominators
  of every point and its sample count (8 bytes per point and denominator per chain, P + D + 1 numbers), and the stream of
  every chain (ADR 0139). The first chain is the remainder of the blocks, so a sample still adds to the blocks alone and
  `end_sample!` is unchanged. `pool!` appends chains and refuses a stream both hold; `measure!` of `Replicas` adds a part to
  the chain of its stream (`load_chains!` names the stream of the part, `store_chains!` adds its sums to that chain or opens a
  new one); `measure!` of a system makes the chain of its stream the first (`select_stream!`); the batch sites, `KernelEx`,
  `CheckerboardEx`, the GPU ladders, go through the same two functions with the stream of each batch chain. The
  constructor takes `stream`, as `BinningAccumulator` does. State files and the MPI gather carry the chains through
  `write_histogram`/`read_histogram!` (`STATE_VERSION` 6).
- **With R ≥ 4 chains** the error of a component is at least √(T/((R - 1) n)), T = Σ n_c m_c² the spread of its chain means:
  m_c = (a_ci - Rᵢ b_cj)/n_c · n/b_j for a point, and (θ - θ₍c₎)(n - n_c)/n_c for f, θ₍c₎ = f of all chains but c, the
  first-order mean of the linearised series of chain c (derivations §16). The scatter is scored against the error of the
  longest level of 8 to 15 merged blocks (`REFERENCE_BLOCKS = 8`) as F(R - 1, k_m - 1) by `f_score`, the score of ADR 0141
  for chains stuck at different values: an offset of a chain shifts every added block by the same amount, so the added blocks
  measure the spread inside the chains without the offsets. `chains` is R when this ran, 0 otherwise.
- **One score per histogram.** The largest score z of a component over the P components with fluctuations is reduced to
  √(z² - 2 ln P) (`combined_score`, the Bonferroni bound of the short drift levels of ADR 0141, which now calls it too), and
  `plateau` is `slow_excess <= 2.5` with at least one component tested. `estimate` of a histogram, every `distribution`,
  `ParameterDerivative`, `jackknife` and the functions built on it return `slow_excess`, `chains` and `plateau` after their
  values, so destructuring the first two names still reads mean and error.
- **A projection per histogram for what the blocks cannot give** (issue 407). Every 16th sample (`PROJECTION_STRIDE`) pushes
  y = Σ_k s_k a_{p_k}, the numerators of the sample at up to 32 points p_k (`PROJECTION_POINTS`, all points when there are
  no more) with signs s_k = ±1, both from a multiplicative hash of k, into a `BinningAccumulator` that the histogram owns and
  that pools, stores, selects streams and batches with it. y is linear in the numerators, so it is read from the block being
  filled, the projection after the sample less that before it (kept from the sample before, and in the state file):
  `add_numerator!` is unchanged and the device kernels, whose lanes and workgroups add disjoint points concurrently, need
  nothing. The two reads of 32 entries and the `push!` sit out of line in `project_sample!`, so `end_sample!` still
  inlines. Its `estimate` gives the drift test of the first blocks of each chain, the scatter against the chains' own blocks and the slow levels below the block length, and its score
  enters `slow_excess` (combined over the histograms of a jackknife as the points are), `chains` is that of its drift test, as
  for a scalar, and `plateau` also requires the effective samples of its blocked error to be at least 200 when it fluctuates:
  the floor of a scalar, counted in projected samples, so a run needs at least 3200 samples to pass. The parity of the bits
  of the hash is the sign: the top bit alone gave the 8 points of a Gaussian profile signs nearly even about its centre, which
  made the projection a function of the square of the shift, of half its correlation time, and one chain of τ = 100
  passed. `effective_samples` is still not reported for a histogram, whose points have no σ² of their own.
- **`push!` of `BinningAccumulator` is `@inline`** (issue 391): keeping the first block of every level (ADR 0141) cost 2 %
  on the cluster and 3.6 % on the desktop as a call; inlined, `push!` costs less than before the first blocks were kept.

## Not adopted

- **The drift test of ADR 0141 per point.** It needs, per chain and level, the first block of every point: 40 (P + D) numbers
  per chain, 320 MB per chain for a histogram of 10⁶ points. The shared drifts it targets are tested through the added blocks
  (slow test above), with the within-chain variance of the blocks as reference instead of the replication over chains. The
  power lost is measured below (shared transient, τ = 100, R = 16). A per-chain first block for small histograms only would be
  a second rule by size.
- **The pooled histogram blocks without chain sums** (the scatter of chains unknown). Then `chains` would always be 0 and
  stuck chains invisible; the sums cost R/64 of the blocks of the histogram.
- **The blocked error at the block level as the F reference.** Added blocks have k - 1 degrees of freedom whatever R, so the
  base level (blocks of n/(32 to 63) samples per chain) is the only one with 31 or more, and its blocks are a few correlation
  times long where a chain is not much longer than 100 τ: with τ = 100, 4 chains of 4000 samples, the score flagged 100 % of
  null pools (6 trial pools), against 0 to 17 % with the level of 8 to 15 merged blocks.
- **A score per point** in the result. It is a vector of up to 10⁶ entries with a null rate per entry, which a user cannot
  read as a verdict; the combined score is the statement about the run, and the points carry their errors.
- **A projection pushed with every sample, added point by point in `add_numerator!`.** Measured with two projections in
  `RatioAccumulator`s (the centred point index and a sign per point, over the mean denominator) and then with one sign
  projection in a `BinningAccumulator`: the calibration is that of the adopted rule (tables below), but the cost is not. The
  running sum in memory is a dependency of every `add_numerator!` on the last, and the warm observables of the suite lost
  20 to 55 % (Density on `lattice_N16_M100`, 1600 numerators a sample), 25 % (PermutationCycles) and 5 to 10 % (StructureFactor,
  the Density of `takahashi_pair_N3_M8`), against the 2 % budget (job `oab_1227121337_1078943`). It also races on a device,
  where many lanes add points of one histogram at once.
- **The projection of all points from the block being filled.** It costs O(P) a sample, 10⁶ reads for the largest histograms,
  where the adopted rule reads 128 entries every 16 samples whatever P.
- **Moments of the point index as the projection.** The centred index sees a shift of weight between points but not a change
  of width; a random sign combination sees both unless it is orthogonal to the change by chance, and needs no geometry of the
  points (grids, cycle lengths, channels of `ParameterDerivative`).
- **The denominator as the projection.** It is constant for most histograms (one per sample).
- **Projecting every sample but over fewer points.** Each sample would still pay a `push!` and two reads of the points, 15 to
  25 % of a cheap observable (PermutationCycles takes 50 to 110 ns a sample); every 16th sample keeps the slow modes the tests
  target (correlation times of hundreds of samples) and divides the cost by 16. The floor then counts projected samples, which
  is stricter.
- **Windows of samples within a block** (the projection of the block after a window of 8 or 32 samples less that before it,
  one read per window). It halves the reads, but windows tile the blocks only once these hold a window, after 256 or 1024
  samples, and the chains of the calls of `measure!` in `test/system/replicas.jl`, 600 samples each, then had no projection:
  `chains` fell to 0. The single projected sample needs no block of any length.
- **The delta method on a K-channel binning for `ParameterDerivative`** in place of the jackknife. It would give the scalar
  rules, the drift test included, for 4 channels, but drops the bias correction of the covariance product the jackknife makes,
  needs K(K + 1)/2 hierarchies, and leaves histograms and the other jackknifed functions outside; one rule over blocks covers
  them all.

## Measured

Script `calib368.jl` (in the PR description), 1000 independent runs per row of chains of 20000 samples, job `c368_1227111747_999744`.
Point 2 of a histogram is an AR(1) of time τ (known mean 0), point 1 a 0/1 event of probability 0.5 + 0.15 x (known 0.5), the
derivative is the covariance of x with u = ρ x + √(1 - ρ²) w (ρ = 0.5, the form of `ParameterDerivative`, through `jackknife`), and
the binning column is `estimate` of a `BinningAccumulator` of x on the same series. Slow modes: `mix` 5 % of the variance in an
AR(1) of τ = 1000; `transient` one standard deviation decaying in a tenth of the run, shared by every chain; `stuck` a constant
offset per chain of 0.1 standard deviations. Coverage of mean ± error about the known value (68.3 % nominal); plateau in percent.

| case | τ | R | histogram x: cover | plateau | cover if plateau | error / true | histogram 0/1: cover | plateau | derivative: cover | plateau | binning x: cover | plateau |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| null | 10 | 1 | 0.684 | 99.0 | 0.685 | 0.98 | 0.680 | 99.0 | 0.671 | 99.0 | 0.700 | 99.1 |
| null | 10 | 4 | 0.715 | 98.5 | 0.713 | 1.10 | 0.706 | 98.5 | 0.744 | 98.9 | 0.731 | 97.2 |
| null | 10 | 16 | 0.728 | 99.1 | 0.730 | 1.07 | 0.699 | 99.1 | 0.735 | 99.0 | 0.738 | 97.4 |
| null | 100 | 1 | 0.623 | 99.6 | 0.622 | 0.90 | 0.622 | 99.6 | 0.622 | 99.1 | 0.627 | 0.5 |
| null | 100 | 4 | 0.701 | 98.6 | 0.700 | 1.05 | 0.699 | 98.6 | 0.709 | 98.6 | 0.734 | 86.9 |
| null | 100 | 16 | 0.691 | 97.8 | 0.692 | 1.02 | 0.698 | 97.8 | 0.703 | 98.8 | 0.715 | 96.4 |
| mix | 10 | 1 | 0.420 | 88.5 | 0.425 | 0.56 | 0.457 | 88.5 | 0.653 | 99.5 | 0.424 | 81.8 |
| mix | 10 | 4 | 0.651 | 85.7 | 0.643 | 0.99 | 0.645 | 85.7 | 0.718 | 98.8 | 0.692 | 95.2 |
| mix | 10 | 16 | 0.665 | 82.2 | 0.645 | 1.00 | 0.660 | 82.2 | 0.746 | 98.5 | 0.691 | 95.4 |
| transient | 10 | 1 | 0.040 | 42.5 | 0.028 | 1.40 | 0.087 | 42.5 | 0.579 | 98.1 | 0.042 | 25.9 |
| transient | 10 | 4 | 0.000 | 0.0 | none | 2.22 | 0.000 | 0.0 | 0.389 | 95.2 | 0.000 | 1.5 |
| transient | 10 | 16 | 0.000 | 0.0 | none | 4.29 | 0.000 | 0.0 | 0.078 | 73.3 | 0.000 | 0.0 |
| transient | 100 | 1 | 0.437 | 92.8 | 0.434 | 0.99 | 0.464 | 92.8 | 0.635 | 98.8 | 0.442 | 0.0 |
| transient | 100 | 4 | 0.225 | 72.3 | 0.223 | 1.15 | 0.228 | 72.3 | 0.669 | 98.3 | 0.227 | 64.1 |
| transient | 100 | 16 | 0.002 | 10.5 | 0.000 | 1.58 | 0.002 | 10.5 | 0.508 | 96.2 | 0.001 | 0.0 |
| stuck | 100 | 1 | 0.446 | 99.5 | 0.444 | 0.63 | 0.453 | 99.5 | 0.620 | 99.2 | 0.452 | 0.5 |
| stuck | 100 | 4 | 0.640 | 95.6 | 0.635 | 0.95 | 0.653 | 95.6 | 0.712 | 98.5 | 0.656 | 60.8 |
| stuck | 100 | 16 | 0.648 | 94.6 | 0.642 | 0.98 | 0.651 | 94.6 | 0.676 | 98.8 | 0.651 | 80.4 |

What the table says of the tests read from the blocks alone, without the projection.

- Null: the histogram and the jackknife cover 0.62 to 0.74 with `plateau` true in 97.8 to 99.6 %, as the binning of the same
  series where its floor of effective samples does not bind. At τ = 100 and R = 1 the chain is 200 τ: the binning fails the
  floor (0.5 %), while the blocks alone, which give no floor, pass 99.6 % at a coverage of 0.62 (error 0.90 of the truth), the
  defect of blocks a few τ long that the docstring states.
- Pooled chains: the scatter is the error where the blocks are too short (error / true 1.02 to 1.10 at R ≥ 4), and stuck
  chains are covered by it (0.64 to 0.65, the binning 0.65 to 0.66).
- Slow modes the histogram sees through its added blocks: the shared transient at τ = 10 (0 % `plateau` from R = 4, the binning
  1.5 % and 0 %), the mix (14 to 18 % flagged, the binning 5 %). Without the drift test of each chain the shared transient at
  τ = 100 passes in 72 % (R = 4, the binning 64 %) and 10.5 % (R = 16, the binning 0 %), with a coverage near 0: the case for
  the projection.
- The derivative is a covariance, whose linearised series x u - ⟨u⟩ x - ⟨x⟩ u carries the transient of x as ρ a(t)² - ..., a few
  times smaller against its noise: it is flagged in 27 % at τ = 10, R = 16 (coverage 0.08), where the binning of x flags all.
  A per-chain drift test sees it with √R power.

**With the projection (issue 407).** The same script and pools, 1000 per row, job `c407c_1227122359_1089243` (the histogram of
2 points and the derivative of 4 project all their points): `plateau` in percent and coverage among the pools that pass, before
(blocks only, the table above) and with the projection, and the binning of x on the same series.

| case | τ | R | histogram x: plateau before | now | cover if plateau now | derivative: plateau before | now | binning x: plateau |
|---|---|---|---|---|---|---|---|---|
| null | 10 | 1 | 99.0 | 98.6 | 0.685 | 99.0 | 98.4 | 99.1 |
| null | 10 | 4 | 98.5 | 95.8 | 0.710 | 98.9 | 96.2 | 97.2 |
| null | 10 | 16 | 99.1 | 97.1 | 0.725 | 99.0 | 96.4 | 97.4 |
| null | 100 | 1 | 99.6 | 11.0 | 0.536 | 99.1 | 14.4 | 0.5 |
| null | 100 | 4 | 98.6 | 95.8 | 0.701 | 98.6 | 95.8 | 96.9 |
| null | 100 | 16 | 97.8 | 95.0 | 0.691 | 98.8 | 96.1 | 96.4 |
| mix | 10 | 1 | 88.5 | 82.7 | 0.422 | 99.5 | 97.3 | 81.8 |
| mix | 10 | 16 | 82.2 | 79.2 | 0.644 | 98.5 | 94.9 | 95.4 |
| transient | 10 | 1 | 42.5 | 33.9 | 0.027 | 98.1 | 96.7 | 25.9 |
| transient | 10 | 16 | 0.0 | 0.0 | none | 73.3 | 32.7 | 0.0 |
| transient | 100 | 1 | 92.8 | 4.4 | 0.341 | 98.8 | 10.9 | 0.0 |
| transient | 100 | 4 | 72.3 | 54.1 | 0.233 | 98.3 | 96.0 | 69.8 |
| transient | 100 | 16 | 10.5 | 0.0 | none | 96.2 | 86.1 | 0.0 |
| stuck | 100 | 1 | 99.5 | 11.4 | 0.421 | 99.2 | 14.1 | 0.5 |
| stuck | 100 | 4 | 95.6 | 87.8 | 0.621 | 98.5 | 95.2 | 89.6 |
| stuck | 100 | 16 | 94.6 | 78.1 | 0.631 | 98.8 | 95.5 | 80.4 |

- One chain of τ = 100 (200 τ long) no longer passes at a coverage of 0.62: `plateau` 11 % instead of 99.6 %, through the floor,
  against 0.5 % for the binning, whose floor counts every sample where the projection counts every 16th of a series diluted by
  the 0/1 point. The shared transient at τ = 100 passes in 54 % at R = 4 (the binning 70 %, both the limit of a drift test of 4
  chains) and 0 % at R = 16 (10.5 % before), and one chain with it 4.4 % (92.8 % before).
- Null pools: 95 to 98.6 % pass, 1 to 3 points below the blocks alone (a second score), at the level of the binning.
- The derivative gains less: its linearised series is a covariance, which the projection of its four channels (x u, x, u, 1)
  mixes with x; the transient at τ = 10, R = 16 now fails 67 % (27 % before), at τ = 100, R = 16 14 % (4 % before).

Cost of the projection (job `oab2_1227122358_1089350`, first form with every 16th sample read in line, five alternating rounds
on one node, median): within the noise of the node (±5 %) for the Density of `lattice_N16_M100`, PairDistance and
StructureFactor; the Density of `takahashi_pair_N3_M8` (4096 points, 1000 ns a sample) lost 5 %, from 128 scattered reads per
16 samples, and PermutationCycles (16 points, 100 ns a sample) 10 to 15 %, from the call of `end_sample!` that the projection
kept from inlining. Moved out of line (`project_sample!`), `end_sample!` inlines again, and 32 points halve the reads. Final
numbers below.

Cost: `push!` of a `BinningAccumulator`, cluster node, one job, six alternating rounds (job `b391_1227111810_1000296`): 8.99 ns
before the first blocks were kept, 9.19 ns with them, 6.34 ns with them and inlined; `measure!` per step of the trap workload
0.376, 0.378, 0.375 µs and of the contact gas 19.25, 19.24, 19.28 µs. `estimate` of a histogram reads O(k) per point and level
and O(R) per point for the chains.

## The floor of a pool (issue 390)

For R ≥ 4 chains the error is max(blocked, scatter) and `effective_samples` is rescaled to it (ADR 0141). The scatter has R - 1
degrees of freedom, so at small R the rescaled n_eff carries its noise, and the floor of 200 in `plateau` failed pools whose error
is fine (τ = 100, R = 4: 10 % of null pools through the floor alone).

**Decision.** `plateau` reads the floor from the effective samples of the blocked error, before the rescaling; `effective_samples`
is still reported rescaled to the error. The floor states that the blocks resolve the series; a disagreement of the chains is the
business of the scores (the drift test, the F score), which are unchanged. **Not adopted:** a floor scaled with the degrees of
freedom of the reported error (a second threshold per R with no stated meaning), and leaving it documented (a test that fails
null pools for a reason outside its statement).

**Measured** (`floor390.jl` in the PR description, job `f390_1227112130_1006508`, 900 pools of chains of 20000 samples per row,
AR(1) of time τ in its stationary distribution, known mean 0; the shared transient as above). Both rules on the same pools:

| case | τ | R | `plateau` before | `plateau` now | floor alone before | coverage | coverage if `plateau` before | now |
|---|---|---|---|---|---|---|---|---|
| null | 10 | 4 | 96.9 | 96.9 | 0.0 | 0.739 | 0.737 | 0.737 |
| null | 10 | 8 | 97.6 | 97.6 | 0.0 | 0.740 | 0.740 | 0.740 |
| null | 100 | 4 | 87.4 | 97.4 | 10.0 | 0.742 | 0.715 | 0.740 |
| null | 100 | 8 | 97.2 | 97.2 | 0.0 | 0.701 | 0.696 | 0.696 |
| null | 1000 | 4 | 0.0 | 0.0 | 93.4 | 0.643 | none | none |
| null | 1000 | 8 | 0.1 | 0.1 | 89.8 | 0.692 | 0.000 | 0.000 |
| transient | 10 | 4 | 1.2 | 1.2 | 0.0 | 0.000 | 0.000 | 0.000 |
| transient | 10 | 8 | 0.0 | 0.0 | 0.0 | 0.000 | none | none |
| transient | 100 | 4 | 67.0 | 74.3 | 7.8 | 0.234 | 0.235 | 0.238 |
| transient | 100 | 8 | 8.7 | 8.7 | 0.0 | 0.062 | 0.064 | 0.064 |
| transient | 1000 | 4 | 0.0 | 0.0 | 91.0 | 0.584 | none | none |
| transient | 1000 | 8 | 0.0 | 0.0 | 74.7 | 0.492 | none | none |

Only τ = 100 at R = 4 changes: the null passes 97.4 % instead of 87.4 % and covers 0.740 instead of 0.715 when it passes. The
price is the shared transient at τ = 100 and R = 4, which passes in 74 % instead of 67 %: the floor had been catching it by
accident, through the noise of the scatter; the drift test of 4 chains (3 degrees of freedom) is the limit there, as ADR 0141
states. At τ = 1000 both rules fail the floor, since the blocks of chains of 20 τ resolve fewer than 200 samples.

## The chain means as the top level of the blocking (issue 382)

The R chain means are a level of R blocks, the coarsest. Read by the rule of the other levels it would replace the F score and
the scatter rule of ADR 0141: in the maximum of the error for R ≥ 32, and for R < 32 in the slow test only, as
χ²(R - 1)/(R - 1) of the scatter against the blocked error, with the error left at the blocked error.

**Decision.** Not adopted; the scatter rule and the F score stay. **Measured** (`chainlevel382.jl` in the PR description, job
`c382_1227120649_1070298`, 1000 pools per row of AR(1) chains of time τ and length n, known mean 0, both rules on the same
pools with the drift test and the floor kept; plateau in percent, coverage of mean ± error, coverage among the pools that pass):

| case | τ | n/τ | R | present: plateau | coverage | if plateau | chain-mean level: plateau | coverage | if plateau |
|---|---|---|---|---|---|---|---|---|---|
| null | 10 | 100 | 4 | 86.7 | 0.695 | 0.677 | 86.6 | 0.641 | 0.627 |
| null | 10 | 100 | 16 | 96.0 | 0.709 | 0.707 | 97.4 | 0.688 | 0.689 |
| null | 100 | 100 | 4 | 72.3 | 0.704 | 0.690 | 72.7 | 0.638 | 0.620 |
| null | 100 | 100 | 8 | 97.7 | 0.688 | 0.689 | 98.1 | 0.657 | 0.661 |
| null | 100 | 1000 | 4 | 98.1 | 0.741 | 0.737 | 98.2 | 0.698 | 0.696 |
| null | any | any | 32, 64 | 95.6 to 97.6 | 0.65 to 0.71 | | identical | | |
| mix | 10 | 2000 | 4 | 94.6 | 0.656 | 0.648 | 95.7 | 0.573 | 0.571 |
| mix | 10 | 2000 | 8 | 93.6 | 0.688 | 0.676 | 97.3 | 0.624 | 0.620 |
| transient | 100 | 200 | 4 | 72.6 | 0.217 | 0.204 | 72.8 | 0.185 | 0.168 |
| transient | 100 | 200 | 16 | 0.0 | 0.005 | | 0.0 | 0.005 | |
| stuck | 100 | 200 | 4 | 88.6 | 0.650 | 0.619 | 91.6 | 0.521 | 0.520 |
| stuck | 100 | 200 | 8 | 86.3 | 0.670 | 0.644 | 92.7 | 0.548 | 0.544 |
| stuck | 100 | 200 | 16 | 81.1 | 0.685 | 0.663 | 95.6 | 0.610 | 0.606 |

Below R = 32 the chain-mean level loses coverage everywhere, most where the chains disagree: stuck chains pass more often (92 to
96 % against 81 to 89 %) and are then covered 0.52 to 0.61 instead of 0.62 to 0.66, since the scatter no longer enters the
error; the slow mix loses 0.03 to 0.08. A χ² of R - 1 degrees of freedom has no power at R = 4 to 16 against an offset of 0.1
standard deviations, which the F score against the chains' own blocks and the error floor of the scatter catch. From R = 32
both rules are the same pools. The short-chain rule is not made unnecessary: the null at n = 100 τ and R = 4 passes 72 % under
both.
