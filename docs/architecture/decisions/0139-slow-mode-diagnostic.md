# 0139. `estimate` states whether a slow mode could be missed

Date: 2026-12-26
Status: Accepted
Related: ADR 0024, ADR 0051, issue 364, issue 351

## Context

`estimate` reports the largest blocked standard error over the levels with at least 32 blocks and
derives n_eff from that error (ADR 0024). A mode slower than n/32 samples is therefore invisible
to both: the blocking curve has not reached its plateau, and the error and n_eff are read from the
levels where it is still rising. Issue 364 measured it on the pinned hard-disc system of #351
(N = 24, M = 8, 3·10⁶ steps, 192 seeds): the package error of the energy is 0.246 against a seed
scatter of 0.364 (ratio 0.68, n_eff 870), while the energy drifts from 18.60 in the first 7.5·10⁵
steps to about 18.1 and the exchange statistic rises from 0.722 to 0.737, far beyond the
2·10⁴ thermalisation steps. The docstring said the error is calibrated above n_eff ≈ 200. That holds
for stationary series without a slow mode only.

Two defects: the estimator cannot see a slow mode (a), and a run that has not thermalised, a
transient, is not detected (b).

## Decision

`estimate` of a `BinningAccumulator` and of a `RatioAccumulator` returns
`(; mean, error, effective_samples, slow_excess, replica_excess, plateau)`.

- **`slow_excess`** (one chain, or the pooled blocks of several): for every level with 2 to 31 blocks per chain,
  the Wilson-Hilferty normal score of e_l²/e² as a χ²(k - 1)/(k - 1) variable (derivations §16), with e the
  plateau error (the largest standard error over level 1 and the levels with at least 32 blocks per chain) and e_l
  the standard error of the level; the degrees of freedom are capped at 31 so that the noise of e is not read as
  signal; the maximum over the levels, at least 0, and 0 when there is none.
- **`replica_excess`**: for an estimate pooled from R ≥ 4 independent chains of one system, the normal score of
  s²/mean(e_c²), with s² the unbiased variance of the chain means and e_c the blocked error of chain c; this is
  χ²(R - 1)/(R - 1) when the chain errors are right. It is 0 for one chain and for fewer than 4 (documented neutral
  value, a `Float64`, not `missing`).
- **Pooled error.** When `replica_excess` is above 2.5 the error is the larger of the blocked error of the pooled
  blocks and √(s²/R), with `effective_samples` rescaled to it. Otherwise the error is unchanged.
- **`plateau`**: `effective_samples >= 200 && slow_excess <= 2.5 && replica_excess <= 2.5`, so also `false` for a
  series without fluctuations. The name says what was tested. The docstring states in one sentence that it is
  necessary and not sufficient and cannot see a mode slower than the run. `Until`, `tune_chemical_potential!`
  and the benchmark stopping rules read it where they read `effective_samples >= 200`, and their documentation
  says the same.
- **One implementation of the pooling.** The chain errors enter the pool in `pool!` itself: the accumulator
  holds, next to the number of parts and the sum and sum of squares of their means (what `replica_error` reads),
  the sum of the squared blocked errors of the parts (`PART_ERRORS`), added when a part is pooled and read by
  `estimate`. A pool of pools adds the sums. Checkpoints carry the extra scalar: `STATE_VERSION` is 3.
- **Tempering.** The code never pools across temperatures: `measure!` of `Tempering` and of the GPU ladders
  holds one set of observables per temperature, and the only pooling in a ladder run is over the independent
  ladders of the same temperature slot (`pool!(observables_per_temp[k], chain_observables(h, c))`), chains with
  the same distribution. A pooled accumulator has no temperature label and `estimate` cannot tell; the
  guarantee is that `pool!` is never called across slots, and the docstring says that pooling different
  systems is a misuse that the test then reports as disagreement.
- The test of one chain needs no state beyond the block sums; both tests cost nothing in the measurement loop, a few
  operations when the estimate is formed, and the per-part error is one `blocked_error` call per pooled part.
- `HistogramAccumulator` and `ParameterDerivative` carry no fields: issue 368 owns it, with the reasons.
- The docstring states what was measured (below) in place of "calibrated above n_eff ≈ 200".

## Measured: one chain

Synthetic series of 2·10⁴ samples with a known mean, 10⁴ realisations each. Coverage is the fraction
of intervals mean ± error that contain the mean (nominal 68.3 %). The error is the same before and
after, so "before" is the coverage of all realisations, "after" splits them by `plateau`. The
noise of the transients and drifts is AR(1) with τ = 10. The transient is A exp(-i/(n/10)), A the number in the table in
standard deviations of the noise, the drift is linear from A standard deviations to 0, the mixes are a
fast AR(1) (τ = 3) with a slow AR(1) of 5 % of the variance.

| series | n_eff | coverage before | `plateau` | coverage, plateau | coverage, not | `slow_excess` > 2.5 |
|---|---|---|---|---|---|---|
| AR(1) τ = 1 | 8580 | 0.708 | 0.987 | 0.708 | 0.722 | 0.013 |
| AR(1) τ = 10 | 974 | 0.694 | 0.984 | 0.694 | 0.714 | 0.016 |
| AR(1) τ = 100 | 125 | 0.630 | 0.002 | 0.474 | 0.630 | 0.045 |
| AR(1) τ = 300 | 64 | 0.521 | 0 | none | 0.521 | 0.176 |
| AR(1) τ = 1000 | 46 | 0.349 | 0 | none | 0.349 | 0.677 |
| AR(1) τ = n/10 | 43 | 0.254 | 0 | none | 0.254 | 0.856 |
| mix, slow τ = 1000 | 810 | 0.383 | 0.487 | 0.366 | 0.398 | 0.513 |
| mix, slow τ = 4000 | 961 | 0.212 | 0.256 | 0.194 | 0.218 | 0.744 |
| transient 0.5 | 816 | 0.316 | 0.731 | 0.313 | 0.326 | 0.269 |
| transient 1.0 | 519 | 0.040 | 0.111 | 0.042 | 0.040 | 0.889 |
| drift 0.5 | 680 | 0.000 | 0.463 | 0.000 | 0.000 | 0.537 |
| drift 1.0 | 346 | 0.000 | 0.020 | 0.000 | 0.000 | 0.980 |

False alarms on stationary AR(1) series at n_eff ≥ 900: 0.3 % at 2·10⁵ samples, 1.3 to 1.6 % at
2·10⁴, 2.3 % at 2·10³ (τ = 1). At n_eff ≈ 230: 1.1 % (2·10⁵, τ = 500), 5 % (2·10³, τ = 5).
The power increases with the run length: the mix with a slow mode of τ = n/20 and 5 % of
the variance is flagged in 51 % at 2·10⁴ samples and in 81 % at 2·10⁵.

The standard error of a level with k blocks has a relative uncertainty 1/√(2(k - 1)), 71 % for two
blocks, 25 % for nine. The coarse levels carry few degrees of freedom, so the test misses part of the
slow modes (the realisations it accepts cover as badly as the others), finds the large ones and the
transients, and does not correct the error.

## Choice of method

- **Flyvbjerg and Petersen blocking with a plateau criterion** (the literature the package cites,
  derivations §16; ADR 0051 tried plateau detectors on the levels with at least 32 blocks to *shrink* the
  error, not to flag a missing plateau). The coarse levels are the levels they discard as too noisy;
  used as a test against the error with the χ² distribution of their variance, they carry the
  information at the cost of nothing. Adopted, with the null distribution of the test as the
  stationary plateau.
- **Sokal's automatic windowing and the rule n ≳ 50 τ_int; Wolff's Γ method with its
  bias/error balance.** Both need the autocorrelation function of the series, and the accumulator holds
  the block sums of 40 levels in constant memory, not the series. Their statements remain the
  motivation: n_eff ≈ n/(2τ_int), so n_eff ≥ 25 is the Sokal floor, far weaker than the floor of 200 the
  package asks for. Their bias estimate of the window is a plateau test of the same kind.
- **Geweke score on the first 10 % against the last 50 %.** Needs the sum of the first part of the
  run, one more state in every accumulator, with its pooling rule, for a comparison the level
  with two blocks already makes (first half against second half) and with a reference error taken
  from the same blocks. A spectral density on each segment is not available in constant memory.
- **The slope of the blocking curve over its last levels.** More power at a fixed
  false alarm rate of 1 % on stationary series (55 % and 68 % for the last two or three levels against 40 % on
  the mix with τ = 1000, 2·10⁴ samples), but the threshold depends on the
  run length (the 99 % point of the null grows from 3.3 to 5.4 between 2·10⁵ and 2·10³ samples),
  where the 99 % point of the χ² score is 2.2 to 3.0.
- **Raising the error to the coarse levels when they exceed it.** The levels with two to nine blocks
  have a 25 to 71 % uncertainty, so the maximum over them overestimates the error of every stationary
  run, and with a trend what is wrong is the bias, which a larger error does not describe.
- **A log message or a thrown error.** Package code does not print, and a short run is legitimate.
- **An enum for the state, or only a Bool.** ADR 0024 declined a reliability state because it hides a
  continuous quantity behind a threshold. `slow_excess` and `effective_samples` keep both quantities, and
  `plateau` states the two conditions the docstring and `Until` already asked users to check by hand.
- **A separate stationarity check on the run per observable.** The test is a property of one series
  and applies to every observable through `estimate`.

## The #351 system

The pinned hard-disc system of #364 (N = 24, M = 8, β = 2, L = 7.5, `Displace` reference, 2·10⁴
thermalisation steps, a sample every 10 steps), 64 seeds, one series per seed, read after 6·10⁵ and 3·10⁶ steps.

| steps | scatter of seed means | mean reported error | ratio | `plateau` false | `slow_excess` > 2.5 | n_eff < 200 | median n_eff |
|---|---|---|---|---|---|---|---|
| 6·10⁵ | 0.505 | 0.459 | 0.91 | 11 of 64 | 6 | 7 | 239 |
| 3·10⁶ | 0.355 | 0.250 | 0.71 | 5 of 64 | 5 | 0 | 822 |

At 3·10⁶ steps the error is still 1.4 times too small and the test flags 8 % of the series, against 1 to 2 % on
stationary series: it shifts the distribution (mean `slow_excess` 1.1) but does not warn a user about
a single run on this system. Coverage of the interval around the mean of the 3·10⁶ series is 0.56 for
the series called plateau and 0.40 for the five that are not. The mode here (the exchange structure, relaxation of order 10⁶
steps) leaves few degrees of freedom in the coarse levels of a run of 3·10⁵ samples. A run several
times the relaxation, as #364 recommends (about 2·10⁶ steps for a thermalisation of the same length), is the remedy;
`plateau` is a necessary check, not a certificate.

## Not tested here

A bias that is the same in every block, such as a constant offset from an unthermalised start of a
series that has relaxed before the first sample, is not detectable from the series. Pooled replicas
read the same test on their pooled blocks; no calibration of it is recorded here. The golden
`ewald_coulomb_trap_N3_M8` fails identically on the base `general-next` tip and on this branch; it is
unrelated to the estimate.
