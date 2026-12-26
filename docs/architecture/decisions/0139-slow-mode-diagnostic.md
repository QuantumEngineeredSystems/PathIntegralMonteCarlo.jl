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

## Measured: independent chains

R chains of 2·10⁴ samples each from the same synthetic series, pooled with `pool!`, 8000/R intervals per row.
Cover is the coverage of the pooled blocked error (no chain test) → that of the reported error; score is the
fraction with `replica_excess` > 2.5; plateau is the fraction with `plateau` true.

| series | R=4 cover | R=4 score / plateau | R=8 cover | R=8 score / plateau | R=16 cover | R=16 score / plateau |
|---|---|---|---|---|---|---|
| AR(1) τ=1 | 0.725 → 0.726 | 0.003 / 0.967 | 0.741 → 0.742 | 0.003 / 0.944 | 0.746 → 0.746 | 0.000 / 0.958 |
| AR(1) τ=10 | 0.719 → 0.720 | 0.004 / 0.957 | 0.738 → 0.741 | 0.006 / 0.927 | 0.744 → 0.744 | 0.002 / 0.946 |
| AR(1) τ=100 | 0.699 → 0.704 | 0.025 / 0.845 | 0.729 → 0.734 | 0.026 / 0.747 | 0.728 → 0.730 | 0.032 / 0.686 |
| AR(1) τ=1000 | 0.562 → 0.656 | 0.472 / 0.000 | 0.668 → 0.705 | 0.763 / 0.000 | 0.696 → 0.714 | 0.956 / 0.000 |
| AR(1) τ=n/10 | 0.472 → 0.630 | 0.707 / 0.000 | 0.622 → 0.679 | 0.951 / 0.000 | 0.678 → 0.698 | 0.996 / 0.000 |
| mix, slow τ=1000 | 0.580 → 0.673 | 0.381 / 0.006 | 0.683 → 0.718 | 0.650 / 0.001 | 0.696 → 0.724 | 0.880 / 0.000 |
| mix, slow τ=4000 | 0.393 → 0.625 | 0.845 / 0.000 | 0.554 → 0.651 | 0.982 / 0.000 | 0.616 → 0.656 | 1.000 / 0.000 |
| transient 0.5 | 0.036 → 0.036 | 0.001 / 0.178 | 0.001 → 0.001 | 0.001 / 0.015 | 0.000 → 0.000 | 0.000 / 0.000 |
| transient 1.0 | 0.000 → 0.000 | 0.000 / 0.000 | 0.000 → 0.000 | 0.000 / 0.000 | 0.000 → 0.000 | 0.000 / 0.000 |
| drift 0.5 | 0.000 → 0.000 | 0.000 / 0.019 | 0.000 → 0.000 | 0.001 / 0.000 | 0.000 → 0.000 | 0.000 / 0.000 |

Stationary chains: the score is above 2.5 in 0 to 0.6 %. The pooled blocked error is 12 to 15 % above the error of the
chain means for stationary chains, so coverage is 0.72 to 0.75, as for one chain. `plateau` is false in 3 to 8 % of the
stationary runs (the two tests add their false alarms) and in 15 to 31 % of chains of τ = n/200, which are under-resolved.
A transient or drift shared by all chains is invisible to the between-chain score (the chains agree) and is found through
`slow_excess` of the pooled blocks: `plateau` is false in 82 to 100 % of the transient and drift rows. The pooled `slow_excess`
reads the levels of 2 to 31 blocks per chain taken over all the chains together, with the degrees of freedom capped at 31
(uncapped, the large degrees of freedom of the pooled levels made the false alarm 6 to 15 %, because the noise of
the shared reference dominates); without per-chain levels the pool of 16 chains would see no coarse level at all.

Alternatives for the reference of the score, measured on the same chains: the pooled blocked error (the error the estimate
reported before) as the reference gives a ratio centred at 0.72 under the null (it is conservative by the maximum over levels) and fires in
2.5 % and 0.2 % of the mix with τ = 1000 at R = 4 and 8, against 38 % and 65 % with the chain errors. The unbiased
replica variance alone as the error covers 0.60, 0.67 and 0.67 at R = 4, 8, 16 on stationary chains (relative noise 41, 27 and 18 %).

**Pooled error rule.** `max(blocked, √(s²/R))` when the score is above 2.5, the blocked error otherwise. Always taking the
larger raises the null coverage by 0.03, 0.02 and 0.01 (R = 4, 8, 16) and covers about the same in the flagged rows; the
conditional rule leaves over 99 % of stationary runs untouched. The replica error alone is unbiased but noisy; the blocked
error of the pool has the spread of the chains built in (blocks across chains), which is why it is the better of the two
on average (ratio 0.88, 0.96 and 1.04 to the seed scatter below).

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
  `plateau` states the conditions the docstring and `Until` already asked users to check by hand. It is named for the
  property tested, not `converged`: on the #351 system it is true for 92 % of single runs whose error is 1.4 times
  too small, so a name that reads as a verdict would certify more than the test can.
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
a single run on this system (the field is true in 92 % of these runs). Coverage of the interval around the mean of the 3·10⁶ series is 0.56 for
the series with `plateau` true and 0.40 for the five with it false. The mode here (the exchange structure, relaxation of order 10⁶
steps) leaves few degrees of freedom in the coarse levels of a run of 3·10⁵ samples. A run several
times the relaxation, as #364 recommends (about 2·10⁶ steps for a thermalisation of the same length), is the remedy;
`plateau` is a necessary check, not a certificate.

### Independent chains on the #351 system

128 chains of 3·10⁶ steps (seeds 20001 to 20128): scatter of the chain means 0.365, mean reported single-chain error
0.252, 117 of 128 with `plateau` true and 11 with `slow_excess` > 2.5. Pooled in groups of R, the truth is 0.365/√R:

| R | groups | truth | mean reported error | ratio | `replica_excess` > 2.5 | `slow_excess` > 2.5 | `plateau` true | ratio of the `plateau` groups | coverage (all / plateau true / false) |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 32 | 0.182 | 0.161 | 0.88 | 4 | 12 | 18 | 0.66 to 0.93 | 0.66 / 0.50 / 0.86 |
| 8 | 16 | 0.129 | 0.124 | 0.96 | 2 | 7 | 9 | 0.70 to 0.91 | 0.69 / 0.44 / 1.00 |
| 16 | 8 | 0.091 | 0.095 | 1.04 | 3 | 4 | 4 | 0.84 to 0.93 | 0.62 / 0.25 / 1.00 |

Coverage is that of the group mean about the mean of the 128 chains. The pooled error is right on average (0.88 to
1.04), but a single group is within 15 % of the truth in 6 of 32, 8 of 16 and 4 of 8 cases: the unbiased variance of R
chain means alone has a relative noise of 41, 27 and 18 %, so no estimate from R chains meets 15 % per group at R = 4 and 8.
The groups with `plateau` true are the quiet ones: their errors are 0.7 to 0.9 of the truth, and they cover worse than
the others. The follow-up target (error within 15 % of the truth, or the flag false) is met at R = 16 (the four groups that
pass are 7 to 16 % low) and not at R = 4 and 8; there `plateau` is a necessary check only.

## Not tested here

A bias that is the same in every block, such as a constant offset from an unthermalised start of a
series that has relaxed before the first sample, is not detectable from the series. Pooled replicas
read the same test on their pooled blocks; no calibration of it is recorded here. The golden
`ewald_coulomb_trap_N3_M8` fails identically on the base `general-next` tip and on this branch (owned by the integration agent).
Tempering across temperatures is excluded by construction (Decision), not by a test. Chains of unequal length are
taken as equal by the between-chain score, as `replica_error` takes them.
