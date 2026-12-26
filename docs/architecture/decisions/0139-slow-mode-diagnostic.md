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
`(; mean, error, effective_samples, slow_excess, slow_levels, chains, replica_excess, plateau)`.

- **`slow_excess`** (one chain, or the pooled blocks of several): for every level with 2 to 31 blocks per chain
  (`2R` to `32R - 1` blocks of R pooled chains), the Wilson-Hilferty normal score of e_l²/e² as a χ²(k - 1)/(k - 1)
  variable (derivations §16), `slow_levels` the number of levels read (0: the test did not run, `plateau` false), with e the plateau error (the largest standard error over level 1 and the levels with
  at least 32 blocks per chain) and e_l the standard error of the level; the maximum over the levels, at least 0,
  and 0 when there is none. The squared standard error of a level of k blocks of b samples is the variance of its
  block means times b/n, not 1/k: the blocks cover b k ≤ n samples, and 1/k overstates it by n/(b k), between 1 and 2,
  which made the false alarm depend on the run length (iid, 16 chains: 0 % at 2¹⁴ samples, 5 % at 20000, 6 % at
  2¹⁵ - 1). The degrees of freedom are capped at 31: a stated tolerance that gives a pooled level the sensitivity of the level of one chain, compensating a plateau reference about 19 % below the true error where blocks are about 5 τ long (see Measured: independent chains).
- **`replica_excess`** and **`chains`**: for an estimate pooled from R ≥ 4 independent chains of one system, the
  normal score of T/((R - 1) σ²), T = Σ nᵢ (mᵢ - m̄)² the spread of the chain means weighted by their samples
  (a χ²(R - 1) variable times σ²), σ² the variance per sample of one chain on its plateau, read from the blocks
  inside the chains: the largest b_l W_l over level 1 and the levels with at least 32R blocks, with W_l the variance
  of the block means less the part that is the spread T (derivations §16). `chains` is R when the test ran and 0
  when it did not, for fewer than 4 chains (R = 2 or 3 included), for a chain of fewer than 2 samples and for chains too short
  to give a reference: the longest reference block must be at least `REFERENCE_RESOLUTION = 8` times the largest inefficiency
  n/n_eff of a chain (chains of about 500 τ). The count is the explicit state that the test ran, so that a score of 0 is
  always a score. A spread of the means of chains without fluctuation (σ² = 0, T > 0) is the score `Inf`. A constant
  series of identical chains is the score 0.
- **Pooled error.** When `replica_excess` is above 2.5 the error is the larger of the blocked error of the pooled
  blocks and √(T/((R - 1) N)), with `effective_samples` rescaled to it. Otherwise the error is unchanged.
- **`plateau`**: `effective_samples >= 200 && slow_levels > 0 && slow_excess <= 2.5 && replica_excess <= 2.5`, and the between-chain test
  ran if R ≥ 4 chains were pooled, so also `false` for a series without fluctuations and for a pool the test could
  not read. The name says what was tested. The docstring states in one sentence that it is necessary and not
  sufficient and cannot see a mode slower than the run. `Until`, `tune_chemical_potential!` and the benchmark
  stopping rules read it where they read `effective_samples >= 200`; the benchmarks of `benchmark/efficiency.jl` and
  `benchmark/estimator_efficiency.jl` therefore stop on `plateau`, which changes what "steps to target" means (it
  includes the two scores) and must be read as a change of definition in the tracked history.
- **A chain is a whole blocking hierarchy.** The accumulator holds, per chain, the complete state of the blocking (the
  deviations, squares, counts, pending block and the two sums of each of 40 levels, 4·40 + 2 numbers). Chain 1 is the live
  fields that `push!` fills, further chains are stored flat in `chains` (one encoding: a single chain has `chains` empty and
  no slot is ever empty-versus-explicit). The pooled levels are derived at read time by merging the chains' levels
  (reshifted, in chain order), `mean` is the pooled total over the samples, and `T` is read from the chain sums. There is
  one pooling path for every site.
  `measure!` of `Replicas` makes a fresh part per replica, hands it the hierarchy of chain i of the observables given
  (`load_chains!`), measures, and takes the hierarchy back (`store_chains!`): a later call goes on with the same chains, so the
  blocks span the calls and the full `estimate` (mean, error, effective samples, both scores, `chains`, `plateau`) of one call over N
  samples equals that of k calls, to rounding, for `SerialEx` and `ThreadedEx`, whose replica streams persist. This replaces
  the first design (blocks never span two calls: short calls, each shorter than the coarse blocks, tested no coarse level and gave
  an error that was biased low with `plateau` true in 83 %, coverage 0.55, for 100 calls of 200 samples at τ = 100) and the second (two
  numbers per chain slot, whose spread was exact but whose slow test and error still read the segments).
  The public pooling of independent runs is `pool!(dest, src)`, which appends the chains of `src` as new chains (a pool of pools is
  the pool of all the chains); there is no chain number argument and no `chain = 0` sentinel. `load_chains!` and `store_chains!` are internal.
  The other sites do the same: the chain batches of `KernelEx` and `CheckerboardEx` start chain c from chain c of the observables and store
  it back, the shards of `MultiDeviceKernelEx` from chain `first(range)` on, and the GPU tempering ladders start chain c at slot k from chain l of
  `observables_per_temp[k]` (`l` the ladder). The batches draw a new stream key per call, so a call is a new run from the same configurations
  and exact equality of k calls with one does not hold there; the state, the counts and the spread of the chains do (tests per site).
  `replica_error` reads the same chains, `√(T/((R - 1) N))`. A checkpoint carries the chains (`STATE_VERSION` stays 3, the field is added
  before any release) and so does the MPI gather: the MPI extension writes each observable with the same `write_obs_field` and `read_obs_field!`
  as the state files, one serialisation definition. Mechanism not adopted: persistent per-chain accumulators owned by the
  batch with a pooled view rebuilt in `measure!`: it is a second owner of the state the user's observables must hold for `estimate`, and
  `estimate(o)` would not be correct between calls. Memory is R hierarchies, 162 numbers each.
  Chains of different temperatures are never pooled.
- **A ratio** (`RatioAccumulator`) is read through the same definition as a single series: the blocked error of the
  linearised series at each level (the variance of a combined with b and a + b, as for one chain) and, for the
  chain spread, T of the linearised series from the spreads of a, b and a + b. A per-chain combination of
  three separately maximised errors, which the first version used, is gone: its denominator was 0.59 to 14.5 of the
  truth.
- **Unequal chain lengths** are weighted by their samples (T and `replica_error`); the null rate with one chain of
  n and three of n/8 is 0.4 to 1.0 %, as for equal lengths (see below), so there is no equal-length assumption.
- **Tempering.** The code never pools across temperatures: `measure!` of `Tempering` and of the GPU ladders
  holds one set of observables per temperature, and the only pooling in a ladder run is over the independent
  ladders of the same temperature slot (chain l of `observables_per_temp[k]` goes on in batch chain c), chains with
  the same distribution. A pooled accumulator has no temperature label and `estimate` cannot tell; the
  guarantee is that `pool!` is never called across slots, and the docstring says that pooling different
  systems is a misuse that the test then reports as disagreement.
- The test of one chain needs no state beyond the block sums; both tests cost nothing in the measurement loop, a few
  operations when the estimate is formed.
- `HistogramAccumulator` and `ParameterDerivative` carry no fields: issue 368 owns it, with the reasons, and notes that code
  reading `e.plateau` generically fails on `ParameterDerivative`, whose `estimate` returns `(; mean, error)`.
- The docstring states what was measured (below) in place of "calibrated above n_eff ≈ 200".

## Measured: one chain

Synthetic series of 2·10⁴ samples with a known mean, 6000 realisations each. Coverage is the fraction
of intervals mean ± error that contain the mean (nominal 68.3 %). The error is the same before and
after, so "before" is the coverage of all realisations, "after" splits them by `plateau`. The
noise of the transients and drifts is AR(1) with τ = 10. The transient is A exp(-i/(n/10)), A the number in the table in
standard deviations of the noise, the drift is linear from A standard deviations to 0, the mixes are a
fast AR(1) (τ = 3) with a slow AR(1) of 5 % of the variance.

| series | n_eff | coverage before | `plateau` | coverage, plateau | coverage, not | `slow_excess` > 2.5 |
|---|---|---|---|---|---|---|
| AR(1) τ = 1 | 8591 | 0.701 | 0.995 | 0.701 | 0.733 | 0.005 |
| AR(1) τ = 10 | 976 | 0.684 | 0.994 | 0.685 | 0.667 | 0.006 |
| AR(1) τ = 100 | 125 | 0.620 | 0.002 | 0.545 | 0.620 | 0.019 |
| AR(1) τ = 300 | 64 | 0.517 | 0 | none | 0.517 | 0.089 |
| AR(1) τ = 1000 | 46 | 0.351 | 0 | none | 0.351 | 0.553 |
| AR(1) τ = n/10 | 43 | 0.260 | 0 | none | 0.260 | 0.779 |
| mix, slow τ = 1000 | 813 | 0.388 | 0.625 | 0.379 | 0.403 | 0.375 |
| mix, slow τ = 4000 | 965 | 0.213 | 0.360 | 0.203 | 0.218 | 0.640 |
| transient 0.5 | 818 | 0.316 | 0.860 | 0.314 | 0.325 | 0.140 |
| transient 1.0 | 520 | 0.041 | 0.269 | 0.042 | 0.040 | 0.731 |
| drift 0.5 | 682 | 0.000 | 0.632 | 0.000 | 0.000 | 0.368 |
| drift 1.0 | 347 | 0.000 | 0.066 | 0.000 | 0.000 | 0.934 |

False alarms on stationary series at n_eff ≥ 900 (white noise, τ = 1, 10): 0.4 to 0.6 % at 2·10⁴ and at 32767 samples, the same
at the two lengths that are not powers of two (before the level errors were normalised by the samples the blocks cover, 20000
samples gave 5 % and 2¹⁴ gave 0 % for iid pooled chains: the null depended on the run length). The power increases with the run length: at 32767 samples the slow
AR(1) τ = 1000 is flagged in 86 %, the mix with τ = n/20 in 82 %, the transient 1.0 in 99 % and the drift 0.5 in 64 %.

The standard error of a level with k blocks has a relative uncertainty 1/√(2(k - 1)), 71 % for two
blocks, 25 % for nine. The coarse levels carry few degrees of freedom, so the test misses part of the
slow modes (the realisations it accepts cover as badly as the others), finds the large ones and the
transients, and does not correct the error.

## Measured: independent chains

R chains of 2·10⁴ samples each from the same synthetic series, pooled with `pool!`, 6000/R intervals per row (measured before the between-chain test
required long chains, `REFERENCE_RESOLUTION`; with it the τ = 100 rows are not read at 2·10⁴ samples, see below).
Cover is the coverage of the pooled blocked error (no chain test) → that of the reported error; score is the
fraction with `replica_excess` > 2.5; plateau is the fraction with `plateau` true.

| series | R=4 cover | R=4 score / plateau | R=8 cover | R=8 score / plateau | R=16 cover | R=16 score / plateau |
|---|---|---|---|---|---|---|
| AR(1) τ=1 | 0.712 → 0.713 | 0.004 / 0.989 | 0.705 → 0.708 | 0.007 / 0.989 | 0.691 → 0.693 | 0.005 / 0.992 |
| AR(1) τ=10 | 0.702 → 0.703 | 0.008 / 0.982 | 0.704 → 0.709 | 0.011 / 0.981 | 0.685 → 0.688 | 0.005 / 0.992 |
| AR(1) τ=100 | 0.673 → 0.679 | 0.029 / 0.933 | 0.683 → 0.691 | 0.027 / 0.929 | 0.680 → 0.683 | 0.032 / 0.912 |
| AR(1) τ=1000 | 0.528 → 0.633 | 0.462 / 0.000 | 0.608 → 0.668 | 0.755 / 0.000 | 0.648 → 0.688 | 0.949 / 0.000 |
| AR(1) τ=2000 | 0.448 → 0.611 | 0.687 / 0.000 | 0.579 → 0.655 | 0.940 / 0.000 | 0.627 → 0.680 | 0.995 / 0.000 |
| mix, slow τ=1000 | 0.569 → 0.667 | 0.389 / 0.024 | 0.656 → 0.711 | 0.668 / 0.001 | 0.632 → 0.667 | 0.869 / 0.003 |
| mix, slow τ=4000 | 0.383 → 0.623 | 0.851 / 0.001 | 0.504 → 0.655 | 0.984 / 0.000 | 0.555 → 0.648 | 1.000 / 0.000 |
| transient 0.5 | 0.030 → 0.030 | 0.001 / 0.441 | 0.000 → 0.000 | 0.001 / 0.112 | 0.000 → 0.000 | 0.000 / 0.043 |
| transient 1.0 | 0.000 → 0.000 | 0.000 / 0.000 | 0.000 → 0.000 | 0.000 / 0.000 | 0.000 → 0.000 | 0.000 / 0.000 |
| drift 0.5 | 0.000 → 0.000 | 0.001 / 0.079 | 0.000 → 0.000 | 0.001 / 0.001 | 0.000 → 0.000 | 0.000 / 0.000 |

Stationary chains (τ ≤ 10): the score is above 2.5 in 0.4 to 1.1 % and `plateau` is true in 98 to 99 % of runs. The pooled blocked error is
12 to 15 % above the error of the chain means, so coverage is 0.69 to 0.71, as for one chain. A transient or drift shared by all chains is invisible to the between-chain score
(the chains agree) and is found through `slow_excess` of the pooled blocks. At τ = 100 the chains are 200 τ long and the score fires in
2.7 to 3.2 %; at 80 τ (chains of 8000 samples) it fires in 13.7 % of the null, for one call and for ten, because the reference level, limited to 32R blocks, is only a few τ
long and underestimates σ²: the chains must be many autocorrelation times long (documented in the `estimate` docstring).

**Short chains and `REFERENCE_RESOLUTION`.** The reference b_l W_l is below σ² until the blocks are a few τ long, so
with the longest reference block b_top = the largest power of two with at least 32R blocks, AR(1) nulls of `replica_excess` > 2.5 at b_top/(2τ) = 1.6, 3.2, 6.4, 12.8:
R = 4: 4.0, 1.5, 1.0, 0.2 %; R = 16: 11.7, 3.1, 0.4 to 1.3, 0.8 to 1.0 %; R = 64: 37, 9.8, 2.0 to 2.7, 1.0 %. A chain of 80 τ is at 1.6 (16 % of nulls at R = 4, 53 % at R = 16).
The test runs only when b_top ≥ 8 times the largest n/n_eff of a chain (about 2τ, so chains of about 500 τ): the null stays near 1 % for R up to 64. What is left of the R dependence is
that a larger R needs the same chain length, since the maximum over more levels of blocks stays, and that the power of the test at a fixed chain length falls with R through the criterion
(R = 4 and 16 at τ = 100, chains of 10³ τ: the test ran in 85 % and 57 % of the series, `plateau` is true in 83 % and 56 %).

Pooled chains with the criterion, 300 series each (null: `slow_excess` > 2.5 / `replica_excess` > 2.5 / `plateau` true): R = 4, τ = 1 (n = 10⁴) 1.0 / 0.7 / 98.7 %, τ = 10 (2·10⁴) 1.3 / 0.3 / 98.7 %, τ = 100 (10⁵) 2.0 / 1.3 / 83.0 %;
R = 16: 0.0 / 0.7 / 99.3 %, 1.3 / 1.0 / 98.0 %, 0.0 / 1.0 / 55.7 %. A transient of one standard deviation decaying in a tenth of the run, a drift of half a standard deviation (common to the chains, n = 2·10⁴, τ = 10): `plateau` true in 0 % (R = 4) and 0 % (R = 16), and in 6 % and 0 %.

**The cap on the degrees of freedom.** The pooled levels have up to 32R - 1 blocks, and for large ν the normal score
of a variable of relative width √(2/ν) is sharp, so the few percent bias of the plateau reference where the blocks are barely longer than
τ is read as signal. After the normalisation of the levels by the samples they cover, measured again with ν = k - 1 uncapped: AR(1) τ = 100, 16 chains,
`slow_excess` above 2.5 in 19 % (20000 samples) and 35 % (32767), against 3.5 % and 2.1 % capped at 31; at 4 chains 3.9 % and 7.5 % uncapped against 3.6 % and 5.0 % capped. The
null at τ = 1 and 10 is unchanged (0 to 0.8 %). The cap is therefore kept, as a stated tolerance and not as the law of the score: the earlier attribution of the false alarm to the missing
normalisation was wrong, the normalisation removed the dependence on the run length and not the reference bias.

Alternatives for the reference of the score, measured on the same chains: the pooled blocked error as the reference gives a ratio centred at 0.72
under the null (it is conservative by the maximum over levels) and fires much less in the mix with τ = 1000. The unbiased
replica variance alone as the error covers 0.60, 0.67 and 0.67 at R = 4, 8, 16 on stationary chains (relative noise 41, 27 and 18 %).
The first version read the means of the chains against their own blocked errors, summed over parts; it gave a false alarm in 99.7 % when a chain
was pooled in 10 calls and could not say that it had not run (a score of 0 for fewer than 4 parts), which the chain slots and `chains` replace.

**Repeated calls and unequal chains.** The reviewer's case, R = 4 chains of τ = 100 with 20000 samples each, measured in 100 parts of 200: with the chains continued the `estimate` of the 100 calls is that of one call exactly (the test, `isequal`, for `SerialEx` and `ThreadedEx`; accumulator level: one call and 100 parts, the same hierarchy). One chain of 20000 and three of 2500 (null 0.7 % at τ = 0.5, 1.0 % at τ = 10), 8192 and three of 1024 (0.7 %): the spread is weighted by the samples of each chain, and the null is that of equal chains.

**Pooled error rule.** `max(blocked, √(T/((R - 1) N)))` when the score is above 2.5, the blocked error otherwise. Always taking the
larger raises the null coverage by 0.03, 0.02 and 0.01 (R = 4, 8, 16) and covers about the same in the flagged rows; the
conditional rule leaves over 99 % of stationary runs untouched. The replica error alone is unbiased but noisy; the blocked
error of the pool has the spread of the chains built in (blocks across chains), which is why it is the better of the two
on average.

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
thermalisation steps, a sample every 10 steps), 64 seeds, one series per seed, read after 6·10⁵ and 3·10⁶ steps
(job `r364_many_1226111557_3089161`).

| steps | scatter of seed means | mean reported error | ratio | `plateau` false | `slow_excess` > 2.5 | n_eff < 200 | median n_eff |
|---|---|---|---|---|---|---|---|
| 6·10⁵ | 0.505 | 0.457 | 0.91 | 7 of 64 | 2 | 5 | 241 |
| 3·10⁶ | 0.355 | 0.249 | 0.70 | 5 of 64 | 5 | 0 | 831 |

At 3·10⁶ steps the error is still 1.4 times too small and the test flags 8 % of the series (`plateau` is true in 92 %), against 0.5 % on
stationary series: it shifts the distribution but does not warn a user about a single run on this system. Coverage of the interval around the
mean of the 3·10⁶ series is 0.56 for the 59 series with `plateau` true and 0.40 for the five with it false. The mode here (the
exchange structure, relaxation of order 10⁶ steps) leaves few degrees of freedom in the coarse levels of a run of 3·10⁵ samples. A
run several times the relaxation, as #364 recommends (about 2·10⁶ steps for a thermalisation of the same length), is the remedy;
`plateau` is a necessary check, not a certificate.

### Independent chains on the #351 system

128 chains of 3·10⁶ steps (seeds 20001 to 20128, job `r364_groups_1226111556_3088919`): scatter of the chain means 0.365, mean reported single-chain error
0.250, 119 of 128 with `plateau` true and 9 with `slow_excess` > 2.5. Pooled in groups of R, the truth is 0.365/√R, and `chains` is R in every group:

| R | groups | truth | mean reported error | ratio | `replica_excess` > 2.5 | `slow_excess` > 2.5 | `plateau` true | ratio of the `plateau` groups | coverage (all / plateau true / false) |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 32 | 0.182 | 0.163 | 0.90 | 5 | 8 | 21 | 0.66 to 0.92 | 0.66 / 0.52 / 0.91 |
| 8 | 16 | 0.129 | 0.121 | 0.94 | 3 | 4 | 11 | 0.69 to 0.89 | 0.62 / 0.45 / 1.00 |
| 16 | 8 | 0.091 | 0.090 | 0.99 | 3 | 4 | 4 | 0.78 to 0.87 | 0.62 / 0.25 / 1.00 |

Coverage is that of the group mean about the mean of the 128 chains. The pooled error is right on average (0.90 to
0.99), but a single group is within 15 % of the truth in 6 of 32, 4 of 16 and 3 of 8 cases: the unbiased variance of R
chain means alone has a relative noise of 41, 27 and 18 %, so no estimate from R chains meets 15 % per group at R = 4 and 8.
The groups with `plateau` true are the quiet ones: their errors are 0.66 to 0.92 of the truth, and they cover worse than
the others. The follow-up target (error within 15 % of the truth, or the flag false) is not met at R = 4, 8 and 16: the four
groups of 16 that pass `plateau` are 13 to 22 % low. `plateau` is a necessary check only; on this system the dominant slow mode is common to the
chains, which the between-chain score cannot see.

## Not tested here

A bias that is the same in every block, such as a constant offset from an unthermalised start of a
series that has relaxed before the first sample, is not detectable from the series. The batch sites that draw a new stream key per
call (`KernelEx`, `CheckerboardEx`, GPU tempering) start new runs from the configurations on each call, so k calls are not one call there; the chains are continued, the stream is not. The golden `takahashi_ewald_dipolar_N3_M8` and the allocation
check `grand_canonical_contact_N4_M10` fail identically on the base `general-next` tip and on this branch (owned by the integration
agent). Tempering across temperatures is excluded by construction (Decision), not by a test. Histograms and `ParameterDerivative` (issue 368).
