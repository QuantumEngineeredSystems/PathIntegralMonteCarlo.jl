# 0139. `estimate` states whether a slow mode could be missed

Date: 2026-12-26
Status: Accepted; the pooled-chain parts are superseded by ADR 0141
Related: ADR 0024, ADR 0051, ADR 0141, issue 364, issue 351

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

ADR 0141 replaces, for 4 or more pooled chains, the `replica_excess` score and its reference, the length rule, the error rule, `plateau`'s between-chain term and the pooled levels of `slow_excess`, and drops the field `replica_excess`. What follows for those parts is the history of the decision and the measured limit that led to ADR 0141; the rules for one chain and for 2 or 3 chains stand.

`estimate` of a `BinningAccumulator` and of a `RatioAccumulator` returns
`(; mean, error, effective_samples, slow_excess, chains, replica_excess, plateau)`.

- **`slow_excess`** (one chain, or the pooled blocks of several): for every level with 2 to 31 blocks per chain
  (`2R` to `32R - 1` blocks of R pooled chains), the Wilson-Hilferty normal score of e_l²/e² as a χ²(k - 1)/(k - 1)
  variable (derivations §16), with e the plateau error (the largest standard error over level 1 and the levels with
  at least 32 blocks per chain) and e_l the standard error of the level; the maximum over the levels, at least 0,
  and 0 when there is none (chains of fewer than 4 samples). The squared standard error of a level of k blocks of b samples is the variance of its
  block means times b/n, not 1/k: the blocks cover b k ≤ n samples, and 1/k overstates it by n/(b k), between 1 and 2,
  which made the false alarm depend on the run length (iid, 16 chains: 0 % at 2¹⁴ samples, 5 % at 20000, 6 % at
  2¹⁵ - 1). The degrees of freedom are capped at 31: a stated tolerance that gives a pooled level the sensitivity of the level of one chain, compensating a plateau reference about 19 % below the true error where blocks are about 5 τ long (see Measured).
- **`replica_excess`** and **`chains`**: for an estimate pooled from R ≥ 4 independent chains of one system, the
  normal score of T/((R - 1) σ²), T = Σ nᵢ (mᵢ - m̄)² the spread of the chain means weighted by their samples
  (a χ²(R - 1) variable times σ²), σ² the variance per sample of one chain on its plateau, read from the blocks
  inside the chains: the largest b_l W_l over level 1 and the levels with at least 32R blocks, with W_l the variance
  of the block means less the part that is the spread T (derivations §16). `chains` is R when the test ran and 0
  when it did not, for fewer than 4 chains (R = 2 or 3 included), for a chain of fewer than 2 samples and for chains too short
  to give a reference: the longest reference block must be at least `REFERENCE_RESOLUTION = 8` times the mean over the chains of their inefficiency
  n/n_eff (chains of 512 τ or more; the mean and not the largest, which grows with R). The count is the explicit state that the test ran, so that a score of 0 is
  always a score. A spread of the means of chains without fluctuation (σ² = 0, T > 0) is the score `Inf`. A constant
  series of identical chains is the score 0.
- **Pooled error.** When `replica_excess` is above 2.5 the error is the larger of the blocked error of the pooled
  blocks and √(T/((R - 1) N)), with `effective_samples` rescaled to it. Otherwise the error is unchanged.
- **`plateau`**: `effective_samples >= 200 && slow_excess <= 2.5 && (chains == 0 || replica_excess <= 2.5)`: a between-chain test that did not run is
  reported by `chains == 0` and does not veto, as for R = 2 or 3, because many chains of moderate length (the main use on a device) would
  otherwise never be on a plateau: with the veto `plateau` was 0 % for 4 chains of 20000 and of 40000 samples at τ = 100 against 98 to 99 % for
  one chain of the same total samples. The frozen-chain case stays a failure, since there the test runs and scores `Inf`. Also `false` for a series
  without fluctuations. A result field that counted the levels the slow test read was dropped: its term in `plateau` is implied by the others
  for every pool with chains of at least 4 samples, and for chains of fewer than 4 samples, where no level is read, `plateau` rests on
  `effective_samples` alone, which the docstring says.
  **The price of not vetoing** (measured, `tables.jl`, AR(1) of τ = 100, chains of 20000): a transient of one standard deviation decaying in a tenth of the run and shared by the chains passes
  `plateau` in 67 % of the series at R = 4 (coverage 0.22) and 36 % at R = 16 (0.01), and chains stuck at means that differ by 0.1 standard deviations in 88 % and 61 % (coverage 0.50 and 0.59), because the chains are
  too short for the between-chain test and a bias that all chains share is invisible to any score between them. The veto only blocked this by blocking every pool of moderate chains. The earlier
  statement that a common transient leaves `plateau` true in 0 % was measured with noise of τ = 10 only. The name says what was tested. The docstring states in one sentence that it is necessary and not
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
  `measure!` of `Replicas` makes a fresh part per replica, hands it the hierarchy of the chain of the replica's stream in the
  observables given (`load_chains!`, see the next item), measures, and takes the hierarchy back (`store_chains!`): a later call goes on with the same chains, so the
  blocks span the calls and the full `estimate` (mean, error, effective samples, both scores, `chains`, `plateau`) of one call over N
  samples equals that of k calls, to rounding, for `SerialEx` and `ThreadedEx`, whose replica streams persist. This replaces
  the first design (blocks never span two calls: short calls, each shorter than the coarse blocks, tested no coarse level and gave
  an error that was biased low with `plateau` true in 83 %, coverage 0.55, for 100 calls of 200 samples at τ = 100) and the second (two
  numbers per chain slot, whose spread was exact but whose slow test and error still read the segments).
  The public pooling of independent runs is `pool!(dest, src)`, which appends the chains of `src` as new chains (a pool of pools is
  the pool of all the chains); there is no chain number argument and no `chain = 0` sentinel. `load_chains!` and `store_chains!` are internal.
  The other sites do the same: the chain batches of `KernelEx` and `CheckerboardEx` start chain c from the chain of the stream of replica c
  and store it back, the shards of `MultiDeviceKernelEx` likewise for the replicas of their range, and the GPU tempering ladders start chain c
  at slot k from the chain of its stream in `observables_per_temp[k]`. The batches draw a new Philox key per call, so a call is a new run from the same configurations
  and exact equality of k calls with one does not hold there; the state, the counts and the spread of the chains do (tests per site).
  `replica_error` reads the same chains, `√(T/((R - 1) N))`. A checkpoint carries the chains and their streams (`STATE_VERSION` 4)
  and so does the MPI gather: the MPI extension writes each observable with the same `write_obs_field` and `read_obs_field!`
  as the state files, one serialisation definition. Mechanism not adopted: persistent per-chain accumulators owned by the
  batch with a pooled view rebuilt in `measure!`: it is a second owner of the state the user's observables must hold for `estimate`, and
  `estimate(o)` would not be correct between calls. Memory is R hierarchies, 162 numbers each.
  Chains of different temperatures are never pooled.
  Cost, 256 replicas and the seven observables of the pair workload on one node: `estimate` of all of them 0.05 ms before this ADR, 2.2 ms with chains
  rebuilt per call, 0.8 ms now (0 bytes); a call of `measure!` with `steps = 0` 4.8 to 7.5 ms, 10.5 to 10.9 ms, 7.8 to 8.8 ms, with `steps = 10` 20.6 to 21.5 ms, 25.3 to 34.5 ms, 20.8 to 21.2 ms
  (two rounds, the commits 945d5ef3, 9bfb3cb6 and 440e80af). Handing the hierarchies over costs the order of the replicas times the levels in use per accumulator and call, independent of `steps`.
- **A chain has an identity, its stream, and `measure!` matches by it.** With chains matched by position, a later call took
  whatever came first as the continuation of chain 1, 2, ...: the documented adaptive cluster workflow (measure `Replicas(s, moves;
  count = 2, offset = 0)`, read the error, measure `count = 2, offset = 2` into the same observables) continued chains 1 and 2 with
  replicas 3 and 4, and gave `replica_error` 0.0395 where four chains give 0.172 (`test/system/cluster_adaptive.jl`), an error bar
  four times too small without a sign. The accumulator could not tell a continuation from a new chain because a chain had no name.
  Now every chain holds the 128-bit key of the generator whose samples it is made of, two words per chain in `streams` (a field of
  the integer array type, so that the batches lay it out and move it to a device as they do the counts). The key is the one the
  package already uses to define a stream, `rng_seed` of the system measured: for a replica its `replica_seed(seed, offset + r)`,
  for a single `System` its seed, for a rung of `Tempering` (also on MPI ranks) the seed of the rung's system, for a chain of a
  `KernelEx` or `CheckerboardEx` batch or a `TemperingBatch` the seed of the replica or batch system the chain writes back to
  (`replica_seed(seed, c)`), and for `DistributedEx` workers and MPI replicas the seed of the replica they run. The Philox key of a
  batch is drawn anew per call and is not an identity; the replica seed is constant over calls. A stream that the accumulator holds
  is continued, a stream it does not hold opens a new chain behind the others; `measure!` of a system makes the chain of its stream
  the one `push!` fills (moving it to the front, or moving the first chain behind the others and opening an empty one). The
  matching is a scan over the chains per accumulator and replica, once per call, never per sample; `push!` is unchanged.
  `Replicas(count = 4)` and two batches of 2 at offsets 0 and 2 give the same chains in the same order and so the same `estimate`,
  `replica_error` and `sample_count` bit for bit; batches in the other order give the same chains in another order, equal to rounding.
  A chain filled by `push!` alone has the stream given to the constructor, `BinningAccumulator(; stream = 0)`: 0 is a stream like any
  other, not an absence; `measure!` overwrites it with the stream of the system.
  **`pool!` rule.** Two accumulators that hold a chain of the same stream hold copies of one chain (the same samples, as from two
  identical `Replicas`) or two pieces of one chain measured at different times; neither is an independent chain, and the
  accumulator cannot tell which. `pool!` throws an `ArgumentError` before changing `dest`, as does `pool_state!` for the same file
  pooled twice. Accumulators filled by hand are pooled when given different streams.
  **State files.** A system section is read only into a system of the seed that wrote it: the generator of a system loaded from the
  file of another seed goes on with the stream of that seed while `rng_seed` names its own, so its next measurement would open a
  new chain for what is the continuation of one. `read_state!` throws an `ArgumentError` for another seed; the tests that loaded
  into a system of another seed now build it with the same one.
  Not adopted: a chain number argument or an explicit "continue" flag (the user would keep a second numbering in step with the
  seeds, the defect this removes); identity by position plus the `offset` of the `Replicas` (it exists for replicas only, not for a
  single system, a tempering rung or a pool, and is not carried by an accumulator); a key derived from the content of a chain (two
  copies of one chain would be told apart once they diverge, and identical chains of different streams would collide); a fresh key per
  constructed accumulator from a counter (global mutable state, and not reproducible across processes or state files); letting
  `read_state!` reseed the system (the seed is an immutable field of `System`, shared by the chain views of a batch).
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

## Measured

Every number below is printed by one script, `tables.jl`, with master seed 364 (`JULIA_NUM_THREADS=2 julia tables.jl src/accumulator.jl`
at the commit of this ADR; the script is not committed), and the docstring of `estimate` and derivations §16 quote this table. Synthetic series with a known mean 0:
stationary AR(1) of time τ, n_eff ≈ n/2τ; the mix is a fast AR(1) (τ = 3) with a slow one of 5 % of the variance; the transient is A exp(-i/(n/10)) and the drift
A (1 - i/n) in standard deviations of an AR(1) noise of τ = 10, A = 1.0 and 0.5. Chains are independent. cover is the fraction of intervals mean ± error that contain 0 (nominal 68.3 %),
`slow`, `rep` the fractions with `slow_excess` and `replica_excess` above 2.5, `test ran` that with `chains > 0`, `plateau` that with `plateau` true, and cover, plateau the coverage within those.
The coverage of the pooled error is read against the one chain of the same total samples (second table of pooled null).

#### One chain, n = 20000
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=1 | 1 | 20000 | 3000 | 0.711 | 0.3 | 0.0 | 0.0 | 99.7 | 0.711 |
| AR τ=10 | 1 | 20000 | 3000 | 0.702 | 0.5 | 0.0 | 0.0 | 99.5 | 0.703 |
| AR τ=100 | 1 | 20000 | 3000 | 0.620 | 1.9 | 0.0 | 0.0 | 0.3 | 0.375 |
| AR τ=1000 | 1 | 20000 | 3000 | 0.332 | 55.6 | 0.0 | 0.0 | 0.0 | NaN |
| mix, slow τ=1000 | 1 | 20000 | 3000 | 0.375 | 36.8 | 0.0 | 0.0 | 63.2 | 0.363 |
| transient 1.0 | 1 | 20000 | 3000 | 0.038 | 74.2 | 0.0 | 0.0 | 25.8 | 0.035 |
| drift 0.5 | 1 | 20000 | 3000 | 0.000 | 36.2 | 0.0 | 0.0 | 63.8 | 0.000 |

#### One chain, n = 32767
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=1 | 1 | 32767 | 2000 | 0.709 | 0.5 | 0.0 | 0.0 | 99.5 | 0.709 |
| AR τ=10 | 1 | 32767 | 2000 | 0.702 | 0.5 | 0.0 | 0.0 | 99.5 | 0.702 |
| AR τ=100 | 1 | 32767 | 2000 | 0.624 | 2.9 | 0.0 | 0.0 | 53.2 | 0.597 |
| AR τ=1000 | 1 | 32767 | 2000 | 0.342 | 85.3 | 0.0 | 0.0 | 0.0 | NaN |
| mix, slow τ=1000 | 1 | 32767 | 2000 | 0.406 | 64.2 | 0.0 | 0.0 | 35.8 | 0.367 |
| transient 1.0 | 1 | 32767 | 2000 | 0.004 | 99.8 | 0.0 | 0.0 | 0.2 | 0.000 |
| drift 0.5 | 1 | 32767 | 2000 | 0.000 | 64.5 | 0.0 | 0.0 | 35.4 | 0.000 |

#### Pooled R = 4 chains of 20000
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=1 | 4 | 20000 | 400 | 0.688 | 0.2 | 0.2 | 100.0 | 99.5 | 0.686 |
| AR τ=10 | 4 | 20000 | 400 | 0.720 | 0.8 | 0.8 | 100.0 | 98.5 | 0.718 |
| AR τ=100 | 4 | 20000 | 400 | 0.655 | 3.8 | 0.0 | 0.0 | 96.2 | 0.655 |
| AR τ=1000 | 4 | 20000 | 400 | 0.547 | 100.0 | 0.0 | 0.0 | 0.0 | NaN |
| mix, slow τ=1000 | 4 | 20000 | 400 | 0.660 | 95.8 | 37.0 | 100.0 | 3.5 | 0.357 |
| transient 1.0 | 4 | 20000 | 400 | 0.000 | 100.0 | 0.0 | 100.0 | 0.0 | NaN |
| drift 0.5 | 4 | 20000 | 400 | 0.000 | 92.0 | 0.2 | 100.0 | 8.0 | 0.000 |

#### Pooled R = 16 chains of 20000
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=1 | 16 | 20000 | 300 | 0.713 | 0.7 | 1.0 | 100.0 | 98.3 | 0.712 |
| AR τ=10 | 16 | 20000 | 300 | 0.730 | 1.7 | 1.0 | 100.0 | 97.3 | 0.726 |
| AR τ=100 | 16 | 20000 | 300 | 0.667 | 3.7 | 0.0 | 0.0 | 96.3 | 0.657 |
| AR τ=1000 | 16 | 20000 | 300 | 0.640 | 100.0 | 0.0 | 0.0 | 0.0 | NaN |
| mix, slow τ=1000 | 16 | 20000 | 300 | 0.667 | 100.0 | 92.7 | 100.0 | 0.0 | NaN |
| transient 1.0 | 16 | 20000 | 300 | 0.000 | 100.0 | 0.0 | 100.0 | 0.0 | NaN |
| drift 0.5 | 16 | 20000 | 300 | 0.000 | 100.0 | 0.0 | 100.0 | 0.0 | NaN |

#### Null with many chains of 20000
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=1 | 64 | 20000 | 100 | 0.760 | 0.0 | 1.0 | 100.0 | 99.0 | 0.758 |
| AR τ=10 | 64 | 20000 | 100 | 0.680 | 0.0 | 0.0 | 100.0 | 100.0 | 0.680 |
| AR τ=100 | 64 | 20000 | 100 | 0.700 | 0.0 | 0.0 | 0.0 | 100.0 | 0.700 |
| AR τ=1 | 256 | 20000 | 60 | 0.633 | 0.0 | 0.0 | 100.0 | 100.0 | 0.633 |
| AR τ=10 | 256 | 20000 | 60 | 0.667 | 0.0 | 1.7 | 100.0 | 98.3 | 0.661 |
| AR τ=100 | 256 | 20000 | 60 | 0.700 | 0.0 | 0.0 | 0.0 | 100.0 | 0.700 |

#### The same samples as one chain
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=1 | 1 | 80000 | 300 | 0.727 | 0.0 | 0.0 | 0.0 | 100.0 | 0.727 |
| AR τ=10 | 1 | 80000 | 300 | 0.693 | 0.0 | 0.0 | 0.0 | 100.0 | 0.693 |
| AR τ=100 | 1 | 80000 | 300 | 0.683 | 1.3 | 0.0 | 0.0 | 98.7 | 0.686 |
| AR τ=1 | 1 | 320000 | 300 | 0.757 | 0.3 | 0.0 | 0.0 | 99.7 | 0.756 |
| AR τ=10 | 1 | 320000 | 300 | 0.667 | 0.3 | 0.0 | 0.0 | 99.7 | 0.666 |
| AR τ=100 | 1 | 320000 | 300 | 0.710 | 0.3 | 0.0 | 0.0 | 99.7 | 0.712 |
| AR τ=1 | 1 | 1280000 | 100 | 0.730 | 2.0 | 0.0 | 0.0 | 98.0 | 0.735 |
| AR τ=10 | 1 | 1280000 | 100 | 0.710 | 0.0 | 0.0 | 0.0 | 100.0 | 0.710 |
| AR τ=100 | 1 | 1280000 | 100 | 0.690 | 0.0 | 0.0 | 0.0 | 100.0 | 0.690 |
| AR τ=1 | 1 | 5120000 | 60 | 0.667 | 0.0 | 0.0 | 0.0 | 100.0 | 0.667 |
| AR τ=10 | 1 | 5120000 | 60 | 0.733 | 1.7 | 0.0 | 0.0 | 98.3 | 0.729 |
| AR τ=100 | 1 | 5120000 | 60 | 0.650 | 0.0 | 0.0 | 0.0 | 100.0 | 0.650 |

#### Chains of τ = 100 at the lengths where the between-chain test starts to run
| case | R | n | reps | cover | slow > 2.5 | rep > 2.5 | test ran | plateau | cover, plateau |
|---|---|---|---|---|---|---|---|---|---|
| AR τ=100 | 3 | 20000 | 300 | 0.623 | 3.3 | 0.0 | 0.0 | 96.7 | 0.617 |
| AR τ=100 | 4 | 40000 | 300 | 0.673 | 2.0 | 0.0 | 0.0 | 98.0 | 0.673 |
| AR τ=100 | 4 | 32768 | 300 | 0.690 | 1.0 | 0.0 | 0.0 | 99.0 | 0.694 |
| AR τ=100 | 16 | 32768 | 300 | 0.673 | 1.7 | 0.0 | 0.0 | 98.3 | 0.671 |
| AR τ=100 | 64 | 32768 | 300 | 0.673 | 0.0 | 0.0 | 0.0 | 100.0 | 0.673 |
| AR τ=100 | 4 | 65536 | 300 | 0.723 | 0.3 | 0.7 | 99.7 | 99.3 | 0.721 |
| AR τ=100 | 4 | 131072 | 300 | 0.713 | 1.0 | 1.3 | 100.0 | 98.0 | 0.711 |
| AR τ=100 | 16 | 65536 | 300 | 0.740 | 0.3 | 0.7 | 100.0 | 99.0 | 0.737 |
| AR τ=100 | 16 | 131072 | 300 | 0.720 | 1.0 | 0.7 | 100.0 | 98.7 | 0.720 |
| AR τ=100 | 64 | 65536 | 300 | 0.710 | 0.0 | 1.3 | 100.0 | 98.7 | 0.706 |
| AR τ=100 | 64 | 131072 | 300 | 0.663 | 0.0 | 0.3 | 100.0 | 99.7 | 0.666 |

#### Null of the between-chain score without the length criterion, b_top/(2τ) (AR(1) τ = 5, n = 32 b_top + 16)
| b_top/(2τ) | R=4 | R=16 | R=64 |
|---|---|---|---|
| 1.6 | 5.5 | 8.8 | 37.5 |
| 3.2 | 1.5 | 3.8 | 8.0 |
| 6.4 | 0.5 | 2.2 | 1.0 |
| 12.8 | 0.5 | 0.8 | 0.5 |

#### Degrees of freedom of a level capped at 31 or not, slow_excess > 2.5 (AR τ = 100)
| R | n | capped | uncapped |
|---|---|---|---|
| 1 | 20000 | 1.2 | 1.2 |
| 4 | 20000 | 3.6 | 4.0 |
| 16 | 20000 | 6.1 | 19.6 |
| 1 | 32767 | 2.3 | 2.3 |
| 4 | 32767 | 3.4 | 5.5 |
| 16 | 32767 | 2.2 | 38.5 |

What the tables say.

- One chain: the null of `slow_excess` is 0.3 to 0.5 % at τ ≤ 10 for both lengths, the flags of the slow modes grow with the run length (the mix 37 % to 64 %, the transient 74 % to 99.8 %, the drift 36 % to 64.5 %), and the
  realisations accepted by `plateau` cover as badly as the others (0.36, 0.04, 0.00 at 20000 samples): `plateau` shifts the distribution and does not certify a run.
- Pooled chains with the between-chain test not running (the chains are 200 τ long at τ = 100, or fewer than 4): `plateau` is true in 96 to 100 % of the null for R from 4 to 256, and the coverage when it is true is that of the one chain of equal total
  samples within the sampling noise (60 to 400 series per entry). At τ = 100 and R = 4 or 16 the coverage 0.66 is that of chains of 20000 samples (0.62 for one chain of that length): the error cannot be better
  than the blocks of a chain of 200 τ allow, and the test cannot see that. The test runs in 99.7 to 100 % of the series from 65536 samples a chain at τ = 100, for R = 4 to 64, with `replica_excess` above 2.5 in 0.3 to 1.3 % (the length criterion uses the mean over the chains of their inefficiency).
- Pooled chains with a slow mode: R = 4 and 16 flag the τ = 1000 mix by `slow_excess` in 96 % and 100 % and by `replica_excess` in 37 % and 93 %, and `plateau` is true in 3.5 % and 0 %; the common transient and drift of noise with τ = 10 are found through `slow_excess` (the chains agree
  with each other), `plateau` true in 0 % and 8 % at R = 4; with noise of τ = 100 and chains of 20000 samples a shared transient passes in 67 % (R = 4) and 36 % (R = 16), see the Decision.
- Without the length criterion the score fires too often in the null where the longest reference block is below a few times 2τ (table of b_top/(2τ)), more so for larger R; with `REFERENCE_RESOLUTION = 8` the null where the test runs is 0.2 to 1.7 %.
- The cap on the degrees of freedom is needed for R = 16 (table above); it is a stated tolerance and not the law of the score: the plateau is the maximum over levels read from few blocks and sits about 19 % below the true error where blocks are about 5 τ long, and a pooled level of many blocks reads the gap as a slow mode.
- The reference of the score is the within-chain variance read from the blocks. The pooled blocked error as the reference gives a ratio centred at 0.72 under the null (conservative by the maximum over levels) and fires much less on the mix.
  The unbiased replica variance alone as the error has a relative noise of 41, 27 and 18 % at R = 4, 8 and 16 (earlier measurement).
- Repeated calls: `estimate` after 100 calls of 200 samples is that of one call, exactly (the test, `isequal`, for `SerialEx` and `ThreadedEx`). Unequal lengths (one chain of n and three of n/8) have the null of equal lengths.
- Pooled error rule: `max(blocked, √(T/((R - 1) N)))` when the score is above 2.5, the blocked error otherwise; it leaves over 99 % of stationary runs untouched.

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
