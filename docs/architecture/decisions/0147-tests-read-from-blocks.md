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
  new one); `measure!` of a system pushes to observables that hold no samples, which take its stream, or the samples of its
  stream alone, and refuses the others with an `ArgumentError` (`select_stream!`, below); the batch sites, `KernelEx`,
  `CheckerboardEx`, the GPU ladders, go through the same two functions with the stream of each batch chain. The
  constructor takes `stream`, as `BinningAccumulator` does. State files and the MPI gather carry the chains through
  `write_histogram`/`read_histogram!` (`STATE_VERSION` 8: thirteen projections, on the ladder sections and observer counter of version 7, ADRs 0150 and 0152), which reads the whole record before it changes the
  accumulator, so that a file cut short leaves it as it was.
- **With R ≥ 4 chains** the error of a component is at least √(T/((R - 1) n)), T = Σ n_c m_c² the spread of its chain means:
  m_c = (a_ci - Rᵢ b_cj)/n_c · n/b_j for a point, and (θ - θ₍c₎)(n - n_c)/n_c for f, θ₍c₎ = f of all chains but c, the
  first-order mean of the linearised series of chain c (derivations §16). The scatter is scored against the error of the
  longest level of 8 to 15 merged blocks (`REFERENCE_BLOCKS = 8`) as F(R - 1, k_m - 1) by `f_score`, the score of ADR 0141
  for chains stuck at different values: an offset of a chain shifts every added block by the same amount, so the added blocks
  measure the spread inside the chains without the offsets. `chains` is R when this ran, 0 otherwise.
- **One score per histogram.** The largest score z of a component over the P components with fluctuations is reduced to
  √(z² - 2 ln P) (`combined_score`, the Bonferroni bound of the short drift levels of ADR 0141, which now calls it too). `estimate` of a histogram, every `distribution`,
  `ParameterDerivative`, `jackknife` and the functions built on it return `slow_excess`, `chains` and `plateau` after their
  values, so destructuring the first two names still reads mean and error; a `distribution` with more fields
  (`RegionDensityMatrix`, `StructureFactor`) puts them after the three diagnostics, one shape for every distribution.
- **Projections of the whole sample for what the blocks cannot give** (issue 407). Every S-th sample of each chain,
  S = 64⌈P/64⌉, is read whole and thirteen weighted sums of it are pushed, each into a `BinningAccumulator` that the
  histogram owns and that pools, stores, selects streams and batches with it: the sum of the numerators; the sum of the
  denominators; the centred first and second moments of the numerators along each axis of the histogram's shape,
  u_d = (i_d - (n_d + 1)/2)/n_d and u_d² less its mean over the axis; the mixed second moment u_d u_e of each pair of axes,
  which sees a tilt of the shape at fixed widths along the axes; the alternating sum (-1)^(i₁ + i₂ + i₃), opposite on neighbours along every axis; and
  a pseudo-random sign per point (the top bit of the SplitMix64 finalizer of k; the parity of the bits of k·C, a cheaper
  hash, alternates on the first eight points and duplicated the alternating sum on small histograms). The shape is an argument of the
  constructor (`HistogramAccumulator(shape)`, `npoints` meaning `(npoints,)`), given by `Density`, `LocalWinding`,
  `GreensFunction` and `DensityITCF`; an axis of one point has no moments, and its two series and the mixed moments of the
  pairs it is in are not pushed. The writers of
  the points add the read sample to a spare column of the blocks (the 65th), so `add_numerator!` does nothing more and the
  device kernels, whose lanes add disjoint points concurrently, need nothing; `end_sample!` then reads the projections
  from that column, exact sums of the sample alone, and moves it to the block being filled, out of line in
  `project_sample!`. A read sample whose column is zero, one to which no numerator was added, has its numerator
  projections pushed as zero, the value the sums give, after a scan for a nonzero point instead of the sums (the
  worm observables in the closed worm add only a denominator). A flag set by `add_numerator!` and cleared by
  `end_sample!` would skip the scan too, and needs no care on a device whose lanes write the same value, but its
  stores cost PermutationCycles 12 % (job `bench3_1227164407_1580908`); the scan reads what the read touches anyway. The next read sample of a chain follows from its sample count, so it is carried across the calls of
  `measure!`, the parts of `Replicas` and the batch views of `KernelEx` (on one device or several, whose shards load
  their batches from the observables) and `CheckerboardEx`: `load_chains!` places the
  blocks of a part where the chain stopped (`continue_chain!`, its block length, complete blocks and filling for that
  count), and a chain measured in many calls reads the same samples with the same values as in one; its blocks hold the
  same samples, so its points agree up to the order of the additions. Each projection that fluctuates, a blocked error
  above the rounding of its sums, P ε times the root mean square of its samples (a sum of P terms of one sign rounds by at
  most (P - 1) ε of their sum), gives the tests of a scalar: the drift test of the first blocks of each chain, the scatter
  against the chains' own blocks and the slow levels below the block length; the scores combine over the projections as
  over the points, and every one must meet the floor of 200 effective samples of its blocked error, counted in read
  samples, so a pool needs at least 200 S samples. A projection that does not fluctuate (a total weight fixed by
  construction, rounding) tells nothing and is left out. Fewer than two read samples in a histogram make `plateau` false,
  an estimate in which no component fluctuates is exact and passes, and one in which a component fluctuates but no
  projection does has nothing to test its chains and fails. `effective_samples` is still not reported for a
  histogram, whose points have no σ² of their own.
- **A system measures into observables of its own** (second review). One observable passed to `measure!` of two systems
  in turn put the blocks of a histogram's points in the order of the calls, not chain by chain as a pool holds them, so
  its errors were not those of the pool of the two chains. `measure!` of a system now accepts observables without
  samples, which take its stream, observables of one chain of stream 0, the samples added without a stream (by hand,
  `observe!`, `measure_sweeps!`), which it takes over, and observables that hold the samples of its stream alone; it
  refuses the samples of another stream and the chains of a pool. The stream of a system is a hash of its seed with the low
  bit set (`chain_label`, kept distinct from `stream_label` of the Philox observer streams), never 0 whatever the seed, so no system measures into the stream another would take over. Two systems are measured into observables of their own and pooled, as
  `Replicas` does with its parts. The check reads the label of each accumulator's first chain and its chain count, in
  line: a histogram's projections carry the label of its first chain whenever theirs is empty (`label_projections!`,
  called where the first chain may change: a stream taken, a pool, a part stored), so nothing about a call depends on the
  number of projections. The reordering of chains it replaces is deleted.
- **The projection accumulators of a histogram are held in a `ProjectionStore`**: the eight fields of a
  `BinningAccumulator` for each projection in eight vectors, and `projections[q]` the accumulator of q built on them. Held
  in line, the thirteen accumulators made a histogram 104 references larger, and every call that copies the observables,
  among them every call of `measure!` from global scope, which a script of short calls or checkpointed chunks makes,
  copied them: a call of `measure!` of the ten histograms of `grand_canonical_N2_M10` cost 1.9 µs more than at base. A
  batch keeps a tuple of views, one per projection, which its chains view without allocating.
- **The calls of `measure!` of a system are one chain.** The count of `every` moves starts at each call (as before this
  decision), so calls whose steps are multiples of `every` take the samples of one call and report the same to the bit
  (estimates, errors, diagnostics, histograms included; test `replicas.jl`), and the last `steps % every` moves of a call
  are not sampled; the docstring of `measure!` states it.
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
- **One ±1 combination of 32 fixed points, read every 16th sample from the difference of the block being filled** (the
  first form of this decision). An independent review (PR 409) found its blind spots: the signs of points 1 to 8 alternated
  exactly, and on a 64² grid no projected point lay within 5.5 bins of the centre. One chain of 20000 samples passed with a
  slow shift of an 8-point Gaussian profile (τ = 100: 98.6 % at a coverage of 0.55), a slow shift of a 4-particle cloud on
  the 64² grid (τ = 1000: 93.6 % at 0.38) and a slow drift of a denominator alone (59 to 70 % at 0.13 to 0.28), where the
  binning of the same series passes 0 to 0.4 %. Its phase restarted with every call, so 40 calls of 100 steps on 4
  replicas projected nothing and passed with `chains = 0`, and a run of 8 samples passed in every case (fail open). Its
  difference of two block sums also carried their rounding, which the tests scored when the combination was constant (null
  pools passed 79 to 81 %). The moments, the alternating sum and the sums of numerators and denominators see these modes
  wherever they lie (tables below), and a read of the spare column is exact.
- **One accumulator of thirteen components with one count and one chain structure for the projections.** The thirteen
  are pushed together, so their counts and carries agree, and one count would make a push one counter update and
  thirteen adds. With no push at all (job `bench5_1227174117_1641921`) the worm observables were still +2.0, +14.9 and
  +6.6 % against base; the pushes were not where their cost was, and the sample-count schedule removed it with separate
  accumulators kept. The size of a histogram, which made the cost per call, the `ProjectionStore` removes without a
  second estimate, pool and state format for components.
- **Two systems into one observable made right** instead of refused: the blocks of a histogram would need a write position
  per chain apart from the extent of the pool, which the merging of blocks and the block being filled read, or a part
  copied and stored at every call. `Replicas` already measures each chain into a part of its own and merges it.
- **A stratified subset of the points.** Any subset of a 64² grid small enough to read often misses a cloud of a few bins, and
  its series is then constant and uninformative: the cloud passes. Moments need every point.
- **Reading every point with the stride of 16.** A pass over 4096 points costs 7 µs, 0.4 µs a sample at a stride of 16,
  against a Density sample of 0.4 µs on the 64² grid; the stride grows with P instead, which keeps the cost per sample
  bounded and counts the floor in read samples.
- **Points equal to the bit across calls.** The blocks of the pool add the blocks of every chain index by index, and a call
  adds its blocks to those of the earlier calls, so the sums are formed in another order than in one call. Equality to the
  bit needs the blocks of each chain apart, 64 P numbers per chain (512 MB per chain at 10⁶ points). The projections, the
  diagnostics they drive and the chain bookkeeping are equal; the points agree to 10⁻¹² (`test/system/replicas.jl`).
- **Moments of the flat point index.** On a grid the index is i₁ + n₁(i₂ - 1): the first moment of the flat index is
  dominated by the slowest axis, and a shift along the first axis reaches it diluted by 1/n₁ (1/64 on the 64² grid). The
  moments are taken along each axis of the shape.
- **The column a sample adds to held as the column index.** `add_numerator!` indexing with `state[column]` in place of
  `state[complete] + 1` cost the Density of `lattice_N16_M100` 18 % on the desktop, a register spilled in its loop; the state
  holds the column less one, as the complete blocks were.
- **Projecting every sample but over fewer points.** Each sample would still pay a `push!` and two reads of the points, 15 to
  25 % of a cheap observable (PermutationCycles takes 50 to 110 ns a sample); every S-th sample keeps the slow modes the tests
  target (correlation times of hundreds of samples) and divides the cost by S. The floor then counts read samples, which is
  stricter.
- **Moments of third and higher order.** Each adds a projection pushed every S samples and kept by every chain of every
  call, and no finite set of moments sees every slow change at fixed lower moments; the signed sums see the rest
  diluted, and the scatter of four or more chains sees it at its own size, point by point. The second order is complete
  with the mixed moments; the third and fourth are not taken.
- **A threshold relative to the mean.** It drops the projections of a histogram that fluctuates about a large mean, and
  with them the floor (the review's probe passed 99.3 %); the rounding of a sum is bounded by the magnitude of its terms,
  which the root mean square of the samples gives for terms of one sign.
- **Windows of samples within a block** (the projection of the block after a window of 8 or 32 samples less that before it,
  one read per window). It halves the reads, but windows tile the blocks only once these hold a window, after 256 or 1024
  samples, and the chains of the calls of `measure!` in `test/system/replicas.jl`, 600 samples each, then had no projection:
  `chains` fell to 0. The single read sample needs no block of any length, and a window is a difference of block sums,
  with their rounding.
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

**With the projection of its first form (issue 407, one ±1 combination, not adopted below).** The same script and pools, 1000 per row, job `c407c_1227122359_1089243` (the histogram of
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

**Projections of the whole sample (adopted).** The scripts of the review (`calibA.jl`, `calibB.jl`, `calibC.jl`, PR 409,
with the cloud given its 64 × 64 shape) and `calib407.jl`, chains of 20000 samples, jobs `c2B_*_1227151808` to `_1815`,
`c2A_1227151816_1477759`, `c2_407_1227151818_1477954`, `cC_1227150759_1462704`; calibB and calibA rerun at the final
sign, jobs `c3B_*_12271557*` and `c3A_1227155723_1528866` (calibA bit-identical, calibB within 1 point except the
exchange between points 1 and 2 at τ = 1000, R = 1: 19.8 % before the SplitMix64 sign, 13.4 % now). `plateau` in percent, and the coverage of
mean ± error among the pools that pass ("none" when none passes); before: the first form, from the review.

| series (calibB, 500 pools) | τ | R = 1 before | R = 1 now | R = 4 now | R = 16 now |
|---|---|---|---|---|---|
| shift of an 8-point profile | 100 | 98.6 at 0.55 | 0.0 | 97.2 at 0.72 | 96.4 at 0.73 |
| shift of an 8-point profile | 1000 | | 0.0 | 0.0 | 29.4 at 0.63 |
| width of an 8-point profile | 100, 1000 | | 0.0, 0.0 | 98.4 at 0.73, 0.0 | 96.2 at 0.73, 28.2 at 0.64 |
| cloud on 64 × 64 | 100, 1000 | 93.6 at 0.38 (τ = 1000) | 0.0, 0.0 | 0.0, 0.0 | 0.0, 0.0 |
| denominator alone | 100, 1000 | 59 to 70 at 0.13 to 0.28 | 0.0, 0.0 | 97.8 at 0.66, 0.0 | 97.0 at 0.70, 19.6 at 0.63 |
| shared transient, profile | 100 | | 0.0 | 13.4 at 0.00 | 0.0 |
| shared transient, cloud | 100 | 9.6 (R = 16) | 0.0 | 0.0 | 0.0 |
| shared transient, denominator | 100 | | 0.0 | 3.4 at 0.00 | 0.0 |
| exchange between neighbours 12, 13 of 16 | 100 | | 88.8 at 0.65 | 97.4 at 0.72 | 97.2 at 0.70 |
| exchange between neighbours 12, 13 of 16 | 1000 | | 32.2 at 0.35 | 84.0 at 0.60 | 82.4 at 0.69 |
| exchange between points 1, 2 of 16 | 1000 | | 13.4 at 0.31 | 83.2 at 0.60 | 83.8 at 0.69 |
| transient, neighbours 12, 13 | 100 | 65 (R = 4) | 68.8 at 0.15 | 60.4 at 0.01 | 0.0 |

| calibA (500 pools) | τ | R | histogram point | ratio point | jackknife f | derivative | binning |
|---|---|---|---|---|---|---|---|
| AR(1) | 1, 10 | 1, 4, 16 | 95.8 to 97.6 | 95.8 to 97.6 | 95.4 to 97.4 | 94.4 to 99.0 | 96.2 to 99.8 |
| AR(1) | 100 | 1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 |
| AR(1) | 100 | 4, 16 | 95.0, 95.4 | 95.0, 95.4 | 95.8, 94.8 | 97.0, 93.8 | 98.0, 97.4 |
| AR(1) | 1000 | 1, 4, 16 | 0.0, 0.0, 8.6 | 0.0, 0.0, 8.6 | 0.0, 0.0, 8.2 | 0.0, 0.0, 29.2 | 0.0, 0.0, 32.2 |
| two times (20 % at 30 τ) | 10 | 1 | 25.2 at 0.43 | 25.2 at 0.68 | 25.6 at 0.66 | 51.2 at 0.65 | 82.8 at 0.51 |
| two times | 100 | 1, 4, 16 | 0.0, 22.6, 64.6 | 0.0, 22.6, 64.6 | 0.0, 25.6, 82.4 | 0.0, 63.6, 86.2 | 0.0, 25.6, 76.8 |
| two times | 1000 | 1, 4, 16 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 2.0 | 0, 0, 0.6 |

`calib407.jl` (400 pools, histogram point x, derivative, binning of x): null at τ = 10 passes 95.0 to 97.8 % (binning 97.0 to
99.2), at τ = 100 0 % at R = 1 (binning 0 %) and 96.0, 96.5 % at R = 4, 16; the slow mix at τ = 10, R = 1 75.8 % (binning
80.5); the shared transient at τ = 100 0 % at R = 1 (4.4 % in the first form, binning 0) and 65.0 % at R = 4 (binning 71.2);
the transient at τ = 10, R = 1 38.8 % at a coverage of 0.03 (binning 26.2 % at 0.01); stuck chains 0 % at R = 1 (binning 0.5),
92.8 and 90.5 % at R = 4, 16 (binning 90.8, 81.5), covered 0.64 and 0.61 by the scatter.

Short runs (`calibC.jl`, one chain of n = 8 to 6400 samples, τ = 1 to 30, 1000 runs each): `plateau` 0 % in every row, where the
first form passed every run of n = 8 at a coverage of 0.07 to 0.46; the binning of the same series passes from n = 400 at τ = 1
(58 %) and n = 3199 at τ = 3 (99 %). A run needs 200 S samples, 12800 for up to 64 points, before the floor can pass.

What the tables say.

- The R = 1 pass rate is that of the binning, 0 to 0.4 %, for every slow mode of the review except the two exchanges between
  two points among 16 of unit noise at τ = 1000 (32 and 13 %, coverage 0.31 to 0.35): a mode of two points of opposite sign is
  orthogonal to the moments and reaches the alternating and signed sums diluted by the noise of all 16 points (14 % of their
  variance). **Limit**, kept with these numbers; the neighbour exchange passed 87 % before the alternating sum was added.
- The cloud of four particles on 64 × 64 never passes at 20000 samples per chain, even at R = 16 with τ = 100, where the error
  is right (0.97 to 1.10 of the truth): S = 4096 leaves 78 read samples in 3.2·10⁵, below the floor. A large histogram needs
  long runs to be certified; fail closed is the price of reading it whole at a bounded cost.
- Null pools pass 93.4 to 97.8 % from R = 4 and at τ ≤ 10 with R = 1; the two-timescale series at τ = 10, R = 1 passes 25 %
  where the binning passes 83 %, and covers 0.43 among them against 0.51: the stricter floor in read samples.
- **Limits.** The shared transient of the 16-point exchange at τ = 100 passes 61 % at R = 4 (binning of such a series about
  70 %, the drift test of 4 chains); the transient at τ = 10, R = 1 passes 39 % against 26 % for the binning; the derivative,
  a covariance, keeps the weaker power of the first table.

Cost of the projections (job `bench2_1227155713_1527491`, one pinned core of one node, 11 alternating rounds against the
base `872c4cd3`, warm `observe!` of every histogram observable of the workloads and `measure!` of `trap_N1_M10`; medians,
quartiles of the per-round ratio, sign test): within 2 % for the Density workloads (-0.1 to +0.9 %), PermutationCycles
(-1.1, +0.4 %), StructureFactor (+0.3 %), DensityITCF (+0.5 %), WindingNumber, ParameterDerivative (+0.6 %), the
superfluid fractions and `measure!` (+1.2 %, quartiles +0.8 to +1.7 %); faster for PairCorrelation (-42 %) and PairDistance
(-6.4 %, -1.4 %), whose folds are now inlined. **Over budget at that commit:** GreensFunction +21 % (12.6 to 15.3 ns), OneBodyDensityMatrix
+34 % (11.4 to 15.3 ns), RegionDensityMatrix +22 % (11.0 to 13.4 ns), p ≤ 0.012: in the closed worm these add one denominator
and close the sample, and the pass over their points every S samples was most of the difference. With the read of a zero
column skipped (job `bench4_1227170035_1599064`): +7.9, +19.9 and +12.2 %. A bound (job `bench5_1227174117_1641921`, the
tip without any push of the projections, and without any read) put most of the rest in the countdown that `end_sample!`
decremented and stored on every sample: without any read, OneBodyDensityMatrix was still +10.8 %. The reads are now
scheduled by the sample count, which a sample updates anyway, against the count at which the next read closes; a sample
that is not read stores nothing more than base did, and the column a sample adds to is stored only when a block completes
or a read sample is next. Final (job `bench6_1227180656_1677661`, scc121, one pinned core, 11 alternating rounds against
`872c4cd3`, node load 18.7 to 19.0 on 24 cores throughout, controls Density lattice +0.0 % and WindingNumber -0.2 %):
GreensFunction -24.3 % (13.3 to 10.1 ns), OneBodyDensityMatrix -7.0 % (11.5 to 10.7 ns), RegionDensityMatrix -14.6 %
(11.1 to 9.4 ns), PermutationCycles -2.4 % and -6.2 %, Density of the trap -2.2 %, `measure!` of `trap_N1_M10` +1.2 %
(quartiles +0.4 to +2.1 %, p = 0.065). Every histogram observable measured is within 2 % of base or faster; issue 417
owns what remains of the per-sample cost (the reads every S samples, about 1 ns a sample on the observables that add
little else, and `measure!` at +1.2 %).

**Second review (PR 409): a large mean, modes beyond the projections, the cost per call.** Script `calibD.jl` (in the
PR description), 200 pools per row, before (the ten projections and the threshold of 10⁻¹⁰ of the mean) and after,
jobs `cd_v1_*_12272022*` and `cd_v2_*_12272022*`; `plateau` in percent and coverage of mean ± error.

| series | τ | R | before | after |
|---|---|---|---|---|
| one point, AR(1) on a mean of 10¹², 20000 samples | 100 | 1 | 96.5 at 0.65 | 0.0 (0.0 without the offset) |
| the same | 100, 1 | 4, 1 | 97.5 at 0.70, 98.5 at 0.59 | 96.5 at 0.69, 98.5 at 0.59 |
| tilt of a 16 × 16 cloud at fixed widths along both axes, 2·10⁵ samples | 10⁴ | 1, 4 | 63.5 at 0.31, 79.5 at 0.53 | 0.0, 0.0 |
| the same, null | 1 | 1, 4 | 100, 99.5 | 100, 99.5 |
| 16-point profile flattening at fixed total, centre and width, 10⁵ samples | 1000 | 1, 4 | 100 at 0.56, 97.5 at 0.63 | the same |
| the same, null | 1 | 1, 4 | 100, 99.0 | the same |

- **A large mean.** A projection was left out when its error was below 10⁻¹⁰ of its mean, so a projection that fluctuated
  about a large mean was dropped, and with every projection dropped the floor was never read: the review's probe (one
  point, 10¹² plus an AR(1) of τ = 100, 20000 samples) passed 99.3 % at a coverage of 0.66, 0 % without the offset. The
  bound is now the rounding of the sums, P ε times the root mean square of the samples of the projection, and an estimate
  with a component that fluctuates and no projection that does fails. The probe now gives the verdict it gives without
  the offset.
- **A tilt.** The moments along each axis do not see a profile whose principal axes turn at fixed widths along the axes of
  the grid; the review's tilting anisotropic 16 × 16 cloud passed 82.7 % at a coverage of 0.32 to 0.36. The mixed second
  moment of each pair of axes (one projection in 2D, three in 3D) sees it in full, and the second order is complete.
- **Limit: beyond second order.** A slow change at fixed total, moments and tilt, such as a Gaussian profile flattening
  towards a Thomas-Fermi one of the same width or the peaks of g(r) sharpening at fixed first and second moments, reaches
  only the alternating and pseudo-random sums, diluted by the noise of every point: the review's 16-point case passed 83 %
  at a coverage of 0.33 with one chain, and covered 0.61 to 0.63 with four; the table's case passes with one chain at
  0.56 and covers 0.63 with four. One chain does not certify it; four or more chains, whose scatter is tested point by
  point, are the remedy, as the docstring of `HistogramAccumulator` states.
- The calibrations of the adopted rule (calibB, calibA, calib407, calibC; jobs `c8B_*_12272040*`, `c8A_1227204034_1812607`,
  `c8_407_1227204035_1812695`, `c8C_1227204036_1811955`) are bit-identical to the reference outputs: the rounding bound
  changes no verdict there, and the mixed moments change only histograms of two or three axes (the 64 × 64 cloud, which
  fails at the floor).

Cost of `measure!` of `grand_canonical_N2_M10` (its thirteen observables, ten of them histograms), one pinned core, against
`872c4cd3`. At `ff4d4284` (job `bench7_1227201836_1791379`, scc181, 11 rounds, load 35 to 38): +7.7 % per step at 1000 steps
a call, +14.2 % at 100 and +89 % at 10, every histogram observable alone within +3.7 %. The cost was in the calls and in
the walk over the observables, not in the observables: a call took 5.5 µs more, nearly all in `select_stream!` of the
projections, most of them without samples (a 1D histogram does not push the moments of its missing axes), each through
the general path that empties the first chain; and `observe_all!` and `check_all` recursed on `Base.tail` of the tuple of
observables, copying at every level the histograms, which hold their projections in line (4 % of a step in a profile).
The observables are now walked by index (generated, as `select_stream!` of a struct was), and the stream of a projection
is checked in line, its first chain being of the stream already when it is labelled with it. Final (job
`bench13_1227210400_1838799`, scc123, 9 rounds, load 7 to 13): -1.2 % per step at 1000 steps a call (quartiles -3.9 to
+1.1 %, p = 0.51), +2.1 % at 100 (+1.5 to +5.3 %), +32 % at 10; `measure!` of `trap_N1_M10` +0.2 %. A call costs 1.9 µs
more than at base (2.7 against 0.8 µs). Every walk of the tuple of observables at a call boundary, and the dynamic call of
`measure!` from global scope, copied the histograms with their projections in line; individually the checks took
under 15 ns each. With the projections in a `ProjectionStore` and the stream read from one label per accumulator (job
`bench14_1227225241_1917862`, scc126, 9 rounds, load 10 to 12): 10 steps a call -6.5 % on `grand_canonical_N2_M10`
(quartiles -6.8 to -6.2 %) and -1.1 % on `trap_N1_M10` (-1.9 to 0.0 %), 100 steps -4.3 %, 1000 steps -5.3 %, a call of no
steps 0.69 against 0.85 µs, `select_stream!` of the observables 0.41 against 0.45 µs, `check_measure` 0.54 against
0.55 µs; every histogram observable alone within -3.5 to +0.7 %.

Cost: `push!` of a `BinningAccumulator`, cluster node, one job, six alternating rounds (job `b391_1227111810_1000296`): 8.99 ns
before the first blocks were kept, 9.19 ns with them, 6.34 ns with them and inlined; `measure!` per step of the trap workload
0.376, 0.378, 0.375 µs and of the contact gas 19.25, 19.24, 19.28 µs. `estimate` of a histogram reads O(k) per point and level
and O(R) per point for the chains.

## One chain (issue 364)

The energy of hard discs (a = 0.3, N = 24, M = 8, β = 2, L = 7.5), 192 chains of 3·10⁵ samples, pools of consecutive chains
(job `r364_1227115759_1059657`; truth the scatter of the 192 chain means over √R): one chain reports 0.62 of the true error,
`plateau` true in 184 runs, coverage 0.49 (0.51 among those that pass), every run above the floor; R = 4, 8, 16 report 0.96,
0.99, 1.00, coverage 0.67 to 0.83. The slow mode is longer than the blocks of one chain resolve, and neither the slow test nor
the floor sees it. **Decision.** No change to the tests: one chain cannot measure a mode it does not sample several times, and
any rule that flagged these chains from their own data would flag null chains of the same length. The `estimate` docstring
states what one chain certifies, that its own blocks agree, and that an error `plateau` certifies needs R ≥ 4 chains, whose
scatter sees the mode. **Not adopted:** a stricter floor for one chain (n_eff ≥ 200 holds in every run here, so no floor of
reasonable size separates them), and refusing `plateau` for R < 4 (it would fail every single-chain null run of a
well-mixed system, where the test is right).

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
