# 0140. Pooled chains: the error from the scatter of the chain means and the drift from their first blocks

Date: 2026-12-26
Status: Accepted
Supersedes: the between-chain score, its reference variance and the length rule of ADR 0139 (`replica_excess`, `REFERENCE_RESOLUTION`, the short-chain rule), and the pooled levels of `slow_excess`
Related: ADR 0139, issue 364, issue 382

## Context

ADR 0139 tested pooled chains against a reference variance read from the blocks inside the chains, and read the slow levels from the pooled blocks. Both rest on blocks of many
autocorrelation times, so a rule had to switch the test off for short chains (`chains = 0`), and `plateau` was then true for a bias that all chains share:
AR(1) of τ = 100, chains of 20000, a transient of one standard deviation decaying in a tenth of the run, `plateau` true in 66 % of the series at R = 4 and 35 % at 16, and
for chains stuck at means 0.1 standard deviations apart in 87 % and 61 % (the tables below, base rule).
Independent chains give two exact statistics instead: the unbiased variance of their means (R - 1 degrees of freedom, any autocorrelation) and, for a bias they share, the first block of
each chain against the second, whose difference is mean 0 and independent over chains whatever τ.

## Decision

`estimate` of a `BinningAccumulator` and a `RatioAccumulator` returns `(; mean, error, effective_samples, slow_excess, chains, plateau)`.

- **`chains`** is R for R ≥ `MIN_REPLICAS = 4` pooled chains and 0 otherwise. R = 4 is the least with a usable Student t: the two-sided 1 % point is 5.84 at 3 degrees of freedom and 9.92 at 2.
- **Error** of R ≥ 4 chains: the larger of the blocked error of the pooled blocks and √(T/((R - 1) N)), T = Σ nᵢ (mᵢ - m̄)² (`replica_error`), with `effective_samples` rescaled to it. The scatter alone
  has coverage 0.61 for ±1 standard error at R = 4 (t₃), the blocked error alone is 12 to 15 % above the truth for stationary chains of a few τ; the larger covers 0.72 to 0.76 at R = 4 and 0.67 to 0.73 at R ≥ 16 when `plateau` is true (table A; 0.56 at τ = 1000, R = 16, where 18 % of the series are on a plateau).
  No reference variance, no length rule and no score of the scatter remain: an error that is the scatter is right whenever the chains are independent, and chains stuck at different means have a large error instead of a flag.
- **`slow_excess`**, for R ≥ 4: the accumulator keeps per chain and level the means of the first two blocks (`blocks`, 2·40 numbers, filled by `push!` when the count of a level becomes 1 and 2). At each of the
  `DRIFT_LEVELS = 2` longest levels that at least 4 chains hold with two blocks, d_c = (first block) - (second block); t = mean(d)/(sd(d)/√R_l) with R_l - 1 degrees of freedom is turned to the normal score
  √((ν - 1/2) ln(1 + t²/ν)) (within 3 % of the normal quantile from ν = 3), and `slow_excess` is the larger score; `Inf` if the d_c are all equal and not zero, 0 if all are 0.
  For R < 4 it is the chi score of the pooled blocks of ADR 0139 (one chain, 2 or 3 chains).
  Two levels, not one or three: one level misses a transient that sits in the first quarter (null 0.2 to 3 %, the τ = 100 transient at R = 4 flagged in 11 %), three raise the null to 4 to 5 % at R = 16 and 64 for 7 points of power. A chain that continues across calls of
  `measure!` has the same first blocks as one that did not stop, and chains of unequal length are read at the levels they have. A chain without two blocks at a level is not read at that level.
- **`plateau`**: `effective_samples >= 200 && slow_excess <= 2.5`.
- **Deleted:** `replica_excess`, `REFERENCE_RESOLUTION`, `mean_inefficiency`, `chain_inefficiency`, `chain_block_variance`, and the pooled `blocked_error(..., R)` argument for R ≥ 4. One rule per meaning: the pooled error is the scatter, the shared bias is the drift.
- The chain stride is 6·40 + 2 numbers; state files and the MPI gather carry the `blocks` through the one serialisation.

## Not adopted

- **Keeping the between-chain score beside the scatter error.** It estimates the same disagreement as the scatter with a model-dependent reference (a variance read from blocks), and flags what the scatter error already
  widens.
- **Adding the chi score of the pooled blocks as a second slow test at R ≥ 4.** Measured at R = 4 and 8 (shared transient, τ = 100): `plateau` true in 70.8 % and 24.5 % with and 71.3 % and 24.5 % without, no gain.
- **A third drift level, or the first two blocks of one level only.** See above.
- **Vetoing `plateau` for a pool whose chains cannot be tested.** There is no such pool any more: every pool of R ≥ 4 is tested.

## Measured

`tables.jl` of this ADR (`sim/tabg.jl`), AR(1) noise of time τ in samples, chains of 20000 samples; interval mean ± error covers the known mean with the coverage given (68.3 % nominal). 900 series per row (1200 for B). The "base" columns are the rule of ADR 0139 on the same series.

Null (A), `plateau` and `slow_excess > 2.5` in per cent:

| τ | R | base `plateau` | base slow | `plateau` | slow | coverage | coverage if `plateau` |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 99.3 | 0.2 | 98.7 | 1.3 | 0.746 | 0.743 |
| 10 | 4 | 98.8 | 0.4 | 98.3 | 1.7 | 0.758 | 0.758 |
| 100 | 4 | 96.7 | 3.3 | 86.4 | 2.2 | 0.737 | 0.724 |
| 1000 | 4 | 0.0 | 99.9 | 0.0 | 2.4 | 0.674 | none |
| 1 | 16 | 99.1 | 0.4 | 97.7 | 2.3 | 0.718 | 0.721 |
| 10 | 16 | 98.2 | 1.0 | 97.3 | 2.7 | 0.734 | 0.731 |
| 100 | 16 | 95.3 | 4.7 | 96.6 | 3.4 | 0.688 | 0.689 |
| 1000 | 16 | 0.0 | 100.0 | 18.3 | 2.4 | 0.694 | 0.558 |
| 1 | 64 | 99.3 | 0.0 | 97.9 | 2.1 | 0.734 | 0.734 |
| 10 | 64 | 99.6 | 0.0 | 97.6 | 2.4 | 0.694 | 0.691 |
| 100 | 64 | 99.9 | 0.1 | 97.9 | 2.1 | 0.700 | 0.699 |
| 1000 | 64 | 0.0 | 100.0 | 96.1 | 3.9 | 0.672 | 0.671 |
| 1 | 256 | 99.3 | 0.0 | 98.6 | 1.4 | 0.702 | 0.702 |
| 10 | 256 | 98.2 | 0.0 | 97.6 | 2.4 | 0.673 | 0.675 |
| 100 | 256 | 100.0 | 0.0 | 96.9 | 3.1 | 0.687 | 0.686 |
| 1000 | 256 | 0.0 | 100.0 | 97.3 | 2.7 | 0.697 | 0.697 |

The base rule flagged every pool of τ = 1000 chains (the blocks of a chain of 20 τ have no plateau), and passed none; the scatter and the first blocks read them. The mix of a fast and a slow mode (τ = 3 plus τ = 1000 at 5 % of the variance): see C.

Shared bias (B): a transient of one standard deviation decaying in a tenth of the run, and chains stuck at means 0.1 standard deviations apart, τ = 100:

| case | R | base `plateau` | `plateau` | coverage if `plateau` (base) | coverage if `plateau` |
|---|---|---|---|---|---|
| shared transient | 4 | 65.9 | 71.3 | 0.188 | 0.210 |
| shared transient | 16 | 35.2 | 0.2 | 0.007 | 0.000 |
| shared transient | 64 | 35.2 | 0.0 | 0.000 | none |
| shared transient | 256 | 29.5 | 0.0 | 0.000 | none |
| stuck | 4 | 87.2 | 58.6 | 0.504 | 0.539 |
| stuck | 16 | 60.7 | 98.0 | 0.554 | 0.668 |
| stuck | 64 | 67.1 | 97.3 | 0.648 | 0.676 |
| stuck | 256 | 74.6 | 97.5 | 0.653 | 0.675 |

Targets: `plateau` true in under 5 % of the shared transients at R = 16 (0.2 %, met) and under 20 % at R = 4 (71.3 %, **not met**); coverage when `plateau` is at least the single-chain value (0.62 to 0.70) for the stuck chains at R = 16 to 256 (met), not at R = 4 (0.54).
The R = 4 transient is not reachable with this statistic: the drift has 3 degrees of freedom, the same chain-level comparison on 8 chains flags 75 %, on 16 99.8 %. Adding the pooled chi score does not help (above). The limit is documented in the `estimate` docstring.
For the stuck chains the flag is not the point: their error is the scatter of the means, and the coverage with `plateau` true is that of independent chains (0.67 to 0.68).

Others (C): AR(1) of τ = 10 with a transient of one standard deviation and with a linear drift of half a standard deviation, shared by the chains, and the mix of a fast mode (τ = 3) and a slow one (τ = 1000, 5 % of the variance), stationary:

| case | R | base `plateau` | `plateau` |
|---|---|---|---|
| mix τ = 1000 | 4 | 2.7 | 97.0 |
| mix τ = 1000 | 16 | 0.0 | 97.9 |
| mix τ = 1000 | 64 | 0.0 | 97.0 |
| transient, τ = 10 | 4 | 0.0 | 6.7 |
| transient, τ = 10 | 16 | 0.0 | 0.0 |
| drift of half σ, τ = 10 | 4 | 8.7 | 36.1 |
| drift of half σ, τ = 10 | 16, 64 | 0.0 | 0.0 |

The stationary mix is a null: the chains of 20 τ_slow are independent and their scatter carries the slow mode, so `plateau` is true in 97 %, and the base rule, which read the pooled blocks, flagged it. The drift of half a standard deviation at R = 4 is flagged less often (64 %) than by the base rule (91 %): the base reads blocks of the pool, the new rule 3 degrees of freedom. At R ≥ 16 both flag every series.

The #351 system (`prepare_interaction` hard discs, N = 24, M = 8, β = 2, `Displace` with `Reshape` and `Permute`, 128 independent chains of 3·10⁶ steps measured every 10, pooled in consecutive groups of R; `r364_g1.jl`):
the mean energy over the 128 chains is 18.259 and the scatter of single chains about it 0.365, against the error of a single chain 0.250 (ratio 0.69, the defect of issue 351). With the scatter error the pools report 0.186, 0.128, 0.091, 0.064 and 0.045 for R = 4, 8, 16, 32 and 64, which is 0.365/√R to 2 %: the error of a pool is the true one, where the blocked error of the pool inherits the 0.69. The coverage of the mean of all chains is 0.72 and 0.69 at R = 4 and 8 (32 and 16 groups), and 0.62, 0.50, 0.50 at 16, 32 and 64 (8, 4 and 2 groups, too few to read).
`plateau` is true in 119 of the 128 single chains, and in 31 of 32 groups of 4, 15 of 16 of 8, 7 of 8 of 16, 2 of 4 of 32 and 0 of 2 of 64: the drift of the energy from 18.6 to 18.1, which the groups of 4 only seldom see, is flagged increasingly with R, as the power of the t-test grows with √R. After 6·10⁵ steps every group is on a plateau (the energy has not left its initial level in the first quarter of such a chain).

Cost: `estimate` allocates nothing; 7 µs for 4 chains of 2000 samples, 46 to 64 µs for 256 chains, 0.2 µs per chain at R = 256, 826 µs for 4096 chains of 200 samples (standalone harness).
