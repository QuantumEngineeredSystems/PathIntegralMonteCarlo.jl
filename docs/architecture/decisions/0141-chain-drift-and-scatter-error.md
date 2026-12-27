# 0141. Pooled chains: the error from the scatter of the chain means, a drift test of their first blocks at every level, and the scatter against their own blocks

Date: 2026-12-26
Status: Accepted
Supersedes: the between-chain score, its reference variance and the length rule of ADR 0139 (`replica_excess`, `REFERENCE_RESOLUTION`, the short-chain rule), and the pooled levels of `slow_excess` for pools whose drift test runs
Related: ADR 0139, issue 364, issue 382

## Context

ADR 0139 tested pooled chains against a reference variance read from the blocks inside the chains, and read the slow levels from the pooled blocks. Both rest on blocks of many
autocorrelation times, so a rule had to switch the test off for short chains (`chains = 0`), and `plateau` was then true for a bias that all chains share:
AR(1) of τ = 100, chains of 20000, a transient of one standard deviation decaying in a tenth of the run, `plateau` true in 66 % of the series at R = 4 and 35 % at 16.
Independent chains give two statistics that need no model of the correlation inside a chain: the unbiased variance of their means (R - 1 degrees of freedom) and, for a bias
they share, a contrast of the start of each chain against the rest of it, of mean 0 and independent over chains whatever τ. Neither sees chains that have not left their
starting values: their scatter is the scatter of the starts, and a frozen chain has no contrast. The ratio of the between-chain to the within-chain variance (Gelman and
Rubin) does.

## Decision

`estimate` of a `BinningAccumulator` and a `RatioAccumulator` returns `(; mean, error, effective_samples, slow_excess, chains, plateau)`. For R ≥ `MIN_REPLICAS = 4` pooled chains:

- **Error**: the larger of the blocked error of the pooled blocks and √(T/((R - 1) N)), T = Σ nᵢ (mᵢ - m̄)² (`replica_error`), with `effective_samples` rescaled to it. The scatter
  is the error of the pool when every chain starts from a draw of the target or has forgotten its start; alone it covers 61 % for ±1 standard error at R = 4 (t₃). The larger
  of the two is biased high by 11 to 16 % at R = 4, 8 to 10 % at 16, 4 to 5 % at 64 and 2 to 3 % at 256 (τ = 1 to 100), and covers 0.73 to 0.78 at R = 4 and 0.68 to 0.72 at R ≥ 16.
- **Drift test.** The accumulator keeps per chain and level the mean of the first block (`first_blocks`, 40 numbers, written by `push!` when the count of a level becomes 1).
  The contrast of the first block of b samples against the rest of chain i, dᵢ = (nᵢ y - Σ(x - shift))/(nᵢ - b), has mean 0 for a stationary chain and variance proportional to
  wᵢ = 1/b + 1/(nᵢ - b) once b exceeds the correlation time. At a level a chain with fewer than 2b samples is left out and a level with fewer than 4 chains is not read; the
  weighted t (weights 1/wᵢ) with R_l - 1 degrees of freedom is turned into the normal score √((ν - 1/2) ln(1 + t²/ν)).
  The **long levels** are the longest at which the chains holding two blocks carry at least half of all samples, and the one below (`DRIFT_LEVELS = 2`); their score is the
  larger of the two. **`chains`** is the number of chains the long levels read, and 0 when they read none: the pooled blocks are then tested by the rule of ADR 0139 with R
  the number of chains holding two blocks of the longest level, the chains that carry the weight.
  The **short levels** are every level of b ≥ 2 below the long ones. A start off target that decays in τ samples moves the first block of a long level by τ/b of its size;
  a level of b near τ sees it whole. Their scatter is read as at least b s_l²/4, s_l² the variance of the pooled block means of the level, so that first blocks too short to
  be normal (a rare event of a 0/1 observable is absent from most of them, the contrasts are then nearly equal) do not make a t of nothing. The largest of their scores z
  over the L levels read enters as √(max(z² - 2 ln L, 0)), a Bonferroni bound (conservative for levels that share samples). The short score is folded in whether or not the
  long levels ran, so it never makes a verdict better.
- **Scatter against the chains' own blocks.** F = [T/(R - 1)] / (b s_w²), s_w² the variance of the block means of a level about each chain's own mean, pooled over the chains
  (ν_w = Σ (kᵢ - 1)), at the longest level with ν_w ≥ 32. For independent chains started in the target F is F(R - 1, ν_w); it is scored by the Wilson-Hilferty transformation of
  both χ² variables (Paulson), ν₂ = min(ν_w, 31), and `Inf` when the chains have no variance of their own but scatter.
- **`slow_excess`** is the largest of the score of the long levels (or the pooled-block score when they did not run), the score of the short levels and the F score;
  **`plateau`** is `effective_samples >= 200 && slow_excess <= 2.5`. One chain and 2 or 3 chains keep the rules of ADR 0139 (`chains = 0`). The three scores stay one field and
  are not split into three: each flags an error the chains do not support, the remedy (longer or more chains, a longer thermalisation) is the same, and the docstring states
  what the field is the maximum of, so a field per test would widen the result without changing what a user does with it.
- **Deleted:** `replica_excess`, `REFERENCE_RESOLUTION`, `mean_inefficiency`, `chain_inefficiency`, `chain_block_variance`, and the pooled `blocked_error(..., R)` argument.
- The chain stride is 5·40 + 2 numbers, and every chain also has its stream, two words in `streams` (ADR 0139); state files and the MPI gather carry `first_blocks` and the streams through the one serialisation, and `STATE_VERSION` is 5.

## Not adopted

- **Only the two long levels.** A start x₀ off target decaying in τ samples biases the mean by x₀ τ/n against an error √(2τ/(nR)), a ratio that grows as √R, while the
  long levels see it diluted by τ/b. With chains of 20000 samples, x₀ = 1: τ = 100, R = 256, `plateau` true in 78 % of the series at a coverage of 0.57; τ = 100, R = 1024,
  20 % at 0.50; τ = 1000, R = 64, 28 % at 0.45 (the reviewer's measurement on the previous rule).
- **Every level under one Bonferroni bound.** At R = 4 the score of t₃ grows as √(ln t): the long levels need t = 5.8 for a score of 2.5, a bound over the 13 levels of a chain
  of 20000 samples t = 17, which would lose the long drifts that the long levels flag (a drift of half a standard deviation at τ = 10, R = 4, is flagged in 91 %). The long
  levels keep their own threshold and the short levels share one bound.
- **Short levels without a floor on their scatter.** Sparse 0/1 series (`sparse` in the script), chains of 4000 samples with an event probability p: `plateau` true in
  26 %, 46 %, 14 % and 20 % of null pools for R = 4, 16, 16, 64 and p = 0.02, 0.02, 0.005, 0.002 (97.4, 95.6, 95.1 and 94.8 % with the floor; 97.4, 96.9, 96.3 and 97.9 %
  on the previous rule): the first blocks of a few samples are 0 in most chains, the contrasts nearly equal, and t is large for no drift.
- **A floor of the whole implied scatter, b s_l², or of half of it.** The whole binds in half of the null pools and costs power where the bias sits near the limit: x₀ = 1,
  τ = 1000, R = 16, `plateau` true in 12.5 % at a coverage of 0.44, against 0 % with a quarter; half of it passes 21 % of the pools of x₀ = 0.5, τ = 1000, R = 16 at a
  coverage of 0.60, a quarter 9.8 % (table D; the two alternatives on a trial of 200 series, not the script). On the sparse series the whole and the half flag 2 to 3.5 % and
  2 to 4.5 % of null pools, a quarter 2.6 to 5.2 %.

- **The first block against the second.** It reads n/2 to n samples of a chain, half the run unseen when n is not a power of two, and has twice the variance of the contrast
  against the rest. On the same series and levels: null 1.4 to 2.5 % either way; the shared τ = 100 transient flagged in 16.7 % against 29.3 % at R = 4 and 75.5 % against
  89.5 % at R = 8; a drift of half a standard deviation at τ = 10, R = 4, 63 % against 90 %. It also needed twice the state.
- **Reading the levels of the longest or of the shortest chain, and skipping a level silently.** With the levels of the longest chain, a chain of one sample pooled with three
  long ones left no level with 4 chains, the drift score was 0 and `plateau` true in 100 % of shared transients that the 3 chains alone flag in 100 %; descending to the levels of
  a short chain read only its length of the long chains (4 chains, one of 2000 samples, τ = 100 transient: `plateau` true in 51 %). Absence is the state `chains = 0`, and the
  levels and the fallback are set by the chains that carry the weight.
- **Scatter only, no between-against-within test.** A pool of chains frozen at different starts has n_eff ≈ R - 1 once the scatter is the error and contrasts of 0: from R = 256
  it passed the floor of 200, and `plateau` was true in 100 % of frozen pools of 256 and 1024 chains (coverage 0) and in 97.5 % of pools of 256 chains of τ = 10⁶ started off target.
- **Uncapped ν_w.** The chains' own variance is low by a relative O(τ/b); with thousands of chains that bias alone is significant: 4096 chains of 64 samples of AR(1) with
  ϕ = 0.5, `plateau` false in 16 % uncapped, 3.5 % capped at 31 (the cap of the levels in ADR 0139).
- **Per-chain blocked errors in place of the pooled within-chain variance (Cochran's Q).** Each has about 31 degrees of freedom and the blocks of n/32 samples, so it is
  noisier and more biased than the pooled variance at the longest level.
- **Keeping the between-chain score of ADR 0139 beside the scatter error.** It estimates the same disagreement with a model-dependent reference variance.

## Measured

Script: `tables.jl` (in the description of PR 388, sections `null`, `white`, `start`, `bias`, `stuck`, `short`, `sparse`), master seed 388, AR(1) of time τ in samples started
in its stationary distribution, chains of 20000 samples, 900 series per row (400 at R = 256 and in the `start` section, fewer where stated); coverage of mean ± error about the
known mean (68.3 % nominal). Base: the rule of ADR 0139 on the same kind of series (reviewer's measurement). Previous: the long levels alone (this ADR before the short levels),
the same script and series.

Null (A): `plateau`, `slow_excess > 2.5`, the floor of 200 alone (n_eff below it and `slow_excess` at most 2.5), coverage, and the reported error over the true one:

| τ | R | `plateau` | slow | floor alone | coverage | coverage if `plateau` | error / true |
|---|---|---|---|---|---|---|---|
| 1 | 1 | 99.4 | 0.6 | 0.0 | 0.712 | 0.712 | 1.054 |
| 1 | 4 | 97.4 | 2.6 | 0.0 | 0.783 | 0.781 | 1.163 |
| 1 | 16 | 96.8 | 3.2 | 0.0 | 0.724 | 0.722 | 1.102 |
| 1 | 64 | 97.6 | 2.4 | 0.0 | 0.712 | 0.712 | 1.051 |
| 1 | 256 | 97.5 | 2.5 | 0.0 | 0.713 | 0.708 | 1.028 |
| 10 | 1 | 99.6 | 0.4 | 0.0 | 0.697 | 0.695 | 1.024 |
| 10 | 4 | 98.1 | 1.9 | 0.0 | 0.749 | 0.747 | 1.145 |
| 10 | 16 | 96.7 | 3.3 | 0.0 | 0.694 | 0.693 | 1.095 |
| 10 | 64 | 96.2 | 3.8 | 0.0 | 0.712 | 0.711 | 1.051 |
| 10 | 256 | 96.8 | 3.2 | 0.0 | 0.710 | 0.708 | 1.028 |
| 100 | 1 | 0.3 | 2.1 | 97.6 | 0.630 | 0.333 | 0.894 |
| 100 | 4 | 89.0 | 2.8 | 8.2 | 0.731 | 0.707 | 1.113 |
| 100 | 16 | 96.1 | 3.9 | 0.0 | 0.708 | 0.702 | 1.079 |
| 100 | 64 | 97.6 | 2.4 | 0.0 | 0.714 | 0.714 | 1.041 |
| 100 | 256 | 96.0 | 4.0 | 0.0 | 0.675 | 0.677 | 1.020 |
| 1000 | 1 | 0.0 | 56.1 | 43.9 | 0.383 | none | 0.447 |
| 1000 | 4 | 0.0 | 8.0 | 92.0 | 0.671 | none | 1.001 |
| 1000 | 16 | 19.3 | 5.1 | 75.6 | 0.683 | 0.609 | 1.031 |
| 1000 | 64 | 96.6 | 3.4 | 0.0 | 0.693 | 0.696 | 1.017 |
| 1000 | 256 | 96.5 | 3.5 | 0.0 | 0.757 | 0.759 | 1.008 |

The short levels add 0 to 1.2 points to `slow > 2.5` against the previous rule (1.5 to 3.8 % there for τ = 1 to 100 and R = 4 to 256, the same rows). Many short chains (`white`): 4096 chains of 64
samples of white noise, `plateau` true in 98.0 % (previous 98.2 %); of AR(1) with ϕ = 0.5, 96.5 % (previous 97.5 %; 83.8 % with ν_w uncapped).
The base flagged every pool of τ = 1000 chains. The scatter against the chains' own blocks does not flag them either: at R ≥ 64 its level has blocks of 8 τ, whose
within-chain variance is low by about 14 %, within the capped tolerance. It would flag chains much shorter than τ, whose starts the data cannot tell from a target draw.

Shared bias (B), τ = 100 unless stated: a transient of one standard deviation decaying in a tenth of the run, a drift of half a standard deviation, chains stuck at means 0.1
standard deviations apart, chains frozen at starts drawn from N(0.5, 1) (2000 samples), and chains of τ = 10⁶ started at 0.5 (true mean 0 in every case):

| case | R | base `plateau` | `plateau` | slow | coverage | coverage if `plateau` |
|---|---|---|---|---|---|---|
| shared transient | 4 | 65.9 | 65.2 | 27.3 | 0.247 | 0.223 |
| shared transient | 8 | | 6.8 | 93.2 | 0.074 | 0.098 |
| shared transient | 16 | 35.2 | 0.0 | 100.0 | 0.001 | none |
| shared transient | 64, 256 | 35.2, 29.5 | 0.0 | 100.0 | 0.000 | none |
| shared transient, τ = 10 | 4 | 0.0 | 1.3 | 98.7 | 0.000 | 0.000 |
| shared transient, τ = 10 | 16 | 0.0 | 0.0 | 100.0 | 0.000 | none |
| shared drift ½ σ, τ = 10 | 4 | 8.7 | 9.4 | 90.6 | 0.000 | 0.000 |
| shared drift ½ σ, τ = 10 | 16 | 0.0 | 0.0 | 100.0 | 0.000 | none |
| stuck | 4 | 87.2 | 58.3 | 10.2 | 0.670 | 0.568 |
| stuck | 16 | 60.7 | 78.7 | 21.3 | 0.673 | 0.665 |
| stuck | 64 (600 series) | 67.1 | 70.2 | 29.8 | 0.688 | 0.682 |
| stuck | 256 (400) | 74.6 | 65.0 | 35.0 | 0.665 | 0.654 |
| stuck | 1024 (400) | | 70.5 | 29.5 | 0.675 | 0.695 |
| frozen | 4, 16, 64, 256, 1024 (900, 900, 600, 400, 400) | 0 at 256 and 1024 | 0.0 | 100.0 | 0.43, 0.15, 0, 0, 0 | none |
| τ = 10⁶ | 4, 64, 256, 1024 (900, 400, 400, 400) | | 0.0 | 100.0 | 0.44, 0.003, 0, 0 | none |

At R = 4 the drift test has 3 degrees of freedom and flags the τ = 100 transient in 27 % of the series: a limit of 4 chains, not of the statistic, since 8 flag 90 % and 16 all.
Stuck chains are covered by their scatter whether flagged or not; the F score flags 10 to 35 % of them. Every row of this table equals the previous rule or flags more
(the previous rule: 9.7 % at R = 8, and 78.9, 70.3, 65.2, 71.0 % for the stuck pools of 16 to 1024 chains). The F score flags when its ratio exceeds 5.0, 2.9, 2.3, 2.15
and 2.1 at R = 4, 16, 64, 256 and 1024 (ν₂ = 31): chains stuck at different values are seen once the variance of their offsets is about 4, 1.9, 1.3, 1.15 and 1.1 times the
variance of the mean of one chain, and the 0.1 σ offsets above (n = 20000, τ = 100: about 1.0 times) sit just below that.

Unequal chains (C), τ = 10 unless stated:

| case | `plateau` | slow | `chains` (mean) |
|---|---|---|---|
| 3 chains, shared transient of 2 σ | 0.0 | 100.0 | 0 |
| the same and a chain of 1, 3 or 2000 samples | 0.0 | 100.0 | 0 |
| 3 chains of 20000, transient exp(-i/2000), τ = 100 | 71.4 | 28.6 | 0 |
| the same and a chain of 2000 samples with it (base 32, the first-two-blocks rule 51) | 37.6 | 26.8 | 0 |
| 4 equal chains, the same transient | 63.7 | 30.6 | 4 |
| the same and a chain of 2000 samples | 51.9 | 27.0 | 4 |
| null, 4 chains, one of 2000 | 99.1 | 0.9 | 0 |
| null, 8192, 1024, 1024, 1024 | 95.4 | 0.8 | 0 |
| null, 2 of 20000 and 2 of 12000 | 98.6 | 1.4 | 4 |
| null, 16 chains of 3000 to 20000 | 97.2 | 2.8 | 15 |

A short chain never makes the verdict better: it is left out of the long levels, the levels and the fallback do not move, its own mean enters the scatter, and the short levels
it is read in can only add a flag. Every row equals the previous rule except the last null, 97.8 % there.

A shared start off target (D, section `start`): every chain starts at x₀ standard deviations and relaxes with its AR(1) time τ, chains of 20000 samples, 400 series per row;
bias / error is x₀ √(Rτ/(2n)), the bias of the mean in units of the true error:

| τ | x₀ | R | bias / error | previous `plateau` | previous coverage if `plateau` | `plateau` | slow | coverage | coverage if `plateau` |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0.5 | 16 | 0.03 | 98.2 | 0.748 | 62.0 | 38.0 | 0.752 | 0.762 |
| 10 | 0.5 | 64 | 0.06 | 97.5 | 0.692 | 0.0 | 100.0 | 0.690 | none |
| 10 | 0.5 | 256 | 0.13 | 97.8 | 0.708 | 0.0 | 100.0 | 0.703 | none |
| 10 | 0.5 | 1024 | 0.25 | 95.5 | 0.668 | 0.0 | 100.0 | 0.662 | none |
| 10 | 1.0 | 16 | 0.06 | 96.8 | 0.716 | 0.0 | 100.0 | 0.715 | none |
| 10 | 1.0 | 64 | 0.13 | 97.8 | 0.714 | 0.0 | 100.0 | 0.715 | none |
| 10 | 1.0 | 256 | 0.25 | 95.0 | 0.645 | 0.0 | 100.0 | 0.652 | none |
| 10 | 1.0 | 1024 | 0.51 | 92.0 | 0.671 | 0.0 | 100.0 | 0.672 | none |
| 10 | 2.0 | 16 | 0.13 | 96.2 | 0.730 | 0.0 | 100.0 | 0.730 | none |
| 10 | 2.0 | 64 | 0.25 | 95.0 | 0.676 | 0.0 | 100.0 | 0.670 | none |
| 10 | 2.0 | 256 | 0.51 | 89.2 | 0.627 | 0.0 | 100.0 | 0.625 | none |
| 10 | 2.0 | 1024 | 1.01 | 59.0 | 0.500 | 0.0 | 100.0 | 0.475 | none |
| 100 | 0.5 | 16 | 0.10 | 98.0 | 0.758 | 50.0 | 50.0 | 0.752 | 0.785 |
| 100 | 0.5 | 64 | 0.20 | 97.0 | 0.729 | 0.0 | 100.0 | 0.728 | none |
| 100 | 0.5 | 256 | 0.40 | 96.0 | 0.669 | 0.0 | 100.0 | 0.662 | none |
| 100 | 0.5 | 1024 | 0.80 | 78.2 | 0.540 | 0.0 | 100.0 | 0.555 | none |
| 100 | 1.0 | 16 | 0.20 | 95.5 | 0.699 | 0.0 | 100.0 | 0.698 | none |
| 100 | 1.0 | 64 | 0.40 | 96.0 | 0.672 | 0.0 | 100.0 | 0.675 | none |
| 100 | 1.0 | 256 | 0.80 | 79.2 | 0.574 | 0.0 | 100.0 | 0.568 | none |
| 100 | 1.0 | 1024 | 1.60 | 20.0 | 0.300 | 0.0 | 100.0 | 0.278 | none |
| 100 | 2.0 | 16 | 0.40 | 95.0 | 0.692 | 0.0 | 100.0 | 0.682 | none |
| 100 | 2.0 | 64 | 0.80 | 80.8 | 0.579 | 0.0 | 100.0 | 0.588 | none |
| 100 | 2.0 | 256 | 1.60 | 23.0 | 0.283 | 0.0 | 100.0 | 0.300 | none |
| 100 | 2.0 | 1024 | 3.20 | 0.0 | none | 0.0 | 100.0 | 0.007 | none |
| 1000 | 0.5 | 16 | 0.32 | 17.2 | 0.493 | 9.8 | 48.2 | 0.677 | 0.385 |
| 1000 | 0.5 | 64 | 0.63 | 82.5 | 0.567 | 0.0 | 100.0 | 0.590 | none |
| 1000 | 0.5 | 256 | 1.26 | 27.5 | 0.345 | 0.0 | 100.0 | 0.375 | none |
| 1000 | 0.5 | 1024 | 2.53 | 0.0 | none | 0.0 | 100.0 | 0.050 | none |
| 1000 | 1.0 | 16 | 0.63 | 19.0 | 0.474 | 0.0 | 100.0 | 0.595 | none |
| 1000 | 1.0 | 64 | 1.26 | 30.0 | 0.392 | 0.0 | 100.0 | 0.400 | none |
| 1000 | 1.0 | 256 | 2.53 | 0.0 | none | 0.0 | 100.0 | 0.055 | none |
| 1000 | 1.0 | 1024 | 5.06 | 0.0 | none | 0.0 | 100.0 | 0.000 | none |
| 1000 | 2.0 | 16 | 1.26 | 12.0 | 0.333 | 0.0 | 100.0 | 0.365 | none |
| 1000 | 2.0 | 64 | 2.53 | 0.0 | none | 0.0 | 100.0 | 0.058 | none |
| 1000 | 2.0 | 256 | 5.06 | 0.0 | none | 0.0 | 100.0 | 0.000 | none |
| 1000 | 2.0 | 1024 | 10.12 | 0.0 | none | 0.0 | 100.0 | 0.000 | none |

Wherever `plateau` is true in more than 10 % of the series, the coverage given `plateau` is 0.76 and 0.79 (x₀ = 0.5 at R = 16, τ = 10 and 100), where the previous rule passed
up to 82.5 % of the series at coverages down to 0.30. The short levels flag a start that the run has not discarded long before it biases the mean (x₀ = 0.5, τ = 10, at
bias / error 0.06 from R = 64): the verdict is that the chains are not stationary, which they are not. **Limit.** The best contrast is that of the first samples, t ≈ x₀ √R,
against a bias of x₀ √(Rτ/(2n)) errors, so no level sees a bias below about 3/√(2n/τ) errors: at n = 20 τ (τ = 1000) that is 0.5 errors, and x₀ = 0.5 at R = 16 (bias 0.32
errors, coverage 0.68 over all series) passes in 9.8 % of the series with a coverage of 0.39 among them; at n = 200 τ (τ = 100) the bound is 0.15 errors.

The #351 system (`prepare_interaction` hard discs, N = 24, M = 8, β = 2, `Displace` with `Reshape` and `Permute`, 128 independent chains of 3·10⁶ steps measured every 10,
pooled in consecutive groups of R; measured with the contrast of the first block against the second): the mean energy over the 128 chains is 18.259 and the scatter of single
chains about it 0.365, against the error of a single chain 0.250 (ratio 0.69, the defect of issue 351). With the scatter error the pools report 0.186, 0.128, 0.091, 0.064 and
0.045 for R = 4, 8, 16, 32 and 64, which is 0.365/√R to 2 %: the error of a pool is the true one, where the blocked error of the pool inherits the 0.69. The drift of the energy
from 18.6 to 18.1 in the first part of the chains is flagged increasingly with R (`plateau` in 31 of 32 groups of 4, 0 of 2 of 64).

Cost: `estimate` allocates nothing; the numbers of `push!`, `estimate` and `measure!` of `Replicas` against the base are in the description of PR 388.
