# 0174: Force-biased worldline displacement (`ForceBiasedDisplace`)

Date: 2026-12-29
Status: Accepted
Related: ADR 0129, ADR 0134, ADR 0142

## Context

The rigid displacement of a cycle (`Displace`) draws a symmetric uniform shift in `[-step, step]^d`.
In a stiff external potential (a deep optical lattice, a tight trap) or a dense repulsive fluid the
action changes at first order in the shift, which forces a small step and slows the diffusion of the
centre of mass. A Gaussian shift about a drift along the force (Smart Monte Carlo, or the
Metropolis-adjusted Langevin algorithm) cancels the terms of order $\sigma$ and $\sigma^2$ in the
log acceptance ratio.

## Decision

An exported move `ForceBiasedDisplace(step; bias = 1.0, weight = 1.0)`:

1. **Unwrapped shift.** The shift $\delta = b(R) + \sigma \xi$ is drawn on $\mathbb{R}^d$, and
   $(R, \delta) \mapsto (\mathrm{shift}(R, \delta), -\delta)$ is a measure-preserving involution on
   periodic and open axes alike, so the proposal ratio needs neither a truncation nor a sum over
   images (`docs/derivations.md` §49).
2. **Capped drift.** The norm of the drift is at most $\min(2.5\,\sigma\sqrt{d}, h)$, with $h$ half
   the shortest period. Drifts at equilibrium lie below it, and a repulsive core cannot carry the
   proposal to where the reverse move is never drawn.
3. **Leading force.** The drift holds the external potential and the pair actions. The squared
   forces of the fourth-order actions and the trial wavefunction of an open path enter through the
   change of the log-weight alone. Detailed balance holds for any drift that is a function of the
   configuration.
4. **One evaluation of a shifted cycle.** `shift_cycle!`, `shifted_cycle_log_ratio!` and
   `commit_cycle_shift!` serve `Displace` and `ForceBiasedDisplace`.
5. **Refusals at the boundary.** A potential without a gradient, or an interaction with a term
   without one (an unshifted cutoff, with or without its tail, a dipolar sum with a core, a hard-core
   table of an anisotropic propagator in two dimensions), throws an `ArgumentError`.
   `DelayedAcceptance` does not wrap the move, and `CheckerboardEx` does not run it.
6. **Step tuning** towards 50 to 65 % acceptance, during thermalisation only.
7. **Kernels.** In a workgroup the first lane makes the whole attempt, as for `Wind`.

## Not adopted

- **The density of the wrapped Gaussian.** A sum over images costs $O(K^d)$ exponentials per
  proposal and is biased where it is cut off.
- **A shift truncated to half the box.** Rejecting longer shifts is exact only with the ratio of the
  two normalisations, since $b(R) \ne b(R')$.
- **The 20 to 30 % window of `tuned_step`.** It drives a Langevin proposal beyond its stability bound
  $\sigma^2 = 2/k$ in a harmonic mode, where the drift overshoots.
- **The gradient of the squared forces, or of the trial wavefunction, in the drift.** The first needs
  Hessians and $O(N^2)$ contractions for a correction of relative order $\tau^2$, the second the whole
  slice for each proposal; neither changes the distribution.

## Consequences

- The default move sets do not contain the move.
- An unshifted cutoff is refused although an inexact drift would be exact in distribution: its
  pointwise gradient is not declared as one.
