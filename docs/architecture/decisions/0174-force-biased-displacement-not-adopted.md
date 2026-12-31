# 0174: Force-biased worldline displacement is not adopted

Date: 2026-12-31
Status: Rejected
Related: ADR 0129

## Context

`Displace` shifts a permutation cycle by a uniform δ in `[-step, step]^d`, blind to the force on it.
Smart Monte Carlo (the Metropolis-adjusted Langevin algorithm) drifts the proposal along the force:

- δ = b(R) + σξ with ξ ~ N(0, I_d) and b = σ²F/2, F the gradient of the log-weight for a rigid shift
  of the cycle and |b| capped at min(2.5σ√d, half the shortest period).
- Accept with min(1, exp(Δ ln π + Σ_a (b_a + b′_a)(b_a - b′_a - 2δ_a) / (2σ²))), b′ the drift at R′.

## Measurement

Speed relative to a tuned `Displace` at equal wall time, the square of the ratio of the errors (above 1
the force-biased move wins), and relative mobility of the centroids per second at the best step:

| system | energy, canonical | mode, canonical | energy, half | mode, half | mobility |
|:--|--:|--:|--:|--:|--:|
| tight trap | 0.64 | 0.54 | 0.27 | 0.34 | 0.17 |
| deep lattice | 0.74 | 0.57 | 0.38 | 0.10 | 0.30 |
| dense soft fluid | 0.45 | 0.44 | 0.30 | 0.29 | 0.22 |
| dilute contact gas | 0.98 | 0.97 | 0.76 | 0.70 | 0.72 |

"Canonical" gives the move the weight of `Displace` in `canonical_moves`, "half" half of all attempts.
The energy is `CentroidVirialEnergy`; the mode is the squared centroid radius in the trap and the lowest
density mode of the centroids elsewhere. Each entry takes the better of the acceptance windows 20 to 30 %
and 50 to 65 %, from 8 seeds of 20 blocks on one Xeon E5-2680 v3, with an uncertainty of about 16 %.

All systems have λ = 1/2:

- Trap: 2D, k = 4, N = 16, M = 16, β = 1, contact coupling 1.
- Lattice: 2D square, depth 20, L = 8, N = 16, M = 40, β = 1, contact coupling 1.
- Fluid: 3D, 10 exp(-r²) cut at 2 with a shifted force, L = 4, N = 64, M = 8, β = 0.5.
- Gas: 2D, L = 32, N = 64, M = 8, β = 0.5, contact coupling 1.

## Decision

The package has no force-biased displacement. The force at both ends of the proposal makes an attempt 1.3
to 3.5 times as expensive. At the same short step the drift moves a cycle further, but `Displace` makes up
for it with longer steps. Among steps below the particle spacing the best mobility per attempt is higher
only in the fluid, by 1.3, and there a `Displace` of half the box moves further still.

## When to look again

If the force on a cycle comes at little extra cost (kept with the cached pair actions), or in a system
where long steps are never accepted and the gain per attempt exceeds the cost ratio.
