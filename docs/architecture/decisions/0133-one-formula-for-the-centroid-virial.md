# 0133. The centroid virial reads the slice weights of the action; the ITCF under Chin stays refused

Date: 2026-12-23
Status: Accepted
Related: #323 (item 2), #326, ADR 0117, ADR 0130, derivations §9.1, §23.1

## Context

`CentroidVirialEnergy` was written per action: `centroid_virial_potential` had a method for `Primitive` and one for `TakahashiImada`, the force term was that of `TakahashiImada`, and `Chin` was refused
at construction. `VirialEnergy`, the thermodynamic energy and the parameter derivatives already read the slice weights (c_j, d_j) of the action through `action_slice_weights`. A third
branch for `Chin` would have repeated a formula that the weights already express.

## Decision

1. **One formula, three sets of weights** (derivations §23.1). `centroid_virial_potential` is one method reading (c_j, d_j); `centroid_force_virial` sums τ²λ d_j (3 Σ|F|² + Q_j); a bead pair term is weighted by
   c_j (`slice_position_weight`, 1 for `Primitive` and `TakahashiImada`, the link of an exact propagator carries none); the parameter derivative of the estimator reads the same weights. `action_slice_weights`
   moves from `derivatives.jl` to `actions.jl`, beside `slice_weights`, as its owner. The window of ADR 0117 needs nothing else, since only the displacements and the kinetic term depend on it.
2. **Rounding.** For `Primitive` the weights (1, 0) give the previous expressions exactly. For `TakahashiImada` d τ²λ = (1/12)(τ²λ) replaces τ²λ/12, which differs in the last digit; no record in `test/golden` involves the
   estimator, and the exact finite-M tests are statistical.
3. **The device kernels call the same host functions** (`centroid_virial_potential`, `centroid_force_virial`, `centroid_pair_virial_term` with the weight as its last argument), so they follow.

## Not adopted

- **A `Chin` branch beside the `TakahashiImada` one.** Two copies of one formula that must stay aligned.
- **`DensityITCF` under `Chin`** (still refused: the derivation does not close for odd lags). F(q, kτ) is the average of ⟨ρ_q(j) ρ_{-q}(j + k)⟩ over j. The exact finite-M correlator of the
  beads (shifted as `observed_slice` shifts them) is the Gaussian covariance of one harmonic mode, the inverse of the action matrix (kinetic Laplacian/(2λτ) plus diag(τ c_j + 2τ³λ d_j)), compared with the
  continuum ⟨x(t)x(0)⟩ = cosh(ω(β/2 - t))/(2ω sinh(βω/2)) at β = 2, ω = 1, λ = 1/2, M = 8 to 64 at fixed t:
  - Even lags (t = β/4, k = M/4, and k = M/2): the average Σ_j c_j ρ̃_j ρ̃_{j+k}/M, with the weight c_j on one slice of the pair and the shifted beads, is fourth order for every α tested (0, 0.3, 1): at α = 0.3 and k = M/4 the
    error is 3.5·10⁻⁵, 2.3·10⁻⁶, 1.4·10⁻⁷, 9.0·10⁻⁹ for M = 8, 16, 32, 64 (ratio 16). The uniform average with the shifted beads is second order for α ≠ 0 (1.5·10⁻³, 3.8·10⁻⁴, 9.4·10⁻⁵, 2.3·10⁻⁵),
    as is the weight c_j c_{j+k} (-1.1·10⁻³ to -1.9·10⁻⁵) and the unshifted beads (4.9·10⁻³ to 7.8·10⁻⁵). The errors of the pairs with odd and with even first slice are at α = 0.3 and M = 8 +5.9·10⁻³ and -2.9·10⁻³ (ratio -2), which the weights (2/3, 4/3) cancel.
  - Odd lags: the error of the pairs (odd, even) and (even, odd) is the same, and proportional to α (α = 0.3, k = 1: 1.7·10⁻³, 4.7·10⁻⁴, 1.2·10⁻⁴, 3.1·10⁻⁵ for M = 8 to 64, second order; α = 1: 5.6·10⁻³ to 1.0·10⁻⁴), so no weighting of
    the two parities removes it, and the weights c_j on the first slice, c_{j+k} on the second and the uniform average give the same number. At α = 0 it is fourth order (3.0·10⁻⁷ to 1.5·10⁻⁹ from M = 16 to 64).
  A fourth-order estimator for all lags needs a different density operator at the interior slices of the pair than the single-slice shift, which was not derived. An estimator exact at even lags only would be a silent restriction of F(q, kτ) in the
  histogram of `DensityITCF` (all lags are filled); it is refused until an odd-lag construction exists.
- **The area estimator parameter derivative under `Chin`** (`derivatives.jl`, `RotationalSuperfluidFraction`; still refused). The derivative needs the parameter derivatives of the shifted beads x̃_j in the area, i.e. of F_j and of the moment arm, which
  the winding and PairDistance estimators have, but the area estimator under `Chin` is the product of two such sums over alternating weights; it was not derived.
