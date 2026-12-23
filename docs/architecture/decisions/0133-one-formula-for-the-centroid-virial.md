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
- **`DensityITCF` under `Chin`** (still refused; derivation does not close). F(q, kτ) is the average of ⟨ρ_q(j) ρ_{-q}(j + k)⟩ over j. Under `Chin` the pair (j, j + k) of slices has a distribution that depends on the parities of j and k, and the bead
  that carries the density at fourth order is the shifted bead of `observed_slice`. The single-slice density is correct at fourth order only in the c_j-weighted average over slices. For the two-point function neither
  the weights c_j c_{j+k}, nor c_j alone, nor the uniform average is shown to be the fourth-order estimator, and the exact finite-M correlator is a function of (parity of j, k) that no one average reproduces; the reference of the existing tests is the
  lag-k average of a time-translation-invariant correlator. The derivation needs the operator form of the Chin step with an insertion at an interior slice; it is not available here and the check would only test a choice.
- **The area estimator parameter derivative under `Chin`** (`derivatives.jl`, `RotationalSuperfluidFraction`; still refused). The derivative needs the parameter derivatives of the shifted beads x̃_j in the area, i.e. of F_j and of the moment arm, which
  the winding and PairDistance estimators have, but the area estimator under `Chin` is the product of two such sums over alternating weights; it was not derived.
