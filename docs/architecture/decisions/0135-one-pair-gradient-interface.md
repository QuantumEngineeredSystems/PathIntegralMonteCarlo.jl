# 0135. One vector gradient interface for the total force

Date: 2026-12-23
Status: Accepted
Related: ADR 0066, ADR 0068, #324, #326

## Context

The force term of `TakahashiImada` and `Chin` needs the total force F_p = ∇V(x_p) + Σ_q ∇U(x_p - x_q).
It was built from the scalar `pair_gradient(U, rr)` = U′(r)/r, which assumes that ∇U lies along
the separation, so `check_action` refused every anisotropic interaction (`EwaldCoulomb`,
`EwaldDipolar`, and `ScaledInteraction` of them) under both actions. The vector gradient
`pair_value_and_gradient_vec` already existed for the bead terms of those interactions.

## Decision

One function, `pair_gradient_vec(U, Δ, rr)`, returns the gradient of the pair potential at the
separation Δ. It dispatches on `is_anisotropic(U)` at compile time: an isotropic interaction
returns `ScalarGradient(pair_gradient(U, rr))`, an anisotropic one `VectorGradient(gx, gy, gz)`
from `pair_value_and_gradient_vec`. `gradient_component(g, Δ, d)` reads component d of either.
The separation is a lazy `Separation` (minimum image of two columns, no buffer). The forces of a
slice, the O(N) update of a moved bead (`move_bead!`), the cross-slice force sum and the
parameter derivatives of the coupled force all run through it, so there is one code path.
`has_force_gradient(U)` is the capability: `has_gradient` for an isotropic interaction and
`has_vector_gradient` for an anisotropic one. `EwaldDipolar` with `rcore > 0` has no vector
gradient (the force jumps at the core) and is refused by name.

Measured on the isotropic hot path (`HarmonicInteraction` in a trap, M = 16, 60 000 steps of
Displace, Reshape and Permute, min/median/max of 5 runs, two interleaved runs before and after):
TI d = 2 N = 8: 218/219/231 ms before, 217/221/237 ms after; TI d = 3 N = 8: 253/255/261
before, 256/258/264 after; TI d = 2 N = 24: 1146/1158/1175 before, 1119/1135/1146 after; Chin
likewise within noise (N = 24: 1145/1156/1178 before, 1120/1130/1148 after). `move_bead!` is
44 ns before and after.

## Not adopted

- **Separate isotropic and anisotropic branches** at every site: two implementations of one
  meaning, five sites each.
- **`pair_gradient_vec!` writing into per-system work buffers:** the same interface, but the
  buffer stores and the extra loop made isotropic sweeps 35 % (N = 8) to 60 % (N = 24) slower and
  `move_bead!` 44 → 96 ns. A return type that the compiler keeps in registers costs nothing.
- **Padding the scalar gradient to a 3-tuple** `U′/r · (dx, dy, dz)`: breaks for d ≠ 3 and
  computes three components where one is read.
- **A component function `pair_gradient_component(U, Δ, rr, d)`:** evaluates the pair potential d
  times for an anisotropic interaction.

## Consequences

Closed cells that remain: `VirialEnergy` for any anisotropic interaction (no anisotropic virial
interface), `CentroidVirialEnergy` for an anisotropic one under the fourth-order actions (needs
the Hessian tensor, only the scalar `pair_hessian` exists), `CheckerboardEx` (Primitive, finite
range, isotropic only), and `EwaldDipolar` with `rcore > 0`.
