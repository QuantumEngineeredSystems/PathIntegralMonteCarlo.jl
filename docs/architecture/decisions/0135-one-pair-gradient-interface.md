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
The separation is a `Separation` (minimum image of two columns, its first three components evaluated once into registers, no buffer). The forces of a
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
44 ns before and after. A real pair potential (Aziz, shifted force, N = 16, d = 3, M = 16; minimum of 5 × 2000
samples of 10 calls, alternating base and branch): `slice_forces!` TI 3048 to 3135 ns before, 2847 to 2878 after, Chin 3084 to
3123 before, 2790 to 2875 after; `move_bead!` TI 698 to 731 before, 679 to 690 after, Chin 782 to 849 before, 783 to 785
after. A lazy separation that evaluated each component twice was 5 to 10 % slower on these; the components are now
evaluated once.

The potential is assumed even, U(-Δ) = U(Δ): the force on the second particle of a pair is the negative
of that on the first, and a moved bead changes the force on the others by the gradient at the separation
of the other from it. The `System` constructor checks it at one separation for an anisotropic interaction.
`has_vector_gradient_parameter_derivative` declares `pair_value_and_gradient_vec_parameter_derivative`, which the
derivative of the total force needs under the fourth-order actions; an anisotropic interaction without it is
refused by `FreeEnergyDerivative` and `ParameterDerivative` with `Parameter.Interaction`, instead of using zeros.

`has_unbounded_attraction(U)` marks an interaction whose attractive channel is bounded by nothing but the
force term (aligned dipoles without a core). `Chin` refuses it for the α at which a slice has no force term, α = 0
and α = 1 (docs/derivations.md §17). The same trait would refuse `Primitive` with such an interaction, which carries
no force term at all and collapses the same way; that refusal is not part of this record.

The virial estimators under a fourth-order action refuse an anisotropic interaction: they need the Hessian tensor.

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
