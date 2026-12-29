# 0131. The parameter of an interaction: strength by default, a length or a coupling where the type has one

Date: 2026-12-23
Status: Accepted
Related: #323 (item 1), #326, #330, ADR 0118, ADR 0130

## Context

`Parameter.Interaction` of `FreeEnergyDerivative` and `ParameterDerivative` was refused for
`NoInteraction`, `HardRodInteraction`, `InverseSquareInteraction`, `PrimitivePairInteraction`
and the tabulated `PairPotentialPropagator`, although `ScaledInteraction` of any of them worked. The
derivative matrix of ADR 0130 listed these as debt.

## Decision

1. **Strength is the default parameter, with one implementation.** An interaction that has no coupling of
   its own declares `has_strength_parameter(U) = true` (`PrimitivePairInteraction`, `PairPotentialPropagator`).
   Its parameter is the scale α of `ScaledInteraction(U, α)` at α = 1, and every derivative function of the
   interface (action, mixed τ, gradient, Hessian, pair virial, centroid-virial pieces, self energy) is, for such
   a `U`, that of `ScaledInteraction(U, 1)`, a fallback on `AbstractInteraction`. There is no formula per type. For a primitive pair potential
   α multiplies the potential V. For a tabulated propagator α is the exponent of the power-tempered weight ρ₀(ρ/ρ₀)^α, the family that `Tempering`
   and thermodynamic integration sample, and the derivative is the table that is sampled, so it is exact for the sampled weight.
   It equals the derivative of the propagator of αV at α = 1 only for a primitive potential.
2. **A length or a coupling is the parameter where the type has one.** `HardRodInteraction`: the rod length a, a closed
   form (derivations §33). `InverseSquareInteraction`: the coupling g. Its Bessel orders depend on g and the order derivative has no
   closed form in Base, so ∂_g is the five-point central difference of the partial wave sum at γ(1 ± 10⁻³), γ(1 ± 2·10⁻³), accurate to about 10⁻¹¹ of the ratio, not to rounding.
3. **`NoInteraction` has no parameter**, and the refusal says so (`interacting(U)` false); the matrix lists it as physical.

## Not adopted

- **A hand-derived strength formula per type.** Each would repeat `pair_action` and its derivatives with a factor, the
  parallel implementations the rules exclude; the fallback is one place.
- **Rod length by dilation covariance** (a ∂_a u = -[2 rr ∂_rr + … + 2τ ∂_τ] u). It needs the pair gradients that the hard
  rod does not have yet (#323, item 1, the centroid virial), and fails at a = 0; the closed form is three lines.
- **Strength for the hard rod and the inverse square** (reusing 1). It is a well-defined power-tempered family but not the
  physical parameter: a user asks for the pressure on rods or the dependence on g. `ScaledInteraction(HardRodInteraction(a), α)` still gives the strength.
- **The generic stencil for every type** (a finite difference of the interaction rebuilt at θ ± h). Exact formulas exist for the strength
  and the rod, and a rebuilt table costs a quadrature per call.
- **Automatic differentiation** (ADR 0130): a dependency in the hot path, and it differentiates the interpolant.
- **The contact table (#330).** The mechanism does not cover it: the table nodes start at the core radius a, so ∂/∂ln a of the
  sampled weight needs the radial derivatives of R at the nodes besides ∂R/∂ln a (two further tables, built by the same quadrature).
  Deferred; the matrix keeps `TABLE_RTOL` for that parameter.
