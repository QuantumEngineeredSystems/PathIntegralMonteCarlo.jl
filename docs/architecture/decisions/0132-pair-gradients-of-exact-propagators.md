# 0132. Pair gradients of the hard-rod and inverse-square links, and the vector virial of the Ewald sums

Date: 2026-12-23
Status: Accepted
Related: #323 (item 1), #326, ADR 0072, ADR 0115, ADR 0130, ADR 0131

## Context

`CentroidVirialEnergy` reads, for an exact pair propagator, `pair_action_gradients` (derivations §9.1), and for an anisotropic interaction `pair_value_and_gradient_vec`.
`HardRodInteraction` and `InverseSquareInteraction` had neither, and `VirialEnergy` had no pair term for `EwaldCoulombInteraction` and `EwaldDipolarInteraction`, which depend on the
separation vector. The derivative matrix (ADR 0130) lists them as debt. `LiebLinigerInteraction` gets its gradients on `b7-lieb-liniger-reference` and is not touched here.

## Decision

1. **Closed-form gradients where the propagator has a closed form** (derivations §18.1 and §19.1). Hard rods: $A, B, C$ from $b = g g'/\sigma$. Inverse square: from the $z$ and $c$ derivatives of the
   partial-wave sum, with the derivatives of the Chebyshev and Legendre recurrences carried in the same loop; in one dimension $u_c = 0$. No numerical differentiation: the derivatives of $\tilde I_\nu$ in $z$
   exist, and $c$ enters through polynomials.
2. **Where the weight is continuous and vanishes on the boundary of its support, there is no boundary term** (hard rods, inverse square). Where it jumps (the dipolar core at `rcore > 0`, a
   `ContactPropagator` table cut at `rmax` with a non-zero ratio there) the integration by parts gains a surface term, the density of pairs on the surface times the jump, which is
   not a function of the configuration. These stay refused, now stated as physical, with the boundary term derived in §18.1.
3. **The Ewald virial is the vector bead term of the centroid virial with the displacement $\mathbf r_{pq}$** (derivations §30.4): $V + \mathbf r\cdot\nabla V/2$ from `pair_value_and_gradient_vec`, one
   branch for every anisotropic interaction with a vector gradient (`has_virial(U)` true when `has_vector_gradient(U)`), and the same for its coupling derivative.

## Not adopted

- **A boundary-term estimator for the dipolar core and the table cut.** The surface density of pairs is a histogram value at the wall, an extrapolation and not an unbiased sample; it would be an estimator of its own.
- **Gradients of the inverse-square action by a stencil.** The analytic $c$ derivative costs one recurrence per partial wave and is exact to rounding, in contrast with the coupling derivative of ADR 0131, where the order of the Bessel function has no closed form.
- **A scalar `pair_virial` of the distance for Ewald.** The periodic sum is not a function of $|\mathbf r|$; a radial form would be wrong in the box and is not adopted.
