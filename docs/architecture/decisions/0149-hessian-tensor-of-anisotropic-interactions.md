# 0149: The Hessian tensor of an anisotropic interaction

Status: accepted

## Context

The virial estimators of the fourth-order actions contain r·∇∇U(r)·(F_p - F_q) for every pair (docs/derivations.md §17), and the centroid virial δR·∇∇U(r)·(F_p - F_q). An isotropic interaction gives ∇∇U from the two radial numbers `pair_gradient` and `pair_hessian`. An anisotropic one (the Ewald sums, and a sum with an anisotropic term) has no radial form, so `VirialEnergy` and `CentroidVirialEnergy` under `TakahashiImada` and `Chin` refused it (#372).

## Decision

An anisotropic interaction gives its Hessian tensor `pair_hessian_vec(U, dx, dy, dz)`, the six components (xx, yy, zz, xy, xz, yz) of the symmetric tensor at the minimum-image separation, declared by `has_vector_hessian(U)` (default false). The estimators contract it with the two vectors they hold (`hessian_form`, u·H·w) at the one site of each estimator where the radial form was read, under a branch on `is_anisotropic(s.interaction)` that the compiler resolves. `EwaldCoulomb` and `EwaldDipolar` without a core give it from the same images, cutoffs and reciprocal vectors as their gradient (§30.5); `ScaledInteraction` scales the inner tensor; an `InteractionSum` adds the tensors of its anisotropic terms and g δ + (h - g) r r / r² of its isotropic pair potentials, and skips its exact propagators, which are not part of the force. The parameter derivative contracts ∂_θ of the tensor of the differentiated interaction, the whole or one term (ADR 0148).

## Considered and not adopted

- **A contraction function `pair_hessian_form(U, r, u, w)`** in place of the tensor. Each estimator contracts with other vectors (r and F_p - F_q, δR and F_p - F_q, the same with dF), so the Ewald sum would be evaluated once per contraction where one tensor serves them all.
- **Finite differences of the vector gradient.** It is not exact to rounding, which the derivative oracle requires (1e-8 against finite differences of the forces is the check of the tensor, not its definition).
- **Keeping the refusal for sums only.** A sum composes the tensors of its terms at no cost of its own, so the refusal would remain only as debt.

## Consequences

The virials of the fourth-order actions are defined for every anisotropic interaction that gives the tensor. `EwaldDipolar` with a core gives none: its force jumps at the core and the fourth-order actions refuse it at construction (#324 item 1).
