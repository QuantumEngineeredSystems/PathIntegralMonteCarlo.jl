# 0151: Estimators differentiate the weight that is sampled, and a weight that does not exist is refused

Status: accepted

## Context

The derivative matrix (ADR 0130, ADR 0142) compares every estimator that is a derivative of the finite-M weight with a finite difference of `log_weight` on fixed configurations. Four of its findings had real alternatives:

- **The contact table (#330).** `ContactPropagator` tabulates R = T/ρ₀ on nodes rᵢ = a + (i - 1)(rmax - a)/(n - 1) that start at the core radius a = e^(ln a), and the sampled weight is the bilinear interpolant. The derivative with respect to ln a read a table of ∂R/∂(ln a) at fixed radii: the derivative of the exact propagator, not of the interpolant, whose nodes move with a. It differed from the difference of the weights by up to 2·10⁻³ of the largest term at 8 nodes, independent of the quadrature tolerance.
- **`log_weight_ratio(s, τ′)` with a table (#331).** A tabulated pair propagator holds one τ. The public function applied it at τ′ and returned a wrong ratio; it could not refuse, since it also ran inside device kernels.
- **Coreless dipoles under `Primitive` (#337).** The attraction -2D/r³ is not integrable at coincidence on a slice without the force term, so Z = ∞ at every M. `Chin` at α = 0 or 1 was refused (ADR 0135); `Primitive`, which has no force term at all, was accepted and collapsed.
- **The centroid-virial parameter derivative of the exact propagators with a parameter of their own (#344).** Hard rods, Lieb-Liniger, the inverse-square propagator and the contact table were refused.

## Decision

1. **The contact table holds the rate of each node value along the motion of its node**, Ṙᵢⱼ = ∂_{ln a}R + wᵢ∂_{r₁}R + wⱼ∂_{r₂}R with wᵢ = drᵢ/d(ln a) = a(n - i)/(n - 1), computed by the same quadrature (the integrand differentiated in the radii, J₀′ = -J₁, Y₀′ = -Y₁), and so for ∂R/∂σ. The estimators add the motion of the point through the grid: the slope of the interpolant times dx/d(ln a) = -a(n - x)/((n - 1)Δr). The result is the derivative of the sampled table to the quadrature tolerance (10⁻¹² against rebuilt tables), at every grid size. The same construction gives the ln a derivatives of the link gradients (the slope changes with the node rates, the cross difference of the cell and the step), so the virial and centroid-virial parameter derivatives of the contact table exist. The quadrature still subdivides on the norm of (T, σ∂T/∂σ), so R and ∂R/∂σ, and every sampled chain, are bit-identical. Preparing a table costs about 25 % more (two more Bessel functions per node of the integrand).
2. **`log_weight_ratio(s, τ′)` refuses at its boundary**: τ′ must be positive and finite, and the interaction of `s` is prepared at τ′, which throws for a table built for another τ (`check_table_step`). The unchecked loop is the internal `cached_log_weight_ratio`, which `anneal!`, the tempering batch and the device kernels call after their own boundary has made the same check for every τ of their schedule.
3. **`Primitive` refuses an interaction with `has_unbounded_attraction`**, in `check_action`, which `system_facts` shares with the constructor, so the refusal is on the facts. A sum carries the trait when one of its terms does. The refusal is physical: the weight does not exist. The composition matrix rows for it are physical, and the derivative matrix cells of the coreless dipoles are those of `TakahashiImada`.
4. **An exact propagator with a parameter of its own implements `pair_action_derivative_and_gradients_parameter_derivative`**, the derivative of the four link coefficients (∂_τu, A, B, C) of the centroid virial; the link term reads them through the same geometry (`centroid_pair_virial_link` takes the coefficient function as an argument). Hard rods and Lieb-Liniger differentiate in closed form, the inverse-square propagator by the five-point difference in the coupling that its other parameter derivatives use, the contact table as in 1.

## Considered and not adopted

- **State the contact estimator as that of the exact propagator with an error bound.** The package standard is the exact finite-M estimator of what is sampled; the bound (2·10⁻³ at 8 nodes, 5·10⁻⁵ at 128) does not close with the grid, and a tolerance per interaction in the oracle is a hidden exception.
- **Nodes that do not move with a** (a grid from a fixed inner radius). The table would then hold the core inside a cell, where the logarithmic variation of T is largest, and the bilinear error near contact would grow; the moving-node derivative costs one quadrature component.
- **Rebuild the table in `log_weight_ratio`.** The prepared table does not hold the specification it was built from (`rtol`, the quadrature), and a rebuild per call is the cost of a whole preparation; `log_weight(s; τ)` already prepares from the specification for the oracle.
- **Return NaN from `log_weight_ratio` for a table.** A sentinel in a public value; the split keeps the kernels free of a throw and the public function honest.
- **Accept the coreless dipoles under `Primitive` and rely on the sampler not finding the collapse.** The measure has no normalisation; any estimate is of a metastable chain, not of the weight.
- **A trait of a sum that a hard-core term clears.** No sum of an unbounded anisotropic term with a hard-core term is offered (ADR 0140), so the disjunction is exact for every sum the package builds.
