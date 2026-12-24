# 0138: The centroid virial takes the mean over the images of the links

Status: accepted

## Context

The centroid virial (ADR 0102, docs/derivations.md §9.1) unwrapped each cycle along the minimum-image links of the stored positions and read its winding from them. A stored configuration is the wrapped image of a path of the covering space whose links are the minimum-image links plus integer boxes, with weights exp(-|Δ + nL|²/4λτ). Where a link is long enough for another image to weigh, the minimum-image winding differs from the true one, and the mean of the estimator has a bias (+1.0·10⁻³ for one free particle at L = 8√(2λτ), 0.07 % of the energy; sampled by exact covering-space sampling and on 24 chains per cell). The estimator was admitted only for L ≥ 8√(2λτ) in the belief that the images were then negligible.

## Decision

`CentroidVirialEnergy` returns the conditional expectation, given the stored positions, of the unconstrained-link estimator: every link at its mean over the images, and the variance of the images added to the squared winding of each cycle (`image_link`). The images of different links are independent given the positions and the estimator is linear in the unwrapped links except for the squared winding, so this is exact. A link shorter than `vanish_radius` has no image of weight above 2⁻⁵³ and is taken at its minimum image, which keeps the estimator, the golden records and the cost of a box where no image weighs (the windowed variant evaluates each link once). The box refusal of the estimator is lifted where the estimator is exact by derivation: `Primitive` with any primitive pair potential or none, and coupled pair forces (`TakahashiImada`) with a pair potential whose `pair_cutoff` is below L/2 or none. The remaining case, coupled pair forces with an interaction that does not vanish before L/2, keeps the box limit L ≥ 8√(2λτ), with the reason in the message (the squared force jumps where a pair separation crosses L/2). The pair propagators keep the 8√(2λτ) that `System` requires of them, whose pair weight reads a relative displacement that is discontinuous at a link of L/2.

## Considered and not adopted

- **Refusing boxes in which an image can weigh.** The bias falls as exp(-L²/16λτ) but is nonzero at 8√(2λτ), and a refusal of a valid cell is debt.
- **Taking the true winding by the image sum of the winding sampler.** The winding is not stored, and the stored positions do not determine it; only its conditional distribution is available, which is what the mean over the images uses.
- **Differentiating the image-summed weight along the minimum-image flow.** That flow is discontinuous at a link of L/2, so its derivative has a boundary term and is not an unbiased energy (§9.1, item 3). The matrix compares the estimator with the contract of §34 instead.
- **Lifting the refusal for every interaction.** The boundary term of an interaction that does not vanish before L/2 under coupled pair forces is real: +3.3·10⁻³ of the energy for `HarmonicInteraction`, `TakahashiImada`, N = 3 at four link widths, +0.8·10⁻³ and +1.1·10⁻³ at κ = 0.3 in four and six, and below 4·10⁻⁵ at eight (§9.1, with the table). A docstring caveat would give a wrong number without a signal. Its weight is that of a pair at L/2, which depends on the system (a trap in L = 200 is exact), so the limit is the old one, 8√(2λτ), where it was measured negligible, and only for that case.
- **Refusing `Primitive` with an infinite-range pair potential.** The weight is continuous at the minimum image with a kink, and the measured difference at four link widths, N = 3 and 4, is below 1.5·10⁻⁴ (largest (+6.2 ± 4.0)·10⁻⁵).
- **Admitting N = 2 at any box.** N = 2 is clean at four link widths ((−0.3 ± 2.8)·10⁻⁵ at κ = 1, (−6 ± 6)·10⁻⁵ at κ = 0.3), since the force on one particle is minus the force on the other, but the grand canonical ensemble makes N a runtime value, and the rule stays one condition on the action, the cutoff and the box.
