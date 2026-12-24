# 0138: The centroid virial takes the mean over the images of the links

Status: accepted

## Context

The centroid virial (ADR 0102, docs/derivations.md §9.1) unwrapped each cycle along the minimum-image links of the stored positions and read its winding from them. A stored configuration is the wrapped image of a path of the covering space whose links are the minimum-image links plus integer boxes, with weights exp(-|Δ + nL|²/4λτ). Where a link is long enough for another image to weigh, the minimum-image winding differs from the true one, and the mean of the estimator has a bias (+1.0·10⁻³ for one free particle at L = 8√(2λτ), 0.07 % of the energy; sampled by exact covering-space sampling and on 24 chains per cell). The estimator was admitted only for L ≥ 8√(2λτ) in the belief that the images were then negligible.

## Decision

`CentroidVirialEnergy` returns the conditional expectation, given the stored positions, of the unconstrained-link estimator: every link at its mean over the images, and the variance of the images added to the squared winding of each cycle (`image_link`). The images of different links are independent given the positions and the estimator is linear in the unwrapped links except for the squared winding, so this is exact. A link shorter than `vanish_radius` has no image of weight above 2⁻⁵³ and is taken at its minimum image, which keeps the estimator, the golden records and the cost of a box where no image weighs (the windowed variant evaluates each link once). The box refusal of the estimator is lifted; the pair propagators keep the 8√(2λτ) that `System` requires of them, whose pair weight reads a relative displacement that is discontinuous at a link of L/2.

## Considered and not adopted

- **Refusing boxes in which an image can weigh.** The bias falls as exp(-L²/16λτ) but is nonzero at 8√(2λτ), and a refusal of a valid cell is debt.
- **Taking the true winding by the image sum of the winding sampler.** The winding is not stored, and the stored positions do not determine it; only its conditional distribution is available, which is what the mean over the images uses.
- **Differentiating the image-summed weight along the minimum-image flow.** That flow is discontinuous at a link of L/2, so its derivative has a boundary term and is not an unbiased energy (§9.1, item 3). The matrix compares the estimator with the contract of §34 instead.
- **Refusing a pair potential that does not vanish before L/2 under coupled pair forces.** Its boundary term is real (+3.3·10⁻³ of the energy for `HarmonicInteraction`, `TakahashiImada`, `N = 3` at four link widths, below 4·10⁻⁵ at eight), but the weight of a pair at L/2 is a property of the system, not of its type: the same interaction in a trap with L = 200 is exact. No test on the interaction and the box separates the two, so the condition is stated in the docstring and §9.1.
