# 0188: One observation window for the observables on open axes

Status: accepted

## Context

Nine observables refuse every cell with an open axis, because they divide by the volume of the
cell or build a grid or wave vectors from its sides, which are infinite there. A system on an
open axis is always confined along it, so its cloud is finite, and most of these quantities
have a meaning. `LocalEnergyProfile` and `LocalPressureProfile` already use a finite grid
on open axes, with their own copy of the span and the cell volume.

## Meaning, estimator and reference

The window R has the side L_d on a periodic axis and a finite length, centred on the origin, on
an open one. V is its volume. A slab has one open axis, a tube two, and an open cell none that
is periodic. The references are ideal bosons at fixed M, periodic ring times harmonic axis,
summed over the cycles of length l.

| observable | slab, tube | fully open | estimator | reference |
|---|---|---|---|---|
| `Density` | yes | yes | count per bin over the bin volume; a bead outside R is in no bin | Gaussian with the variance of the ring of l M beads |
| `RegionDensityMatrix` with `Cells` | yes | yes | the existing one, with the cells of R; an end outside R is in no region | Gaussian kernel of l β integrated over two cells |
| `WindingSuperfluidFraction` with `Cells` | yes, winding along the periodic axes | no: no path winds | the existing one per cell of R | winding moment of each cycle times its density along the open axis |
| `StructureFactor` | yes | yes | the existing one at q = 2πn/R_d | N = 2: direct and exchange term, with the covariances of the harmonic ring |
| `DensityITCF` | yes | yes | the same | the same at lag t |
| `GreensFunction` | yes | yes | the existing one at k = 2πn/R_d, divided by V | Fourier transform of the kernels; the open chain of l M + g links at lag g |
| `PairCorrelation` | yes, relative to N particles uniform in R | the same | the existing one with V of R | N = 2: distance distribution of the direct and exchange term |
| `Compressibility` | yes, per length or area of the periodic axes | yes, as (∂⟨N⟩/∂μ)/⟨N⟩² | β A (⟨N²⟩ - ⟨N⟩²)/⟨N⟩², A the product of the periodic sides, 1 without any | grand-canonical sum over the cycles |
| `CondensateFraction` | no | no | | |

**Wave vectors on open axes.** ρ_q and a_k integrate over all of space, so they are defined
for every real q on an open axis, and no bead is dropped. The window only chooses the spacing
2π/R_d. With the operator normalised by V, the occupation
n_k = V⁻¹ ∫∫ e^{ik·(x-x′)} ρ₁(x, x′) dx dx′ is (2π)^d/V times the momentum density, the number of
particles per momentum cell. Its sum over all k is ⟨N⟩ up to ρ₁ at a separation of one window.

**Refusals that stay.** `CondensateFraction` is the occupation of the uniform mode. A confined
system does not condense into it, and its occupation scales as 1/V with the chosen window. The
error names the Penrose-Onsager fraction of `RegionDensityMatrix`, which has a meaning on every
cell. Local winding on a fully open cell has no periodic axis to wind along.

## Decision

`observation_window(f::SystemFacts, window)` returns a `Box` with finite sides: the cell itself when every
axis is periodic, and otherwise the cell with each open side replaced by the window. An observable holds this
`window` where it held the `cell` for its volume, grid or wave vectors. `volume`, `bin_volume`, `box_bin`,
`box_bin_centres` and `momentum_rows` then serve open axes unchanged. Distances and wraps read the cell of the
system, never the window, whose sides are not periods. On a periodic cell the window equals the cell, so every
result there is bit-identical.

- **The user sets it.** Every constructor that takes the window has the keyword `window`: one length for all open axes
  or a tuple with one each. The default is 12 cloud sizes of each axis.
- **Beads outside are dropped and counted.** `Density`, `RegionDensityMatrix` with `Cells` and the local superfluid
  fraction leave a bead outside the window out of every bin, so that each bin stays unbiased. They accumulate the
  fraction left out, which `outside_fraction` returns with its error and `show` prints. The local energy and
  pressure keep such a bead in the edge cell, which their sum rules need (ADR 0176).
- **`Compressibility` takes no window.** Its volume is the product of the periodic sides.
- `WindingSuperfluidFraction` checks confinement per periodic axis, as `SuperfluidTensor` does.

## Not adopted

- **A window type of its own.** It would repeat the volume, the sides and the wave vectors of `Box`, and remove nothing
  more from the observables.
- **Wave vectors along the periodic axes alone.** They are the rows n_d = 0 of the grid, and a
  fully open cell would have none.
- **The window as the volume of `Compressibility`.** The value would scale with the window.
- **Edge bins that hold every bead beyond the window in `Density`.** They would report a wrong
  density there.
- **An error when beads leave the window.** One far bead would end a long run; a fraction lets the user judge.

## Consequences

The pair correlation on an open axis scales with the window, as it scales with the box for a trap
inside a periodic cell; g/V is the density of pair distances, which does not. The default window follows
the thermal cloud of one particle, which a strong repulsion can exceed: `outside_fraction` then is not small.
The default depends on β, so the rungs of a batched tempering ladder, which share the settings of an
observable, need an explicit `window`.
