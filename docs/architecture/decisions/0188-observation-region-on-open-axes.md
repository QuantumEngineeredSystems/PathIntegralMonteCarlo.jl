# 0188: One observation region for the observables on open axes

Status: proposed (#472; builds on ADR 0164 and ADR 0176)

## Context

Nine observables refuse every cell with an open axis, because they divide by the volume of the
cell or build a grid or wave vectors from its sides, which are infinite there. A system on an
open axis is always confined along it, so its cloud is finite, and most of these quantities
have a meaning. `LocalEnergyProfile` and `LocalPressureProfile` already use a finite grid
on open axes, with their own copy of the span and the cell volume.

## Meaning, estimator and reference

The region R has the side L_d on a periodic axis and 12 cloud sizes, centred on the origin, on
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
for every real q on an open axis, and no bead is dropped. The region only chooses the spacing
2π/R_d. With the operator normalised by V, the occupation
n_k = V⁻¹ ∫∫ e^{ik·(x-x′)} ρ₁(x, x′) dx dx′ is (2π)^d/V times the momentum density, the number of
particles per momentum cell. Its sum over all k is ⟨N⟩ up to ρ₁ at a separation of one window.

**Refusals that stay.** `CondensateFraction` is the occupation of the uniform mode. A confined
system does not condense into it, and its occupation scales as 1/V with the chosen window. The
error names the Penrose-Onsager fraction of `RegionDensityMatrix`, which has a meaning on every
cell. Local winding on a fully open cell has no periodic axis to wind along.

## Decision

`observation_region(f::SystemFacts)` returns a `Box` with finite sides: the cell itself when every
axis is periodic, and otherwise the cell with each open side replaced by the window. Every
observable that holds a `cell` for its volume, grid or wave vectors holds this `region` instead.
`volume`, `bin_volume`, `box_bin`, `box_bin_centres`, `momentum_rows`, `momentum_axes`,
`plane_waves!` and `bead_plane_waves!` then serve open axes unchanged. Distances and wraps
keep reading the cell of the system, never the region, whose sides are not periods.

- It replaces `profile_span`, `profile_length`, the second bin function and the fields `span`,
  `cell_vol` and `grid_vol` of the two profiles, and `refuse_open_axes`.
- `Density`, `RegionDensityMatrix` and the local winding skip a bead outside the window, tested
  on open axes only. The profiles keep adding it to the edge cell, which their sum rules need
  (ADR 0176).
- `WindingSuperfluidFraction` refuses confinement per periodic axis, as `SuperfluidTensor` does,
  and no longer refuses a confined slab.
- `Compressibility` takes no window: its factor is the product of the periodic sides.

On a periodic cell the region equals the cell, so every result there is bit-identical.

## Not adopted

- **A region type of its own.** It would repeat the volume, the sides, the inverse sides and the
  wave vectors of `Box`, and remove nothing more from the observables.
- **Wave vectors along the periodic axes alone.** They are the rows n_d = 0 of the grid, and a
  fully open cell would have none.
- **The window as the volume of `Compressibility`.** The value would scale with the window.
- **Edge bins that hold every bead beyond the window in `Density`.** They would report a wrong
  density there.

## Consequences

The pair correlation on an open axis scales with the window, as it scales with the box for a trap
inside a periodic cell; g/V is the density of pair distances, which does not. The window follows
the thermal cloud of one particle. A strongly repulsive cloud can be wider, and the density then
sums to less than ⟨N⟩.
