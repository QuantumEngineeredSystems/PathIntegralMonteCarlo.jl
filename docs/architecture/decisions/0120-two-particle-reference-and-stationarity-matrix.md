# 0120. One two-particle reference for any pair action, and a stationarity coverage matrix

Date: 2026-12-22
Status: Accepted
Related: #146 N6, ADR 0036 (combined pull test), ADR 0010 (golden records)

## Context

Each exact pair action had its own helper for the finite-M two-particle weight: contact,
hard rods, inverse square and Lieb-Liniger by closed forms; one dimension, two and three by
transfer matrices written separately (`trapped_pair_transfer`, `swave_kernel_2d`,
`partial_wave_kernels`). A new pair action needed a new helper before a move could be tested
against it. The coverage matrix (`system/coverage_matrix.jl`) ran every cell but compared nothing
with an exact value, and an exclusion was any `ArgumentError`.

## Decision

1. **One entry point per topology.** `pair_reference` (two particles in `HarmonicTrap`, relative
   coordinate on a grid in one dimension and in partial waves in two and three) and
   `pair_ring_reference` (two particles on a ring, the torus (x₁, x₂)) in
   `test/helpers/pair_reference.jl` take the interaction as the package evaluates it (`pair_action`
   on the arguments of `link_geometry`, `core_radius`, `pair_gradient`, `slice_weights`) and the action
   (`Primitive`, `TakahashiImada`, `Chin`). They return the canonical `Z` and `E` of 0, 1 and 2
   bosons, the energy of two distinguishable particles and the exchange probability. The
   grand-canonical reference is the sum over these sectors (`grand_canonical_moments`).
2. **The energy is a central difference of ln Z in τ over interactions prepared at τ ± ϵ.** So the
   sampled `ThermodynamicEnergy` also checks `pair_action_derivative`.
3. **The superseded transfer-matrix helpers are deleted** (`trapped_pair_transfer`,
   `trapped_pair_transfer_3d`, `swave_kernel_2d`, `partial_wave_kernels`) and their callers
   migrated; the references that reproduce the weight independently of the package's pair action
   stay (Bethe ansatz, image-method propagators, the closed-form inverse-square spectrum, the
   `pair_on_ring` lattice and winding references), and `system/pair_reference.jl` checks the new
   helper against them.
4. **Every cell of the coverage matrix is sampled or excluded by a row of `EXCLUSIONS`.** A row
   states its reason and its `holds` function, which the test calls for every cell it excludes:
   either the cell still throws the `ArgumentError` with the message, or the structural premise
   (`is_anisotropic`) still holds. The test also asserts that the sampled and excluded cells
   are all cells, and that every row excludes at least one cell. The cells run in three files so
   that the parallel runner spreads their compile time.

## Alternatives not adopted

- **Reference through the closed forms only.** They are independent of the pair action, which is
  their value, but each covers one interaction and one action; the matrix needs a value for
  every (interaction, action) pair. The closed forms stay as the check on the helper and on
  the pair actions themselves.
- **A reference that does not read the package's pair action.** It would test the action as well,
  but needs a second implementation of each. A stationarity cell asks whether the sampler samples
  the weight it is given, so it reads the action as given; the action is checked against the
  closed forms in `system/*.jl`.
- **One six-dimensional torus for Ewald.** The relative coordinate of the periodic sum has no
  rotation symmetry, so two particles are a point of a six-dimensional grid. Ewald with the
  `Primitive` action stays an excluded row with a premise, not a sampled cell.
