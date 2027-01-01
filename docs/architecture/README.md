# Architecture

PathIntegralMonteCarlo.jl samples the imaginary-time path integral of N bosons in continuous space. Everything
below serves two contracts: the sampled distribution is exact for the chosen action
(detailed balance, tested against exact finite-M results), and the Monte Carlo loop is
statically dispatched, allocation-free and trimmable (the `inference`, `allocations` and trim gates).

## Module map

One Julia module, `PathIntegralMonteCarlo`, split into files with a strict include order. Each file depends
only on itself and files above it, a review rule. The exported and `public` names are listed
once, in `src/PathIntegralMonteCarlo.jl`; each is defined in the file that owns its responsibility below.

| File | Owns |
|---|---|
| `random.jl` | the counter-based generator `PhiloxStream`, and the two draws (`uniform`, `normal`) every move takes ([0087](decisions/0087-chains-side-by-side.md)) |
| `geometry.jl` | simulation cell (`Box`, `Periodic`, `Open`), periodic and open coordinate arithmetic, minimum-image distances, periodic images of links, free-particle bridges ([0164](decisions/0164-box-cells-and-boundaries.md)) |
| `grid.jl` | the grid of cells over a box that the cell list and the checkerboard share, and the fold over neighbouring cells ([0175](decisions/0175-rectangular-checkerboard-and-orthorhombic-ewald.md)) |
| `fields.jl` | which fields of an observable or move are settings, samples or derived, and the walk over its parts ([0186](decisions/0186-observable-setup-and-state.md)) |
| `accumulator.jl` | online blocking analysis of scalars, ratios and histograms |
| `potentials.jl` | external one-body potentials (`HarmonicTrap`, `OpticalLattice`, `StandingWaves`; extension point) |
| `potential_sum.jl` | `PotentialSum`, the sum of external potentials as one potential ([0187](decisions/0187-axis-traps-and-potential-sums.md)) |
| `interactions.jl` | pair propagators (`HarmonicInteraction`, `ContactInteraction`, `LiebLinigerInteraction`, `HardRodInteraction`, `ScaledInteraction`; extension point) |
| `inverse_square.jl` | the inverse-square interaction g/r², its exact pair propagator in one, two and three dimensions, and the scaled Bessel function it sums |
| `pair_potentials.jl` | isotropic pair potentials (`AzizPotential`, `HardCorePotential`, `TabulatedPairPotential`, `read_lammps_table`; extension point), `PrimitivePairInteraction` with `CutoffMode`, and `PairPotentialInteraction` by matrix squaring |
| `anisotropic_pair_propagator.jl` | anisotropic pair potentials (extension point) and `AnisotropicPairInteraction`, tabulated on the displacement vector; the tail corrections of `CutoffMode.TailCorrected` and the tables at several time steps ([0180](decisions/0180-anisotropic-pair-propagator-and-tail-correction.md)) |
| `ewald.jl` | three-dimensional periodic Ewald summation for Coulomb (`EwaldCoulombInteraction`) and aligned dipolar (`EwaldDipolarInteraction`) bosons ([0115](decisions/0115-ewald-long-range-interactions.md)) |
| `interaction_sum.jl` | `InteractionSum`, the sum of interactions as one interaction, and the traits of its terms ([0140](decisions/0140-interaction-sum.md)) |
| `trial_wavefunction.jl` | the imaginary-time boundary (`PeriodicTime`, `OpenTime`) and the trial wavefunctions at open path ends (`ConstantTrial`, `GaussianTrial`, `JastrowTrial`; extension point) ([0179](decisions/0179-path-integral-ground-state-open-paths.md)) |
| `actions.jl` | the factorisation of one time step: `Primitive`, `TakahashiImada` and `Chin`, and the check that an action fits a potential and an interaction |
| `system.jl` | the configuration, its ensemble (`Canonical`, `GrandCanonical`) and sector, `ForceCache`, `CellList`, and every write to them; `positions` and `permutation` are read-only views |
| `pruning.jl` | pair-pruning queries over worldline bounds and cell lists: which particle pairs can interact |
| `lanes.jl` | the execution context of a move (`Solo` on the host, the workgroup of the KernelAbstractions extension) and the lane primitives `once`, `share` and `lane_sum` with the fixed order of the sum, and `in_workgroup` ([0136](decisions/0136-lane-primitives.md)) |
| `moves.jl` | Metropolis-Hastings moves (`Displace`, `MultiTryDisplace`, `Reshape`, `Permute`, `OpenClose`, `AdvanceRecede`, `Swap`) and their bookkeeping (`MoveStats`) |
| `proposal_ratio.jl` | the log proposal ratio of a move from its definition, against which its log ratio is tested; not on the path of a chain ([0134](decisions/0134-move-protocol.md)) |
| `delayed_acceptance.jl` | two-stage `DelayedAcceptance` of a move and its screens ([0183](decisions/0183-delayed-acceptance-and-multilevel-screening.md)) |
| `event_chain.jl` | rejection-free `EventChainDisplace` worldline move ([0108](decisions/0108-event-chain-worldline-move.md), [0153](decisions/0153-event-chain-budgets-keyed-by-candidate.md), [0157](decisions/0157-event-chain-external-potentials-and-general-interactions.md)) |
| `observables.jl` | estimators (energies, densities, pair correlations, structure factor, density ITCF, Green's function, density matrices, superfluidity, Luttinger parameter), distribution covariance, and observable checks |
| `analytic_continuation.jl` | spectra from imaginary-time correlations by maximum entropy with the full covariance (`MaxEnt`, `analytic_continue`) ([0178](decisions/0178-analytic-continuation-with-covariance.md)) |
| `derivatives.jl` | `Parameter`, `FreeEnergyDerivative` and `ParameterDerivative` at finite M ([0118](decisions/0118-parameter-derivatives.md)) |
| `correlators.jl` | `OperatorITCF`, `frequency_moments` and `FidelitySusceptibility` ([0169](decisions/0169-operator-itcf-and-fidelity-susceptibility.md)) |
| `renyi.jl` | the second Rényi entropy of a particle or spatial partition: `SwapEstimator` and the two-replica sampler `RenyiSwap` ([0185](decisions/0185-renyi-entanglement-entropy-replica-swap.md)) |
| `log_weight.jl` | `log_weight`, the brute-force weight of a configuration that moves and estimators are checked against ([0130](decisions/0130-log-weight-oracle.md)) |
| `run.jl` | the driver: move selection, tuned sampling interval ([0079](decisions/0079-tuned-sampling-interval.md)), `Until` stopping rule, chemical-potential tuning, argument validation |
| `replicas.jl` | independent `Replicas` of one setup, their derived streams, executors (`SerialEx`, `ThreadedEx`, `DistributedEx`, `MPIEx`) and observable pooling ([0086](decisions/0086-replicas-and-executors.md)) |
| `control_variates.jl` | minimum-variance control-variate energy estimator (`ControlVariateEnergy`), thermalisation-only `calibrate!`, and `optimal_control_variate_weights` ([0167](decisions/0167-control-variate-energy.md)) |
| `ladder_adaptation.jl` | the swap statistics, diagnostics, schedule map and adaptation shared by `Tempering` and `TemperingBatch` ([0143](decisions/0143-adaptive-tempering.md)) |
| `tempering.jl` | non-reversible (DEO) parallel `Tempering` in β, μ, potential or interaction strength ([0089](decisions/0089-non-reversible-tempering.md), [0101](decisions/0101-interaction-strength-replica-exchange.md)) |
| `parameter_hash.jl` | the hash of the parameters of a Hamiltonian that a state file stores ([0091](decisions/0091-state-files.md)) |
| `state_io.jl` | versioned binary state files (`save_state`, `load_state!`, `pool_state!`, `run_checkpointed!`) with atomic rename ([0091](decisions/0091-state-files.md)) |
| `reweighting.jl` | `TimeSeries` streaming to an `IO`, `reweight` and `mbar` ([0166](decisions/0166-timeseries-reweighting-and-mbar.md)) |
| `adaptive.jl` | `next_allocation` for adaptive replica allocation over parameter scans ([0093](decisions/0093-cluster-runs-and-adaptive-allocation.md)) |
| `chains.jl` | replicas stored side by side as `Chains` (each a `System` of views), `KernelEx` (1-thread and workgroup-per-chain), and the host loop ([0087](decisions/0087-chains-side-by-side.md), [0103](decisions/0103-gpu-workgroup-per-chain.md)) |
| `checkerboard.jl` | `CheckerboardEx` spatial domain decomposition for large-N bosons and parallel observables ([0109](decisions/0109-gpu-checkerboard-domain-decomposition.md), [0110](decisions/0110-gpu-checkerboard-bosons-and-observables.md)) |
| `population_annealing.jl` | GPU/batched sequential Monte Carlo cooling `anneal!` and free-energy estimator ([0090](decisions/0090-population-annealing.md)) |
| `gpu_tempering.jl` | GPU-resident `TemperingBatch` with device-side DEO swaps ([0092](decisions/0092-gpu-tempering.md)) |
| `converge.jl` | the τ → 0 extrapolation `extrapolate_tau` and the driver `converge` ([0172](decisions/0172-tau-extrapolation-driver.md)) |
| `precompile.jl` | the precompile workload: the interaction tables and two canonical systems are built, thermalised, measured and read once while the package is precompiled; the workspace turns it off through its preferences and the Juliac job precompiles it ([0145](decisions/0145-precompile-workload-and-compilation-boundaries.md)) |
| `ext/PIMCCarloExt.jl` | a PIMC chain as an `AbstractMC` of Carlo.jl, built from its parameter dictionary; exempt from trim ([0007](decisions/0007-carlo-as-extension.md)) |
| `ext/PIMCDistributedExt.jl` | `DistributedEx` methods on `Distributed` workers; exempt from trim ([0088](decisions/0088-distributed-executor.md)) |
| `ext/PIMCMPIExt.jl` | `MPIEx` methods for `Replicas` and coupled `Tempering` via `MPI.jl`; exempt from trim ([0094](decisions/0094-mpi-extension.md)) |
| `ext/PIMCKernelAbstractionsExt.jl` (+ `ext/PIMCKernelAbstractionsExt/*.jl`) | `KernelAbstractions`/`Adapt` device kernels for `Chains`, workgroup moves, `CheckerboardEx`, `TemperingBatch` and `anneal!`; exempt from trim |

```
potentials ─────────────────────┬────────────────────────┐
geometry ──┬──► interactions ───┼─┬──────────────────────┤
           │                    │ ├──► inverse_square ───┤
           │                    │ ├──► pair_potentials ──┤
           │                    │ ├──► ewald ────────────┤
           │                    └─┴──► actions ──────────┤
           └─────────────────────────────────────────────┼──► system ──► pruning ──┬──► moves, event_chain ──┬──► run ──► replicas ──► tempering, state_io, adaptive
                                                                                   └──► observables ◄────────┤               └──► chains ──► checkerboard, population_annealing, gpu_tempering
accumulator ─────────────────────────────────────────────────────────────────────────────────────────────────┘ (observables only)
```

`inverse_square.jl`, `pair_potentials.jl` and `ewald.jl` implement the interface of
`interactions.jl`, and `system.jl` reaches all of them through that interface only.
`interactions.jl` uses the minimum image of geometry; `actions.jl` checks a potential and an
interaction against an action; `system.jl` uses geometry, potentials, interactions and
actions; `observables.jl` also uses the accumulator and the pruning queries. Moves
(`moves.jl`, `event_chain.jl`) and measurements read the configuration; moves never reference
measurements, while G-sector estimators in `observables.jl` hold a one-way reference to
`OpenClose` for its sector weight ([0031](decisions/0031-g-sector-estimators.md)). Only `system.jl` writes the configuration (except parallel in-sweep device writes in `checkerboard.jl`, which resync via `system.jl` on writeback), and the driver `run.jl` coordinates
both. Above `run.jl`, `replicas.jl`, `tempering.jl`, `state_io.jl` and `adaptive.jl` compose
multi-replica and checkpointed workflows; `chains.jl`, `checkerboard.jl`,
`population_annealing.jl` and `gpu_tempering.jl` lay replicas side by side as views for
batched and device execution. The weak-dependency extensions (`PIMCDistributedExt`,
`PIMCMPIExt`, `PIMCKernelAbstractionsExt`) add distributed, MPI and GPU execution without
entering the core trimmable dependency graph.

## State ownership

| State | Owner | Invariant | Writers |
|---|---|---|---|
| bead positions `r` (dim × M × N), wrapped into [-L/2, L/2) | `System` | every coordinate in the box [-L/2, L/2) | `initialise_paths!` (construction), `write_chain!`, `move_worldline!`, `exchange_tails!`, `insert_worldline!`, `splice_worldline!`, `excise_worldline!`, `relabel_last!` (through `remove_worldline!` and `excise_worldline!`); `positions(s)` is read-only, and only the invariant tests write through `parent` |
| particle count `N` (`state[COUNT]`, read by `nparticles`) | `System` | N fixed in `Canonical`, 0 ≤ N ≤ capacity in `GrandCanonical`; particles 1..N present, arrays sized for the capacity | `insert_worldline!`, `splice_worldline!`, `relabel_last!` ([0030](decisions/0030-grand-canonical-worm.md)) |
| permutation `next` | `System` | a permutation of 1:N | `exchange_tails!`, `insert_worldline!`, `splice_worldline!`, `excise_worldline!`, `relabel_last!`; `permutation(s)` is read-only |
| worm (`state[HEAD]`, `state[SLICE]`, `state[GAP]`, `state[LIMIT]`, read by `worm_state`) | `System` | `head == slice == 0` when the gap is zero (closed configuration) | `set_worm!`; read through `worm_head`, `worm_tail` and `worm_gap` ([0027](decisions/0027-open-worldline-readers.md)) |
| potential cache `pot` (M × N) | `System` | `pot[j, p] == potential(V, r[:, j, p])` bit for bit | the same writers as `r` |
| force cache (dim × M × N forces, M sums, M stale flags), Takahashi-Imada with a pair potential only | `System` | a slice that is not stale holds the forces and the sum of squares that `trial_force_sum` returns for it, bit for bit | marked stale by the writers of `r`, `next` and `worm`; recomputed by `load_forces!` ([0068](decisions/0068-force-cache-of-the-total-force.md), [0066](decisions/0066-total-force-adopted.md)) |
| pair cache `pairs` (N × N × M, or 0 × 0 × 0 when `cache_pairs = false`) | `System` | when active (default when table ≤ 2 MiB), `pairs[q, p, j] == pairs[p, q, j] ==` the recomputed pair action of links j of p and q, bit for bit, when both are present, and zero when either is absent; when inactive, pair links are evaluated on the fly in O(N M) memory ([0096](decisions/0096-sparse-pairs-and-cell-lists.md)) | `initialise_paths!`, `commit_pairs!`, `commit_mutual_pairs!`, `commit_worldline_pairs!`, `exchange_tails!`, `clear_links!` and `insert_worldline!` (zeros), `splice_worldline!`, `excise_worldline!`, `relabel_last!` |
| cell list `cells` (`CellList`) | `System` | when finite-range pruning uses a cell grid, the centre bead `r[:, centre_slice, p]`, the bound `radius[p]` and the label of every present worldline sit in a slot of the cell of that bead, exactly as `r` and `radius` hold them, or the worldline is counted in `spilled` and the queries scan until `refit_cells!` stores it again after a step in which its cell has room, or `fit_cells!` gives the cells room ([0096](decisions/0096-sparse-pairs-and-cell-lists.md), [0100](decisions/0100-cell-list-swap-and-observables.md), [0127](decisions/0127-cell-list-fixed-slots.md)) | `refresh_bounds!` (`cell_update!`), `remove_worldline!` and `relabel_last!` (`cell_relabel_last!`), `refit_cells!` after every step of every loop that steps a system while a worldline is spilled, and `rebuild_cells!`, which `fit_cells!` calls at the entry of a run when worldlines were spilled |
| worldline radii `radius` (N) | `System` | every bead of p within `radius[p]` of its centre bead, when pruning is active | `refresh_bounds!`, `relabel_last!` |
| scratch buffers | `Workspace` in `System` | none across moves | moves |
| RNG | `System`: `rng`, and `choices` for the draws that do not depend on the configuration (the same `Xoshiro` for a system of its own, `PhiloxStream`s with counters stored in the batch for a chain of a batch); the seed for `rng_seed` | the only source of randomness; no (key, counter, label) of a `PhiloxStream` is used twice | every draw takes it explicitly, through `uniform`, `normal` and `rand(rng, range)` |
| move sizes and counters | each move, in arrays (a zero-dimensional cell for the size, `MoveStats.counts`) so that a batch of chains holds them per chain | tuned only in `thermalise!` | `tune!`, `record!` |
| accumulated samples | each observable; a G-sector estimator also holds the `OpenClose` whose C it divides by ([0031](decisions/0031-g-sector-estimators.md)) | | `observe!` |

`PathIntegralMonteCarlo.check_invariants(s)` verifies these invariants; `test/system/invariants.jl` runs it
after every workload.

## Not applicable

The package has no UI, network API, authentication, configuration files, environment
variables, logging or retry logic (state files write only to an `IO` or path the caller
passes, [0091](decisions/0091-state-files.md)). Invalid input raises an `ArgumentError`
at the API boundary, and `check_invariants` raises an `ErrorException` on a corrupted
configuration. Inside `thermalise!` and `measure!` neither moves nor observables throw: the
boundary checks rule out every mismatch first, and `VirialEnergy(s)` rejects an unconfined
potential or an interaction without a pair virial at construction. `observe!` called
directly with a system its measurement was not built for may raise a `BoundsError`.

See `decisions/` for the records behind these choices.
