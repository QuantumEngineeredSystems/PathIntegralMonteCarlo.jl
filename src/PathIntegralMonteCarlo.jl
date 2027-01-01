"""
Continuous-space path integral Monte Carlo for bosons at finite and zero temperature.

A [`System`](@ref) holds `N` imaginary-time worldlines of `M` beads in a simulation box with
an external [`AbstractPotential`](@ref), a pair [`AbstractInteraction`](@ref), an action
([`Primitive`](@ref), [`TakahashiImada`](@ref) or [`Chin`](@ref)), an ensemble
([`Canonical`](@ref) or [`GrandCanonical`](@ref)), and an imaginary-time boundary
([`PeriodicTime`](@ref) for finite-temperature PIMC, or [`OpenTime`](@ref) with a trial
wavefunction such as [`ConstantTrial`](@ref), [`GaussianTrial`](@ref) or [`JastrowTrial`](@ref)
for zero-temperature PIGS). Moves ([`Displace`](@ref), [`MultiTryDisplace`](@ref),
[`EventChainDisplace`](@ref), [`Reshape`](@ref), [`EndReshape`](@ref), [`Permute`](@ref),
[`Wind`](@ref), [`DelayedAcceptance`](@ref), and the worm moves [`OpenClose`](@ref), [`AdvanceRecede`](@ref), [`Swap`](@ref))
are applied by [`thermalise!`](@ref) and [`measure!`](@ref), for a number of steps or until a
stopping rule [`Until`](@ref) holds. Independent [`Replicas`](@ref) run on [`SerialEx`](@ref),
[`ThreadedEx`](@ref), [`KernelEx`](@ref) or [`CheckerboardEx`](@ref); replica-exchange and
annealing workflows are provided by [`Tempering`](@ref), [`TemperingBatch`](@ref) and
[`anneal!`](@ref). Observables (including [`MixedEnergy`](@ref), [`PotentialEnergy`](@ref) and
[`projection_convergence`](@ref) for PIGS) accumulate samples, and [`estimate`](@ref) and
[`distribution`](@ref) read them with autocorrelation-corrected errors.
"""
module PathIntegralMonteCarlo

using EnumX: @enumx
using LinearAlgebra: I, Symmetric, dot, eigen, eigen!, eigvals, issuccess, ldiv!, lu!, mul!, svd!, svdvals!
using QuadGK: quadgk
using Random: Random, AbstractRNG, RandomDevice, Xoshiro
using SpecialFunctions: besselj0, besselj1, bessely0, bessely1, gamma_inc

export Box, Periodic, Open, cell
export System, nparticles, nslices, positions, permutation, timestep, rng_seed, Sector, sector
export worm_head, worm_tail, worm_gap
export NoPotential, HarmonicTrap, OpticalLattice, lattice_angles, StandingWaves, PotentialSum
export NoInteraction, HarmonicInteraction, ContactInteraction, LiebLinigerInteraction, HardRodInteraction, InverseSquareInteraction, ScaledInteraction, InteractionSum
export AzizPotential, HardCorePotential, TabulatedPairPotential, read_lammps_table, PairPotentialInteraction, PrimitivePairInteraction, CutoffMode
export AnisotropicPairInteraction, AnisotropicPairPropagator
export EwaldCoulombInteraction, EwaldDipolarInteraction, GaussianBreakup, OptimisedBreakup, optimised_breakup
export Primitive, TakahashiImada, Chin
export PeriodicTime, OpenTime
export ConstantTrial, GaussianTrial, JastrowTrial
export Canonical, GrandCanonical
export Displace, MultiTryDisplace, EventChainDisplace, Reshape, EndReshape, Permute, Wind, DelayedAcceptance, ShortRangeScreen, CoarseSliceScreen, CoarseInteractionScreen, OpenClose, AnalyticTail, AdaptiveTail, AdvanceRecede, Swap
export canonical_moves, worm_moves, move_size, sector_weight, acceptance_rate, attempts, stage1_acceptance_rate, stage2_acceptance_rate, stage2_attempts
export thermalise!, measure!, Until, to_sector!, sampling_interval, tune_chemical_potential!, chemical_potential
export ThermodynamicEnergy, VirialEnergy, CentroidVirialEnergy, ControlVariateEnergy, MixedEnergy, PotentialEnergy, projection_convergence, Density, PairDistance, PairCorrelation, PermutationCycles, WindingNumber, WindingSuperfluidFraction, SuperfluidTensor, RotationalSuperfluidFraction
export LocalEnergyProfile, LocalPressureProfile
export calibrate!, control_variate_weights, component_estimates, variance_reduction
export ParticleNumber, Compressibility, CanonicalFreeEnergy, CanonicalProjection, free_energy, Pressure, SpecificHeat, luttinger_parameter
export Parameter, FreeEnergyDerivative, ParameterDerivative, ParameterOperator, OperatorITCF, FidelitySusceptibility, frequency_moments
export StructureFactor, GreensFunction, DensityITCF, MomentumShells, MomentumGrid, OneBodyDensityMatrix, CondensateFraction, RegionDensityMatrix, Cells, Shell, OscillatorBasis, natural_orbital, occupations, coherence
export BondOrientationalOrder, SteinhardtOrder
export ParticlePartition, SpatialPartition, HalfSpace, BoxRegion, SwapEstimator, RenyiSwap, swap_log_weights
export estimate, distribution, sample_count, covariance, outside_fraction
export Replicas, SerialEx, ThreadedEx, DistributedEx, MPIEx, KernelEx, CheckerboardEx, replica_error, carlo_mc
export Tempering, TemperingBatch, swap_rates, round_trips, rejection_rates, communication_barrier, replica_round_trips, round_trip_rate, ladder_points
export write_state, read_state!, save_state, load_state!, read_observables!, pool_state!, run_checkpointed!
export TimeSeries, read_series, reweight, MBARResult, mbar, mbar_weights, mbar_expectation
export next_allocation
export anneal!, AnnealingResult
export MaxEnt, SpectralResult, SpectralKernel, CovarianceMode, AlphaSelection, analytic_continue, write_itcf, read_itcf
export extrapolate_tau, TauExtrapolation, converge, ConvergenceResult

# Extension interface for user potentials, interactions and observables, and building blocks.
public AbstractBoundary, box_length, is_periodic, is_all_periodic, is_cubic, volume
public AbstractTimeBoundary, AbstractTrialWavefunction, log_trial, trial_gradient, trial_gradient!, trial_laplacian, local_energy
public AbstractPotential, AbstractInteraction, AbstractAction, AbstractEnsemble, AbstractMove, AbstractScreen, AbstractTailDensity, AbstractMomenta, BinningAccumulator, RatioAccumulator
public tail_density
public HistogramAccumulator, add_numerator!, add_denominator!, end_sample!, jackknife
public sum_pair_squared_distances!
public AbstractExecutor, replica_seed, replica_moves, pool!
public potential, virial, potential_and_gradient!, hessian!, has_gradient, has_hessian, is_confining, is_rotation_invariant, cloud_size, check_dimension, periods, is_inversion_symmetric
public pair_action, pair_action_derivative, has_pair_action_second_derivative, pair_action_second_derivative, has_bead_terms, bead_term, bead_pair_action, bead_pair_action_derivative, is_anisotropic, bead_term_vec, has_vector_gradient, pair_value_and_gradient_vec, has_vector_hessian, pair_hessian_vec, interaction_self_energy, interaction_tail_energy, interaction_tail_virial, interaction_tail_energy_parameter_derivative, pair_virial, pair_action_virial, has_pair_action_virial, pair_action_gradients, has_pair_action_gradients, pair_gradient, pair_hessian, link_geometry, interaction_range, has_virial, is_exact_propagator, prepare_interaction, ContactPropagator, InverseSquarePropagator, AbstractEwaldBreakup, BreakupShortRangePotential, EwaldCoulomb, EwaldDipolar, scaled_besseli, scaled_besseli_slope
public pair_action_vec, pair_action_derivative_vec, pair_action_second_derivative_vec, pair_action_virial_vec, pair_action_gradients_vec, pair_action_derivative_and_gradients_vec, pair_action_scaling_vec
public propagator_taus, tau_level, pair_action_at_tau, pair_action_derivative_at_tau
public AbstractPairPotential, pair_potential, pair_potential_derivative, pair_potential_second_derivative, core_radius, PairPotentialPropagator
public AbstractAnisotropicPairPotential, anisotropic_pair_potential
public measure_sweeps!, thermalise_sweeps!, check_thermalise, default_slots
public interaction_terms, pair_gradient_vec, has_force_gradient, has_vector_gradient_parameter_derivative, pair_value_and_gradient_vec_parameter_derivative, has_unbounded_attraction, repulsion_order, attraction_order
public pair_event_distance, external_event_distance, force_event_distance, thinning_step, thinning_rate, force_thinning_step, force_thinning_rate
public cell_window, query_paths, reset_query_paths!, CellPath, QueryKind, near_worldlines, partner_candidates, slab_candidates, cells_ready, spilled_worldlines, slice_weights, trotter_order, observe!, levy_bridge!, torus_log_propagator, check_invariants, is_applicable
public Plan, Lanes, Solo, lane_sum, lane_logsumexp, lane_logsumexp!, once, share, in_workgroup, attempt!, propose!, accept!, reject!, log_ratios, is_possible, log_acceptance, worm_state
public has_parameter_derivative, has_strength_parameter, potential_parameter_derivative, potential_and_gradient_parameter_derivative!, hessian_parameter_derivative!, pair_action_parameter_derivative, has_pair_action_mixed_derivative, pair_action_mixed_derivative, has_pair_virial_parameter_derivative, pair_action_virial_parameter_derivative, has_pair_action_gradients_parameter_derivative, pair_action_derivative_and_gradients_parameter_derivative, pair_gradient_parameter_derivative, interaction_self_energy_parameter_derivative, action_parameter_derivative, has_observable_derivative, observable_sample_and_derivative, has_observable_sample, observable_sample
public is_energy_estimator, energy_sample, optimal_control_variate_weights
public uniform, normal, metropolis, PhiloxStream, philox4x32, generator
public SystemFacts, system_facts, per_particle_accumulator
public tuned_step, CellStream, draw_block, draw_uniform, draw_uniform2, draw_normal, draw_normal2, draw_image, draw_metropolis, keyed_exponential
public LinkImages, image_link
public log_weight, log_weight_ratio, log_weight_difference, Centre, copy_configuration!
public series_value
public AbstractPartition, AbstractSpatialRegion, in_region, swap_log_weight, record_swap!
public adapted_ladder, adapt_ladder!, predicted_round_trip_rate, swap_rounds, swap_attempts, swap_uniform, parameter_hash, derived_fields, setup_fields
public Chains, ChainLayout, ChainFirst, ChainLast, HostLoop, chain, nchains, kernel_observable, batched, chain_observable, chain_view

include("random.jl")
include("geometry.jl")
include("grid.jl")
include("fields.jl")
include("accumulator.jl")
include("potentials.jl")
include("interactions.jl")
include("inverse_square.jl")
include("pair_potentials.jl")
include("anisotropic_pair_propagator.jl")
include("ewald.jl")
include("interaction_sum.jl")
include("potential_sum.jl")
include("trial_wavefunction.jl")
include("actions.jl")
include("system.jl")
include("pruning.jl")
include("lanes.jl")
include("moves.jl")
include("proposal_ratio.jl")
include("delayed_acceptance.jl")
include("event_chain.jl")
include("observables.jl")
include("analytic_continuation.jl")
include("derivatives.jl")
include("correlators.jl")
include("log_weight.jl")
include("run.jl")
include("replicas.jl")
include("control_variates.jl")
include("ladder_adaptation.jl")
include("tempering.jl")
include("renyi.jl")
include("parameter_hash.jl")
include("state_io.jl")
include("reweighting.jl")
include("adaptive.jl")
include("chains.jl")
include("checkerboard.jl")
include("population_annealing.jl")
include("gpu_tempering.jl")
include("converge.jl")
include("precompile.jl")

end # module
