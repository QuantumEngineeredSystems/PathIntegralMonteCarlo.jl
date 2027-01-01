# The executor `KernelEx(backend)` on a device: either one work-item per chain (`lanes_per_chain = 1`),
# running `sweep!` of the core on its chain, or one workgroup of `lanes_per_chain` lanes per chain,
# splitting the inner particle and pair-action loops across lanes and reducing in workgroup local memory.
# Adapt moves the storage of a `Chains` batch to the device and back.
module PIMCKernelAbstractionsExt

using Adapt: Adapt, adapt
using KernelAbstractions: Backend, @index, @kernel, @localmem, @synchronize, allocate, synchronize
using PathIntegralMonteCarlo: PathIntegralMonteCarlo, AdaptiveTail, AdvanceRecede, BinningAccumulator, Box, CanonicalFreeEnergy, CanonicalProjection, CentroidVirialEnergy, ChainLayout, Chains, CheckerboardEx,
    Compressibility, CondensateFraction, ContactPropagator, CoarseInteractionScreen, DelayedAcceptance, Density, DensityITCF, Displace, EndReshape, EventChainDisplace, FreeEnergyDerivative, GrandCanonical, GreensFunction,
    HistogramAccumulator, KernelEx, LocalEnergyProfile, LocalPressureProfile, LocalWinding, MixedEnergy, MultiTryDisplace, OneBodyDensityMatrix, OpenClose, OpenTime,
    OpticalLattice, PairCorrelation, PairDistance, PairPotentialPropagator, AnisotropicPairPropagator, ParameterDerivative, ParticleNumber, PermutationCycles, Permute, PotentialEnergy,
    PrimitivePairInteraction, RatioAccumulator, RegionDensityMatrix, Reshape, RotationalSuperfluidFraction,
    ScaledInteraction, SingleDevice, StandingWaves, StructureFactor, SuperfluidTensor, Swap, TabulatedPairPotential, ThermodynamicEnergy, VirialEnergy, Wind, WindingNumber,
    WindingSuperfluidFraction

Adapt.@adapt_structure Chains
Adapt.@adapt_structure PathIntegralMonteCarlo.RungSlot
Adapt.@adapt_structure PathIntegralMonteCarlo.RungValues
Adapt.@adapt_structure PathIntegralMonteCarlo.RungArray
Adapt.@adapt_structure PathIntegralMonteCarlo.RungTuple
Adapt.@adapt_structure PathIntegralMonteCarlo.RungStruct
Adapt.@adapt_structure GrandCanonical
Adapt.@adapt_structure OpenTime
Adapt.@adapt_structure PathIntegralMonteCarlo.CheckerboardState
Adapt.@adapt_structure PathIntegralMonteCarlo.SwapStatistics
Adapt.@adapt_structure PathIntegralMonteCarlo.TemperingState
Adapt.@adapt_structure PathIntegralMonteCarlo.CellList
Adapt.@adapt_structure OpticalLattice
Adapt.@adapt_structure StandingWaves
Adapt.@adapt_structure ContactPropagator
Adapt.@adapt_structure PairPotentialPropagator
Adapt.@adapt_structure AnisotropicPairPropagator
Adapt.@adapt_structure ScaledInteraction
# the checked constructors of the sums, on the adapted terms
Adapt.adapt_structure(to, S::PathIntegralMonteCarlo.PotentialSum) = PathIntegralMonteCarlo.PotentialSum(map(t -> Adapt.adapt(to, t), S.terms)...)
Adapt.adapt_structure(to, S::PathIntegralMonteCarlo.InteractionSum) = PathIntegralMonteCarlo.InteractionSum(map(t -> Adapt.adapt(to, t), S.terms)...)
Adapt.@adapt_structure TabulatedPairPotential
Adapt.@adapt_structure PrimitivePairInteraction
Adapt.@adapt_structure PathIntegralMonteCarlo.BreakupShortRangePotential
Adapt.@adapt_structure PathIntegralMonteCarlo.EwaldCoulomb
Adapt.@adapt_structure PathIntegralMonteCarlo.EwaldDipolar
Adapt.@adapt_structure PathIntegralMonteCarlo.MoveStats
Adapt.@adapt_structure PathIntegralMonteCarlo.SectorLedger
Adapt.@adapt_structure Displace
Adapt.@adapt_structure MultiTryDisplace
Adapt.@adapt_structure EventChainDisplace
Adapt.@adapt_structure Reshape
Adapt.@adapt_structure EndReshape
Adapt.@adapt_structure Permute
Adapt.@adapt_structure Wind
Adapt.adapt_structure(to, sc::CoarseInteractionScreen) =
    CoarseInteractionScreen(Adapt.adapt(to, sc.interaction); stride = sc.stride)
Adapt.@adapt_structure DelayedAcceptance
Adapt.@adapt_structure AdaptiveTail
Adapt.@adapt_structure OpenClose
Adapt.@adapt_structure AdvanceRecede
Adapt.@adapt_structure Swap
Adapt.@adapt_structure BinningAccumulator
Adapt.@adapt_structure RatioAccumulator
Adapt.@adapt_structure HistogramAccumulator
Adapt.@adapt_structure PathIntegralMonteCarlo.EndCandidates
Adapt.@adapt_structure PathIntegralMonteCarlo.SectorCounter
Adapt.@adapt_structure ThermodynamicEnergy
Adapt.@adapt_structure VirialEnergy
Adapt.@adapt_structure CentroidVirialEnergy
Adapt.@adapt_structure MixedEnergy
Adapt.@adapt_structure PotentialEnergy
Adapt.@adapt_structure Density
Adapt.@adapt_structure PairCorrelation
Adapt.@adapt_structure PairDistance
Adapt.@adapt_structure PermutationCycles
Adapt.@adapt_structure WindingNumber
Adapt.@adapt_structure WindingSuperfluidFraction
Adapt.@adapt_structure SuperfluidTensor
Adapt.@adapt_structure LocalEnergyProfile
Adapt.@adapt_structure LocalPressureProfile
Adapt.@adapt_structure LocalWinding
Adapt.@adapt_structure RotationalSuperfluidFraction
Adapt.@adapt_structure ParticleNumber
Adapt.@adapt_structure Compressibility
Adapt.@adapt_structure CanonicalFreeEnergy
Adapt.@adapt_structure CanonicalProjection
Adapt.@adapt_structure FreeEnergyDerivative
Adapt.@adapt_structure ParameterDerivative
Adapt.@adapt_structure CondensateFraction
Adapt.@adapt_structure OneBodyDensityMatrix
# an observable that is not measured in a kernel stays on the host, where its copies are observed
Adapt.adapt_structure(to, o::PathIntegralMonteCarlo.ChainCopies) = o
Adapt.@adapt_structure RegionDensityMatrix
Adapt.@adapt_structure GreensFunction
Adapt.@adapt_structure DensityITCF
Adapt.@adapt_structure StructureFactor

# Steps of one move-kernel launch at most, so that no launch runs for long.
const LAUNCH_STEPS = 20_000

# Move kernel (one work-item per chain): runs `steps` Monte Carlo steps with no observable code

include("PIMCKernelAbstractionsExt/workgroup.jl")
include("PIMCKernelAbstractionsExt/chains.jl")
include("PIMCKernelAbstractionsExt/tempering.jl")
include("PIMCKernelAbstractionsExt/annealing.jl")
include("PIMCKernelAbstractionsExt/checkerboard.jl")

end # module
