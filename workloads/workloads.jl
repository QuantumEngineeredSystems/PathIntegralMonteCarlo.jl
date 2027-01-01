# Shared workload corpus: benchmarks, JET/inference/allocation checks and the trim entry
# point all read these, so a new public feature gets a workload here. Public API only.
# Each workload returns a seeded system, its move tuple and its measurement tuple; every
# exported potential, interaction, action, move and measurement appears in at least one of them.
using PathIntegralMonteCarlo
using PathIntegralMonteCarlo: BinningAccumulator, ChainLayout, generator, uniform

# Two observables of the user's own, through the public `observe!`: one measured on the host on a batch executor (the
# sum of the squared bead coordinates plus a uniform drawn from the generator it is handed), and one that declares
# `kernel_observable` and is measured in the kernels (the number of particles), with its batched storage made of
# public names.
struct SquaredCoordinates
    acc::BinningAccumulator{Vector{Float64}, Vector{Int}}
end
SquaredCoordinates() = SquaredCoordinates(BinningAccumulator())
PathIntegralMonteCarlo.observe!(o::SquaredCoordinates, s::System) = (push!(o.acc, sum(abs2, positions(s)) + uniform(generator(s))); nothing)
PathIntegralMonteCarlo.estimate(o::SquaredCoordinates) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::SquaredCoordinates) = length(o.acc)

struct ParticleCount{A <: BinningAccumulator}
    acc::A
end
ParticleCount() = ParticleCount(BinningAccumulator())
PathIntegralMonteCarlo.observe!(o::ParticleCount, s::System) = (push!(o.acc, Float64(nparticles(s))); nothing)
PathIntegralMonteCarlo.estimate(o::ParticleCount) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::ParticleCount) = length(o.acc)
PathIntegralMonteCarlo.kernel_observable(::ParticleCount) = true
PathIntegralMonteCarlo.batched(o::ParticleCount, layout::ChainLayout, R::Int) = ParticleCount(PathIntegralMonteCarlo.batched(o.acc, layout, R))
PathIntegralMonteCarlo.chain_observable(o::ParticleCount, layout::ChainLayout, c::Int) = ParticleCount(PathIntegralMonteCarlo.chain_view(o.acc, layout, c))

# Zero-size callable slice operator for OperatorITCF workloads: first-coordinate dipole sum on slice j.
struct DipoleSlice end
function (::DipoleSlice)(s::System, j::Int)
    r = positions(s)
    acc = 0.0
    for p in 1:nparticles(s)
        acc += r[1, j, p]
    end
    return acc
end

function trap_N1_M10(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0); N = 1, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    return s, (Displace(1.0), Reshape(5)), (ThermodynamicEnergy(s), VirialEnergy(s), Density(s; nbins = 32))
end

function pair_N2_M10(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(5), Permute(5))
    return s, moves, (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), RotationalSuperfluidFraction(s; rmax = 4.0), SpecificHeat(s), ControlVariateEnergy(s), LocalEnergyProfile(s, Cells(4)), LocalPressureProfile(s, Cells(4)),
            OperatorITCF(s, ParameterOperator(Parameter.Interaction), ParameterOperator(Parameter.Potential)),
            FidelitySusceptibility(s; parameter = Parameter.Interaction), FidelitySusceptibility(s; parameter = Parameter.Potential),
        )
end

function lattice_N16_M100(; seed::Integer = 1234)
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 16, M = 100, β = 4.0, cell = Box(Periodic(8.0); dim = 2), seed)
    return s, (Displace(0.5), Reshape(10), Permute(10)), (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 32), PermutationCycles(s), WindingSuperfluidFraction(s), WindingSuperfluidFraction(s, Cells(32)),
        )
end

function contact_N8_M20(; seed::Integer = 1234)
    β, M, λ = 2.0, 20, 0.5
    U = ContactInteraction(1.0; rmax = 3.0, ngrid = 32)
    s = System(HarmonicTrap(1.0), U; N = 8, M, β, cell = Box(Periodic(16.0); dim = 2), λ, seed, initial_extent = 3.0)
    return s, (Displace(1.0), Reshape(5), Permute(5)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), SpecificHeat(s),
        )
end

# The largest hard core the contact interaction accepts at this time step (a ≈ √(2λτ)/3), in
# a dense trapped gas: proposals overlap often enough that the moves stop evaluating a pair
# sum at its first impossible link.
function hardcore_N16_M20(; seed::Integer = 1234)
    U = ContactInteraction(2.8; rmax = 2.0, ngrid = 32)
    s = System(HarmonicTrap(1.0), U; N = 16, M = 20, β = 2.0, cell = Box(Periodic(16.0); dim = 2), λ = 0.5, seed, initial_extent = 3.0)
    return s, (Displace(1.0), Reshape(5), Permute(5)), (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

function free_N4_M16(; seed::Integer = 1234)
    s = System(NoPotential(); N = 4, M = 16, β = 1.0, cell = Box(Periodic(4.0); dim = 2), seed)
    return s, (Displace(0.5), Reshape(5), Permute(5)), (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 16), PermutationCycles(s), WindingNumber(s), WindingSuperfluidFraction(s), SuperfluidTensor(s),
            DensityITCF(s; nmax = 2), DensityITCF(s, MomentumGrid(); nmax = 2), StructureFactor(s), BondOrientationalOrder(s; rmax = 1.5, nbins = 16), Pressure(s), SpecificHeat(s),
            LocalEnergyProfile(s, Cells(4)), LocalPressureProfile(s, Cells(4)),
            SquaredCoordinates(), ParticleCount(), OperatorITCF(s, DipoleSlice()),
        )
end

# A box of two thermal steps: every link of every configuration has its periodic images
# evaluated, so the energy, the centroid virial (full cycle and windowed), the winding and the superfluid fraction take their image
# branches at run time.
function images_N3_M4(; seed::Integer = 1234)
    s = System(NoPotential(); N = 3, M = 4, β = 0.5, cell = Box(Periodic(2.0); dim = 2), seed)
    return s, (Displace(0.5), Reshape(3), Permute(2)), (ThermodynamicEnergy(s), CentroidVirialEnergy(s), CentroidVirialEnergy(s; window = 2), PermutationCycles(s), WindingNumber(s; wmax = 3), WindingSuperfluidFraction(s), SuperfluidTensor(s), Pressure(s), SpecificHeat(s), LocalEnergyProfile(s, Cells(4)), LocalPressureProfile(s, Cells(4)))
end

function worm_N4_M16(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 4, M = 16, β = 2.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(5), OpenClose(8; sector_weight = 0.03), AdvanceRecede(4), Swap(6))
    return s, moves, (
            ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), GreensFunction(s, moves),
            OneBodyDensityMatrix(s, moves; nbins = 16, rmax = 4.0),
            RegionDensityMatrix(s, moves, [Shell([-1.5, 0.0]; rmax = 1.0), Shell([1.5, 0.0]; rmax = 1.0), Shell([0.0, 0.0]; rmin = 2.6, rmax = 3.5)]),
        )
end

# Free bosons on a torus with the worm moves: every G-sector estimator applies, the
# condensate fraction, the Green's function at non-zero momenta on shells and on the grid,
# and the density matrix on a grid of cells included.
function worm_free_N4_M8(; seed::Integer = 1234)
    s = System(NoPotential(); N = 4, M = 8, β = 0.5, cell = Box(Periodic(3.0); dim = 2), seed)
    moves = (Displace(1.0), Reshape(4), OpenClose(7; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (
            ThermodynamicEnergy(s), PermutationCycles(s), GreensFunction(s, moves; nmax = 2), GreensFunction(s, moves, MomentumGrid(); nmax = 2),
            OneBodyDensityMatrix(s, moves; nbins = 16), CondensateFraction(s, moves), RegionDensityMatrix(s, moves, Cells(6)),
            StructureFactor(s, MomentumGrid(); nmax = 2),
        )
end

function oscillator_N1_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0); N = 1, M = 8, β = 1.0, cell = Box(Periodic(3.0); dim = 3), seed)
    moves = (Displace(0.5), Reshape(3), OpenClose(7; sector_weight = 0.3), AdvanceRecede(2), Swap(2))
    return s, moves, (ThermodynamicEnergy(s), RegionDensityMatrix(s, moves, OscillatorBasis(; length = 1.0, nmax = 1)))
end

# Worm moves on a hard-core gas with a finite range: open links next to pruned pairs.
function worm_contact_N4_M12(; seed::Integer = 1234)
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
    s = System(HarmonicTrap(1.0), U; N = 4, M = 12, β = 1.5, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), OpenClose(6; sector_weight = 0.03), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

# The setup a user writes first: a time step instead of a bead count, the default start and
# the default move set.
function defaults_N3_M12(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 3, β = 1.5, τ = 0.125, cell = Box(Periodic(16.0); dim = 2), seed)
    return s, canonical_moves(s), (ThermodynamicEnergy(s), VirialEnergy(s), PermutationCycles(s))
end

# The lattice of lattice_N16_M100 at the same temperature with the Takahashi-Imada action,
# which needs a quarter of the beads; the density and the local superfluid fraction read the
# shifted beads.
function takahashi_lattice_N16_M25(; seed::Integer = 1234)
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 16, M = 25, β = 4.0, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada(), seed)
    moves = (Displace(0.5), Reshape(5), Permute(5))
    return s, moves, (ThermodynamicEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 32), PermutationCycles(s), WindingSuperfluidFraction(s, Cells(32)))
end

# The production system of the thesis (arXiv:2406.03959, Ch. 5): contact-interacting bosons
# (g = 2) in the ring lattice of field norm 25 at V₀ = 4 recoil energies, under the
# Takahashi-Imada action with the default worm moves, in a box of three lattice periods at
# about the thesis density. Every bead feels the lattice gradient, and the pair sum is pruned
# at the range of the contact table.
function ring_lattice_N20_M40(; seed::Integer = 1234)
    U = ContactInteraction(2.0; rmax = 1.0, ngrid = 64)
    s = System(OpticalLattice(-4.0, lattice_angles(25)), U; N = 20, M = 40, β = 5.0, cell = Box(Periodic(15.0); dim = 2), λ = 1 / π^2, action = TakahashiImada(), seed)
    return s, worm_moves(s), (ThermodynamicEnergy(s), Density(s; nbins = 32), PermutationCycles(s), WindingSuperfluidFraction(s))
end

# The rational approximant 5/7 of the eightfold quasicrystal of incoherent standing waves
# (docs/architecture/decisions/0065-quasicrystal-in-a-rational-approximant.md) in its box of
# 7 spacings, in the units of the quasicrystal (spacing 1, λ = 1/π², recoil energy 1), under
# the Takahashi-Imada action, which evaluates the gradient of the waves.
function quasicrystal_N4_M8(; seed::Integer = 1234)
    V = StandingWaves([2.5 => [π, 0], 2.5 => [0, π], 2.5 => π * 5 / 7 .* [1, 1], 2.5 => π * 5 / 7 .* [1, -1]])
    s = System(V; N = 4, M = 8, β = 2.0, cell = Box(Periodic(7.0); dim = 2), λ = 1 / π^2, action = TakahashiImada(), seed)
    moves = (Displace(0.5), Reshape(4), Permute(4))
    return s, moves, (ThermodynamicEnergy(s), Density(s; nbins = 14), WindingSuperfluidFraction(s))
end

# The Takahashi-Imada action in a trap with a pair propagator and the worm moves, in a cell open along both axes.
function takahashi_worm_contact_N4_M8(; seed::Integer = 1234, cell = Box(Open(); dim = 2))
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
    s = System(HarmonicTrap(1.0), U; N = 4, M = 8, β = 1.5, cell, action = TakahashiImada(), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), OpenClose(7; sector_weight = 0.03), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

# The Takahashi-Imada action in a trap with every estimator it supports, the virial energy
# with its Hessian term included.
function takahashi_trap_N2_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    return s, moves, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 32), PairDistance(s; rmax = 4.0), PermutationCycles(s), SpecificHeat(s), ControlVariateEnergy(s, (ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s))))
end

# The Chin action in a trap with the estimators it supports: the potential and gradient weights
# alternate between the odd and the even slices, and the virial energy takes its Hessian term.
function chin_trap_N2_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.3), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    return s, moves, (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s), SpecificHeat(s), DensityITCF(s; nmax = 1),
            OperatorITCF(s, ParameterOperator(Parameter.Potential)), FidelitySusceptibility(s; parameter = Parameter.Potential),
        )
end

# The Chin action with a pair propagator: only the external potential is corrected.
function chin_contact_N4_M8(; seed::Integer = 1234)
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
    s = System(HarmonicTrap(1.0), U; N = 4, M = 8, β = 1.5, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.6), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    return s, moves, (ThermodynamicEnergy(s), PermutationCycles(s))
end

# The Chin action with a primitive pair potential and worm moves: alternating slice weights
# on both the pair potential and the squared total force.
function chin_worm_pair_N3_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.3), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), VirialEnergy(s), Density(s; nbins = 16), PairDistance(s; rmax = 4.0), PermutationCycles(s), RotationalSuperfluidFraction(s; rmax = 4.0), CentroidVirialEnergy(s), ParameterDerivative(s, RotationalSuperfluidFraction(s; rmax = 4.0); parameter = Parameter.Interaction))
end

# The Chin action in the grand-canonical ensemble with a pair potential and G-sector estimators.
function chin_grand_canonical_pair_N2_M8(; seed::Integer = 1234)
    s = System(
        HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(; α = 0.3), seed, initial_extent = 2.0,
        ensemble = GrandCanonical(1.0; capacity = 6),
    )
    moves = (Displace(1.0), Reshape(4), OpenClose(5; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (
            ThermodynamicEnergy(s), Density(s; nbins = 16), ParticleNumber(s), Compressibility(s), PairDistance(s; rmax = 4.0), PermutationCycles(s),
            GreensFunction(s, moves), DensityITCF(s; nmax = 1), OneBodyDensityMatrix(s, moves; nbins = 16), StructureFactor(s),
        )
end

# The Takahashi-Imada action with a pair potential, where every slice carries the squared
# total force on its particles: three particles, so the force on one has two pair terms.
function takahashi_pair_N3_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4))
    return s, moves, (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), Density(s; nbins = 32), PairDistance(s; rmax = 4.0), PermutationCycles(s),
            FreeEnergyDerivative(s; parameter = Parameter.Potential),
            ParameterDerivative(s, PairDistance(s; rmax = 4.0); parameter = Parameter.Interaction),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
            ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Potential),
            FidelitySusceptibility(s; parameter = Parameter.Interaction),
            SpecificHeat(s),
        )
end

# The same with the worm moves: beads enter and leave the slices, and with them their forces.
function takahashi_worm_pair_N3_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

# The same in the grand-canonical ensemble: Insert, Remove and the whole-worldline steps add
# and delete the beads of every slice, and the end regrowth of the Green's function and the
# one-body density matrix weighs a candidate end with the forces of its slice.
function takahashi_grand_canonical_pair_N2_M8(; seed::Integer = 1234)
    s = System(
        HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed, initial_extent = 2.0,
        ensemble = GrandCanonical(1.0; capacity = 6),
    )
    moves = (Displace(1.0), Reshape(4), OpenClose(5; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (
            ThermodynamicEnergy(s), Density(s; nbins = 16), ParticleNumber(s), PairDistance(s; rmax = 4.0), PermutationCycles(s),
            GreensFunction(s, moves), DensityITCF(s; nmax = 1), OneBodyDensityMatrix(s, moves; nbins = 16), StructureFactor(s),
        )
end

# The grand-canonical ensemble: OpenClose also inserts and removes worldlines, with a pair
# interaction between them, and N varies up to the capacity; the G-sector estimators and the
# estimators per particle and per pair average over N.
function grand_canonical_N2_M10(; seed::Integer = 1234)
    s = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 10, β = 1.0, cell = Box(Periodic(13.0); dim = 2), seed, initial_extent = 2.0,
        ensemble = GrandCanonical(1.0; capacity = 6),
    )
    moves = (Displace(1.0), Reshape(4), OpenClose(5; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (
            ThermodynamicEnergy(s), Density(s; nbins = 16), ParticleNumber(s), Compressibility(s), CanonicalFreeEnergy(s),
            CanonicalProjection(s, ThermodynamicEnergy(s)), CanonicalProjection(s, CentroidVirialEnergy(s)),
            RotationalSuperfluidFraction(s; rmax = 4.0),
            PairDistance(s; rmax = 4.0), BondOrientationalOrder(s; rmax = 4.0, order = 4, nbins = 16), PermutationCycles(s), GreensFunction(s, moves), DensityITCF(s; nmax = 1), OneBodyDensityMatrix(s, moves; nbins = 16),
            RegionDensityMatrix(s, moves, Cells(8)),
            FreeEnergyDerivative(s; parameter = Parameter.ChemicalPotential),
            ParameterDerivative(s, ParticleNumber(s); parameter = Parameter.ChemicalPotential),
            FidelitySusceptibility(s; parameter = Parameter.ChemicalPotential),
        )
end

# A dense repulsive cloud in the grand-canonical ensemble, ⟨N⟩ ≈ 12 at μ = 3 in the unit trap
# with the strongest contact coupling inside its validity range, under the default worm
# moves: insertions draw from the Gaussian tail of the trap and pay the pair action of the new
# worldline, and N mostly changes through the whole-worldline steps of AdvanceRecede
# (docs/architecture/decisions/0055-advance-recede-by-a-whole-worldline.md).
function grand_canonical_contact_N4_M10(; seed::Integer = 1234)
    U = ContactInteraction(2.0; rmax = 3.0, ngrid = 32)
    s = System(HarmonicTrap(1.0), U; N = 4, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, ensemble = GrandCanonical(3.0; capacity = 64))
    return s, worm_moves(s), (ThermodynamicEnergy(s), ParticleNumber(s), Compressibility(s))
end

# Bosons in an optical lattice of two periods per side in the grand-canonical ensemble: the
# winding superfluid fraction (about 0.7, limited by tunnelling between the wells) and its
# local profile, which the trapped workload above cannot take. The bosons do not interact,
# so ⟨N⟩ is finite only for a chemical potential below the single-particle ground energy
# (about 0.8): above it P(N + 1)/P(N) stays above one and N sits at any capacity. At
# μ = 0.75, ⟨N⟩ ≈ 3.2 and N runs over 0 to 8; with capacity 8 the chain is at the cap in
# about 5 % of the samples (9 % with capacity 6), so the cap barely shapes P(N). N = 0 holds
# 14 % of the samples, and the energy fluctuates with N: the efficiency benchmark resolves it
# to a looser error than 1 %.
function grand_canonical_lattice_N2_M8(; seed::Integer = 1234)
    V = OpticalLattice(4.0, lattice_angles(1); scale = 0.5)
    s = System(V; N = 2, M = 8, β = 2.0, cell = Box(Periodic(4.0); dim = 2), seed, ensemble = GrandCanonical(0.75; capacity = 8))
    moves = (Displace(0.5), Reshape(4), OpenClose(7; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (
            ThermodynamicEnergy(s), ParticleNumber(s), CanonicalProjection(s, PermutationCycles(s)), PermutationCycles(s), WindingNumber(s), WindingSuperfluidFraction(s), SuperfluidTensor(s),
            WindingSuperfluidFraction(s, Cells(16)), LocalEnergyProfile(s, Cells(4)), LocalPressureProfile(s, Cells(4)),
        )
end

# The one-dimensional contact gas on a ring at finite coupling, with the canonical moves, and
# its hard-core limit, hard rods of length 0, with the worm moves: links through contact,
# links past the antipode, and in the hard core links of zero weight that every move must
# reject.
function lieb_liniger_N4_M16(; seed::Integer = 1234)
    s = System(NoPotential(), LiebLinigerInteraction(4.0); N = 4, M = 16, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed)
    return s, (Displace(0.5), Reshape(5), Permute(5)), (
            ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s), WindingNumber(s), Pressure(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction),
            ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
            FidelitySusceptibility(s; parameter = Parameter.Interaction),
        )
end

# Strongly repulsive 1D ring with the collective winding shear `Wind`: reaches the winding
# sectors directly in the canonical ensemble without crossing worldlines.
function lieb_liniger_wind_N4_M16(; seed::Integer = 1234)
    s = System(NoPotential(), LiebLinigerInteraction(50.0); N = 4, M = 16, β = 1.5, cell = Box(Periodic(4.0); dim = 1), seed)
    return s, (Displace(0.5), Reshape(5), Permute(5), Wind()), (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), WindingNumber(s), PermutationCycles(s),
        )
end

function tonks_N4_M16(; seed::Integer = 1234)
    s = System(NoPotential(), HardRodInteraction(0); N = 4, M = 16, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed)
    moves = (Displace(0.5), Reshape(5), OpenClose(6; sector_weight = 0.1), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s))
end

# Hard rods of length 0.8 on a ring, with the canonical moves: beads proposed inside a core
# of finite length and rods that would pass, both of zero weight.
function hard_rods_N4_M16(; seed::Integer = 1234)
    s = System(NoPotential(), HardRodInteraction(0.8); N = 4, M = 16, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed)
    return s, (Displace(0.5), Reshape(5), Permute(5)), (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s), PermutationCycles(s), WindingNumber(s), Pressure(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
        )
end

# The inverse-square interaction: Calogero particles in a one-dimensional trap, which cannot
# cross, with the worm moves, and a three-dimensional trapped gas, whose pair action sums
# partial waves of both signs, with the canonical moves.
function calogero_N4_M16(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), InverseSquareInteraction(2.0); N = 4, M = 16, β = 1.0, cell = Box(Periodic(16.0); dim = 1), λ = 0.5, seed, initial_extent = 2.0)
    moves = (Displace(0.5), Reshape(5), OpenClose(6; sector_weight = 0.1), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction))
end

function inverse_square_N3_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), InverseSquareInteraction(1.0); N = 3, M = 8, β = 1.0, cell = Box(Periodic(13.0); dim = 3), λ = 0.5, seed, initial_extent = 1.5)
    return s, (Displace(0.5), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
        )
end

# Helium in three dimensions, in kelvin and ångström, with the pair action of the Aziz
# potential squared and tabulated when the system is built (a coarse table, so that the
# setup stays short): partial-wave tables, the tricubic lookup and pruning at the range,
# under the canonical moves and the worm moves together, so that every move reads the table.
function helium_N4_M20(; seed::Integer = 1234)
    U = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 40, nangle = 16, nsquare = 8)
    s = System(NoPotential(), U; N = 4, M = 20, β = 0.5, cell = Box(Periodic(7.2); dim = 3), λ = 6.0596, seed)
    moves = (Displace(0.5), Reshape(5), Permute(5), OpenClose(6; sector_weight = 0.1), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s), FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction))
end

# Helium in a trap: the table propagator and the primitive potential with their virial and the strength derivative of it, which
# needs a confining potential, in a slab cell of unequal sides. The table is that of the derivative matrix.
function helium_trap_N3_M8(; seed::Integer = 1234, cell = Box(Periodic(22.0), Periodic(24.0), Open()))
    U = PairPotentialInteraction(AzizPotential(); rmax = 3.0, ngrid = 8, nangle = 4, nsquare = 2, cutoff = CutoffMode.ShiftedForce)
    s = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 0.5, cell, λ = 6.0596, seed, initial_extent = 1.5)
    return s, (Displace(0.5), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
        )
end

function primitive_pair_trap_N3_M8(; seed::Integer = 1234)
    U = PrimitivePairInteraction(AzizPotential(); rmax = 3.0, cutoff = CutoffMode.ShiftedForce)
    s = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 0.5, cell = Box(Periodic(22.0); dim = 3), λ = 6.0596, seed, initial_extent = 1.5)
    return s, (Displace(0.5), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
            ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction),
        )
end

# Bulk helium in a periodic box at n = 0.02198 Å⁻³, in the primitive approximation of the Aziz
# potential cut at L/2 (bead terms: each bead pair of the pair sums is evaluated once), under
# the worm moves, with a sector weight at which the sector of a system of this size settles.
function helium_primitive_N64_M50(; seed::Integer = 1234)
    N, n = 64, 0.02198
    L = (N / n)^(1 / 3)
    U = PrimitivePairInteraction(AzizPotential(); rmax = L / 2)
    s = System(NoPotential(), U; N, M = 50, β = 0.5, cell = Box(Periodic(L); dim = 3), λ = 6.0596, seed)
    moves = (Displace(0.5), Reshape(5), Permute(5), OpenClose(6; sector_weight = 1.5), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s), PermutationCycles(s))
end

# Hard spheres in a three-dimensional trap on the squared table of a hard core, with the worm
# moves: worldlines started straight beside the cores, links into a core that every move must
# reject, and open links beside spheres.
function hard_spheres_N8_M12(; seed::Integer = 1234)
    U = PairPotentialInteraction(HardCorePotential(0.5); rmax = 2.0, ngrid = 16, nangle = 8, nsquare = 4)
    s = System(HarmonicTrap(1.0), U; N = 8, M = 12, β = 1.5, cell = Box(Periodic(16.0); dim = 3), seed, initial_extent = 2.0)
    moves = (Displace(1.0), Reshape(4), Permute(4), OpenClose(6; sector_weight = 0.03), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

function scaled_pair_N2_M10(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), ScaledInteraction(HarmonicInteraction(2.0), 0.5); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)
    moves = (Displace(1.0), MultiTryDisplace(1.0; trials = 4), Reshape(5), Permute(5))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PairCorrelation(s; nbins = 16, rmax = 4.0), PermutationCycles(s))
end

function event_chain_N3_M8(; seed::Integer = 1234)
    s = System(NoPotential(), HarmonicInteraction(1.0); N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 2), seed)
    moves = (EventChainDisplace(1.0), Reshape(4), Permute(4))
    return s, moves, (ThermodynamicEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

# Three-dimensional Coulomb bosons with Ewald summation in a cubic periodic box.
function ewald_coulomb_N4_M8(; seed::Integer = 1234)
    U = EwaldCoulombInteraction(1.0; tol = 1.0e-8)
    s = System(NoPotential(), U; N = 4, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed)
    moves = (Displace(0.8), Reshape(4), Permute(4))
    return s, moves, (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s), SteinhardtOrder(s; rmax = 2.5), SteinhardtOrder(s; rmax = 2.5, l = 4), Pressure(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction),
            ParameterDerivative(s, CentroidVirialEnergy(s); parameter = Parameter.Interaction),
            OperatorITCF(s, ParameterOperator(Parameter.Interaction)),
            FidelitySusceptibility(s; parameter = Parameter.Interaction),
        )
end

# Ewald bosons in a harmonic trap inside the periodic box: the virial of the anisotropic periodic sum
# (docs/derivations.md §30.4) and its interaction derivative, which need a confining potential.
function ewald_coulomb_trap_N3_M8(; seed::Integer = 1234)
    U = EwaldCoulombInteraction(1.0; tol = 1.0e-8)
    s = System(HarmonicTrap(3.0), U; N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 3), seed, initial_extent = 1.0)
    return s, (Displace(0.8), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), PermutationCycles(s),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.Interaction),
        )
end

# Three-dimensional aligned dipolar bosons with Ewald summation and a repulsive core.
function ewald_dipolar_N4_M8(; seed::Integer = 1234)
    U = EwaldDipolarInteraction(0.5; rcore = 0.4, tol = 1.0e-8)
    s = System(NoPotential(), U; N = 4, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed)
    moves = (Displace(0.8), Reshape(4), Permute(4))
    return s, moves, (ThermodynamicEnergy(s), PermutationCycles(s), SpecificHeat(s))
end

# The Takahashi-Imada action with an anisotropic pair interaction: aligned dipoles with a tilted
# axis and no core, whose gradient does not lie along the separation, and whose attractive
# channel only the force term of the action bounds (docs/derivations.md §17). Three particles, so
# that the force on one has two pair terms.
function takahashi_ewald_dipolar_N3_M8(; seed::Integer = 1234)
    U = EwaldDipolarInteraction(0.3; axis = (1.0, 2.0, 2.0), tol = 1.0e-6)
    s = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 2.0, cell = Box(Periodic(8.0); dim = 3), action = TakahashiImada(), seed, initial_extent = 1.5)
    moves = (Displace(0.5), MultiTryDisplace(0.5; trials = 3), Reshape(4), Permute(4))
    return s, moves, (
            ThermodynamicEnergy(s), PermutationCycles(s), Density(s; nbins = 16), PairDistance(s; rmax = 3.0),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), FreeEnergyDerivative(s; parameter = Parameter.Potential),
            ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
        )
end

# The Chin action with the Coulomb Ewald interaction, with the worm moves in the grand-canonical
# ensemble: beads enter and leave the slices, and with them their vector forces.
function chin_ewald_coulomb_worm_N2_M8(; seed::Integer = 1234)
    U = EwaldCoulombInteraction(1.0; tol = 1.0e-6)
    s = System(
        HarmonicTrap(1.0), U; N = 2, M = 8, β = 2.0, cell = Box(Periodic(8.0); dim = 3), action = Chin(; α = 0.3), seed, initial_extent = 1.5,
        ensemble = GrandCanonical(1.0; capacity = 4),
    )
    moves = (Displace(0.5), Reshape(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), ParticleNumber(s), PairDistance(s; rmax = 3.0), SteinhardtOrder(s; rmax = 3.0), PermutationCycles(s))
end

# A homogeneous two-dimensional contact gas in a box of 32 cells per side: no pair cache, near
# lists from the cells, and the partners of Permute within their cutoff found through the cells
# (docs/derivations.md §6.1), which needs their neighbourhood to stay a small part of the grid.
function contact_box_N256_M20(; seed::Integer = 1234)
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    s = System(NoPotential(), U; N = 256, M = 20, β = 2.0, cell = Box(Periodic(48.0); dim = 2), seed)
    return s, (Displace(1.0), Reshape(5), Permute(5)), (ThermodynamicEnergy(s), PermutationCycles(s))
end

# A sum of interactions is one interaction type (docs/derivations.md §36): an exact contact propagator with a
# finite-range pair potential, whose link weight is the contact factor times the pair-potential action, under the
# primitive action with the virial estimators and the parameter derivatives of the common strength and of one term.
function sum_contact_tabulated_N4_M10(; seed::Integer = 1234)
    r = collect(range(0.4, 3.0; length = 40))
    V = PrimitivePairInteraction(TabulatedPairPotential(r, 2.0 .* exp.(-3.0 .* r)); rmax = 2.5, cutoff = CutoffMode.ShiftedForce)
    U = InteractionSum(ContactInteraction(1.0; rmax = 3.0, ngrid = 32), V)
    s = System(HarmonicTrap(1.0), U; N = 4, M = 10, β = 2.0, cell = Box(Periodic(16.0); dim = 2), λ = 0.5, seed, initial_extent = 2.0)
    return s, (Displace(1.0), MultiTryDisplace(1.0; trials = 3), Reshape(5), Permute(5)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), FreeEnergyDerivative(s; parameter = Parameter.InteractionTerm(2)),
            FidelitySusceptibility(s; parameter = Parameter.Interaction),
            FidelitySusceptibility(s; parameter = Parameter.InteractionTerm(2)),
        )
end

# Two pair potentials under the fourth-order action with the worm moves: the force term is built from the
# summed gradient, whose square has the cross terms of the two potentials, and so has the derivative with respect to
# the scale of one term.
function sum_takahashi_worm_N3_M8(; seed::Integer = 1234)
    U = InteractionSum(HarmonicInteraction(0.6), ScaledInteraction(HarmonicInteraction(0.5), 0.8))
    # one trap per axis: the sum is the isotropic trap of strength 1 to the last bit
    V = PotentialSum(HarmonicTrap(1.0, 0.0), HarmonicTrap(0.0, 1.0))
    s = System(V, U; N = 3, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0, action = TakahashiImada())
    moves = (Displace(1.0), Reshape(4), Permute(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (
            ThermodynamicEnergy(s), VirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), GreensFunction(s, moves),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.InteractionTerm(2)),
        )
end

# An anisotropic term next to a term without bead terms under the fourth-order action: every link of the sum carries the
# separation vectors of its ends for the Coulomb term and the distances for the harmonic one (docs/derivations.md §36),
# and the virials take the Hessian tensor of the sum (§30.5).
function takahashi_sum_ewald_harmonic_trap_N3_M8(; seed::Integer = 1234)
    U = InteractionSum(EwaldCoulombInteraction(1.0; tol = 1.0e-8), HarmonicInteraction(0.3))
    s = System(HarmonicTrap(3.0), U; N = 3, M = 8, β = 1.0, cell = Box(Periodic(8.0); dim = 3), seed, initial_extent = 1.0, action = TakahashiImada())
    return s, (Displace(0.8), MultiTryDisplace(0.8; trials = 3), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PermutationCycles(s), SpecificHeat(s),
            ParameterDerivative(s, VirialEnergy(s); parameter = Parameter.InteractionTerm(1)),
        )
end

# Every interaction the package exports, in each dimension where its pair action takes its own
# branch: the trim trace prepares one per prepared type and covers it pairwise with the other
# factors of a system (test/trim/public_calls.jl),
# the extension contract checks them (test/system/interface.jl) and the allocation gate proves
# their pair action allocation-free (test/quality/allocations.jl). A new interaction enters
# here. The tables are coarse, so that preparing them stays short.
# Takahashi-Imada with a shifted-force primitive pair potential in a periodic box: the pressure
# takes the scaling derivative of the squared total force, and the specific heat its second
# τ derivative.
function takahashi_box_N4_M10(; seed::Integer = 1234)
    U = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
    s = System(NoPotential(), U; N = 4, M = 10, β = 0.5, cell = Box(Periodic(7.2); dim = 3), λ = 6.0596, action = TakahashiImada(), seed)
    return s, (Displace(0.5), Reshape(5), Permute(5)), (ThermodynamicEnergy(s), Pressure(s), SpecificHeat(s), PermutationCycles(s), LocalEnergyProfile(s, Cells(3)), LocalPressureProfile(s, Cells(3)))
end

# Chin with a pair potential in a periodic box: the slice weights of the pair term and of the
# force term alternate in the pressure and the specific heat.
function chin_box_N3_M8(; seed::Integer = 1234)
    s = System(NoPotential(), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(6.0); dim = 2), action = Chin(; α = 0.3), seed)
    return s, (Displace(1.0), Reshape(4), Permute(4)), (ThermodynamicEnergy(s), Pressure(s), SpecificHeat(s), PermutationCycles(s), LocalEnergyProfile(s, Cells(4)), LocalPressureProfile(s, Cells(4)))
end

# EventChainDisplace under a coupled fourth-order Chin action: slice-weighted leading external
# and pair factors plus the coupled squared-force reflection factor.
function chin_event_chain_N3_M8(; seed::Integer = 1234)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(0.8); N = 3, M = 8, β = 1.6, cell = Box(Periodic(12.0); dim = 2), action = Chin(; α = 0.4), seed, initial_extent = 1.5)
    return s, (EventChainDisplace(2.0), Reshape(4), Permute(4)), (ThermodynamicEnergy(s), VirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s))
end

# Path Integral Ground State (PIGS) open imaginary-time paths with a Gaussian trial wavefunction:
# exercises EndReshape, MixedEnergy, PotentialEnergy, middle-slice Density/PairDistance/PairCorrelation,
# and open-path ThermodynamicEnergy.
function pigs_trap_N2_M9(; seed::Integer = 1234)
    s = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5);
        N = 2, M = 9, β = 2.0, cell = Box(Periodic(16.0); dim = 2),
        time = OpenTime(GaussianTrial(0.5)), seed, initial_extent = 2.0,
    )
    moves = (Displace(1.0), Reshape(4), EndReshape(4))
    return s, moves, (
            MixedEnergy(s), PotentialEnergy(s), ThermodynamicEnergy(s),
            Density(s; nbins = 16), PairDistance(s; rmax = 4.0), PairCorrelation(s; nbins = 16, rmax = 4.0),
        )
end

# 3D Ewald Coulomb gas with two-stage delayed acceptance (`ShortRangeScreen` and `CoarseSliceScreen`).
function delayed_ewald_coulomb_N4_M8(; seed::Integer = 1234)
    s = System(NoPotential(), EwaldCoulombInteraction(1.0; tol = 1.0e-8); N = 4, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed)
    moves = (
        DelayedAcceptance(Displace(0.8), ShortRangeScreen()),
        DelayedAcceptance(Reshape(4), CoarseSliceScreen(2)),
        DelayedAcceptance(Permute(4), CoarseSliceScreen(2)),
    )
    return s, moves, (ThermodynamicEnergy(s), PermutationCycles(s), WindingNumber(s))
end

# Smooth inversion-symmetric anisotropic Gaussian pair potential for shared workloads.
struct AnisotropicGaussianPotential <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential
    v0::Float64
    ax::Float64
    ay::Float64
    az::Float64
end
PathIntegralMonteCarlo.anisotropic_pair_potential(V::AnisotropicGaussianPotential, rx::Float64, ry::Float64, rz::Float64) =
    V.v0 * exp(-(V.ax * rx * rx + V.ay * ry * ry + V.az * rz * rz))

# Two-dimensional anisotropic pair propagator table (Cartesian bicubic B-spline, multi-τ)
# in a harmonic trap with canonical, event-chain, virial and derivative estimators.
function anisotropic_2d_N3_M8(; seed::Integer = 1234)
    U = AnisotropicPairInteraction(
        AnisotropicGaussianPotential(1.5, 0.8, 1.6, 0.0);
        rmax = 2.5, ngrid = 12, cutoff = CutoffMode.ShiftedForce, tau_factors = (1.0, 2.0),
    )
    s = System(HarmonicTrap(1.0), U; N = 3, M = 8, β = 1.6, cell = Box(Periodic(12.0); dim = 2), λ = 0.5, seed, initial_extent = 1.5)
    return s, (Displace(0.8), EventChainDisplace(1.0), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), PairDistance(s; rmax = 4.0), PermutationCycles(s), SpecificHeat(s),
            FreeEnergyDerivative(s; parameter = Parameter.Interaction), ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
        )
end

# Three-dimensional uniaxial anisotropic pair propagator table (cylindrical `(r, cos²θ)`)
# in a periodic box with pressure and specific heat estimators.
function anisotropic_3d_N3_M6(; seed::Integer = 1234)
    U = AnisotropicPairInteraction(
        AnisotropicGaussianPotential(1.5, 1.0, 1.0, 2.0);
        rmax = 2.5, ngrid = 10, nangle = 6, cutoff = CutoffMode.ShiftedForce,
    )
    s = System(NoPotential(), U; N = 3, M = 6, β = 1.2, cell = Box(Periodic(7.0); dim = 3), λ = 0.5, seed)
    return s, (Displace(0.8), Reshape(3), Permute(3)), (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), Pressure(s), SpecificHeat(s), PermutationCycles(s),
        )
end

# Bulk helium in a periodic box with analytical long-range tail correction:
# exercises tail energy and pressure across both Z and G sectors and worm moves.
function helium_tail_N4_M8(; seed::Integer = 1234)
    U = PrimitivePairInteraction(AzizPotential(); rmax = 3.2, cutoff = CutoffMode.TailCorrected)
    s = System(NoPotential(), U; N = 4, M = 8, β = 0.5, cell = Box(Periodic(7.2); dim = 3), λ = 6.0596, seed)
    moves = (Displace(0.5), Reshape(4), OpenClose(5; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    return s, moves, (ThermodynamicEnergy(s), Pressure(s), SpecificHeat(s), PermutationCycles(s))
end

# 2D+1D slab Coulomb Ewald bosons confined by a 3D harmonic trap with open z-axis.
function slab_ewald_coulomb_N3_M8(; seed::Integer = 1234)
    U = EwaldCoulombInteraction(1.0; tol = 1.0e-8)
    s = System(HarmonicTrap(3.0), U; N = 3, M = 8, β = 1.0, cell = Box(Periodic(10.0), Periodic(10.0), Open()), seed, initial_extent = 1.0)
    return s, (Displace(0.8), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), VirialEnergy(s), CentroidVirialEnergy(s), SpecificHeat(s),
            ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
        )
end

# 3D periodic Coulomb bosons with Natoli-Ceperley optimised breakup.
function optimised_breakup_coulomb_N3_M8(; seed::Integer = 1234)
    U = EwaldCoulombInteraction(1.0; tol = 1.0e-8, breakup = OptimisedBreakup())
    s = System(NoPotential(), U; N = 3, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 3), seed)
    return s, (Displace(0.8), Reshape(4), Permute(4)), (
            ThermodynamicEnergy(s), CentroidVirialEnergy(s), Pressure(s), SpecificHeat(s),
            ParameterDerivative(s, ThermodynamicEnergy(s); parameter = Parameter.Interaction),
        )
end

const INTERACTIONS = let
    helium = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 12, nangle = 8, nsquare = 4)
    helium_sf = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 12, nangle = 8, nsquare = 4, cutoff = CutoffMode.ShiftedForce)
    helium_tail = PairPotentialInteraction(AzizPotential(); rmax = 3.5, ngrid = 12, nangle = 8, nsquare = 4, cutoff = CutoffMode.TailCorrected, tau_factors = (1.0, 2.0))
    core = PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 12, nangle = 8, nsquare = 4)
    primitive = PrimitivePairInteraction(AzizPotential(); rmax = 3.5)
    primitive_sf = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
    primitive_tail = PrimitivePairInteraction(AzizPotential(); rmax = 3.5, cutoff = CutoffMode.TailCorrected)
    aniso_2d = AnisotropicPairInteraction(AnisotropicGaussianPotential(1.5, 0.8, 1.6, 0.0); rmax = 2.5, ngrid = 12, cutoff = CutoffMode.ShiftedForce, tau_factors = (1.0, 2.0))
    aniso_3d = AnisotropicPairInteraction(AnisotropicGaussianPotential(1.5, 1.0, 1.0, 2.0); rmax = 2.5, ngrid = 10, nangle = 6, cutoff = CutoffMode.ShiftedForce)
    r_tab = collect(range(0.0, 4.0; length = 65))
    tab = TabulatedPairPotential(r_tab, [PathIntegralMonteCarlo.pair_potential(AzizPotential(), r) for r in r_tab])
    tab_prim_sf = PrimitivePairInteraction(tab; rmax = 3.5, cutoff = CutoffMode.ShiftedForce)
    (
        (NoInteraction(), 2), (HarmonicInteraction(0.5), 2), (ContactInteraction(1.0; rmax = 1.5, ngrid = 16), 2),
        (LiebLinigerInteraction(2.0), 1), (HardRodInteraction(0), 1), (HardRodInteraction(0.3), 1),
        (InverseSquareInteraction(1.0), 1), (InverseSquareInteraction(1.0), 2), (InverseSquareInteraction(1.0), 3),
        (helium, 2), (helium, 3), (helium_sf, 3), (helium_tail, 3), (core, 1), (core, 2), (core, 3),
        (primitive, 2), (primitive, 3), (primitive_sf, 3), (primitive_tail, 3), (tab_prim_sf, 3),
        (aniso_2d, 2), (aniso_3d, 3),
        (EwaldCoulombInteraction(1.0; tol = 1.0e-8), 3),
        (EwaldCoulombInteraction(1.0; tol = 1.0e-8, breakup = OptimisedBreakup()), 3),
        (EwaldDipolarInteraction(0.5; rcore = 0.3, tol = 1.0e-8), 3),
        (EwaldDipolarInteraction(0.5; tol = 1.0e-8), 3),
        (EwaldDipolarInteraction(0.5; tol = 1.0e-8, breakup = OptimisedBreakup()), 3),
        (ScaledInteraction(HarmonicInteraction(0.5), 0.5), 2), (ScaledInteraction(LiebLinigerInteraction(2.0), 0.5), 1),
        (InteractionSum(ContactInteraction(1.0; rmax = 1.5, ngrid = 16), PrimitivePairInteraction(tab; rmax = 1.0, cutoff = CutoffMode.ShiftedForce)), 2),
    )
end

const WORKLOADS = (;
    trap_N1_M10, pair_N2_M10, lattice_N16_M100, contact_N8_M20, hardcore_N16_M20, free_N4_M16, images_N3_M4, worm_N4_M16, worm_free_N4_M8, worm_contact_N4_M12,
    defaults_N3_M12, takahashi_lattice_N16_M25, quasicrystal_N4_M8, takahashi_worm_contact_N4_M8, takahashi_trap_N2_M8, grand_canonical_N2_M10,
    grand_canonical_lattice_N2_M8, lieb_liniger_N4_M16, lieb_liniger_wind_N4_M16, tonks_N4_M16, hard_rods_N4_M16, calogero_N4_M16, inverse_square_N3_M8,
    helium_N4_M20, helium_trap_N3_M8, primitive_pair_trap_N3_M8, helium_primitive_N64_M50, hard_spheres_N8_M12, ring_lattice_N20_M40, grand_canonical_contact_N4_M10,
    chin_trap_N2_M8, chin_contact_N4_M8, chin_worm_pair_N3_M8, chin_grand_canonical_pair_N2_M8, takahashi_pair_N3_M8, takahashi_worm_pair_N3_M8, takahashi_grand_canonical_pair_N2_M8, oscillator_N1_M8,
    scaled_pair_N2_M10, event_chain_N3_M8, chin_event_chain_N3_M8, delayed_ewald_coulomb_N4_M8, ewald_coulomb_N4_M8, ewald_coulomb_trap_N3_M8, ewald_dipolar_N4_M8, takahashi_ewald_dipolar_N3_M8, chin_ewald_coulomb_worm_N2_M8, contact_box_N256_M20, takahashi_box_N4_M10, chin_box_N3_M8,
    sum_contact_tabulated_N4_M10, sum_takahashi_worm_N3_M8, takahashi_sum_ewald_harmonic_trap_N3_M8, pigs_trap_N2_M9,
    anisotropic_2d_N3_M8, anisotropic_3d_N3_M6, helium_tail_N4_M8,
    slab_ewald_coulomb_N3_M8, optimised_breakup_coulomb_N3_M8,
)

"""A workload after `steps` thermalisation steps."""
function thermalised(build; seed::Integer = 1234, steps::Integer = 20_000)
    s, moves, measurements = build(; seed)
    thermalise!(s, moves; steps)
    return s, moves, measurements
end

"""The sector in which `move` can run alone: Z, unless it acts on an open worm only."""
lone_sector(move) = PathIntegralMonteCarlo.is_applicable(move, Sector.Z) ? Sector.Z : Sector.G

"""A two-rung tempering ladder with an intermediate target state for TimeSeries, reweight, and MBAR checks."""
function reweighting_tempering(; seed::Integer = 1234)
    systems = [
        System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β, cell = Box(Periodic(16.0); dim = 2), seed = seed + i, initial_extent = 2.0)
            for (i, β) in enumerate((0.8, 1.2))
    ]
    mid = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = seed + 10, initial_extent = 2.0)
    t = Tempering(systems, (Displace(1.0), Reshape(3), Permute(3)); seed)
    return t, mid
end
