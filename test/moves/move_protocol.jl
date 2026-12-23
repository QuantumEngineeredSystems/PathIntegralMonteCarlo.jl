# The move protocol through its public functions: for every move, on systems of every action
# and of a bead-term and a link-action interaction, in both ensembles and in every sector the
# move acts in, a proposal that is rejected leaves the system as it was, and a proposal that is
# accepted is what the driver `attempt!` makes of an accepted attempt from the same generator.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, Plan, attempt!, propose!, accept!, reject!, log_ratios, check_invariants, worm_state, is_applicable

# helium in the primitive approximation of the Aziz potential: bead terms
const BEAD_TERM = PrimitivePairInteraction(AzizPotential(); rmax = 3.5)

function protocol_systems()
    contact = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
    harmonic = HarmonicInteraction(1.0)
    trap = HarmonicTrap(1.0)
    closed = (; N = 3, M = 8, β = 2.0, L = 16.0, initial_extent = 2.0, seed = 7)
    grand = (; M = 8, β = 2.0, L = 16.0, initial_extent = 2.0, seed = 7)
    helium = (; M = 6, β = 0.5, L = 7.2, dim = 3, λ = 6.0596, seed = 7)
    return (
        "harmonic pair, Primitive" => System(trap, harmonic; closed...),
        "harmonic pair, Chin" => System(trap, harmonic; closed..., action = Chin(; α = 0.3)),
        "contact, TakahashiImada" => System(trap, contact; closed..., action = TakahashiImada()),
        "bead terms, Primitive" => System(NoPotential(), BEAD_TERM; N = 3, helium...),
        "no interaction, Primitive" => System(trap; closed...),
        "harmonic pair, grand canonical" => System(trap, harmonic; N = 2, grand..., ensemble = GrandCanonical(1.0; capacity = 6)),
        "contact, TakahashiImada, grand canonical" => System(trap, contact; N = 2, grand..., action = TakahashiImada(), ensemble = GrandCanonical(1.0; capacity = 6)),
        "bead terms, grand canonical" => System(NoPotential(), BEAD_TERM; N = 2, helium..., ensemble = GrandCanonical(1.0; capacity = 6)),
    )
end

protocol_moves() = (
    Displace(1.0), MultiTryDisplace(1.0; trials = 3), Reshape(4), Permute(4),
    OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4),
)

snapshot(s) = (copy(positions(s)), copy(permutation(s)), sector(s), nparticles(s), worm_state(s))

# A configuration of `s` in `target`, away from the previous one.
function advance_to!(s, mixture, target)
    measure!(s, mixture, (); steps = 6)
    to_sector!(s, mixture, target)
    return s
end

@testset "propose! then reject! restores, propose! then accept! is attempt!: $label" for (label, s) in protocol_systems()
    mixture = (Displace(1.0), Reshape(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    thermalise!(s, mixture; steps = 200)
    for move in protocol_moves(), target in (Sector.Z, Sector.G)
        is_applicable(move, target) || continue
        accepted = rejected = trials = 0
        # at least 20 attempts, and on to the first of each decision for a move that mostly decides one way
        while trials < 20 || (accepted == 0 || rejected == 0) && trials < 400
            trials += 1
            advance_to!(s, mixture, target)
            sector(s) == target || continue
            before = snapshot(s)
            # reject: the configuration and every cache are as they were
            plan = propose!(move, s, Solo())
            @test plan isa Plan
            ratios = log_ratios(move, s, plan)
            @test (isnan(ratios.target) && isnan(ratios.proposal)) || !isnan(ratios.target + ratios.proposal)
            reject!(move, s, plan)
            @test snapshot(s) == before
            @test check_invariants(s)
            # accept: what the driver makes of an accepted attempt from the same generator state
            s1, s2 = deepcopy(s), deepcopy(s)
            decision = attempt!(move, s2, Solo())
            plan = propose!(move, s1, Solo())
            decision ? accept!(move, s1, plan) : reject!(move, s1, plan)
            @test snapshot(s1) == snapshot(s2)
            @test check_invariants(s1) && check_invariants(s2)
            accepted += decision
            rejected += !decision
        end
        @testset "$(nameof(typeof(move))) in $target" begin
            @test accepted > 0
            @test rejected > 0
        end
    end
end
