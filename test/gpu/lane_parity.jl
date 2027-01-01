# A move written once against the lane primitives (docs/architecture/decisions/0136-lane-primitives.md)
# adds its sums in one order for every number of lanes, one lane being the kernel of a chain on the
# host context. Hence the chains of the host and of a workgroup agree to the bit, not only in their
# energies: for the split into items below and above 64 terms, with and without the pair cache,
# and for every kind of system whose links or beads the lanes evaluate differently.
using PathIntegralMonteCarlo, Test, KernelAbstractions
using PathIntegralMonteCarlo: AdaptiveTail, CellPath, ChainLast, HostLoop, check_invariants, prepare_interaction, spilled_worldlines, worm_state

const CONTACT = ContactInteraction(0.5; rmax = 1.2, ngrid = 16)
const SOFT = let r = collect(range(0.0, 1.4; length = 32))
    PrimitivePairInteraction(TabulatedPairPotential(r, 1.5 .* exp.(-2.0 .* r .^ 2)); rmax = 1.2, cutoff = CutoffMode.ShiftedForce)
end
const HARD = prepare_interaction(PairPotentialInteraction(HardCorePotential(0.3); rmax = 1.5, ngrid = 30, nangle = 10, nsquare = 8), 2, 0.25, 0.5)
const TORUS = Box(Periodic(16.0); dim = 2)

canonical(slices) = (Displace(0.8), Reshape(slices; weight = 4.0), Permute(4; weight = 6.0, cutoff = 6.0))
worm(m) = (Displace(0.8), Reshape(4; weight = 2.0), OpenClose(6; sector_weight = 0.3), AdvanceRecede(3), Swap(m; weight = 6.0, cutoff = 6.0))
trapped(U; V = HarmonicTrap(1.0), cell = TORUS, β = 1.0, kw...) = System(V, U; β, cell, seed = 81, initial_extent = 2.0, kw...)
const AXES_SUM = PotentialSum(HarmonicTrap(1.0, 0.5), StandingWaves([0.8 => [π / 2, π / 2]]))
const STRIP_SUM = PotentialSum(HarmonicTrap(0.0, 1.0), StandingWaves([0.8 => [π / 3, 0.0]]))
free(U; kw...) = System(NoPotential(), U; β = 1.0, seed = 82, kw...)

# name, lanes, system, moves
const CASES = (
    ("cached, up to 64 items", (1, 2, 4), () -> trapped(HarmonicInteraction(1.5); N = 8, M = 8, cache_pairs = true), canonical(4)),
    ("cached, more than 64 items", (8,), () -> trapped(HarmonicInteraction(0.5); N = 24, M = 12, cache_pairs = true), canonical(10)),
    ("rectangular cell, no cache", (4,), () -> free(CONTACT; N = 12, M = 8, cell = Box(Periodic(6.0), Periodic(9.0)), cache_pairs = false), canonical(5)),
    ("bead terms", (4,), () -> free(SOFT; N = 16, M = 8, cell = Box(Periodic(5.0), Periodic(6.0), Periodic(4.0)), cache_pairs = true), canonical(5)),
    ("coupled forces in a sum of potentials", (4,), () -> trapped(HarmonicInteraction(1.0); V = AXES_SUM, N = 4, M = 8, action = TakahashiImada()), canonical(5)),
    (
        "worm in a mixed open and periodic cell", (4,), () -> trapped(CONTACT; N = 6, M = 8, cell = Box(Open(), Periodic(5.0)), cache_pairs = true),
        worm(4),
    ),
    (
        "grand-canonical worm in a sum of potentials on a strip", (4,),
        () -> trapped(CONTACT; V = STRIP_SUM, N = 6, M = 8, cell = Box(Periodic(6.0), Open()), ensemble = GrandCanonical(2.0; capacity = 16)),
        worm(4),
    ),
    (
        "worm with partners from the cells", (4,), () -> free(CONTACT; N = 16, M = 8, λ = 2.0, cell = Box(Periodic(9.0); dim = 2), cache_pairs = false, cell_path = CellPath.Cells),
        worm(3),
    ),
)

# The sector changes of the worm moves, which change the state that every lane reads at the start of a step.
sectors(; tail...) = (Displace(0.8), OpenClose(6; sector_weight = 0.3, weight = 3.0, tail...), AdvanceRecede(3; weight = 3.0))
const SECTOR_CASES = (
    (
        "grand canonical, cached, adaptive tail",
        () -> trapped(HarmonicInteraction(0.5); N = 2, M = 8, cache_pairs = true, ensemble = GrandCanonical(1.0; capacity = 8)),
        sectors(; tail = AdaptiveTail(2; nbins = 16)),
    ),
    (
        "grand canonical, partners from the cells",
        () -> free(CONTACT; N = 8, M = 8, cell = Box(Periodic(14.0); dim = 2), cache_pairs = false, cell_path = CellPath.Cells, ensemble = GrandCanonical(0.5; capacity = 16)),
        sectors(),
    ),
    (
        "grand canonical, bead terms",
        () -> free(SOFT; N = 4, M = 6, cell = Box(Periodic(5.0); dim = 3), cache_pairs = false, ensemble = GrandCanonical(0.5; capacity = 8)),
        sectors(),
    ),
    (
        "grand canonical, coupled forces",
        () -> trapped(HarmonicInteraction(1.0); N = 2, M = 8, action = TakahashiImada(), ensemble = GrandCanonical(1.0; capacity = 6)),
        sectors(),
    ),
    ("no interaction", () -> trapped(NoInteraction(); N = 2, M = 8, ensemble = GrandCanonical(0.5; capacity = 6)), sectors()),
    ("hard rods", () -> free(HardRodInteraction(0.6); N = 4, M = 10, cell = Box(Periodic(4.5); dim = 1), cache_pairs = false), sectors()),
)

same_chain(a, b) = nparticles(a) == nparticles(b) && worm_state(a) == worm_state(b) &&
    positions(a) == positions(b) && permutation(a) == permutation(b)

@testset "Host and lanes take the same chain: $name" for (name, widths, build, moves) in CASES
    host = KernelEx(HostLoop(); layout = ChainLast())
    r_h = Replicas(build(), deepcopy(moves); count = 3, executor = host)
    thermalise!(r_h; steps = 300, executor = host)
    @test any(c -> permutation(r_h[c]) != 1:nparticles(r_h[c]), 1:3)   # some exchange was accepted
    for lanes in widths
        ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = lanes)
        r_w = Replicas(build(), deepcopy(moves); count = 3, executor = ex)
        thermalise!(r_w; steps = 300, executor = ex)
        @test all(c -> same_chain(r_h[c], r_w[c]), 1:3)
        @test check_invariants(r_w)
    end
end

@testset "Host and lanes take the same chain through the sectors: $name" for (name, build, moves) in SECTOR_CASES
    host = KernelEx(HostLoop(); layout = ChainLast())
    ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    r_h = Replicas(build(), deepcopy(moves); count = 3, executor = host)
    r_w = Replicas(build(), deepcopy(moves); count = 3, executor = ex)
    agree = opened = 0
    for _ in 1:10
        thermalise!(r_h; steps = 40, executor = host)
        thermalise!(r_w; steps = 40, executor = ex)
        agree += all(c -> same_chain(r_h[c], r_w[c]), 1:3)
        opened += count(c -> worm_state(r_w[c]).gap > 0, 1:3)
    end
    @test agree == 10
    @test 0 < opened < 30   # the worm opened and closed
    @test check_invariants(r_w)
end

# Hard cores refuse windows with a weight of zero, and two pinned slots per cell (mean occupancy
# 0.8) spill worldlines, so that the near lists come from the cells and from the scan.
@testset "Host and lanes take the same chain: hard cores with spilled worldlines" begin
    build() = free(HARD; N = 30, M = 4, cell = Box(Periodic(9.0); dim = 2), cache_pairs = false, cell_slots = 2, cell_path = CellPath.Cells)
    host = KernelEx(HostLoop(); layout = ChainLast())
    ex = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    moves = (Displace(0.8; weight = 2), Reshape(3; weight = 4), Permute(3; weight = 4, cutoff = 2.0))
    r_h = Replicas(build(), deepcopy(moves); count = 3, executor = host)
    r_w = Replicas(build(), deepcopy(moves); count = 3, executor = ex)
    spilled = agree = 0
    for _ in 1:20
        thermalise!(r_h; steps = 50, executor = host)
        thermalise!(r_w; steps = 50, executor = ex)
        agree += all(c -> same_chain(r_h[c], r_w[c]), 1:3)
        spilled += count(c -> spilled_worldlines(r_w[c]) > 0, 1:3)
    end
    @test agree == 20
    @test spilled > 0
    @test check_invariants(r_w)
end
