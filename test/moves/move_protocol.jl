# The move protocol through its public functions: for every move, on systems of every action
# and of a bead-term and a link-action interaction, in both ensembles and in every sector the
# move acts in, a proposal that is rejected leaves the system as it was, and a proposal that is
# accepted is what the driver `attempt!` makes of an accepted attempt from the same generator,
# with the same draws of the generator and the same statistics. A refused plan stages nothing and
# draws no acceptance uniform. The target of `log_ratios` of every proposal of finite weight,
# accepted by force, is the change of `log_weight`, the weight read from the positions and the
# permutation alone, to a relative 10⁻⁹. The public
# `accept!` and `reject!` throw for a plan that is refused or stale. The target of `log_ratios` is
# also checked against a brute-force weight written here, for systems without an interaction.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, Plan, attempt!, propose!, accept!, reject!, log_ratios, is_possible, log_acceptance, check_invariants, worm_state, is_applicable, log_weight

# helium in the primitive approximation of the Aziz potential: bead terms
const BEAD_TERM = PrimitivePairInteraction(AzizPotential(); rmax = 3.5)

function protocol_systems()
    contact = ContactInteraction(1.0; rmax = 1.5, ngrid = 32)
    harmonic = HarmonicInteraction(1.0)
    trap = HarmonicTrap(1.0)
    closed = (; N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), initial_extent = 2.0, seed = 7)
    grand = (; M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), initial_extent = 2.0, seed = 7)
    helium = (; M = 6, β = 0.5, cell = Box(Periodic(7.2); dim = 3), λ = 6.0596, seed = 7)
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
    Displace(1.0), MultiTryDisplace(1.0; trials = 3), Reshape(4), Permute(4), Wind(),
    DelayedAcceptance(Displace(1.0), CoarseSliceScreen(2)),
    OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4),
)

snapshot(s) = (copy(positions(s)), copy(permutation(s)), sector(s), nparticles(s), worm_state(s))

# the bytes of the configuration and the generator of `s`
function state_bytes(s)
    io = IOBuffer()
    write_state(io, s)
    return take!(io)
end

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
        accepted = rejected = trials = forced = 0
        # at least 20 attempts, and on to the first of each decision for a move that mostly decides one way
        while trials < 20 || (accepted == 0 || rejected == 0) && trials < 400
            trials += 1
            advance_to!(s, mixture, target)
            sector(s) == target || continue
            before = snapshot(s)
            # reject: the configuration and every cache are as they were, and no draw is made
            plan = propose!(move, s, Solo(s))
            @test plan isa Plan
            if is_possible(plan)
                ratios = log_ratios(move, s, plan)
                @test !isnan(ratios.target + ratios.proposal)
                @test ratios.target + ratios.proposal ≈ log_acceptance(plan) atol = 1.0e-9
                drawn = state_bytes(s)
                reject!(move, s, plan)
                @test state_bytes(s) == drawn
            else
                @test_throws ArgumentError log_ratios(move, s, plan)
                @test_throws ArgumentError log_acceptance(plan)
                @test_throws ArgumentError reject!(move, s, plan)
                @test_throws ArgumentError accept!(move, s, plan)
            end
            @test snapshot(s) == before
            @test check_invariants(s)
            # the target of the log ratio is the change of the sampled weight, read by `log_weight` from the
            # positions and the permutation alone (every pair sum of a three-particle exchange included), for
            # every proposal of finite weight, accepted by force whatever the driver would decide
            s3 = deepcopy(s)
            plan = propose!(move, s3, Solo(s3))
            if is_possible(plan) && isfinite(log_ratios(move, s3, plan).target)
                logw = log_ratios(move, s3, plan).target
                lw0 = log_weight(s3; sector_weight = 0.3)
                accept!(move, s3, plan)
                @test logw ≈ log_weight(s3; sector_weight = 0.3) - lw0 atol = 1.0e-9 * max(1.0, abs(lw0)) rtol = 1.0e-9
                @test check_invariants(s3)
                forced += 1
            elseif is_possible(plan)
                reject!(move, s3, plan)
            end
            # accept: what the driver makes of an accepted attempt from the same generator state
            s1, s2 = deepcopy(s), deepcopy(s)
            decision = attempt!(move, s2, Solo(s2))
            plan = propose!(move, s1, Solo(s1))
            if is_possible(plan)
                decision ? accept!(move, s1, plan) : reject!(move, s1, plan)
                # the driver drew one acceptance uniform more than the two public calls
                @test state_bytes(s1) != state_bytes(s2)
            else
                @test !decision
                # a refused plan consumes no uniform: the driver ends in the state of `propose!`
                @test state_bytes(s1) == state_bytes(s2)
            end
            @test snapshot(s1) == snapshot(s2)
            @test check_invariants(s1) && check_invariants(s2)
            accepted += decision
            rejected += !decision
        end
        @testset "$(nameof(typeof(move))) in $target" begin
            # Winding across a wide confining trap or dense 3D helium box has exponentially tiny
            # weight; Wind acceptance is tested on 1D rings in test/moves/wind.jl, while forced
            # acceptance checks log_ratios against log_weight on every system here.
            if !(move isa Wind)
                @test accepted > 0
            end
            @test rejected > 0
            @test forced > 0
        end
    end
end


# The statistics are those of the driver: every attempt of `step!` is recorded, refusals included.
@testset "attempts are recorded: $label" for (label, s) in protocol_systems()
    mixture = (Displace(1.0), Reshape(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    thermalise!(s, mixture; steps = 100)
    for move in protocol_moves(), target in (Sector.Z, Sector.G)
        is_applicable(move, target) || continue
        advance_to!(s, mixture, target)
        sector(s) == target || continue
        t = deepcopy(s)
        measure!(t, (move,), (); steps = 5)
        @testset "$(nameof(typeof(move))) in $target" begin
            @test attempts(move) > 0
            @test 0 <= acceptance_rate(move) <= 1
        end
    end
end

# The misuse of the public calls throws and leaves the system as it was. A second `propose!`
# before the first is finished is itself forbidden, so the system of that case is not used again.
function possible_plan!(move, s)
    plan = propose!(move, s, Solo(s))
    while !is_possible(plan)
        plan = propose!(move, s, Solo(s))
    end
    return plan
end

@testset "accept! of a proposal of weight zero throws and leaves the plan to reject!" begin
    s = System(NoPotential(), HardRodInteraction(0.8); N = 4, M = 16, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 7)
    move = Displace(2.0)
    found = false
    for _ in 1:200
        plan = propose!(move, s, Solo(s))
        is_possible(plan) || continue
        if log_acceptance(plan) == -Inf
            before = snapshot(s)
            @test_throws "weight zero" accept!(move, s, plan)
            reject!(move, s, plan)
            @test snapshot(s) == before
            found = true
            break
        end
        reject!(move, s, plan)
    end
    @test found
    @test check_invariants(s)
end

@testset "accept! and reject! of a plan that is stale or spent throw" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), initial_extent = 2.0, seed = 7)
    thermalise!(s, (Displace(1.0), Reshape(4)); steps = 50)
    for move in (Displace(1.0), MultiTryDisplace(1.0; trials = 3), Reshape(4), Permute(4), Wind(), DelayedAcceptance(Displace(1.0), CoarseSliceScreen(2)))
        # a plan that another proposal has followed
        t = deepcopy(s)
        plan = possible_plan!(move, t)
        propose!(move, t, Solo(t))
        before = snapshot(t)
        @test_throws ArgumentError accept!(move, t, plan)
        @test_throws ArgumentError reject!(move, t, plan)
        @test_throws ArgumentError log_ratios(move, t, plan)
        @test snapshot(t) == before
        # a plan that was rejected is spent, by either call
        t = deepcopy(s)
        plan = possible_plan!(move, t)
        reject!(move, t, plan)
        @test_throws ArgumentError accept!(move, t, plan)
        @test_throws ArgumentError reject!(move, t, plan)
        @test_throws ArgumentError log_ratios(move, t, plan)
        @test check_invariants(t)
        # and so is a plan that was accepted
        t = deepcopy(s)
        plan = possible_plan!(move, t)
        accept!(move, t, plan)
        after = snapshot(t)
        @test_throws ArgumentError accept!(move, t, plan)
        @test_throws ArgumentError reject!(move, t, plan)
        @test snapshot(t) == after
        @test check_invariants(t)
        # the driver finishes its own plans
        @test attempt!(move, t, Solo(t)) isa Bool
        @test check_invariants(t)
    end
end

# The brute-force weight of a configuration of free or trapped bosons in the primitive
# approximation, from the positions, the permutation and the worm alone: every present link has
# the torus density of a free link, every present bead the potential, βμN with the chemical
# potential of the grand-canonical ensemble, and an open worm the constant w (4πλm̄τ)^(-d/2)/(N M m̄)
# of the sector weight w of the move that opened it, with m̄ its largest gap.
function brute_log_weight(s, V, L, μ, w)
    x, next = positions(s), permutation(s)
    n, M, d, τ, λ = nparticles(s), nslices(s), size(x, 1), timestep(s), 0.5
    link, bead = trues(M, n), trues(M, n)
    if sector(s) == Sector.G
        p, j = worm_head(s)
        for k in 0:(worm_gap(s) - 1)
            link[j, p] = false
            k > 0 && (bead[j, p] = false)
            p, j = j < M ? (p, j + 1) : (next[p], 1)
        end
    end
    logw = 0.0
    for p in 1:n, j in 1:M
        p′, j′ = j < M ? (p, j + 1) : (next[p], 1)
        if link[j, p]
            for a in 1:d
                Δ = x[a, j′, p′] - x[a, j, p]
                logw += log(sum(exp(-(Δ + k * L)^2 / (4λ * τ)) for k in -3:3) / sqrt(4π * λ * τ))
            end
        end
        bead[j, p] && (logw -= τ * V(view(x, :, j, p)))
    end
    logw += μ * M * τ * n
    if sector(s) == Sector.G
        mbar = worm_state(s).limit
        logw += log(w) - 0.5 * d * log(4π * λ * mbar * τ) - log(n * M * mbar)
    end
    return logw
end

@testset "log_ratios target is the brute-force weight ratio: $label" for (label, s, V, L, μ) in (
        ("free, small box", System(NoPotential(); N = 3, M = 8, β = 2.0, cell = Box(Periodic(2.0); dim = 2), initial_extent = 1.0, seed = 3), x -> 0.0, 2.0, 0.0),
        ("free, small box, grand canonical", System(NoPotential(); N = 2, M = 8, β = 2.0, cell = Box(Periodic(2.0); dim = 2), initial_extent = 1.0, seed = 4, ensemble = GrandCanonical(1.0; capacity = 6)), x -> 0.0, 2.0, 1.0),
        ("trap", System(HarmonicTrap(1.0); N = 3, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), initial_extent = 2.0, seed = 5), x -> 0.5 * sum(abs2, x), 16.0, 0.0),
        ("trap, grand canonical", System(HarmonicTrap(1.0); N = 2, M = 8, β = 2.0, cell = Box(Periodic(16.0); dim = 2), initial_extent = 2.0, seed = 6, ensemble = GrandCanonical(1.0; capacity = 6)), x -> 0.5 * sum(abs2, x), 16.0, 1.0),
    )
    mixture = (Displace(0.5), Reshape(4), Permute(4), OpenClose(4; sector_weight = 0.3), AdvanceRecede(3), Swap(4))
    thermalise!(s, mixture; steps = 200)
    for move in protocol_moves(), target in (Sector.Z, Sector.G)
        is_applicable(move, target) || continue
        w = move isa OpenClose ? sector_weight(move) : 0.3
        checked = trials = 0
        while checked < 15 && trials < 300
            trials += 1
            measure!(s, mixture, (); steps = 3)
            to_sector!(s, mixture, target)
            sector(s) == target || continue
            t = deepcopy(s)
            plan = propose!(move, t, Solo(t))
            is_possible(plan) || continue
            ratios = log_ratios(move, t, plan)
            lw0 = brute_log_weight(t, V, L, μ, w)
            accept!(move, t, plan)
            lw1 = brute_log_weight(t, V, L, μ, w)
            isfinite(lw1 - lw0) || continue
            @test ratios.target ≈ lw1 - lw0 atol = 1.0e-8 rtol = 1.0e-8
            checked += 1
        end
        @testset "$(nameof(typeof(move))) in $target" begin
            @test checked > 0
        end
    end
end
