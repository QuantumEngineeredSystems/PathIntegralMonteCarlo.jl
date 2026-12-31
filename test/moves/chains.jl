# Chains side by side (docs/derivations.md §24, ADR 0087): the counter-based streams, the executor
# KernelEx on the host loop, independence of the storage layout, resumption, and the energy of a
# batch against the exact finite-M value with shared and with own choices, and the Chin energy
# of the workgroup kernel on the KernelAbstractions CPU backend against the host loop.
# pocl-kernels
using PathIntegralMonteCarlo, Test, Random, KernelAbstractions
using PathIntegralMonteCarlo: pool!, copy_configuration!, ChainFirst, ChainLast, HostLoop, PhiloxStream, CellStream, philox4x32, uniform, normal, metropolis, query_paths, check_invariants
using PathIntegralMonteCarlo: draw_uniform, draw_uniform2, draw_normal, draw_normal2, draw_image, draw_metropolis, generator, replica_moves, BinningAccumulator
include(joinpath(@__DIR__, "..", "helpers", "references.jl"))

# A log-ratio that is zero in exact arithmetic comes out as rounding noise of either sign, and
# the sign differs between the host and a device (4.0e-18 against -2.4e-17 on the step that
# parted two executors). The stream after the test must not depend on it.
@testset "The acceptance test takes one uniform whatever the log-ratio" begin
    for logratio in (4.0e-18, -2.4e-17, 0.0, 1.0, -1.0, Inf, -Inf, NaN)
        a, b = Xoshiro(7), Xoshiro(7)
        metropolis(a, logratio)
        uniform(b)
        @test uniform(a) == uniform(b)
    end
    @test metropolis(Xoshiro(7), Inf) && metropolis(Xoshiro(7), 4.0e-18)
    @test !metropolis(Xoshiro(7), -Inf) && !metropolis(Xoshiro(7), NaN)
    u = uniform(Xoshiro(7))
    @test metropolis(Xoshiro(7), log(u) + 1.0e-9) && !metropolis(Xoshiro(7), log(u) - 1.0e-9)
end

@testset "Philox4x32-10 known-answer vectors of Random123" begin
    z = 0x00000000
    @test philox4x32((z, z, z, z), (z, z)) == (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8)
    f = 0xffffffff
    @test philox4x32((f, f, f, f), (f, f)) == (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd)
    @test philox4x32((0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344), (0xa4093822, 0x299f31d0)) ==
        (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1)
end

@testset "a stream resumes from its counter" begin
    a = PhiloxStream(0x1234, UInt64(7), Ref(UInt64(0)))
    first_draws = [rand(a) for _ in 1:5]
    later = [rand(a, UInt64) for _ in 1:3]
    b = PhiloxStream(0x1234, UInt64(7), Ref(UInt64(5)))
    @test [rand(b, UInt64) for _ in 1:3] == later
    @test all(x -> 0 <= x < 1, first_draws)
    # another label or key is another stream
    @test rand(PhiloxStream(0x1234, UInt64(8), Ref(UInt64(5))), UInt64) != later[1]
    @test rand(PhiloxStream(0x1235, UInt64(7), Ref(UInt64(5))), UInt64) != later[1]
end

@testset "uniform and normal deviates" begin
    r = PhiloxStream(0x99, UInt64(1), Ref(UInt64(0)))
    n = 200_000
    u = [rand(r) for _ in 1:n]
    x = [randn(r) for _ in 1:n]
    @test abs(sum(u) / n - 0.5) < 5 * sqrt(1 / 12 / n)
    @test abs(sum(x) / n) < 5 / sqrt(n)
    @test abs(sum(abs2, x) / n - 1) < 5 * sqrt(2 / n)
    @test abs(sum(y -> y^4, x) / n - 3) < 5 * sqrt(96 / n)
    # Tail beyond the ziggurat cutoff (ZIG_R ≈ 3.654): expected prob ≈ 2.58e-4 (~52 in 200k)
    ntail = count(y -> abs(y) > 3.6541528853610092, x)
    @test 20 <= ntail <= 100
    @test all(i -> 1 <= rand(r, 1:3) <= 3, 1:100)
end

# A cell stream and a stream with a counter cell run the same draws: with the counter below 2^32
# the words of the block of the latter are (n, 0, stream_lo, stream_hi), those of the former
# (counter, c1, sweep, c3).
function twin_streams()
    ctr = Ref(UInt64(0))
    p = PhiloxStream(0x00000000deadbeef, 0x0000000700000005, ctr)
    c = CellStream((0xdeadbeef, 0x00000000), 0x00000000, 0x00000005, 0x00000007, 0x00000000)
    return p, ctr, c
end

@testset "a CellStream draws what a PhiloxStream draws" begin
    p, ctr, c = twin_streams()
    @test isbitstype(typeof(c))
    for _ in 1:2000
        u, c = draw_uniform(c)
        @test u == uniform(p)
        z, c = draw_normal(c)
        @test z == normal(p)
        k, c = draw_image(c, 0.3, 4.0, 0.9)
        @test k == first(draw_image(p, 0.3, 4.0, 0.9))
        a, c = draw_metropolis(c, -0.4)
        @test a == metropolis(p, -0.4)
    end
    # the streams stand at the same block
    @test first(draw_uniform(c)) == uniform(p)

    # the wedge and the tail of the ziggurat, reached on both streams: a normal that takes more
    # than one block was rejected in the wedge or the tail, and one beyond ZIG_R is a tail deviate
    p, ctr, c = twin_streams()
    ndraw, nblocks_extra, ntail = 200_000, 0, 0
    for _ in 1:ndraw
        before = ctr[]
        zp = normal(p)
        nblocks_extra += Int(ctr[] - before) - 1
        z, c = draw_normal(c)
        @test z == zp
        ntail += abs(z) > 3.6541528853610092
    end
    @test nblocks_extra > 1000
    @test ntail > 30
    @test first(draw_uniform(c)) == uniform(p)
end

# A stream that is a value must not be dropped: a draw through a function that returns only the
# value would repeat itself, so those functions do not exist for it.
@testset "a CellStream has no draw that drops its successor" begin
    c = CellStream((0x01, 0x02), 0x03, 0x04, 0x05, 0x00)
    @test_throws MethodError uniform(c)
    @test_throws MethodError normal(c)
    @test_throws MethodError metropolis(c, -0.5)
    @test_throws MethodError rand(c)
    @test_throws MethodError randn(c)
    @test_throws MethodError rand(c, UInt64)
    @test !(c isa AbstractRNG)
end

@testset "uniform and normal are rand and randn of a standard-library generator" begin
    a, b = Xoshiro(3), Xoshiro(3)
    @test [uniform(a) for _ in 1:10] == [rand(b) for _ in 1:10]
    @test [normal(a) for _ in 1:10] == [randn(b) for _ in 1:10]
    a2, b2 = Xoshiro(4), Xoshiro(4)
    for _ in 1:10
        u1, u2, _ = draw_uniform2(a2)
        @test (u1, u2) == (rand(b2), rand(b2))
        z1, z2, _ = draw_normal2(a2)
        @test (z1, z2) == (randn(b2), randn(b2))
    end
end

@testset "full-block paired draws on PhiloxStream and CellStream" begin
    # Exact bit-for-bit agreement between PhiloxStream and CellStream, including wedge/tail fallbacks.
    p, ctr, c = twin_streams()
    n_u = 10_000
    su1 = su2 = scov_u = 0.0
    for _ in 1:n_u
        before = ctr[]
        u1p, u2p, p = draw_uniform2(p)
        @test ctr[] == before + 1
        u1c, u2c, c = draw_uniform2(c)
        @test u1c == u1p && u2c == u2p
        @test 0.0 <= u1p < 1.0 && 0.0 <= u2p < 1.0
        su1 += u1p
        su2 += u2p
        scov_u += (u1p - 0.5) * (u2p - 0.5)
    end
    @test abs(su1 / n_u - 0.5) < 5 * sqrt(1 / 12 / n_u)
    @test abs(su2 / n_u - 0.5) < 5 * sqrt(1 / 12 / n_u)
    @test abs(scov_u / n_u) < 5 / (12 * sqrt(n_u))

    n_z = 100_000
    sz1 = sz2 = sz1_2 = sz2_2 = sz1_4 = sz2_4 = scov_z = 0.0
    n_fast = n_extra = n_tail = 0
    for _ in 1:n_z
        before = ctr[]
        z1p, z2p, p = draw_normal2(p)
        used = Int(ctr[] - before)
        n_fast += used == 1
        n_extra += used - 1
        z1c, z2c, c = draw_normal2(c)
        @test z1c == z1p && z2c == z2p
        sz1 += z1p; sz2 += z2p
        sz1_2 += z1p * z1p; sz2_2 += z2p * z2p
        sz1_4 += z1p^4; sz2_4 += z2p^4
        scov_z += z1p * z2p
        n_tail += (abs(z1p) > 3.6541528853610092) + (abs(z2p) > 3.6541528853610092)
    end
    @test n_fast > 0.97 * n_z
    @test n_extra > 1000
    @test 20 <= n_tail <= 100
    @test abs(sz1 / n_z) < 5 / sqrt(n_z)
    @test abs(sz2 / n_z) < 5 / sqrt(n_z)
    @test abs(sz1_2 / n_z - 1.0) < 5 * sqrt(2 / n_z)
    @test abs(sz2_2 / n_z - 1.0) < 5 * sqrt(2 / n_z)
    @test abs(sz1_4 / n_z - 3.0) < 5 * sqrt(96 / n_z)
    @test abs(sz2_4 / n_z - 3.0) < 5 * sqrt(96 / n_z)
    @test abs(scov_z / n_z) < 5 / sqrt(n_z)
    # Streams remain synchronised after paired draws.
    @test first(draw_uniform(c)) == uniform(p)
end

pair_system(seed) = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, initial_extent = 2.0)

moves_of_pair() = (Displace(1.0), Reshape(5), Permute(5))
function run(s, moves, thermalise, measure; count, layout = ChainLast(), shared_choices = true)
    ex = KernelEx(HostLoop(); layout, shared_choices)
    r = Replicas(s, moves; count, executor = ex)
    thermalise!(r; steps = thermalise, executor = ex)
    o = (ThermodynamicEnergy(s),)
    foreach(n -> measure!(r, o; steps = n, executor = ex), measure)
    return o[1]
end

@testset "the replicas of a batch are different chains" begin
    s = pair_system(5)
    o = run(s, moves_of_pair(), 3_000, (3_000,); count = 6)
    @test sample_count(o) == 6 * 300
    @test replica_error(o) > 0
end

@testset "the storage layout does not change the chains" begin
    s = pair_system(6)
    a = run(s, moves_of_pair(), 2_000, (2_000,); count = 5, layout = ChainLast())
    b = run(s, moves_of_pair(), 2_000, (2_000,); count = 5, layout = ChainFirst())
    @test estimate(a) == estimate(b)
    @test replica_error(a) == replica_error(b)
end

@testset "measuring in two calls is one call" begin
    s = pair_system(8)
    moves = (Displace(1.0), Reshape(5))
    ex = KernelEx(HostLoop())
    one, two = Replicas(s, moves; count = 3, executor = ex), Replicas(s, moves; count = 3, executor = ex)
    thermalise!(one; steps = 1_000, executor = ex)
    thermalise!(two; steps = 400, executor = ex)
    thermalise!(two; steps = 600, executor = ex)
    # a call starts new streams, so two calls are not one call; the samples of both are
    # of the same distribution
    o1, o2 = (ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)
    measure!(one, o1; steps = 2_000, executor = ex)
    measure!(two, o2; steps = 1_200, executor = ex)
    measure!(two, o2; steps = 800, executor = ex)
    @test sample_count(o1[1]) == sample_count(o2[1])
    e1, e2 = estimate(o1[1]), estimate(o2[1])
    @test abs(e1.mean - e2.mean) < 5 * hypot(e1.error, e2.error)
end

# A chain is a replica of the batch, and a second call goes on with it: the observables hold the blocking
# hierarchy of each chain, which the next batch starts from. A call starts new streams, so what is checked is the
# bookkeeping, that every chain of every call is in its place: the samples of both calls, in the chains of the replicas.
@testset "the calls of measure! on a batch go on with the same chains" begin
    function calls_on(executor, calls; count = 6)
        s = pair_system(9)
        moves = (Displace(1.0), Reshape(5))
        r = Replicas(s, moves; count, executor)
        thermalise!(r; steps = 1_000, executor)
        o = (ThermodynamicEnergy(s),)
        foreach(steps -> measure!(r, o; steps, executor), calls)
        return o
    end
    for (label, executor) in (
            ("one device", KernelEx(HostLoop())),
            ("two devices (host shards of 3)", KernelEx(HostLoop(), _ -> nothing, [1, 2])),
            ("three devices (host shards of 2)", KernelEx(HostLoop(), _ -> nothing, [1, 2, 3])),
        )
        o = calls_on(executor, (3_000, 3_000, 3_000))
        @test sample_count(o[1]) == 6 * 900
        e = estimate(o[1])
        @test replica_error(o[1]) > 0
        # the six chains of nine hundred samples: one more call of the same length adds six chains' worth
        more = calls_on(executor, (3_000, 3_000, 3_000, 3_000))
        @test sample_count(more[1]) == 6 * 1200
        # the chain of the stream of replica i starts with 100 i samples: a batch that starts a chain from another, or
        # stores it back to another, changes the total
        s = pair_system(10)
        moves = (Displace(1.0), Reshape(5))
        o = (ThermodynamicEnergy(s),)
        for i in 1:6
            one = Replicas(s, moves; count = 1, offset = i - 1, executor = SerialEx())
            pre = (ThermodynamicEnergy(s),)
            measure!(one, pre; steps = 1_000i, executor = SerialEx())
            pool!(o, pre)
        end
        r = Replicas(s, moves; count = 6, executor)
        thermalise!(r; steps = 500, executor)
        measure!(r, o; steps = 3_000, executor)
        @test sample_count(o[1]) == 6 * 300 + 100 * sum(1:6)
        @test replica_error(o[1]) > 0
    end
    # A call starts new streams, so calls split differently sample different trajectories. Frozen chains sample the same
    # ones: six replicas thermalised apart, then measured with a displacement that moves no bead (x + 10⁻³⁰⁰ η rounds to
    # x). A histogram reads every 64th sample of each chain whatever the calls and the devices, and every chain goes on
    # where it stopped: one call and 10 calls of 30 samples, each shorter than the stride, give the same estimates and
    # diagnostics, the histogram up to the order of its additions.
    function frozen(executor, calls)
        s = pair_system(9)
        r = Replicas(s, (Displace(1.0), Reshape(5)); count = 6, executor)
        thermalise!(r; steps = 1_000, executor)
        f = Replicas(s, (Displace(1.0e-300),); count = 6, executor)
        foreach(i -> copy_configuration!(f[i], r[i]), 1:6)
        o = (Density(s; nbins = 8), ThermodynamicEnergy(s))
        foreach(steps -> measure!(f, o; steps, executor), calls)
        return o
    end
    for executor in (KernelEx(HostLoop()), KernelEx(HostLoop(), _ -> nothing, [1, 2]), KernelEx(HostLoop(), _ -> nothing, [1, 2, 3]))
        once, split = frozen(executor, (3_000,)), frozen(executor, ntuple(_ -> 300, 10))
        h, h1 = distribution(split[1]), distribution(once[1])
        @test sample_count(split[1]) == sample_count(once[1]) == 6 * 300 && h.chains == h1.chains == 6
        @test h.mean ≈ h1.mean rtol = 1.0e-12
        @test h.error ≈ h1.error rtol = 1.0e-10
        @test isapprox(h.slow_excess, h1.slow_excess; rtol = 1.0e-10) && h.plateau == h1.plateau
        @test isequal(estimate(split[2]), estimate(once[2]))
        @test maximum(h.error) > 0
    end
end

@testset "energy of a batch, $(shared ? "shared" : "own") choices" for (shared, seed) in ((true, 21), (false, 22))
    s = pair_system(seed)
    o = run(s, (Displace(1.0), Reshape(5)), 10_000, (40_000,); count = 32, shared_choices = shared)
    exact = exact_energy_2(1.0, 10, 2; κ = 2.0, bosons = false)
    e = estimate(o)
    @info "KernelEx, shared choices = $shared" exact e replica_error(o)
    @test agrees(e, exact)
    @test abs(e.mean - exact) < 4 * replica_error(o)
end

# The stream of the choices that do not depend on the configuration (docs/derivations.md §24): while N is
# fixed the chains of a batch take them from the shared stream, so that they move the same particle at the same
# step; when N varies each chain takes them from its own, so that the shared stream gives one draw per step, the
# selection of the move, and the chains select the same move at every step whatever their particle numbers.
@testset "the choices of a batch: shared while N is fixed, the chain's own when it varies" begin
    ex = KernelEx(HostLoop(); shared_choices = true)
    s = System(HarmonicTrap(1.0); N = 6, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 31, initial_extent = 2.0)
    r = Replicas(s, (Displace(0.3),); count = 4, executor = ex)
    shared_moves = 0
    for _ in 1:40
        before = [copy(positions(r[c])) for c in 1:4]
        measure!(r, (); steps = 1, executor = ex)
        moved = [findall(p -> view(positions(r[c]), :, :, p) != view(before[c], :, :, p), 1:6) for c in 1:4]
        accepted = filter(!isempty, moved)
        @test all(==(first(accepted)), accepted)
        shared_moves += length(accepted) > 1
    end
    @test shared_moves > 20
    # the grand-canonical chains: OpenClose, Reshape and Displace act in both sectors, so their attempts count
    # the selections, and AdvanceRecede, which acts in G only, makes the particle numbers differ
    g = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(1.0; capacity = 6), seed = 32, initial_extent = 1.0)
    moves = (OpenClose(4; sector_weight = 0.5), AdvanceRecede(2), Reshape(2), Displace(1.0))
    rg = Replicas(g, moves; count = 4, executor = ex)
    numbers = Set{Vector{Int}}()
    for _ in 1:20
        measure!(rg, (); steps = 100, executor = ex)
        push!(numbers, [nparticles(rg[c]) for c in 1:4])
    end
    @test any(n -> !allequal(n), numbers)
    for k in (1, 3, 4)
        @test allequal(attempts(replica_moves(rg, c)[k]) for c in 1:4)
    end
end

# Permute dominates: its shared start (n₁, j₀) with the partner drawn by each chain
@testset "energy of three bosons, Permute with shared choices" begin
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 12, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 23, initial_extent = 2.0)
    o = run(s, (Displace(1.0), Reshape(4), Permute(4; weight = 10)), 10_000, (40_000,); count = 32)
    exact = pair_bosons(1.0, 12, 2, 3; κ = 1.0)[1]
    e = estimate(o)
    @info "KernelEx, three bosons" exact e replica_error(o)
    @test agrees(e, exact)
    @test abs(e.mean - exact) < 4 * replica_error(o)
end

@testset "TakahashiImada on KernelEx(HostLoop())" begin
    host_ex = KernelEx(HostLoop(); layout = ChainFirst())
    st = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 6, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = TakahashiImada(), seed = 14, initial_extent = 2.0)
    mt = canonical_moves(st)
    rt = Replicas(st, mt; count = 4, executor = host_ex)
    obs_ti = (ThermodynamicEnergy(st), VirialEnergy(st))
    measure!(rt, obs_ti; steps = 200, every = 10, executor = host_ex)
    @test all(o -> sample_count(o) == 4 * 20, obs_ti)
end

# The workgroup kernel (lanes_per_chain > 1) evaluates the link pair-action derivative itself;
# under Chin it carries the slice weights, so the energy agrees with the host loop to rounding.
@testset "Chin energy with a pair potential: workgroup kernel equals the host loop" begin
    build() = System(HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 4, M = 4, β = 1.0, cell = Box(Periodic(14.0); dim = 2), action = Chin(), seed = 208, initial_extent = 1.5, cache_pairs = false)
    energies = map((KernelEx(HostLoop(); layout = ChainLast()), KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4))) do executor
        s = build()
        r = Replicas(s, (Displace(0.8), Reshape(3)); count = 2, executor)
        E = ThermodynamicEnergy(s)
        measure!(r, (E,); steps = 20, every = 5, executor)
        estimate(E).mean
    end
    @test isapprox(energies[1], energies[2]; rtol = 1.0e-12)
end

# The partners of Permute within its cutoff (docs/derivations.md §6.1) on the workgroup kernel:
# lane 1 collects them and the lanes reduce the sums, so the chain is that of the host loop. A
# contact gas in a box of ten cells per side finds them through the cells; the chain at the
# default cutoff is another one, which shows that the restricted set is in use.
@testset "Permute partners within a cutoff: workgroup kernel equals the host loop" begin
    function energy(executor, cutoff)
        s = System(NoPotential(), ContactInteraction(1.0; rmax = 1.5, ngrid = 16); N = 64, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 209, cache_pairs = false, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
        r = Replicas(s, (Displace(0.8), Reshape(3), Permute(2; weight = 4.0, cutoff)); count = 2, executor)
        E = ThermodynamicEnergy(s)
        measure!(r, (E,); steps = 400, every = 10, executor)
        return estimate(E).mean, r
    end
    host = KernelEx(HostLoop(); layout = ChainLast())
    lanes = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    Eh, rh = energy(host, 1.5)
    El, rl = energy(lanes, 1.5)
    @test isapprox(Eh, El; rtol = 1.0e-12)
    @test Eh != energy(host, 6.0)[1]
    # a start with room: the kernels of both executors read the cells (the spills are below)
    for r in (rh, rl), i in 1:length(r)
        q = query_paths(r[i])
        @test q.near.cells > 0 && q.partner.cells > 0
    end
end

# A cell that is full spills its worldline, and the queries scan (ADR 0127): the chains of the
# batch cannot grow their cells, so they scan until the loop places the worldlines again after
# a step, on the host loop and on the workgroup kernel alike. A start crowded into few cells spills the replicas, which the batch
# is built without. The two executors make the same chain through the spill and the next call.
@testset "Spilled cells: the workgroup kernel equals the host loop" begin
    function run_replicas(executor, build)
        s = build()
        r = Replicas(s, (Displace(0.8), Reshape(3), Permute(2; weight = 4.0, cutoff = 1.5)); count = 2, executor)
        E = ThermodynamicEnergy(s)
        measure!(r, (E,); steps = 150, every = 10, executor)
        measure!(r, (E,); steps = 150, every = 10, executor)
        return estimate(E).mean, r
    end
    host = KernelEx(HostLoop(); layout = ChainLast())
    lanes = KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4)
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    pinned() = System(NoPotential(), U; N = 64, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 211, cache_pairs = false, cell_slots = 1, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    crowded() = System(NoPotential(), U; N = 64, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 212, cache_pairs = false, initial_extent = 2.5, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    for build in (pinned, crowded)
        Eh, rh = run_replicas(host, build)
        El, rl = run_replicas(lanes, build)
        @test isapprox(Eh, El; rtol = 1.0e-12)
        # the cells are pinned: the queries of the kernels ran on them while every worldline fitted, and
        # on the scan while one was spilled (the batch cannot grow its cells within a call), on both
        for r in (rh, rl)
            @test check_invariants(r)
            for i in 1:length(r)
                q = query_paths(r[i])
                @test q.near.cells + q.near.scan > 0
                @test q.partner.cells + q.partner.scan > 0
            end
        end
    end
end

# The pinned start of the testset above spills the replicas all the time. After every single step, on the host loop
# and on the workgroup kernel, a chain holds the spilled worldlines that a system built from its state holds: the
# refit after a step stored again every worldline whose cell has room. The energies of the testset above cannot
# see it, since the near lists are sorted and do not depend on the slot order. The moves and the system type are
# those of the testset above, so that the kernels it compiled are reused (an event-chain kernel takes minutes to
# compile on a CI runner).
@testset "Spilled cells: every executor refits after the step" begin
    U = ContactInteraction(1.0; rmax = 1.5, ngrid = 16)
    build(seed = 211) = System(NoPotential(), U; N = 64, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed, cache_pairs = false, cell_slots = 1, cell_path = PathIntegralMonteCarlo.CellPath.Cells)
    function spilled_after_reading(chain, reader)
        io = IOBuffer()
        write_state(io, chain)
        seekstart(io)
        read_state!(io, reader)
        return PathIntegralMonteCarlo.spilled_worldlines(reader)
    end
    executors = (
        KernelEx(HostLoop(); layout = ChainLast()),
        KernelEx(KernelAbstractions.CPU(); layout = ChainLast(), lanes_per_chain = 4),
    )
    for executor in executors
        s = build()
        r = Replicas(s, (Displace(0.8), Reshape(3), Permute(2; weight = 4.0, cutoff = 1.5)); count = 2, executor)
        # a state is read into a system of the seed that wrote it
        readers = [build(rng_seed(r[i])) for i in 1:length(r)]
        agree = steps_spilled = 0
        for _ in 1:40
            measure!(r, (); steps = 1, every = 1, executor)
            for i in 1:length(r)
                n = PathIntegralMonteCarlo.spilled_worldlines(r[i])
                steps_spilled += n > 0
                agree += n == spilled_after_reading(r[i], readers[i])
            end
        end
        @test agree == 40 * length(r)
        @test steps_spilled > 0
    end
end

@testset "lanes_per_chain argument validation" begin
    for bad in (0, -1, 3, 5, 12, 128)
        @test_throws ArgumentError KernelEx(HostLoop(); lanes_per_chain = bad)
    end
    for good in (1, 2, 4, 8, 16, 32, 64)
        @test KernelEx(HostLoop(); lanes_per_chain = good) isa KernelEx
    end
end

struct UnknownMove <: PathIntegralMonteCarlo.AbstractMove
    weight::Float64
end
struct NoObservation end

@testset "an observable without observe! is refused at the boundary on every executor" begin
    s = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 4, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 3, cache_pairs = false)
    for ex in (SerialEx(), ThreadedEx(), KernelEx(HostLoop()), CheckerboardEx(HostLoop()))
        r = Replicas(s, (Displace(0.5), Reshape(2)); count = 2, executor = ex)
        @test_throws "has no method observe!" measure!(r, (NoObservation(),); steps = 2, executor = ex)
    end
    @test_throws "has no method observe!" measure!(s, (Displace(0.5), Reshape(2)), (NoObservation(),); steps = 2)
end

# An observable that keeps the uniforms it draws from the generator it is handed.
struct Uniforms
    draws::Vector{Float64}
end
PathIntegralMonteCarlo.observe!(o::Uniforms, s::System) = (push!(o.draws, uniform(generator(s))); nothing)

@testset "an observable draws from the observer stream of its chain and position" begin
    s = System(NoPotential(), ContactInteraction(0.5; rmax = 1.2, ngrid = 16); N = 4, M = 6, β = 1.0, cell = Box(Periodic(12.0); dim = 2), seed = 3, cache_pairs = false)
    r = Replicas(s, (Displace(0.5), Reshape(2)); count = 2, executor = SerialEx())
    u = [Uniforms(Float64[]) for _ in 1:2]
    foreach(i -> measure!(r[i], replica_moves(r, i), (u[i],); steps = 4, every = 1), 1:2)
    # two chains, two samples, and two positions of one chain draw different numbers
    @test length(u[1].draws) == 4 && allunique(u[1].draws) && u[1].draws != u[2].draws
    a, b = Uniforms(Float64[]), Uniforms(Float64[])
    t = deepcopy(r[1])
    measure!(t, replica_moves(r, 1), (a, b); steps = 2, every = 1)
    @test a.draws != b.draws
    # the chain is the same whatever is measured, and a resumed chain draws what the uninterrupted one draws
    x, y = deepcopy(r[1]), deepcopy(r[1])
    mx, my = deepcopy(replica_moves(r, 1)), deepcopy(replica_moves(r, 1))
    measure!(x, mx, (Uniforms(Float64[]),); steps = 20, every = 1)
    measure!(y, my, (ThermodynamicEnergy(y),); steps = 20, every = 1)
    @test positions(x) == positions(y)
    io = IOBuffer()
    write_state(io, x, mx)
    v, w = Uniforms(Float64[]), Uniforms(Float64[])
    measure!(x, mx, (v,); steps = 3, every = 1)
    seekstart(io)
    read_state!(io, y, my)
    measure!(y, my, (w,); steps = 3, every = 1)
    @test v.draws == w.draws && positions(x) == positions(y)
end

# The mean of the uniforms an observable draws, sampled in the Z sector.
struct UniformMean{A}
    acc::A
end
PathIntegralMonteCarlo.observe!(o::UniformMean, s::System) = (push!(o.acc, uniform(generator(s))); nothing)
PathIntegralMonteCarlo.estimate(o::UniformMean) = estimate(o.acc)
PathIntegralMonteCarlo.sample_count(o::UniformMean) = length(o.acc)

@testset "a batch draws for its observables what systems of the same seeds draw on their own" begin
    # Two replicas, one with an open worm, whose moves leave the configuration as it is (a displacement too small to
    # change a coordinate, the worm move at a weight too small to be drawn): systems of the same seeds, copied before
    # the batch runs and counting their own observer streams, see the same configurations, so the uniforms of the
    # user's observable and the regrown ends of the Green's function are those of the batch, call after call.
    g = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(6.0); dim = 1), ensemble = GrandCanonical(0.5; capacity = 4), seed = 9)
    frozen = (Displace(1.0e-300), OpenClose(1; sector_weight = 0.8, weight = 1.0e-300))
    for ex in (KernelEx(HostLoop()), ThreadedEx())
        r = Replicas(g, frozen; count = 2, executor = ex)
        live = [(Displace(0.5), OpenClose(1; sector_weight = 0.8)) for _ in 1:2]
        for (i, wanted) in ((1, Sector.G), (2, Sector.Z))
            for _ in 1:2000
                sector(r[i]) == wanted && break
                thermalise!(r[i], live[i]; steps = 1)
            end
        end
        @test sector(r[1]) == Sector.G && sector(r[2]) == Sector.Z
        alone = [deepcopy(r[i]) for i in 1:2]
        moves = [deepcopy(replica_moves(r, i)) for i in 1:2]
        batch = (UniformMean(BinningAccumulator()), GreensFunction(r[1], replica_moves(r, 1); nmax = 1))
        own = [(UniformMean(BinningAccumulator()), GreensFunction(alone[i], moves[i]; nmax = 1)) for i in 1:2]
        for _ in 1:3
            measure!(r, batch; steps = 6, every = 2, executor = ex)
            foreach(i -> measure!(alone[i], moves[i], own[i]; steps = 6, every = 2), 1:2)
        end
        foreach(pool!, own[1], own[2])
        @test sample_count(batch[1]) == sample_count(own[1][1]) == 9
        @test isapprox(estimate(batch[1]).mean, estimate(own[1][1]).mean; rtol = 1.0e-12)
        @test sample_count(batch[2]) == sample_count(own[1][2]) == 18
        @test isapprox(distribution(batch[2]).mean, distribution(own[1][2]).mean; rtol = 1.0e-12)
    end
end

@testset "multi-device KernelEx shards replicas and pools in order" begin
    @test_throws ArgumentError KernelEx(HostLoop(), identity, Int[])
    @test KernelEx(HostLoop(), identity, [1, 2]) isa KernelEx
    seen = Threads.Atomic{Int}(0)
    ex = KernelEx(HostLoop(), d -> Threads.atomic_add!(seen, d), 1:3; layout = ChainLast())
    @test ex isa KernelEx
    s = pair_system(21)
    r = Replicas(s, moves_of_pair(); count = 10, executor = ex)
    thermalise!(r; steps = 200, executor = ex)
    @test seen[] == 1 + 2 + 3
    obs = (energy = ThermodynamicEnergy(s), virial = VirialEnergy(s))
    measure!(r, obs; steps = 200, every = 10, executor = ex)
    @test sample_count(obs.energy) == 10 * 20
    @test sample_count(obs.virial) == 10 * 20
    @test replica_error(obs.energy) > 0
    @test seen[] == 2 * (1 + 2 + 3)
end

@testset "unloaded KernelEx backend throws ArgumentError" begin
    s = pair_system(22)
    ex = KernelEx(Val(:fake_backend))
    r = Replicas(s, moves_of_pair(); count = 2, executor = ex)
    @test_throws ArgumentError thermalise!(r; steps = 10, executor = ex)
    @test_throws ArgumentError measure!(r, (ThermodynamicEnergy(s),); steps = 10, executor = ex)
end

@testset "what a batch holds" begin
    s = pair_system(9)
    ex = KernelEx(HostLoop())
    r = Replicas(s, (Displace(1.0), UnknownMove(1.0)); count = 2, executor = ex)
    @test_throws ArgumentError thermalise!(r; steps = 10, executor = ex)
    g = System(HarmonicTrap(1.0); N = 1, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.0; capacity = 3), seed = 1)
    @test_throws ArgumentError thermalise!(Replicas(g, (Displace(1.0),); count = 2, executor = ex); steps = 10, executor = ex)
end
