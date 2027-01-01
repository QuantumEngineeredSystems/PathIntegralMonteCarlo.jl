# compile-bound
# Versioned binary state files and offline pooling: bit-identical resume across canonical,
# worm (including open worms), grand-canonical, Takahashi-Imada and pair-propagator workloads,
# invariant checks after restore, atomic save/load with Tuple and NamedTuple observables,
# offline pooling against in-memory pool!, and ArgumentError on invalid or mismatched files.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: BinningAccumulator, RatioAccumulator, check_invariants, pool!
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))

function read_out(f, o)
    try
        return f(o)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

function compare_one_observable(oa, ob)
    @test sample_count(oa) == sample_count(ob)
    if hasmethod(estimate, Tuple{typeof(oa)})
        @test isequal(read_out(estimate, oa), read_out(estimate, ob))
    end
    if hasmethod(distribution, Tuple{typeof(oa)})
        @test isequal(read_out(distribution, oa), read_out(distribution, ob))
    end
    return nothing
end

function compare_one_observable_approx(oa, ob)
    @test sample_count(oa) == sample_count(ob)
    if hasmethod(estimate, Tuple{typeof(oa)})
        ea, eb = read_out(estimate, oa), read_out(estimate, ob)
        if ea !== nothing && eb !== nothing
            @test isapprox(ea.mean, eb.mean; rtol = 1.0e-12, atol = 1.0e-12)
            @test isapprox(ea.error, eb.error; rtol = 1.0e-12, atol = 1.0e-12)
        end
    end
    return nothing
end

function compare_observables(a, b)
    @test length(a) == length(b)
    va = collect(Any, values(a))
    vb = collect(Any, values(b))
    for i in eachindex(va, vb)
        compare_one_observable(va[i], vb[i])
    end
    return nothing
end

function compare_observables_approx(a, b)
    @test length(a) == length(b)
    va = collect(Any, values(a))
    vb = collect(Any, values(b))
    for i in eachindex(va, vb)
        compare_one_observable_approx(va[i], vb[i])
    end
    return nothing
end

function compare_one_move(ma, mb)
    @test move_size(ma) === move_size(mb)
    @test attempts(ma) == attempts(mb)
    @test acceptance_rate(ma) === acceptance_rate(mb)
    ma isa OpenClose && @test sector_weight(ma) === sector_weight(mb)
    return nothing
end

function compare_moves(a, b)
    @test length(a) == length(b)
    va = collect(Any, a)
    vb = collect(Any, b)
    for i in eachindex(va, vb)
        compare_one_move(va[i], vb[i])
    end
    return nothing
end

function check_systems_equal(s_b, s_a; check_worm::Bool = false)
    @test check_invariants(s_b)
    @test nparticles(s_b) == nparticles(s_a)
    @test sector(s_b) == sector(s_a)
    if check_worm
        @test worm_gap(s_b) == worm_gap(s_a)
        if sector(s_a) == Sector.G
            @test worm_head(s_b) == worm_head(s_a)
            @test worm_tail(s_b) == worm_tail(s_a)
        end
    end
    @test positions(s_b) == positions(s_a)
    @test permutation(s_b) == permutation(s_a)
    return nothing
end

function force_open_worm!(s, moves)
    to_sector!(s, moves, Sector.G)
    @test sector(s) == Sector.G
    return nothing
end

function test_resume(build; seed = 42, therm_steps = 150, first_steps = 50, second_steps = 50, force_open_worm = false, exact = true)
    s_ref, moves_ref, obs_ref = build(; seed)
    thermalise!(s_ref, moves_ref; steps = therm_steps)
    measure!(s_ref, moves_ref, obs_ref; steps = first_steps, every = 5)
    force_open_worm && force_open_worm!(s_ref, moves_ref)
    measure!(s_ref, moves_ref, obs_ref; steps = second_steps, every = 5)

    s_a, moves_a, obs_a = build(; seed)
    thermalise!(s_a, moves_a; steps = therm_steps)
    measure!(s_a, moves_a, obs_a; steps = first_steps, every = 5)
    force_open_worm && force_open_worm!(s_a, moves_a)

    # Save and restore into a freshly constructed system of the same seed, whose generator is at its start.
    s_b, moves_b, obs_b = build(; seed)
    mktempdir() do dir
        path = joinpath(dir, "checkpoint.bin")
        save_state(path, s_a, moves_a, obs_a)
        load_state!(path, s_b, moves_b, obs_b)
    end

    check_systems_equal(s_b, s_a; check_worm = true)
    compare_moves(moves_b, moves_a)
    compare_observables(obs_b, obs_a)

    measure!(s_b, moves_b, obs_b; steps = second_steps, every = 5)
    check_systems_equal(s_b, s_ref; check_worm = exact)
    compare_moves(moves_b, moves_ref)
    if exact
        compare_observables(obs_b, obs_ref)
    else
        # Coupled-force Takahashi-Imada recomputes force_cache cleanly from positions, removing
        # incremental rounding drift; positions and estimates agree to machine precision.
        compare_observables_approx(obs_b, obs_ref)
    end
    return nothing
end

@testset "Bit-identical resume across workloads" begin
    @testset "canonical" begin
        test_resume(pair_N2_M10)
    end
    @testset "worm (open)" begin
        test_resume(worm_N4_M16; therm_steps = 200, force_open_worm = true)
    end
    @testset "grand-canonical (closed and open)" begin
        test_resume(grand_canonical_N2_M10; therm_steps = 200, force_open_worm = false)
        test_resume(grand_canonical_N2_M10; therm_steps = 200, force_open_worm = true)
    end
    @testset "Takahashi-Imada" begin
        test_resume(takahashi_worm_contact_N4_M8; therm_steps = 200, force_open_worm = true)
        test_resume(takahashi_pair_N3_M8; exact = false)
    end
    @testset "pair propagator and winding" begin
        test_resume(lieb_liniger_N4_M16)
    end
end

@testset "Mid-thermalisation resume is bit-identical" begin
    s_ref, moves_ref, _ = worm_N4_M16(; seed = 7)
    thermalise!(s_ref, moves_ref; steps = 150)
    thermalise!(s_ref, moves_ref; steps = 150)

    s_a, moves_a, _ = worm_N4_M16(; seed = 7)
    thermalise!(s_a, moves_a; steps = 150)

    s_b, moves_b, _ = worm_N4_M16(; seed = 7)
    buf = IOBuffer()
    write_state(buf, s_a, moves_a)
    seekstart(buf)
    read_state!(buf, s_b, moves_b)
    @test check_invariants(s_b)

    thermalise!(s_b, moves_b; steps = 150)
    @test check_invariants(s_b)
    @test positions(s_b) == positions(s_ref)
    @test permutation(s_b) == permutation(s_ref)
    @test sector(s_b) == sector(s_ref)
    compare_moves(moves_b, moves_ref)
end

@testset "Grand-canonical N = 0 round-trip" begin
    s_a = System(NoPotential(); N = 0, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), ensemble = GrandCanonical(-1.0; capacity = 4), seed = 13)
    s_b = System(NoPotential(); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0); dim = 1), ensemble = GrandCanonical(-1.0; capacity = 4), seed = 13)
    buf = IOBuffer()
    write_state(buf, s_a)
    seekstart(buf)
    read_state!(buf, s_b)
    @test check_invariants(s_b)
    @test nparticles(s_b) == 0
    @test sector(s_b) == Sector.Z
end

@testset "Atomic save_state and Tuple / NamedTuple observables" begin
    s, moves, obs_tuple = grand_canonical_N2_M10(; seed = 21)
    obs_named = (; E = obs_tuple[1], D = obs_tuple[2], N = obs_tuple[3], κ = obs_tuple[4], G = obs_tuple[8])
    thermalise!(s, moves; steps = 200)
    measure!(s, moves, obs_named; steps = 150, every = 5)

    mktempdir() do dir
        path = joinpath(dir, "state.bin")
        # Save once, then overwrite atomically to confirm force replacement and no leftover temp files.
        save_state(path, s, moves, obs_named)
        save_state(path, s, moves, obs_named)
        @test readdir(dir) == ["state.bin"]

        s2, moves2, obs_tuple2 = grand_canonical_N2_M10(; seed = 21)
        obs_named2 = (; E = obs_tuple2[1], D = obs_tuple2[2], N = obs_tuple2[3], κ = obs_tuple2[4], G = obs_tuple2[8])
        load_state!(path, s2, moves2, obs_named2)
        @test check_invariants(s2)
        compare_moves(moves2, moves)
        compare_observables(obs_named2, obs_named)

        # read_observables! reads only observables from a full checkpoint file.
        _, _, obs_tuple3 = grand_canonical_N2_M10(; seed = 23)
        obs_named3 = (; E = obs_tuple3[1], D = obs_tuple3[2], N = obs_tuple3[3], κ = obs_tuple3[4], G = obs_tuple3[8])
        open(io -> read_observables!(io, obs_named3), path, "r")
        compare_observables(obs_named3, obs_named)

        # Observables-only save_state / load_state!
        obs_path = joinpath(dir, "obs.bin")
        save_state(obs_path, obs_named)
        _, _, obs_tuple4 = grand_canonical_N2_M10(; seed = 24)
        obs_named4 = (; E = obs_tuple4[1], D = obs_tuple4[2], N = obs_tuple4[3], κ = obs_tuple4[4], G = obs_tuple4[8])
        load_state!(obs_path, obs_named4)
        compare_observables(obs_named4, obs_named)
    end
end

@testset "Offline pooling matches in-memory pool! bit for bit" begin
    nrep = 4
    mktempdir() do dir
        full_paths = String[]
        obs_paths = String[]
        _, _, inmem_tuple = grand_canonical_N2_M10(; seed = 100)
        inmem_named = (; E = inmem_tuple[1], D = inmem_tuple[2], N = inmem_tuple[3], κ = inmem_tuple[4], G = inmem_tuple[8])

        for r in 1:nrep
            sr, movesr, obsr_t = grand_canonical_N2_M10(; seed = 100 + r)
            obsr = (; E = obsr_t[1], D = obsr_t[2], N = obsr_t[3], κ = obsr_t[4], G = obsr_t[8])
            thermalise!(sr, movesr; steps = 200)
            measure!(sr, movesr, obsr; steps = 150, every = 5)
            pool!(inmem_named, obsr)

            fp = joinpath(dir, "full_$r.bin")
            op = joinpath(dir, "obs_$r.bin")
            save_state(fp, sr, movesr, obsr)
            save_state(op, obsr)
            push!(full_paths, fp)
            push!(obs_paths, op)
        end

        _, _, from_full_t = grand_canonical_N2_M10(; seed = 200)
        from_full = (; E = from_full_t[1], D = from_full_t[2], N = from_full_t[3], κ = from_full_t[4], G = from_full_t[8])
        for p in full_paths
            pool_state!(from_full, p)
        end

        _, _, from_obs_t = grand_canonical_N2_M10(; seed = 201)
        from_obs = (from_obs_t[1], from_obs_t[2], from_obs_t[3], from_obs_t[4], from_obs_t[8])
        for p in obs_paths
            pool_state!(from_obs, p)
        end

        compare_observables(from_full, inmem_named)
        compare_observables(from_obs, values(inmem_named))
        for k in (:E, :N, :κ)
            @test replica_error(from_full[k]) === replica_error(inmem_named[k])
        end
        @test replica_error(from_obs[1]) === replica_error(inmem_named.E)
        @test replica_error(from_obs[3]) === replica_error(inmem_named.N)
        @test replica_error(from_obs[4]) === replica_error(inmem_named.κ)

        # a saved and restored pool keeps its chains: the between-chain statistics survive
        pooled_path = joinpath(dir, "pooled.bin")
        save_state(pooled_path, inmem_named)
        _, _, restored_t = grand_canonical_N2_M10(; seed = 202)
        restored = (; E = restored_t[1], D = restored_t[2], N = restored_t[3], κ = restored_t[4], G = restored_t[8])
        load_state!(pooled_path, restored)
        @test isequal(estimate(restored.E), estimate(inmem_named.E))
        @test replica_error(restored.E) === replica_error(inmem_named.E)
        # and the stream of each chain: the restored chains are those of the pool, which `pool!` does not count twice
        @test_throws ArgumentError pool!(restored, inmem_named)
        @test_throws ArgumentError pool_state!(from_obs, obs_paths[1])
    end
end

# The first two blocks of every level of every chain are the state that the drift of a pool is read from.
@testset "A saved pool keeps the drift of its chains" begin
    mktempdir() do dir
        pool, ratio = BinningAccumulator(), RatioAccumulator()
        for c in 1:5
            # each chain a stream of its own: `pool!` refuses two chains of one stream
            chain, rchain = BinningAccumulator(; stream = c), RatioAccumulator(; stream = c)
            for i in 1:2048
                x = (-1)^i + (i > 1024 ? 0.125 + (c - 3) / 64 : 0.0)
                push!(chain, x)
                push!(rchain, x, 2.0)
            end
            pool!(pool, chain)
            pool!(ratio, rchain)
        end
        e = estimate(pool)
        @test e.chains == 5
        @test 0 < e.slow_excess < Inf
        path = joinpath(dir, "pool.bin")
        save_state(path, (; pool, ratio))
        restored = (; pool = BinningAccumulator(), ratio = RatioAccumulator())
        load_state!(path, restored)
        @test isequal(estimate(restored.pool), e)
        @test isequal(estimate(restored.ratio), estimate(ratio))
        @test estimate(restored.ratio).slow_excess > 0
    end
end

# Observables saved after a measurement of `Replicas` and restored into fresh ones go on with the chains of the replicas'
# streams when the same replicas are measured again, as the observables kept in memory do.
@testset "Restored observables continue the chains of their replicas" begin
    function replicas()
        s, moves, _ = pair_N2_M10(; seed = 61)
        r = Replicas(s, moves; count = 3, executor = SerialEx())
        thermalise!(r; steps = 200, executor = SerialEx())
        return r, s
    end
    (r_kept, s), (r_restored, _) = replicas(), replicas()
    kept, saved = (ThermodynamicEnergy(s),), (ThermodynamicEnergy(s),)
    measure!(r_kept, kept; steps = 300, executor = SerialEx())
    measure!(r_restored, saved; steps = 300, executor = SerialEx())
    restored = (ThermodynamicEnergy(s),)
    mktempdir() do dir
        path = joinpath(dir, "replicas.bin")
        save_state(path, saved)
        load_state!(path, restored)
    end
    measure!(r_kept, kept; steps = 300, executor = SerialEx())
    measure!(r_restored, restored; steps = 300, executor = SerialEx())
    @test sample_count(restored[1]) == sample_count(kept[1]) == 3 * 60
    @test isequal(estimate(restored[1]), estimate(kept[1]))
    @test replica_error(restored[1]) === replica_error(kept[1])
end

@testset "Corrupt, wrong-version, and mismatched files throw ArgumentError" begin
    s, moves, obs = pair_N2_M10(; seed = 31)
    thermalise!(s, moves; steps = 100)
    measure!(s, moves, obs; steps = 100, every = 5)

    full_bytes = let buf = IOBuffer()
        write_state(buf, s, moves, obs)
        take!(buf)
    end

    # A system of another seed: its generator would go on with the stream of the seed of the file
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), pair_N2_M10(; seed = 32)[1], moves, obs)

    # Invalid magic header
    bad_magic = copy(full_bytes)
    bad_magic[1] = UInt8('X')
    @test_throws ArgumentError read_state!(IOBuffer(bad_magic), s, moves, obs)

    # Wrong version
    bad_ver = copy(full_bytes)
    bad_ver[9] = bad_ver[9] + 0x01
    @test_throws ArgumentError read_state!(IOBuffer(bad_ver), s, moves, obs)

    # Unknown section flags
    bad_flags = copy(full_bytes)
    bad_flags[13] = 0xff
    @test_throws ArgumentError read_state!(IOBuffer(bad_flags), s, moves, obs)

    # Truncated stream at several cut points
    for cut in (0, 4, 15, 24, length(full_bytes) ÷ 2, length(full_bytes) - 1)
        @test_throws ArgumentError read_state!(IOBuffer(full_bytes[1:cut]), s, moves, obs)
    end

    # Wrong system dimension / M / capacity / ensemble / β / L
    s_dim = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 3), seed = 1)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s_dim)
    s_M = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 12, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s_M)
    s_N = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 3, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s_N)
    s_gc = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), ensemble = GrandCanonical(0.0; capacity = 2), seed = 1)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s_gc)
    s_β = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 2.0, cell = Box(Periodic(16.0); dim = 2), seed = 1)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s_β)
    s_L = System(HarmonicTrap(1.0), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(20.0); dim = 2), seed = 1)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s_L)
    # One other strength, in a trap per axis or in a term of a sum, is another Hamiltonian
    for trap in (k -> HarmonicTrap(1.0, k), k -> PotentialSum(HarmonicTrap(1.0, 0.0), HarmonicTrap(0.0, k)))
        build(k) = System(trap(k), HarmonicInteraction(2.0); N = 2, M = 10, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0)
        written, equal = build(2.0), build(2.0)
        energy = (ThermodynamicEnergy(written),)
        worldline_moves = (Displace(1.0), Reshape(5))
        measure!(written, worldline_moves, energy; steps = 200)
        bytes = let buf = IOBuffer()
            write_state(buf, written, worldline_moves, energy); take!(buf)
        end
        read_state!(IOBuffer(bytes), equal, worldline_moves)
        @test positions(equal) == positions(written)
        pooled = (ThermodynamicEnergy(equal),)
        pool_state!(pooled, IOBuffer(bytes))
        @test estimate(pooled[1]).mean == estimate(energy[1]).mean
        other = build(2.5)
        @test_throws "another Hamiltonian" read_state!(IOBuffer(bytes), other, worldline_moves)
        other_energy = (ThermodynamicEnergy(other),)
        measure!(other, worldline_moves, other_energy; steps = 200)
        @test_throws "another system" pool_state!(other_energy, IOBuffer(bytes))
    end

    # Missing sections
    sys_only = let buf = IOBuffer()
        write_state(buf, s); take!(buf)
    end
    @test_throws ArgumentError read_state!(IOBuffer(sys_only), s, moves)
    @test_throws ArgumentError read_observables!(IOBuffer(sys_only), obs)
    @test_throws ArgumentError pool_state!(obs, IOBuffer(sys_only))

    obs_only = let buf = IOBuffer()
        write_state(buf, obs); take!(buf)
    end
    @test_throws ArgumentError read_state!(IOBuffer(obs_only), s)

    # Mismatched move tuple (wrong count or wrong move order/type)
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s, (Displace(1.0), Reshape(5)))
    @test_throws ArgumentError read_state!(IOBuffer(full_bytes), s, (Reshape(5), Displace(1.0), Permute(5)))

    # Mismatched observable count, accumulator type, or histogram shape
    @test_throws ArgumentError read_observables!(IOBuffer(full_bytes), (ThermodynamicEnergy(s),))
    @test_throws ArgumentError read_observables!(IOBuffer(full_bytes), (PairDistance(s; rmax = 4.0), VirialEnergy(s), ThermodynamicEnergy(s), PermutationCycles(s), RotationalSuperfluidFraction(s; rmax = 4.0)))
    @test_throws ArgumentError read_observables!(IOBuffer(full_bytes), (ThermodynamicEnergy(s), VirialEnergy(s), PairDistance(s; nbins = 10, rmax = 4.0), PermutationCycles(s), RotationalSuperfluidFraction(s; rmax = 4.0)))
end
