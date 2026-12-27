# MPIEx weak-dependency extension (PIMCMPIExt): missing-extension and uninitialised-MPI
# boundary checks, and Replicas and coupled non-reversible parallel tempering bit-identical to
# SerialEx across 4, 2 and 1 MPI ranks.
using PathIntegralMonteCarlo, MPI, Test

const WORKER_SCRIPT = raw"""
using PathIntegralMonteCarlo, MPI, Test
using PathIntegralMonteCarlo: swap_rounds, swap_attempts, pool!
include(joinpath(ARGS[1], "workloads", "workloads.jl"))

# Each rank is a fresh process, so it checks the boundary before MPI.Init. The test worker cannot:
# an earlier file on the same worker may have initialised MPI (Carlo's SingleScheduler calls MPI.Init).
@testset "Boundary checks before MPI.Init" begin
    @test !MPI.Initialized()
    s1 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, L = 16.0, seed = 1)
    s2 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.5, L = 16.0, seed = 2)
    m = canonical_moves(s1)
    r = Replicas(s1, m; count = 2)
    @test_throws ArgumentError thermalise!(r; steps = 10, executor = MPIEx(MPI.COMM_WORLD))
    @test_throws ArgumentError measure!(r, (ThermodynamicEnergy(s1),); steps = 10, executor = MPIEx(MPI.COMM_WORLD))
    t = Tempering([s1, s2], m)
    @test_throws ArgumentError thermalise!(t; steps = 10, executor = MPIEx(MPI.COMM_WORLD))
    @test_throws ArgumentError measure!(t, [(ThermodynamicEnergy(s1),), (ThermodynamicEnergy(s2),)]; steps = 10, executor = MPIEx(MPI.COMM_WORLD))
end

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)
nprocs = MPI.Comm_size(comm)
@assert nprocs == 4

function read_out(f, o)
    hasmethod(f, Tuple{typeof(o)}) || return nothing
    try
        return f(o)
    catch e
        e isa ArgumentError || rethrow()
        return nothing
    end
end

function run_replicas_workload(build, executor; count, steps, seed = 5, calls = 1)
    s, moves, observables = build(; seed)
    r = Replicas(s, moves; count)
    thermalise!(r; steps, executor)
    for _ in 1:calls
        measure!(r, observables; steps, every = 5, executor)
    end
    return map(o -> (sample_count(o), read_out(estimate, o), read_out(distribution, o), read_out(replica_error, o)), observables)
end

@testset "MPI rank $rank" begin
    @testset "Boundary checks inside MPI" begin
        s1 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, L = 16.0, seed = 1)
        s2 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.5, L = 16.0, seed = 2)
        t2 = Tempering([s1, s2], canonical_moves(s1))
        @test_throws ArgumentError thermalise!(t2; steps = 10, executor = MPIEx(comm))
        obs2 = [(ThermodynamicEnergy(t2[i]),) for i in eachindex(t2)]
        @test_throws ArgumentError measure!(t2, obs2; steps = 10, executor = MPIEx(comm))

        r = Replicas(s1, canonical_moves(s1); count = 2)
        bad_ex = MPIEx(comm; local_executor = MPIEx(comm))
        @test_throws ArgumentError thermalise!(r; steps = 10, executor = bad_ex)
    end

    @testset "Replicas bit-identical to SerialEx" begin
        for name in (:pair_N2_M10, :worm_N4_M16)
            build = WORKLOADS[name]
            for count in (4, 6)
                serial = run_replicas_workload(build, SerialEx(); count, steps = 200)
                mpi_serial = run_replicas_workload(build, MPIEx(comm); count, steps = 200)
                @test isequal(mpi_serial, serial)
                # the gathered observables hold the chains of the replicas (a gather that drops them has no spread of the means)
                @test mpi_serial[1][4] isa Float64 && mpi_serial[1][4] > 0
            end
        end
        # A second call goes on with the chain of the first, which the gather carries whole (its pending blocks):
        # 200 samples a call leave odd counts at the coarse levels, so a chain that arrives without them changes the estimate
        for count in (4, 6)
            serial = run_replicas_workload(WORKLOADS[:pair_N2_M10], SerialEx(); count, steps = 1_000, calls = 2)
            mpi = run_replicas_workload(WORKLOADS[:pair_N2_M10], MPIEx(comm); count, steps = 1_000, calls = 2)
            @test isequal(mpi, serial)
            @test mpi[1][4] isa Float64 && mpi[1][4] > 0
        end
        # Hybrid MPI + ThreadedEx per rank
        build = WORKLOADS[:pair_N2_M10]
        serial = run_replicas_workload(build, SerialEx(); count = 8, steps = 200)
        mpi_threaded = run_replicas_workload(build, MPIEx(comm; local_executor = ThreadedEx()); count = 8, steps = 200)
        @test isequal(mpi_threaded, serial)
    end

    # Tempering under MPIEx is the SerialEx chain for any number of ranks (ADR 0150): one launch of four ranks runs
    # the ladders on the whole communicator, on two communicators of two ranks (blocks of two rungs, a pair inside a
    # block and one across) and on four of one rank, and compares every rank with SerialEx. The physics of the swap is
    # owned by the SerialEx tests against exact finite-M ladders (system/tempering.jl). The ladders cover what an
    # exchange across ranks carries, on two system types: grand-canonical Chin rungs with worms in a β ladder (every
    # cache rebuilt, the total forces re-evaluated) and in a μ ladder (the sector weight of the partner, open worms,
    # potentials, pair actions and total forces moved), and a μ ladder of a contact gas (bounds and cell list moved).
    chin_rung(β, μ, seed) = System(
        HarmonicTrap(1.0), HarmonicInteraction(0.5); N = 2, M = 8, β, L = 16.0, dim = 2, action = Chin(; α = 0.3),
        ensemble = GrandCanonical(μ; capacity = 10), seed,
    )
    contact = ContactInteraction(2.0; rmax = 3.0, ngrid = 32)
    contact_rung(μ, seed) = System(HarmonicTrap(1.0), contact; N = 4, M = 10, β = 1.0, L = 16.0, ensemble = GrandCanonical(μ; capacity = 32), seed)
    ladder(ss) = Tempering(ss, [worm_moves(s) for s in ss])
    tempering_ladders = (
        chin_beta = offset -> ladder([chin_rung(β, 1.0, 200 + i + offset) for (i, β) in enumerate([0.6, 0.9, 1.3, 1.8])]),
        chin_mu = offset -> ladder([chin_rung(1.0, μ, 100 + i + offset) for (i, μ) in enumerate([0.6, 1.0, 1.4, 1.8])]),
        contact_mu = offset -> ladder([contact_rung(μ, 300 + i + offset) for (i, μ) in enumerate([2.0, 2.5, 3.0, 3.5])]),
        # a ladder in β built from a rung constructor, whose interior points `thermalise!` adapts (#375)
        chin_adapted = offset -> Tempering((β, seed) -> chin_rung(β, 1.0, seed), worm_moves(chin_rung(1.0, 1.0, 1)), [0.4, 0.6, 1.2, 1.8]; seed = 40 + offset),
    )
    adapt = (chin_beta = 0, chin_mu = 0, contact_mu = 0, chin_adapted = 2)
    # Two measure! calls, the first on observables that already hold a chain of another run of the ladder (other seeds),
    # so that the gather carries chains measured before the call and the second call goes on from the swap streams of
    # the first.
    function run_tempering(make, executor; adapt = 0)
        t = make(0)
        thermalise!(t; steps = 600, swap_every = 10, executor, adapt)
        observe(t) = [(; E = ThermodynamicEnergy(t[i]), N = ParticleNumber(t[i])) for i in eachindex(t)]
        obs = observe(t)
        other = make(10)
        pre = observe(other)
        measure!(other, pre; steps = 100, swap_every = 10, every = 10, executor = SerialEx())
        foreach(pool!, obs, pre)
        measure!(t, obs; steps = 1_000, swap_every = 10, every = 5, executor)
        measure!(t, obs; steps = 500, swap_every = 10, every = 5, executor)
        return (
            estimates = [(estimate(o.E), estimate(o.N), sample_count(o.E), sample_count(o.N)) for o in obs],
            rates = swap_rates(t), rejection = rejection_rates(t), attempts = swap_attempts(t), rounds = swap_rounds(t),
            trips = replica_round_trips(t), round_trips = round_trips(t), points = adapt > 0 ? ladder_points(t) : Float64[],
        )
    end

    @testset "Tempering bit-identical to SerialEx on $size rank(s)" for size in (4, 2, 1)
        sub = MPI.Comm_split(comm, rank ÷ size, rank)
        @test MPI.Comm_size(sub) == size
        for (name, make) in pairs(tempering_ladders)
            serial = run_tempering(make, SerialEx(); adapt = adapt[name])
            mpi = run_tempering(make, MPIEx(sub); adapt = adapt[name])
            @test isequal(mpi, serial)
            @test all(>(0.1), serial.rates) && serial.round_trips > 0
            adapt[name] > 0 && @test serial.points != [0.4, 0.6, 1.2, 1.8]
        end
        # hybrid: ThreadedEx inside each rank
        size == 2 && @test isequal(run_tempering(tempering_ladders.chin_mu, MPIEx(sub; local_executor = ThreadedEx())), run_tempering(tempering_ladders.chin_mu, SerialEx()))
        MPI.free(sub)
    end
end

MPI.Finalize()
"""

@testset "Missing extension without MPI" begin
    code = """
    using PathIntegralMonteCarlo, Test
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, L = 16.0, seed = 1)
    m = canonical_moves(s)
    r = Replicas(s, m; count = 2)
    @test_throws ArgumentError thermalise!(r; steps = 10, executor = MPIEx(nothing))
    @test_throws ArgumentError measure!(r, (ThermodynamicEnergy(s),); steps = 10, executor = MPIEx(nothing))
    s2 = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.5, L = 16.0, seed = 2)
    t = Tempering([s, s2], m)
    @test_throws ArgumentError thermalise!(t; steps = 10, executor = MPIEx(nothing))
    @test_throws ArgumentError measure!(t, [(ThermodynamicEnergy(s),), (ThermodynamicEnergy(s2),)]; steps = 10, executor = MPIEx(nothing))
    """
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no -e $code`
    @test success(cmd)
end

@testset "MPIEx 4-rank execution" begin
    repo_root = normpath(joinpath(@__DIR__, "..", ".."))
    mktemp() do path, io
        write(io, WORKER_SCRIPT)
        close(io)
        cmd = `$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no $path $repo_root`
        # two ranks that disagree on a swap wait for each other forever: a hang fails the test instead of the job
        p = run(pipeline(cmd; stdout = stdout, stderr = stderr); wait = false)
        timedwait(() -> !process_running(p), 900.0)
        process_running(p) && kill(p)
        @test success(p)
    end
end
