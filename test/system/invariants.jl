# compile-bound
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: observe!
include(joinpath(@__DIR__, "..", "..", "workloads", "workloads.jl"))

const USED_TYPES = Set{Any}()

@testset "Configuration invariants and observable counts hold for every workload" begin
    @testset "$name" for (name, build) in pairs(WORKLOADS)
        s, moves, measurements = build(; seed = 7)
        P, I, A = typeof(s).parameters
        push!(USED_TYPES, P, I, A)
        foreach(x -> push!(USED_TYPES, typeof(x)), (moves..., measurements...))

        @test PathIntegralMonteCarlo.check_invariants(s)
        # Every observable counts samples, one per `observe!`.
        for o in collect(Any, measurements)
            @test sample_count(o) == 0
            observe!(o, s)
            @test sample_count(o) == 1
            observe!(o, s)
            @test sample_count(o) == 2
        end
        @test PathIntegralMonteCarlo.check_invariants(s)

        thermalise!(s, moves; steps = 200)
        holds = true
        for _ in 1:100
            thermalise!(s, moves; steps = 1)
            holds &= PathIntegralMonteCarlo.check_invariants(s)
        end
        for o in collect(Any, measurements)
            observe!(o, s)
            @test sample_count(o) == 3
        end
        @test holds && PathIntegralMonteCarlo.check_invariants(s)
    end
end

# A time series owns one stream, so it is not in a workload that is replicated or saved: it has the tempering workload.
@testset "A time series counts samples and keeps the invariants" begin
    t, mid = reweighting_tempering(; seed = 7)
    series = TimeSeries(IOBuffer(), (ThermodynamicEnergy(t[1]),); targets = [t[1], t[2], mid])
    push!(USED_TYPES, typeof(series))
    @test sample_count(series) == 0
    observe!(series, t[1])
    @test sample_count(series) == 1
    @test PathIntegralMonteCarlo.check_invariants(t[1])
end

@testset "check_invariants detects corruption without repairing it" begin
    @testset "stale potential cache" begin
        s, _, _ = trap_N1_M10(; seed = 3)
        parent(positions(s))[1, 1, 1] += 0.25
        @test_throws ErrorException PathIntegralMonteCarlo.check_invariants(s)
    end
    # A free contact gas: the cached potential stays exact, so only the bound can be stale.
    β, M, λ = 1.0, 8, 0.5
    U = ContactInteraction(1.0; rmax = 1.0, ngrid = 16)
    contact_gas() = System(NoPotential(), U; N = 4, M, β, cell = Box(Periodic(10.0); dim = 2), λ, seed = 5)
    @testset "stale worldline bound" begin
        s = contact_gas()
        x = positions(s)[1, 4, 1]
        parent(positions(s))[1, 1, 1] = x > 0 ? x - 2.5 : x + 2.5   # far from the centre bead, inside the box
        @test_throws "worldline bound" PathIntegralMonteCarlo.check_invariants(s)
        @test_throws "worldline bound" PathIntegralMonteCarlo.check_invariants(s)   # still detected: nothing repaired
    end
    @testset "stale pair cache" begin
        # no external potential and an unbounded pair potential: only the pair cache can be stale
        s = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M, β, cell = Box(Periodic(10.0); dim = 2), λ, seed = 5)
        @test PathIntegralMonteCarlo.check_invariants(s)
        parent(positions(s))[1, 3, 1] += 0.25
        @test_throws "cached pair action" PathIntegralMonteCarlo.check_invariants(s)
    end
    @testset "stale force cache" begin
        # no external potential, so the potential cache stays exact; observing the energy loads
        # every slice into the force cache, and a slice that is stale is not compared
        s = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M, β, cell = Box(Periodic(10.0); dim = 2), λ, seed = 5, action = TakahashiImada())
        PathIntegralMonteCarlo.observe!(ThermodynamicEnergy(s), s)
        @test PathIntegralMonteCarlo.check_invariants(s)
        parent(positions(s))[1, 3, 1] += 0.25
        @test_throws "cached force" PathIntegralMonteCarlo.check_invariants(s)
    end
    @testset "bead outside the box" begin
        s = contact_gas()
        parent(positions(s))[2, 3, 2] = 7.0
        @test_throws "outside the cell" PathIntegralMonteCarlo.check_invariants(s)
    end
end

# The rounding that the incremental force updates leave in a slice is bounded by the terms that passed through it, also
# when none of them remains: at seed 33 the particle number of this chain falls to one at step 23, where the slices hold
# the rounding of the pair forces of the particles that left and no pair force is left to compare it with.
@testset "force cache after the particle number falls to one" begin
    s = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(10.0); dim = 2), λ = 0.5, action = TakahashiImada(), ensemble = GrandCanonical(0.0; capacity = 4), seed = 33)
    thermalise!(s, (Displace(0.5), Reshape(3), OpenClose(3; sector_weight = 0.8), AdvanceRecede(2), Swap(3)); steps = 23)
    @test nparticles(s) == 1
    @test PathIntegralMonteCarlo.check_invariants(s)
end

# The corpus promise of workloads.jl: every exported model type appears in a workload.
@testset "Workloads cover every exported potential, interaction, action, move and measurement" begin
    exported(T) = Set(
        x for x in (getfield(PathIntegralMonteCarlo, n) for n in names(PathIntegralMonteCarlo)) if x isa Type &&
            Base.unwrap_unionall(x) isa DataType && !isabstracttype(x) && Base.unwrap_unionall(x) <: T
    )
    used = USED_TYPES
    # A type is covered when a workload uses a concrete type of it: the type itself, or for a
    # parametric type (or a method signature that fixes some of its parameters) an instance.
    covered(T) = any(U -> U <: T, used)
    @test all(covered, exported(PathIntegralMonteCarlo.AbstractPotential))
    prepared(T) = Base.return_types(PathIntegralMonteCarlo.prepare_interaction, (T, Int, Float64, Float64, Box))
    @test all(T -> covered(T) || any(covered, prepared(T)), exported(PathIntegralMonteCarlo.AbstractInteraction))
    @test exported(PathIntegralMonteCarlo.AbstractAction) == Set((Primitive, TakahashiImada, Chin))
    @test all(covered, exported(PathIntegralMonteCarlo.AbstractAction))
    @test all(covered, exported(PathIntegralMonteCarlo.AbstractMove))
    # the package's own exported observables; a test file may add its own method to the public `observe!`, and an
    # observable that is not exported (the samples `calibrate!` collects) is built by the package alone
    package_measurement_types = Set(m.sig.parameters[2] for m in methods(PathIntegralMonteCarlo.observe!) if m.module === PathIntegralMonteCarlo)
    measurement_types = filter(T -> Base.isexported(PathIntegralMonteCarlo, nameof(T)), package_measurement_types)
    @test length(measurement_types) >= 5
    @test all(covered, measurement_types)
    # An estimator per particle or per pair takes a different accumulator in each ensemble, so
    # a parametric observable used with one of them must be used with every one: each
    # accumulator path then has its own inference, allocation, trim and golden coverage.
    probe(ensemble) = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = Box(Periodic(10.0); dim = 2), ensemble)
    accumulators = Set(
        last(typeof(PairDistance(probe(e); rmax = 1.0)).parameters) for e in (Canonical(), GrandCanonical(0.0; capacity = 2))
    )
    @test length(accumulators) == 2
    variant(U, A) = U.name.wrapper{(p in accumulators ? A : p for p in U.parameters)...}
    typevars(T) = T isa UnionAll ? (T.var, typevars(T.body)...) : ()
    takes_both(U) = U isa DataType && any(
        ((p, tv),) -> p in accumulators && all(A -> A <: tv.ub, accumulators),
        zip(U.parameters, typevars(U.name.wrapper)),
    )
    per_particle = filter(takes_both, used)
    @test !isempty(per_particle)
    @test all(U -> all(A -> variant(U, A) in used, accumulators), per_particle)
end
