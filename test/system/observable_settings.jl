# Results of another setting are never pooled into, nor read from a file into, an observable: for every exported
# observable, each keyword of its constructor and each other positional argument is changed once, and `pool!`,
# `pool_state!` and `read_observables!` must refuse it by name. The observables and their keywords are found by
# reflection, so a new one is covered as it is exported.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: BinningAccumulator, observe!, parameter_hash, pool!

const CELL = Box(Periodic(4.0); dim = 2)
pair_system(; β = 1.0, cell = CELL, kwargs...) = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 8, β, cell, seed = 1, kwargs...)
trap_system(; kwargs...) = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0, kwargs...)
free_system(; β = 1.0, cell = CELL, kwargs...) = System(NoPotential(); N = 2, M = 8, β, cell, seed = 1, kwargs...)
# an observable is built on the first of these that it accepts
const SYSTEMS = (
    trap_system(), pair_system(), free_system(), free_system(; ensemble = GrandCanonical(0.5; capacity = 4)),
    pair_system(; cell = Box(Periodic(4.0); dim = 3)), trap_system(; time = OpenTime(GaussianTrial(0.5))),
    System(HarmonicTrap(0.0, 1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(4.0), Open()), seed = 1),
)
const MOVES = (Displace(0.5), Reshape(3), OpenClose(4), AdvanceRecede(2), Swap(3))

# The positional arguments after the system, one set per variant: `()` where there are none.
const ARGUMENTS = Dict(
    ControlVariateEnergy => (s -> (), s -> ((ThermodynamicEnergy(s), CentroidVirialEnergy(s; window = 2)),)),
    WindingSuperfluidFraction => (s -> (Cells(3),), s -> (Cells(4),), s -> ()),
    LocalEnergyProfile => (s -> (Cells(3),), s -> (Cells(4),)),
    LocalPressureProfile => (s -> (Cells(3),), s -> (Cells(4),)),
    CanonicalProjection => (s -> (ThermodynamicEnergy(s),), s -> (CentroidVirialEnergy(s),), s -> (CentroidVirialEnergy(s; window = 2),)),
    ParameterDerivative => (s -> (ThermodynamicEnergy(s),), s -> (CentroidVirialEnergy(s),), s -> (CentroidVirialEnergy(s; window = 2),)),
    OperatorITCF => (s -> (ParameterOperator(Parameter.Interaction),), s -> (ParameterOperator(Parameter.Potential),)),
    GreensFunction => (s -> (MOVES,), s -> (MOVES, MomentumGrid())),
    DensityITCF => (s -> (), s -> (MomentumGrid(),)),
    StructureFactor => (s -> (), s -> (MomentumGrid(),)),
    OneBodyDensityMatrix => (s -> (MOVES,),),
    CondensateFraction => (s -> (MOVES,),),
    RegionDensityMatrix => (s -> (MOVES, Cells(3)), s -> (MOVES, Cells(4)), s -> (MOVES, [Shell([0.0, 0.0]; rmax = 1.0)]), s -> (MOVES, [Shell([0.0, 0.0]; rmax = 1.5)])),
)
# The keywords without a default.
const REQUIRED = Dict(BondOrientationalOrder => (; rmax = 1.0), SteinhardtOrder => (; rmax = 1.0))
# A value of each keyword that is no default. `regrowths` is not a setting: any number of regrown ends samples the same mean.
const CHANGED = (nbins = 7, rmax = 1.3, nmax = 2, window = 2, wmax = 5, axis = 1, order = 4, l = 4, rmax_corr = 1.2, parameter = Parameter.Potential, weights = (0.25, 0.75))
const NOT_SETTINGS = (:regrowths,)

observable_types() = [T for T in (getfield(PathIntegralMonteCarlo, n) for n in names(PathIntegralMonteCarlo)) if T isa Type && T !== TimeSeries && !isempty(methods(observe!, Tuple{T, System}))]
keywords(T) = [k for k in unique(reduce(vcat, Base.kwarg_decl.(methods(T)))) if !endswith(String(k), "...") && k ∉ NOT_SETTINGS]

builds(f) = try
    (f(); true)
catch e
    e isa ArgumentError || rethrow()
    false
end
function on_a_system(makes...)
    k = findfirst(s -> all(make -> builds(() -> make(s)), makes), SYSTEMS)
    k === nothing && error("no system of SYSTEMS takes this observable")
    return map(make -> make(SYSTEMS[k]), makes)
end

function refuses(f, T)
    try
        f()
    catch e
        return e isa ArgumentError && occursin(String(nameof(T)), e.msg)
    end
    return false
end
state_of(o) = (io = IOBuffer(); write_state(io, (o,)); seekstart(io))
function test_refused(T, a, b, what; restored = false)
    return @testset "$(nameof(T)): $what" begin
        @test refuses(() -> pool!(a, b), T)
        @test refuses(() -> pool_state!((a,), state_of(b)), T)
        restored || @test refuses(() -> read_observables!(state_of(b), (a,)), T)
    end
end

@testset "Another setting is refused" begin
    @testset "$(nameof(T))" for T in observable_types()
        arguments = get(ARGUMENTS, T, (s -> (),))
        required = get(REQUIRED, T, (;))
        default = s -> T(s, first(arguments)(s)...; required...)
        a, b = on_a_system(default, default)
        @test pool!(a, b) === a
        @test read_observables!(state_of(b), (a,)) === nothing
        for i in eachindex(arguments), j in 1:(i - 1)
            test_refused(T, on_a_system(s -> T(s, arguments[i](s)...), s -> T(s, arguments[j](s)...))..., "arguments $i and $j")
        end
        for k in keywords(T)
            # the weights of a control variate are calibrated, so a file restores them
            test_refused(T, on_a_system(default, s -> T(s, first(arguments)(s)...; merge(required, (; k => CHANGED[k]))...))..., k; restored = k === :weights)
        end
    end
end

# The settings an observable takes from its system.
@testset "Another system is refused" begin
    gc = GrandCanonical(0.5; capacity = 4)
    hot, wide = (; β = 2.0), (; cell = Box(Periodic(5.0); dim = 2))
    for (T, change) in (
            (SpecificHeat, hot), (DensityITCF, hot), (Density, wide), (PairCorrelation, wide), (StructureFactor, wide),
            (SuperfluidTensor, wide),
        )
        test_refused(T, T(free_system()), T(free_system(; change...)), only(keys(change)))
    end
    for T in (Compressibility, CanonicalFreeEnergy)
        test_refused(T, T(free_system(; ensemble = gc)), T(free_system(; ensemble = gc, β = 2.0)), "β")
    end
end

# `ThermodynamicEnergy` has no settings: its samples know the system that `measure!` took them from.
@testset "Samples of another system are refused" begin
    gc(μ) = free_system(; ensemble = GrandCanonical(μ; capacity = 4))
    system(; N = 2, β = 1.0, k = 1.0, seed = 1) = System(NoPotential(), HarmonicInteraction(k); N, M = 8, β, cell = CELL, seed)
    function energy(s, e = ThermodynamicEnergy(s); moves = (Displace(0.5),), steps = 20)
        measure!(s, moves, (e,); steps, every = 5)
        return e
    end
    for other in (system(; β = 2.0, seed = 2), system(; k = 2.0, seed = 2), system(; N = 3, seed = 2))
        a, b = energy(system()), energy(other)
        @test_throws "another system" pool!(a, b)
        @test_throws "another system" pool_state!((a,), state_of(b))
        @test_throws "another system" energy(other, a)
        @test_throws "another system" measure!(Replicas(other, (Displace(0.5),); count = 2), (a,); steps = 20, every = 5)
        @test sample_count(a) == 4
    end
    @test_throws "another system" pool!((energy(gc(μ); moves = MOVES, steps = 1_000) for μ in (0.5, 0.6))...)
    # the same system under another seed, and the same chain after a restart
    a = pool!(energy(system()), energy(system(; seed = 2)))
    @test sample_count(a) == 8
    s = system()
    b, c = energy(s), ThermodynamicEnergy(s)
    read_observables!(state_of(b), (c,))
    @test sample_count(energy(s, c)) == 8
end

# A setting held in a type parameter, and samples held in an array.
struct Mode{K} end
(::Mode{K})(s, j) where {K} = cospi(K * positions(s)[1, j, 1] / 2)
struct Levels
    accs::Vector{BinningAccumulator}
end
@testset "User types" begin
    s = free_system()
    test_refused(OperatorITCF, OperatorITCF(s, Mode{1}()), OperatorITCF(s, Mode{2}()), "type parameter")
    # a generated name does not identify a function in another session
    @test_throws "anonymous" state_of(OperatorITCF(s, (s, j) -> 1.0))

    levels(stream) = Levels([push!(BinningAccumulator(; stream), 1.0) for _ in 1:2])
    a = levels(1)
    pool!(a, levels(2))
    @test length.(a.accs) == [2, 2]
    b = Levels([BinningAccumulator(), BinningAccumulator()])
    read_observables!(state_of(a), (b,))
    @test length.(b.accs) == [2, 2]
    @test_throws ArgumentError pool!(a, Levels([BinningAccumulator()]))
    @test_throws ArgumentError pool!(BinningAccumulator(), TimeSeries(IOBuffer(), (ThermodynamicEnergy(s),)))
    @test parameter_hash(-0.0, UInt64(0)) == parameter_hash(0.0, UInt64(0))
end

@testset "The moves of a state file" begin
    s = pair_system()
    state(m) = (io = IOBuffer(); write_state(io, s, (m,)); take!(io))
    read_move(bytes, m) = (read_state!(IOBuffer(bytes), s, (m,)); m)
    for (a, b, field) in (
            (Permute(3), Permute(4), "slices"), (Swap(3), Swap(4), "slices"),
            (MultiTryDisplace(0.5; trials = 2), MultiTryDisplace(0.5; trials = 3), "trials"),
        )
        @test_throws field read_move(state(a), b)
    end
    # the tuned size is state; the weight and the targets of the tuning change no distribution
    @test move_size(read_move(state(Displace(0.5)), Displace(0.7; weight = 2.0))) == 0.5
    @test move_size(read_move(state(Reshape(3)), Reshape(4; target = (0.3, 0.5), scale = 1.25))) == 3
    # a corrupt value, `offset` bytes after the hashes of the type and the `n` fields
    hashes(n) = (io = IOBuffer(); write_state(io, s); position(io) + 12 + 8 + 8 * (n + 1))
    for (m, n, offset, value) in (
            (Reshape(3), 6, 0, 1), (OpenClose(4), 7, 160, -1.0), (OpenClose(4), 7, 208, 0x02),
        )
        bytes = state(m)
        at = hashes(n) + offset
        bytes[(at + 1):(at + sizeof(value))] = reinterpret(UInt8, [value])
        @test_throws ArgumentError read_move(bytes, m)
    end
end
