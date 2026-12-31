# Results of another setting are never pooled into, nor read from a file into, an observable: for every exported
# observable, each keyword of its constructor and each other positional argument is changed once, and `pool!`,
# `pool_state!` and `read_observables!` must refuse it by name. The observables and their keywords are found by
# reflection, so a new one is covered as it is exported.
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: observe!, pool!

const CELL = Box(Periodic(4.0); dim = 2)
pair_system(; β = 1.0, cell = CELL, kwargs...) = System(NoPotential(), HarmonicInteraction(1.0); N = 2, M = 8, β, cell, seed = 1, kwargs...)
trap_system(; kwargs...) = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), seed = 1, initial_extent = 2.0, kwargs...)
free_system(; β = 1.0, cell = CELL, kwargs...) = System(NoPotential(); N = 2, M = 8, β, cell, seed = 1, kwargs...)
# an observable is built on the first of these that it accepts
const SYSTEMS = (
    trap_system(), pair_system(), free_system(), free_system(; ensemble = GrandCanonical(0.5; capacity = 4)),
    pair_system(; cell = Box(Periodic(4.0); dim = 3)), trap_system(; time = OpenTime(GaussianTrial(0.5))),
)
const MOVES = (Displace(0.5), Reshape(3), OpenClose(4), AdvanceRecede(2), Swap(3))

# The positional arguments after the system, one set per variant: `()` where there are none.
const ARGUMENTS = Dict(
    ControlVariateEnergy => (s -> (), s -> ((ThermodynamicEnergy(s), CentroidVirialEnergy(s; window = 2)),)),
    WindingSuperfluidFraction => (s -> (), s -> (Cells(3),), s -> (Cells(4),)),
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

observable_types() = [T for T in (getfield(PathIntegralMonteCarlo, n) for n in names(PathIntegralMonteCarlo)) if T isa Type && T !== TimeSeries && hasmethod(observe!, Tuple{T, System})]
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

@testset "A move of other fixed parameters is refused" begin
    s = pair_system()
    for (a, b) in (
            (Displace(0.5), Displace(0.5; weight = 2.0)), (Permute(3), Permute(4)), (MultiTryDisplace(0.5; trials = 2), MultiTryDisplace(0.5; trials = 3)),
        )
        io = IOBuffer()
        write_state(io, s, (a,))
        @test refuses(() -> read_state!(seekstart(io), s, (b,)), typeof(b))
    end
    # a tuned size is state: the file restores it
    io = IOBuffer()
    write_state(io, s, (Displace(0.5),))
    m = Displace(0.7)
    read_state!(seekstart(io), s, (m,))
    @test move_size(m) == 0.5
end
