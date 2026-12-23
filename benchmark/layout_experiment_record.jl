# EXPERIMENT (ADR 0127, decision 5 of ADR 0121): record the neighbour queries that the moves of
# a thermalised system issue, so that benchmark/layout_experiment.jl replays real queries.
# `mark_within!` and `collect_partner_candidates!` are wrapped by more specific methods that log
# their arguments; the wrapped calls are the production calls (`invoke`), so the chain is
# unchanged. Run in its own process: the wrappers slow the queries.
#
#   julia --project=benchmark benchmark/layout_experiment_record.jl <contact|helium> <N> <state> <out> [attempts=N]
using PathIntegralMonteCarlo
using Serialization

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

const NEAR = Vector{Tuple{Vector{Float64}, Float64}}()
const PARTNER = Vector{Tuple{Vector{Float64}, Int, Float64, Float64}}()
const ON = Ref(false)

function install_hooks()
    @eval P function mark_within!(s::System, centre::SubArray{Float64, 1}, R::Float64)
        Main.ON[] && push!(Main.NEAR, (Float64[centre...], R))
        return invoke(mark_within!, Tuple{System, AbstractVector{Float64}, Float64}, s, centre, R)
    end
    @eval P function mark_within!(s::System, centre::Vector{Float64}, R::Float64)
        Main.ON[] && push!(Main.NEAR, (copy(centre), R))
        return invoke(mark_within!, Tuple{System, AbstractVector{Float64}, Float64}, s, centre, R)
    end
    sig = Tuple{System, AbstractVector{Float64}, Int, Float64, Float64, Int, Int, Int}
    @eval P function collect_partner_candidates!(s::System, o::SubArray{Float64, 1}, jm::Int, t::Float64, R::Float64, a::Int, b::Int, n0::Int)
        Main.ON[] && push!(Main.PARTNER, (Float64[o...], jm, t, R))
        return invoke(collect_partner_candidates!, $sig, s, o, jm, t, R, a, b, n0)
    end
    @eval P function collect_partner_candidates!(s::System, o::Vector{Float64}, jm::Int, t::Float64, R::Float64, a::Int, b::Int, n0::Int)
        Main.ON[] && push!(Main.PARTNER, (copy(o), jm, t, R))
        return invoke(collect_partner_candidates!, $sig, s, o, jm, t, R, a, b, n0)
    end
    return nothing
end

function main(args)
    workload, N, state, out = args[1], parse(Int, args[2]), args[3], args[4]
    kv = Dict(split(a, '=') for a in args[5:end])
    attempts = parse(Int, get(kv, "attempts", string(N)))
    s = build(workload, N)
    moves = canonical_moves(s)
    open(io -> read_state!(io, s, moves), state)
    install_hooks()
    result = Dict{String, Any}()
    for (i, m) in enumerate(moves)
        # the near queries and partner queries of this move alone
        empty!(NEAR); empty!(PARTNER)
        Base.invokelatest(measure!, s, (m,), (); steps = 10)            # compile the wrappers, tuned sizes stay frozen
        empty!(NEAR); empty!(PARTNER)
        ON[] = true
        Base.invokelatest(measure!, s, (m,), (); steps = attempts)
        ON[] = false
        name = string(nameof(typeof(m)))
        result["near_$name"] = copy(NEAR)
        result["partner_$name"] = copy(PARTNER)
        result["size_$name"] = P.move_size(m)
        result["weight_$name"] = m.weight
        emit(workload, N, "recorded_$(name)", "near=$(length(NEAR)) partner=$(length(PARTNER)) size=$(P.move_size(m))")
    end
    serialize(out, result)
    emit(workload, N, "written", out)
    return nothing
end

main(ARGS)
