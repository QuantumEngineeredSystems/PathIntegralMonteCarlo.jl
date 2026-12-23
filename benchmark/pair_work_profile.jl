# EXPERIMENT (ADR 0137, issue #325): where the time of one attempt of each canonical move goes at
# large N, and how much pair work it does. Reads package internals (the experiment replaces
# methods with counting wrappers, as benchmark/layout_experiment_record.jl did), so it is not
# part of the benchmark suite.
#
#   julia --project=benchmark benchmark/pair_work_profile.jl <workload> <N> [state=<file>] [therm=8] [seconds=40] [count_attempts=2000]
#
# `state` is read when the file exists and written after thermalisation when it does not.
# Per move, alone on the frozen thermalised state:
#   time<TAB>…<TAB>us_per_attempt            median of three samples
#   profile<TAB>…<TAB>category<TAB>percent  self time by category (samples whose innermost package frame is in it)
#   profile<TAB>…<TAB>self<TAB>percent<TAB>function file:line   the 25 largest self lines
#   count<TAB>…<TAB>key<TAB>per_attempt      hardware-independent counts (second pass, counting wrappers)
using PathIntegralMonteCarlo
using Profile

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

const SRC = dirname(pathof(PathIntegralMonteCarlo))

# function name -> category of the split table of ADR 0137
const CATEGORIES = [
    "query" => [:mark_within!, :mark_within_cells!, :visit_cell!, :collect_partner_candidates!, :mark_near!, :window_radius, :max_distance, :insertion_sort!, :mark_all!, :partner_pass!, :slice_squared_distances!],
    "geometry" => [
        :worldline_separations!, :worldline_squared_distances!, :worldline_link_geometry, :slice_pair_link_geometry!, :indexed_slice_pair_link_geometry!,
        :joint_link, :link_geometry, :min_image, :min_image_inv, :squared_distance, :apart, :torus_distance, :relative_displacement, :gather_chain!, :shift_rounding,
    ],
    "potential" => [
        :pair_action, :interpolate_link, :cubic_stencil, :angle_stencil, :wall_log_weight, :inside_core, :beyond_table, :slice_pair_action, :slice_pair_action_at,
        :interpolate_table, :table_cell, :bead_term, :slice_bead_pair_action, :bead_potential, :interior_potential_change!,
    ],
    "cache" => [:commit_pairs!, :commit_worldline_pairs!, :clear_links!],
    "state_write" => [:move_worldline!, :write_chain!, :refresh_bounds!, :cell_update!, :cell_relabel_last!, :cell_insert!, :refresh_bounds_and_cells!, :invalidate_forces!],
    "proposal" => [:propose_bridge!, :metropolis, :uniform, :choice_stream, :rand, :collect_cycle!, :clear_cycle!, :wrap, :free_log_propagator, :torus_log_propagator, :images_vanish, :collect_permute_candidates!],
]
const CATEGORY_OF = Dict{Symbol, String}(f => c for (c, fs) in CATEGORIES for f in fs)

function frame_symbol(f)
    return f.func
end

function aggregate(data, lidict; innermost = :measure!)
    self_line, self_cat, inclusive = Dict{String, Int}(), Dict{String, Int}(), Dict{String, Int}()
    total = 0
    sample = UInt[]
    function flush_sample()
        isempty(sample) && return
        frames = Base.StackTraces.StackFrame[]
        for ip in sample
            append!(frames, lidict[ip])
        end
        if any(f -> f.func === :measure! || f.func === :sweep!, frames)
            total += 1
            pk = filter(f -> startswith(string(f.file), SRC), frames)
            isempty(pk) && (pk = frames)
            leaf = first(pk)
            key = string(leaf.func, "\t", basename(string(leaf.file)), ":", leaf.line)
            self_line[key] = get(self_line, key, 0) + 1
            # the innermost frame of the stack that has a category names the sample
            cat = "rest"
            for f in pk
                c = get(CATEGORY_OF, f.func, "")
                isempty(c) && continue
                cat = c
                break
            end
            self_cat[cat] = get(self_cat, cat, 0) + 1
            for k in unique(string(f.func) for f in pk)
                inclusive[k] = get(inclusive, k, 0) + 1
            end
        end
        empty!(sample)
    end
    for ip in data
        ip == 0 ? flush_sample() : push!(sample, ip)
    end
    flush_sample()
    return self_line, self_cat, inclusive, total
end

# ---- counting wrappers (second pass) ----------------------------------------------------------

const COUNTS = Dict{String, Float64}()
const ON = Ref(false)
bump!(k, v = 1.0) = (COUNTS[k] = get(COUNTS, k, 0.0) + v; nothing)

function install_counters(s)
    T = typeof(s.interaction)
    @eval P function pair_action(U::$T, rr::Float64, rr′::Float64, dd::Float64, τ::Float64, λ::Float64)
        if Main.ON[]
            g = U.grid
            if inside_core(g, rr, rr′)
                Main.bump!("pair_action_core")
            elseif beyond_table(g, rr, rr′)
                Main.bump!("pair_action_beyond")
            else
                Main.bump!("pair_action_table")
            end
        end
        return invoke(pair_action, Tuple{$T, Any, Any, Any, Any, Any}, U, rr, rr′, dd, τ, λ)
    end
    for C in (:(SubArray{Float64, 1}), :(Vector{Float64}))
        @eval P function mark_within!(s::System, centre::$C, R::Float64)
            r = invoke(mark_within!, Tuple{System, AbstractVector{Float64}, Float64}, s, centre, R)
            if Main.ON[]
                Main.bump!("queries")
                Main.bump!("near_listed", s.work.nnear[])
                Main.bump!("scan_queries", cells_ready(s) ? 0.0 : 1.0)
                cl = s.cells
                D = R + interaction_range(s.interaction) * (1 + 1.0e-9) + cl.max_radius[]
                k = floor(Int, D * cl.inv_cell * (1 + 1.0e-9)) + 1
                span = 2k + 1
                # the condition of mark_within! for reading cells instead of scanning every worldline
                took = cells_ready(s) && D * cl.inv_cell < cl.ncells / 2 && span < cl.ncells && 4 * span^s.dim <= length(cl.occupancy)
                Main.bump!("cell_path_queries", took ? 1.0 : 0.0)
                Main.bump!("reach_in_cells_sum", D * cl.inv_cell)
            end
            return r
        end
    end
    @eval P function displace_pair_uncached!(
            s::System, b::Array{Float64, 3}, c::Int, c′::Int, cb::Int, cb′::Int, p::Int, q::Int, open::Bool, logratio::Float64,
        )
        Main.ON[] && Main.bump!("displace_neighbours_evaluated")
        return invoke(
            displace_pair_uncached!, Tuple{System, AbstractArray{Float64, 3}, Int, Int, Int, Int, Int, Int, Bool, Float64},
            s, b, c, c′, cb, cb′, p, q, open, logratio,
        )
    end
    for A in (:(SubArray{Float64, 1}), :(Vector{Float64}))
        @eval P function pair_sum_trial!(s::System, a::$A, a′::$A, j::Int, skip1::Int, skip2::Int, i::Int, slot::Int)
            if Main.ON[]
                Main.bump!("pair_sum_trial_calls")
                Main.bump!("pair_sum_trial_terms", s.work.nnear[])
            end
            return invoke(pair_sum_trial!, Tuple{System, AbstractVector{Float64}, AbstractVector{Float64}, Int, Int, Int, Int, Int}, s, a, a′, j, skip1, skip2, i, slot)
        end
    end
    return nothing
end

function main(args)
    workload, N = args[1], parse(Int, args[2])
    kv = Dict(split(a, '=') for a in args[3:end])
    therm, seconds = parse(Int, get(kv, "therm", "8")), parse(Float64, get(kv, "seconds", "40"))
    count_attempts = parse(Int, get(kv, "count_attempts", "2000"))
    only = haskey(kv, "moves") ? split(kv["moves"], ",") : String[]
    s = build(workload, N)
    moves = canonical_moves(s)
    k = sweep_steps(s)
    statefile = get(kv, "state", "")
    if !isempty(statefile) && isfile(statefile)
        open(io -> read_state!(io, s, moves), statefile)
        emit(workload, N, "state_read", statefile)
    else
        thermalise!(s, moves; steps = 2)
        for c in 1:therm
            emit(workload, N, "therm_sweep_$(c)_s", timed(() -> thermalise!(s, moves; steps = k)))
        end
        isempty(statefile) || (open(io -> write_state(io, s, moves), statefile, "w"); emit(workload, N, "state_written", statefile))
    end
    while true  # freeze the step sizes
        try
            measure!(s, moves, (); steps = 100)
            break
        catch err
            err isa ArgumentError || rethrow()
            thermalise!(s, moves; steps = k)
        end
    end
    cl = s.cells
    emit(workload, N, "cells", "ncells_per_axis=$(cl.ncells) cell_size=$(1 / cl.inv_cell) slots=$(P.cell_slots(cl)) max_radius=$(cl.max_radius[]) interaction_range=$(P.interaction_range(s.interaction)) L=$(s.L)")
    emit(workload, N, "cpu", Sys.CPU_NAME * " " * first(Sys.cpu_info()).model)
    emit(workload, N, "spilled", P.spilled_worldlines(s))
    for (i, m) in enumerate(moves)
        emit(workload, N, "move_$(nameof(typeof(m)))_size", move_size(m))
        emit(workload, N, "move_$(nameof(typeof(m)))_weight", m.weight)
    end
    # time per attempt, then the profile, one move alone
    for m in moves
        name = string(nameof(typeof(m)))
        isempty(only) || name in only || continue
        one = (m,)
        measure!(s, one, (); steps = 20)
        probe = timed(() -> measure!(s, one, (); steps = 50)) / 50
        n = max(50, round(Int, seconds / 3 / probe))
        t = [timed(() -> measure!(s, one, (); steps = n)) for _ in 1:3]
        emit(workload, N, "time\t$name\tus_per_attempt", 1.0e6 * median(t) / n)
        Profile.clear()
        Profile.init(; n = 20_000_000, delay = 0.001)
        np = max(100, round(Int, seconds / probe))
        Profile.@profile measure!(s, one, (); steps = np)
        data = Profile.fetch(; include_meta = false)
        lidict = Profile.getdict(data)
        self_line, self_cat, inclusive, total = aggregate(data, lidict)
        emit(workload, N, "profile\t$name\tsamples", total)
        for (c, v) in sort!(collect(self_cat); by = last, rev = true)
            emit(workload, N, "profile\t$name\tcategory\t$c", round(100v / total; digits = 2))
        end
        for (c, v) in sort!(collect(self_line); by = last, rev = true)[1:min(25, length(self_line))]
            emit(workload, N, "profile\t$name\tself\t$c", round(100v / total; digits = 2))
        end
        for (c, v) in sort!(collect(inclusive); by = last, rev = true)[1:min(25, length(inclusive))]
            emit(workload, N, "profile\t$name\tinclusive\t$c", round(100v / total; digits = 2))
        end
    end
    # hardware-independent counts
    install_counters(s)
    for m in moves
        name = string(nameof(typeof(m)))
        isempty(only) || name in only || continue
        one = (m,)
        Base.invokelatest(measure!, s, one, (); steps = 10)
        empty!(COUNTS)
        ON[] = true
        Base.invokelatest(measure!, s, one, (); steps = count_attempts)
        ON[] = false
        for (key, v) in sort!(collect(COUNTS))
            emit(workload, N, "count\t$name\t$key", round(v / count_attempts; sigdigits = 5))
        end
    end
    return nothing
end

main(ARGS)
