# EXPERIMENT (ADR 0137): does the inner loop of the pair work vectorise? Counts vector instructions in the
# native code of the kernels that the moves call, for the He-4 table interaction in 3D.
#
#   julia --project=benchmark benchmark/pair_work_vectorisation.jl
#
# Lines: `result<TAB>kernel<TAB>…`: native lines, 256-bit vector instructions (ymm), packed double arithmetic
# (vmulpd, vaddpd, vfmadd…pd, vsubpd), scalar double arithmetic (…sd), gathers, conditional branches.
using PathIntegralMonteCarlo
using InteractiveUtils

const P = PathIntegralMonteCarlo
include(joinpath(@__DIR__, "large_n_common.jl"))

function report(name, f, types)
    io = IOBuffer()
    code_native(io, f, types; debuginfo = :none)
    n = String(take!(io))
    lines = split(n, '\n')
    packed = count(l -> occursin(r"\bv(mul|add|sub|div|fmadd\d*|fnmadd\d*|fmsub\d*|min|max|sqrt|round)pd\b", l), lines)
    scalar = count(l -> occursin(r"\bv(mul|add|sub|div|fmadd\d*|fnmadd\d*|fmsub\d*|min|max|sqrt|round)sd\b", l), lines)
    branches = count(l -> occursin(r"^\s+j(?!mp)\w+\s", l), lines)
    println("result\t", name, "\tlines=", length(lines), "\tymm=", count(l -> occursin("ymm", l), lines), "\tpacked_pd=", packed, "\tscalar_sd=", scalar, "\tgathers=", count(l -> occursin("vgather", l), lines), "\tcond_branches=", branches, "\tcalls=", count(l -> occursin(r"\bcall\b", l), lines))
end

s = build("helium", 256)
U = s.interaction
V = Vector{Float64}
A3 = Array{Float64, 3}
report("worldline_separations!(dim 3, across the M beads of one worldline)", P.worldline_separations!, (V, V, V, V, A3, Int, A3, Int, Float64, Int, Int))
report("slice_squared_distances!(dim 3, across particles)", P.slice_squared_distances!, (V, V, A3, Int, Float64, Int, Int))
report("indexed_slice_pair_link_geometry!(dim 3, exact, across listed particles)", P.indexed_slice_pair_link_geometry!, (V, V, V, Vector{Int}, V, V, A3, Int, Float64, Int, Int, Bool))
report("pair_action(table, one link)", P.pair_action, (typeof(U), Float64, Float64, Float64, Float64, Float64))
report("interpolate_link(table, one in-range link)", P.interpolate_link, (A3, typeof(U), Float64, Float64, Float64, Float64, Float64))
report("cubic_stencil", P.cubic_stencil, (Float64, Int))
report("mark_within!(cell path)", P.mark_within!, (typeof(s), V, Float64))

# time of the vectorisable kernels on this machine and code target (ns per call, minimum of 7 batches)
function ns_per_call(f, n)
    best = Inf
    for _ in 1:7
        t = time_ns()
        for _ in 1:n
            f()
        end
        best = min(best, (time_ns() - t) / n)
    end
    return best
end
a, b = rand(3, 64, 4) .* 30, rand(3, 64, 4) .* 30
sx, sy, sz, rr = zeros(64), zeros(64), zeros(64), zeros(64)
println("result\ttiming\tworldline_separations!(M=64, dim 3)\tns=", ns_per_call(() -> P.worldline_separations!(sx, sy, sz, rr, a, 1, b, 2, 36.0, 64, 3), 20000))
println("result\ttiming\tjulia_cpu_target\t", get(ENV, "JULIA_CPU_TARGET", "default"), "\tcpu=", Sys.CPU_NAME)

# Candidate layout of the same work: the 3 × M block of one worldline is contiguous, so the minimum-image difference
# of all 3M coordinates is one elementwise pass without a stride-3 load, and the squared norms are summed afterwards
# from the buffer (L1). Same arithmetic per coordinate as `worldline_separations!`, so the values are equal.
function flat_separations!(d::Vector{Float64}, rr::Vector{Float64}, a::Array{Float64, 3}, ca::Int, b::Array{Float64, 3}, cb::Int, L::Float64, M::Int)
    checkbounds(d, 1:(3M)); checkbounds(rr, 1:M); checkbounds(a, 1:3, 1:M, ca); checkbounds(b, 1:3, 1:M, cb)
    invL = inv(L)
    oa, ob = 3M * (ca - 1), 3M * (cb - 1)
    af, bf = vec(a), vec(b)
    @inbounds @simd for k in 1:(3M) # bounds: checked above
        d[k] = P.min_image_inv(af[oa + k] - bf[ob + k], L, invL)
    end
    @inbounds for j in 1:M # bounds: d has 3M entries
        x, y, z = d[3j - 2], d[3j - 1], d[3j]
        rr[j] = (x * x + y * y) + z * z
    end
    return nothing
end
d = zeros(192); rr2 = zeros(64)
flat_separations!(d, rr2, a, 1, b, 2, 36.0, 64)
P.worldline_separations!(sx, sy, sz, rr, a, 1, b, 2, 36.0, 64, 3)
println("result\ttiming\tflat_separations! equals the package values\t", rr2 == rr)
println("result\ttiming\tflat_separations!(M=64, dim 3)\tns=", ns_per_call(() -> flat_separations!(d, rr2, a, 1, b, 2, 36.0, 64), 20000))
io = IOBuffer(); code_native(io, flat_separations!, (V, V, A3, Int, A3, Int, Float64, Int); debuginfo = :none)
n = String(take!(io)); println("result\ttiming\tflat_separations! native\tymm=", count("ymm", n), " zmm=", count("zmm", n), " gathers=", count("vgather", n))
