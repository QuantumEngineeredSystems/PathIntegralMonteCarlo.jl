# Periodic box [-L/2, L/2)^dim of side L, and free-particle bridges.

# The common axis of four vectors, which the loops over them index: their axes are compared pairwise.
# `eachindex` of four arrays builds its mismatch message from a splatted tuple, which a trimmed binary
# cannot always resolve.
@inline function shared_axis(a::AbstractVector, b::AbstractVector, c::AbstractVector, d::AbstractVector)
    axes(a) == axes(b) == axes(c) == axes(d) || throw(DimensionMismatch("the four vectors must share their axes"))
    return eachindex(a)
end

# `clamp(floor(Int, x), lo, hi)` without `InexactError` control flow: clamping to `[lo, hi]` before
# truncation keeps GPUCompiler from hoisting unreachable exception paths across `@noinline` boundaries.
@inline function clamped_floor(x::Float64, lo::Int, hi::Int)
    lo_f = Float64(lo)
    xc = ifelse(isnan(x), lo_f, clamp(x, lo_f, Float64(hi)))
    return unsafe_trunc(Int, floor(xc))
end

# Non-negative integer power `base^dim` for spatial dimensions, without the negative-exponent throw path.
@inline function pow_dim(base::Int, dim::Int)
    dim == 1 && return base
    dim == 2 && return base * base
    dim == 3 && return base * base * base
    p = 1
    for _ in 1:dim
        p *= base
    end
    return p
end

"""
Map a coordinate into the periodic interval [-L/2, L/2). A coordinate of the interval is
returned as it is, so wrapping is idempotent and never moves a stored bead. The result lies
in the interval for every finite input.
"""
@inline function wrap(x::Float64, L::Float64)
    h = L / 2
    # |x| < L/2 gives |x/L| < 1/2 after rounding too, hence the period 0 and y = x exactly;
    # the ties ±1/2 round to the even period 0
    y = x - L * round(x / L)
    # the nearest period leaves y in [-L/2, L/2] up to a few units in the last place: bring
    # the lower excess back by one period, and identify y at or above L/2 with -L/2. For
    # y < -L/2 the sum y + L is exact and below L/2; it lies below -L/2 only for |x| beyond
    # 2⁵³ periods, where a float resolves no position in the box. Both tests read y alone,
    # so they do not wait for each other.
    a = y + L
    return ifelse(y < -h, ifelse(a < -h, -h, a), ifelse(y >= h, -h, y))
end

"""
Minimum-image representative of a coordinate difference. It multiplies by 1/L, which a loop
over coordinates computes once, instead of dividing every difference by L; the nearest
period differs from that of dx/L only where dx is within rounding of a half period, where
both images are a minimum image.
"""
@inline min_image(dx::Float64, L::Float64) = dx - L * round(dx * inv(L))

"""
The minimum-image separation `a - b` in a box of side `L`, as a vector: the argument of
[`pair_gradient_vec`](@ref PathIntegralMonteCarlo.pair_gradient_vec), which keeps the force loops free of a
buffer for it. The first three components are evaluated once, when it is built, and live in
registers; a component beyond the third is evaluated when read.
"""
struct Separation{A <: AbstractVector{Float64}, B <: AbstractVector{Float64}} <: AbstractVector{Float64}
    a::A
    b::B
    L::Float64
    x::Float64
    y::Float64
    z::Float64
end
Base.@propagate_inbounds function Separation(a::AbstractVector{Float64}, b::AbstractVector{Float64}, L::Float64)
    @boundscheck (axes(a) == axes(b) || throw(DimensionMismatch("the two vectors must share their axes")))
    n = length(a)
    x = n >= 1 ? min_image(a[1] - b[1], L) : 0.0
    y = n >= 2 ? min_image(a[2] - b[2], L) : 0.0
    z = n >= 3 ? min_image(a[3] - b[3], L) : 0.0
    return Separation(a, b, L, x, y, z)
end
Base.size(Δ::Separation) = size(Δ.a)
Base.@propagate_inbounds Base.getindex(Δ::Separation, d::Int) = d == 1 ? Δ.x : d == 2 ? Δ.y : d == 3 ? Δ.z : min_image(Δ.a[d] - Δ.b[d], Δ.L)

"""The squared length Σ_d Δ[d]² of a separation."""
@inline function squared_norm(Δ::AbstractVector{Float64})
    rr = 0.0
    # bounds: eachindex of Δ
    @inbounds for d in eachindex(Δ)
        rr += Δ[d]^2
    end
    return rr
end

@inline function squared_norm(Δ::Separation)
    n = length(Δ.a)
    rr = n >= 1 ? Δ.x^2 : 0.0
    n >= 2 && (rr += Δ.y^2)
    n >= 3 && (rr += Δ.z^2)
    for d in 4:n
        # bounds: d ∈ 4:length(Δ.a), and Separation enforces axes(Δ.a) == axes(Δ.b)
        rr += @inbounds Δ[d]^2
    end
    return rr
end

"""Squared minimum-image distance |x - y|² between two points of the box."""
Base.@propagate_inbounds @inline function squared_distance(x::AbstractVector{Float64}, y::AbstractVector{Float64}, L::Float64)
    @boundscheck (axes(x) == axes(y) || throw(DimensionMismatch("the two vectors must share their axes")))
    rr = 0.0
    @inbounds for d in eachindex(x) # bounds: axes match by check above (or caller invariant)
        rr += min_image(x[d] - y[d], L)^2
    end
    return rr
end

@inline min_image_inv(dx::Float64, L::Float64, invL::Float64) = dx - L * round(dx * invL)

"""
Squared minimum-image distances `out[q] = |a - r[:, j, q]|²` for `q in 1:n`.
Specialised on `dim ∈ 1:3` so the inner coordinate loop is unrolled and LLVM auto-vectorises
across `q` without reassociating any sum.
"""
Base.@propagate_inbounds function slice_squared_distances!(
        out::AbstractVector{Float64}, a::AbstractVector{Float64}, r::AbstractArray{Float64, 3},
        j::Int, L::Float64, n::Int, dim::Int,
    )
    @boundscheck checkbounds(out, 1:n)
    @boundscheck checkbounds(a, 1:dim)
    @boundscheck checkbounds(r, 1:dim, j, 1:n)
    invL = inv(L)
    if dim == 3
        ax, ay, az = @inbounds a[1], a[2], a[3] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            dx = min_image_inv(ax - r[1, j, q], L, invL)
            dy = min_image_inv(ay - r[2, j, q], L, invL)
            dz = min_image_inv(az - r[3, j, q], L, invL)
            out[q] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        ax, ay = @inbounds a[1], a[2] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            dx = min_image_inv(ax - r[1, j, q], L, invL)
            dy = min_image_inv(ay - r[2, j, q], L, invL)
            out[q] = dx * dx + dy * dy
        end
    elseif dim == 1
        ax = @inbounds a[1] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            dx = min_image_inv(ax - r[1, j, q], L, invL)
            out[q] = dx * dx
        end
    else
        @inbounds for q in 1:n # bounds: checked above
            out[q] = squared_distance(a, view(r, :, j, q), L)
        end
    end
    return nothing
end

"""
Squared minimum-image distances `out[q] = |x[:, p] - x[:, q]|²` for `q in (p + 1):n`.
Specialised on `dim ∈ 1:3` for auto-vectorisation across `q`.
"""
function matrix_squared_distances!(
        out::AbstractVector{Float64}, x::AbstractMatrix{Float64}, p::Int, L::Float64, n::Int, dim::Int,
    )
    checkbounds(out, 1:n)
    checkbounds(x, 1:dim, 1:n)
    invL = inv(L)
    if dim == 3
        px, py, pz = @inbounds x[1, p], x[2, p], x[3, p] # bounds: checked above
        @inbounds for q in (p + 1):n # bounds: checked above
            dx = min_image_inv(px - x[1, q], L, invL)
            dy = min_image_inv(py - x[2, q], L, invL)
            dz = min_image_inv(pz - x[3, q], L, invL)
            out[q] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        px, py = @inbounds x[1, p], x[2, p] # bounds: checked above
        @inbounds for q in (p + 1):n # bounds: checked above
            dx = min_image_inv(px - x[1, q], L, invL)
            dy = min_image_inv(py - x[2, q], L, invL)
            out[q] = dx * dx + dy * dy
        end
    elseif dim == 1
        px = @inbounds x[1, p] # bounds: checked above
        @inbounds for q in (p + 1):n # bounds: checked above
            dx = min_image_inv(px - x[1, q], L, invL)
            out[q] = dx * dx
        end
    else
        @inbounds for q in (p + 1):n # bounds: checked above
            out[q] = squared_distance(view(x, :, p), view(x, :, q), L)
        end
    end
    return nothing
end

# In-place ascending heapsort of `a[1:n]`: no recursion, no allocation and nothing that throws,
# so that it compiles in a device kernel and under `juliac --trim=safe`, in O(n log n) worst case.
function heapsort!(a::AbstractVector{Float64}, n::Int)
    checkbounds(a, 1:n)
    # bounds: every index below is in 1:n, the children 2i and 2i + 1 are tested against `last`
    # before they are read, and the root and the last element are in 1:n by the check above
    @inbounds begin
        for root in (n ÷ 2):-1:1
            sift_down!(a, root, n)
        end
        for last in n:-1:2
            a[1], a[last] = a[last], a[1]
            sift_down!(a, 1, last - 1)
        end
    end
    return nothing
end

@inline function sift_down!(a::AbstractVector{Float64}, root::Int, last::Int)
    # bounds: root ∈ 1:last and last ≤ length(a) (heapsort!), the children are tested against last
    @inbounds begin
        v = a[root]
        child = 2 * root
        while child <= last
            child < last && a[child + 1] > a[child] && (child += 1)
            a[child] > v || break
            a[root] = a[child]
            root = child
            child = 2 * root
        end
        a[root] = v
    end
    return nothing
end

"""
    sum_pair_squared_distances!(buf, x, n, L, dim)

Sum of the squared minimum-image distances over the pairs p < q of the columns 1..n of the
`dim × n` matrix `x` in a periodic box of side `L`, in O(dim n log n) and exact up to rounding
(ADR 0123). The squared minimum-image distance is a sum over axes, and f(d) = (d - L round(d/L))²
is L-periodic, so on one axis the sum is unchanged by a common shift of the coordinates. The
coordinates are shifted to their circular mean and folded into [-L/2, L/2], which puts a cloud
of small spread at the origin whatever its position and the seam of the box, so the sums below
do not cancel; in sorted order a pair at distance d ∈ [0, L] has f = d² for d ≤ L/2 and
(d - L)² beyond, and for each q the partners at d ≤ L/2 are a contiguous run that moves forward
with q, so the sums over the partners follow from running sums of the coordinates and their
squares. `buf` holds at least n entries and is overwritten.
"""
function sum_pair_squared_distances!(buf::AbstractVector{Float64}, x::AbstractMatrix{Float64}, n::Int, L::Float64, dim::Int)
    checkbounds(buf, 1:n)
    checkbounds(x, 1:dim, 1:n)
    invL, halfL = inv(L), L / 2
    y = view(buf, 1:n)
    total = 0.0
    for d in 1:dim
        sc = ss = 0.0
        @inbounds for p in 1:n # bounds: checked above
            sn, cs = sincos((2π * invL) * x[d, p])
            ss += sn
            sc += cs
        end
        ref = atan(ss, sc) * (L / 2π)
        @inbounds for p in 1:n # bounds: checked above
            y[p] = min_image_inv(x[d, p] - ref, L, invL)
        end
        heapsort!(y, n)
        # the partners p < q at distance at most L/2 are lo:(q - 1), the others 1:(lo - 1)
        lo = 1
        s1w = s2w = s1f = s2f = 0.0
        @inbounds for q in 1:n # bounds: q ∈ 1:n, lo ∈ 1:q, and y has n entries
            yq = y[q]
            while lo < q && yq - y[lo] > halfL
                yl = y[lo]
                s1w -= yl
                s2w -= yl * yl
                s1f += yl
                s2f += yl * yl
                lo += 1
            end
            u = yq - L
            total += (q - lo) * yq * yq - 2 * yq * s1w + s2w + (lo - 1) * u * u - 2 * u * s1f + s2f
            s1w += yq
            s2w += yq * yq
        end
    end
    return total
end

"""
Squared minimum-image distances `out[j] = |a[:, j, ca] - b[:, j, cb]|²` for `j in 1:M`.
Specialised on `dim ∈ 1:3` for auto-vectorisation across `j`.
"""
function worldline_squared_distances!(
        out::AbstractVector{Float64}, a::AbstractArray{Float64, 3}, ca::Int,
        b::AbstractArray{Float64, 3}, cb::Int, L::Float64, M::Int, dim::Int,
    )
    checkbounds(out, 1:M)
    checkbounds(a, 1:dim, 1:M, ca)
    checkbounds(b, 1:dim, 1:M, cb)
    invL = inv(L)
    if dim == 3
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_inv(a[1, j, ca] - b[1, j, cb], L, invL)
            dy = min_image_inv(a[2, j, ca] - b[2, j, cb], L, invL)
            dz = min_image_inv(a[3, j, ca] - b[3, j, cb], L, invL)
            out[j] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_inv(a[1, j, ca] - b[1, j, cb], L, invL)
            dy = min_image_inv(a[2, j, ca] - b[2, j, cb], L, invL)
            out[j] = dx * dx + dy * dy
        end
    elseif dim == 1
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_inv(a[1, j, ca] - b[1, j, cb], L, invL)
            out[j] = dx * dx
        end
    else
        @inbounds for j in 1:M # bounds: checked above
            out[j] = squared_distance(view(a, :, j, ca), view(b, :, j, cb), L)
        end
    end
    return nothing
end

"""
Minimum-image separation components `(sx[j], sy[j], sz[j])` and squared norm `rr[j]` of
`a[:, j, ca] - b[:, j, cb]` for `j in 1:M` and `dim ∈ 1:3`. Separate component vectors let
LLVM prove no aliasing and auto-vectorise across `j`.
"""
function worldline_separations!(
        sx::AbstractVector{Float64}, sy::AbstractVector{Float64}, sz::AbstractVector{Float64}, rr::AbstractVector{Float64},
        a::AbstractArray{Float64, 3}, ca::Int, b::AbstractArray{Float64, 3}, cb::Int, L::Float64, M::Int, dim::Int,
    )
    checkbounds(rr, 1:M)
    checkbounds(sx, 1:M)
    dim >= 2 && checkbounds(sy, 1:M)
    dim >= 3 && checkbounds(sz, 1:M)
    checkbounds(a, 1:dim, 1:M, ca)
    checkbounds(b, 1:dim, 1:M, cb)
    invL = inv(L)
    if dim == 3
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_inv(a[1, j, ca] - b[1, j, cb], L, invL)
            dy = min_image_inv(a[2, j, ca] - b[2, j, cb], L, invL)
            dz = min_image_inv(a[3, j, ca] - b[3, j, cb], L, invL)
            sx[j] = dx
            sy[j] = dy
            sz[j] = dz
            rr[j] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_inv(a[1, j, ca] - b[1, j, cb], L, invL)
            dy = min_image_inv(a[2, j, ca] - b[2, j, cb], L, invL)
            sx[j] = dx
            sy[j] = dy
            rr[j] = dx * dx + dy * dy
        end
    else
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_inv(a[1, j, ca] - b[1, j, cb], L, invL)
            sx[j] = dx
            rr[j] = dx * dx
        end
    end
    return nothing
end

"""
Primitive-link geometry `(rr[q], rr′[q], dd[q])` for `a → a′` against `r[:, j, q] → r[:, j+1, q]`
over `q in 1:n` (`dim ∈ 1:3`, non-exact propagator, `j < M`). Specialised on `dim` so LLVM
auto-vectorises across `q`.
"""
function slice_pair_link_geometry!(
        rr::AbstractVector{Float64}, rr′::AbstractVector{Float64}, dd::AbstractVector{Float64},
        a::AbstractVector{Float64}, a′::AbstractVector{Float64}, r::AbstractArray{Float64, 3},
        j::Int, L::Float64, n::Int, dim::Int,
    )
    checkbounds(rr, 1:n)
    checkbounds(rr′, 1:n)
    checkbounds(dd, 1:n)
    checkbounds(a, 1:dim)
    checkbounds(a′, 1:dim)
    checkbounds(r, 1:dim, j:(j + 1), 1:n)
    invL = inv(L)
    halfL = L / 2
    j′ = j + 1
    if dim == 3
        ax, ay, az = @inbounds a[1], a[2], a[3] # bounds: checked above
        a′x, a′y, a′z = @inbounds a′[1], a′[2], a′[3]
        @inbounds for q in 1:n # bounds: checked above
            rx = min_image_inv(ax - r[1, j, q], L, invL)
            ry = min_image_inv(ay - r[2, j, q], L, invL)
            rz = min_image_inv(az - r[3, j, q], L, invL)
            r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
            r′y = min_image_inv(a′y - r[2, j′, q], L, invL)
            r′z = min_image_inv(a′z - r[3, j′, q], L, invL)
            Δx = r′x - rx
            Δy = r′y - ry
            Δz = r′z - rz
            Δx = ifelse(abs(Δx) > halfL, Δx - copysign(L, Δx), Δx)
            Δy = ifelse(abs(Δy) > halfL, Δy - copysign(L, Δy), Δy)
            Δz = ifelse(abs(Δz) > halfL, Δz - copysign(L, Δz), Δz)
            rr[q] = (rx * rx + ry * ry) + rz * rz
            rr′[q] = (r′x * r′x + r′y * r′y) + r′z * r′z
            dd[q] = (Δx * Δx + Δy * Δy) + Δz * Δz
        end
    elseif dim == 2
        ax, ay = @inbounds a[1], a[2] # bounds: checked above
        a′x, a′y = @inbounds a′[1], a′[2]
        @inbounds for q in 1:n # bounds: checked above
            rx = min_image_inv(ax - r[1, j, q], L, invL)
            ry = min_image_inv(ay - r[2, j, q], L, invL)
            r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
            r′y = min_image_inv(a′y - r[2, j′, q], L, invL)
            Δx = r′x - rx
            Δy = r′y - ry
            Δx = ifelse(abs(Δx) > halfL, Δx - copysign(L, Δx), Δx)
            Δy = ifelse(abs(Δy) > halfL, Δy - copysign(L, Δy), Δy)
            rr[q] = rx * rx + ry * ry
            rr′[q] = r′x * r′x + r′y * r′y
            dd[q] = Δx * Δx + Δy * Δy
        end
    else
        ax = @inbounds a[1] # bounds: checked above
        a′x = @inbounds a′[1]
        @inbounds for q in 1:n # bounds: checked above
            rx = min_image_inv(ax - r[1, j, q], L, invL)
            r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
            Δx = r′x - rx
            Δx = ifelse(abs(Δx) > halfL, Δx - copysign(L, Δx), Δx)
            rr[q] = rx * rx
            rr′[q] = r′x * r′x
            dd[q] = Δx * Δx
        end
    end
    return nothing
end

"""
Link geometry `(rr[k], rr′[k], dd[k])` for `a → a′` against `r[:, j, near[k]] → r[:, j+1, near[k]]`
over `k in 1:n` (`dim ∈ 1:3`, `j < M`). Specialised on `dim` and `exact` with independent SoA
writes so LLVM vectorises across `k` with zero floating-point reassociation.
"""
Base.@propagate_inbounds function indexed_slice_pair_link_geometry!(
        rr::AbstractVector{Float64}, rr′::AbstractVector{Float64}, dd::AbstractVector{Float64},
        near::AbstractVector{Int}, a::AbstractVector{Float64}, a′::AbstractVector{Float64},
        r::AbstractArray{Float64, 3}, j::Int, L::Float64, n::Int, dim::Int, exact::Bool,
    )
    checkbounds(rr, 1:n)
    checkbounds(rr′, 1:n)
    checkbounds(dd, 1:n)
    checkbounds(near, 1:n)
    checkbounds(a, 1:dim)
    checkbounds(a′, 1:dim)
    checkbounds(r, 1:dim, j:(j + 1), :)
    @boundscheck for k in 1:n
        checkbounds(r, 1:dim, j:(j + 1), near[k])
    end
    invL = inv(L)
    halfL = L / 2
    j′ = j + 1
    if dim == 3
        ax, ay, az = @inbounds a[1], a[2], a[3] # bounds: checked above
        a′x, a′y, a′z = @inbounds a′[1], a′[2], a′[3] # bounds: checked above
        if exact
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_inv(ax - r[1, j, q], L, invL)
                ry = min_image_inv(ay - r[2, j, q], L, invL)
                rz = min_image_inv(az - r[3, j, q], L, invL)
                r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
                r′y = min_image_inv(a′y - r[2, j′, q], L, invL)
                r′z = min_image_inv(a′z - r[3, j′, q], L, invL)
                Δx = r′x - rx
                Δy = r′y - ry
                Δz = r′z - rz
                rr[k] = (rx * rx + ry * ry) + rz * rz
                rr′[k] = (r′x * r′x + r′y * r′y) + r′z * r′z
                dd[k] = (Δx * Δx + Δy * Δy) + Δz * Δz
            end
        else
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_inv(ax - r[1, j, q], L, invL)
                ry = min_image_inv(ay - r[2, j, q], L, invL)
                rz = min_image_inv(az - r[3, j, q], L, invL)
                r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
                r′y = min_image_inv(a′y - r[2, j′, q], L, invL)
                r′z = min_image_inv(a′z - r[3, j′, q], L, invL)
                Δx = r′x - rx
                Δy = r′y - ry
                Δz = r′z - rz
                Δx = ifelse(abs(Δx) > halfL, Δx - copysign(L, Δx), Δx)
                Δy = ifelse(abs(Δy) > halfL, Δy - copysign(L, Δy), Δy)
                Δz = ifelse(abs(Δz) > halfL, Δz - copysign(L, Δz), Δz)
                rr[k] = (rx * rx + ry * ry) + rz * rz
                rr′[k] = (r′x * r′x + r′y * r′y) + r′z * r′z
                dd[k] = (Δx * Δx + Δy * Δy) + Δz * Δz
            end
        end
    elseif dim == 2
        ax, ay = @inbounds a[1], a[2] # bounds: checked above
        a′x, a′y = @inbounds a′[1], a′[2] # bounds: checked above
        if exact
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_inv(ax - r[1, j, q], L, invL)
                ry = min_image_inv(ay - r[2, j, q], L, invL)
                r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
                r′y = min_image_inv(a′y - r[2, j′, q], L, invL)
                Δx = r′x - rx
                Δy = r′y - ry
                rr[k] = rx * rx + ry * ry
                rr′[k] = r′x * r′x + r′y * r′y
                dd[k] = Δx * Δx + Δy * Δy
            end
        else
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_inv(ax - r[1, j, q], L, invL)
                ry = min_image_inv(ay - r[2, j, q], L, invL)
                r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
                r′y = min_image_inv(a′y - r[2, j′, q], L, invL)
                Δx = r′x - rx
                Δy = r′y - ry
                Δx = ifelse(abs(Δx) > halfL, Δx - copysign(L, Δx), Δx)
                Δy = ifelse(abs(Δy) > halfL, Δy - copysign(L, Δy), Δy)
                rr[k] = rx * rx + ry * ry
                rr′[k] = r′x * r′x + r′y * r′y
                dd[k] = Δx * Δx + Δy * Δy
            end
        end
    else
        ax = @inbounds a[1] # bounds: checked above
        a′x = @inbounds a′[1] # bounds: checked above
        if exact
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_inv(ax - r[1, j, q], L, invL)
                r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
                Δx = r′x - rx
                rr[k] = rx * rx
                rr′[k] = r′x * r′x
                dd[k] = Δx * Δx
            end
        else
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_inv(ax - r[1, j, q], L, invL)
                r′x = min_image_inv(a′x - r[1, j′, q], L, invL)
                Δx = r′x - rx
                Δx = ifelse(abs(Δx) > halfL, Δx - copysign(L, Δx), Δx)
                rr[k] = rx * rx
                rr′[k] = r′x * r′x
                dd[k] = Δx * Δx
            end
        end
    end
    return nothing
end

# Images of a coordinate difference further than this many box lengths are not summed. `System`
# requires (MAX_IMAGES L)² ≥ 4 IMAGES_VANISH λβ, so over every segment of at most β their
# weight has vanished.
const MAX_IMAGES = 64
# The sum over the images of a coordinate difference is evaluated relative to the nearest one,
# as 1 + w in Float64. With E = c L (L - 2|Δ|) the nearest other image has relative weight
# exp(-E) and w < 2.1 exp(-E), so for E above this bound w is below 2⁻⁵³ and 1 + w is exactly
# 1: the other images cannot change the result, and are not evaluated.
const IMAGES_VANISH = 40.0

"""
Whether the images Δ ± nL of a minimum-image coordinate difference of size `reach` can be
left out of a Gaussian exp(-c x²): their weight relative to Δ itself is below 2⁻⁵³ (see
`IMAGES_VANISH`).
"""
@inline images_vanish(reach::Float64, L::Float64, c::Float64) = c * L * (L - 2 * reach) > IMAGES_VANISH

"""
Weights of the images Δ + nL (`up`) and Δ - nL (`down`) of a minimum-image coordinate
difference Δ for one n ≥ 1, relative to Δ itself under a Gaussian exp(-c x²):
exp(-c[(Δ ± nL)² - Δ²]) = exp(-cnL(nL ± 2Δ)). Successive n follow by multiplication
(`next_images`): the ratio of the weights of n + 1 and n is exp(-cL(L ± 2Δ)) exp(-2ncL²),
so two exponentials give every image, and for |Δ| ≤ L/2 every factor is at most one.
"""
struct ImagePair
    up::Float64
    down::Float64
    up_ratio::Float64   # weight of n + 1 over weight of n, for Δ + nL
    down_ratio::Float64 # weight of n + 1 over weight of n, for Δ - nL
    step::Float64       # exp(-2cL²), the change of both ratios from n to n + 1
end

"""The images Δ ± L of a minimum-image coordinate difference Δ (see `ImagePair`)."""
@inline function first_images(Δ::Float64, L::Float64, c::Float64)
    up, down = exp(-c * L * (L + 2Δ)), exp(-c * L * (L - 2Δ))
    step = up * down
    return ImagePair(up, down, up * step, down * step, step)
end

"""The images Δ ± (n + 1)L, given those of Δ ± nL."""
@inline next_images(p::ImagePair) =
    ImagePair(p.up * p.up_ratio, p.down * p.down_ratio, p.up_ratio * p.step, p.down_ratio * p.step, p.step)

"""
Weight w of the images Δ ± nL, n ≥ 1, of a minimum-image coordinate difference Δ relative to
Δ itself, for a Gaussian exp(-c x²): Σ_{n≠0} exp(-c[(Δ + nL)² - Δ²]). Returns zero when
1 + w is exactly 1 in Float64 (see `IMAGES_VANISH`), and stops adding images once a term no
longer changes the sum; the terms decrease with n, so no later one would.
"""
@inline function image_weight(Δ::Float64, L::Float64, c::Float64)
    images_vanish(abs(Δ), L, c) && return 0.0
    images = first_images(Δ, L, c)
    total = images.up + images.down
    for _ in 2:MAX_IMAGES
        images = next_images(images)
        term = images.up + images.down
        total + term == total && break
        total += term
    end
    return total
end

"""
    torus_log_propagator(x, y, L, λ, t) -> Float64

ln of the free propagator on the torus of side `L` from `x` to `y` over an imaginary time
`t`, up to the normalisation (4πλt)^(-d/2): ln Πₐ Σₙ exp(-(Δₐ + nL)²/4λt), with Δ the
minimum-image difference of x and y and n running over the periodic images of every
coordinate. It is the weight that every move gives a segment of several links. The result
agrees with the exact image sum to a few units in the last place for every Δ, and it is
-|Δ|²/4λt when no other image can change the sum in double precision (`IMAGES_VANISH`).
The sum stops at 64 box lengths: for (64 L)² < 160 λt the images beyond them still carry
weight and are left out. A [`System`](@ref) admits only boxes with (64 L)² ≥ 160 λβ, and no
segment of its paths spans more than β, so its image sums are complete.
"""
@inline function torus_log_propagator(x::AbstractVector{Float64}, y::AbstractVector{Float64}, L::Float64, λ::Float64, t::Float64)
    c = 1 / (4 * λ * t)
    rr, images = 0.0, 1.0
    @inbounds for d in eachindex(x, y) # bounds: eachindex checks that x and y share their axes
        Δ = min_image(x[d] - y[d], L)
        rr += Δ^2
        images *= 1 + image_weight(Δ, L, c)
    end
    return images == 1 ? -c * rr : -c * rr + log(images)
end

"""
The images of the links of a box of side `L` under the Gaussian exp(-c x²) of a link, with what the centroid virial
needs of them: `radius`, the largest minimum-image coordinate difference for which the other images are left out
(`images_vanish`; negative when even a vanishing difference has an image that weighs, in a box of less than
√(IMAGES_VANISH / c) = √(2 IMAGES_VANISH) = 8.9 link widths, a link width being √(2λτ) = 1/√(2c)).
"""
struct LinkImages
    L::Float64
    c::Float64
    radius::Float64
end
LinkImages(L::Float64, c::Float64) = LinkImages(L, c, (L - IMAGES_VANISH / (c * L)) / 2)

# Whether the links of a configuration are typically shorter than `radius`: a coordinate of a thermal link has the
# standard deviation 1/√(2c), and one beyond five of them (6·10⁻⁷) is rare enough that a pass which takes every link at
# its minimum image is worth trying first.
@inline typical_links_vanish(g::LinkImages) = g.radius > 5 / sqrt(2 * g.c)

# Above this c L² the images of a link beyond n = ±1 weigh less than 2⁻⁵³ of its total, since their weight relative to
# the nearest image is at most exp(-2 c L²).
const NEAREST_IMAGES = 20.0

"""
Mean and variance of the unwrapped link `Δ + nL` over the images n of a minimum-image coordinate
difference Δ, weighted by exp(-c (Δ + nL)²). Where `c L² ≥ 20` only n = -1, 0, 1 weigh and the
moments are closed forms of the weights of n = ±1, each evaluated directly: a quotient of the two
would be 0/0 where both underflow.
"""
@inline function image_link(g::LinkImages, Δ::Float64)
    (; L, c) = g
    if c * L^2 >= NEAREST_IMAGES
        w₊ = exp(-c * (L^2 + 2L * Δ))
        w₋ = exp(-c * (L^2 - 2L * Δ))
        Z = 1 + w₊ + w₋
        μ = (w₊ - w₋) / Z
        return Δ + L * μ, L^2 * ((w₊ + w₋) / Z - μ^2)
    end
    m, second, _ = image_moments(Δ, L, c)
    return m, max(second - m * m, 0.0)
end

"""
First, second and fourth moments, ⟨Δ + nL⟩, ⟨(Δ + nL)²⟩ and ⟨(Δ + nL)⁴⟩, and the virial excess
⟨nL (Δ + nL)⟩ over the images n of a minimum-image coordinate difference Δ, weighted by the
Gaussian exp(-c (Δ + nL)²). They are the mean displacement, squared length, the second moment
of the squared length (whose variance is the fourth moment less the square of the second, the
τ derivative of the squared length) and the part of the squared length absent from the virial.
With no other images they are Δ, Δ², zero and Δ⁴; the sum stops once no image changes the
weight or any numerator. Returns `(first, second, excess, fourth)`.
"""
function image_moments(Δ::Float64, L::Float64, c::Float64)
    images_vanish(abs(Δ), L, c) && return Δ, Δ^2, 0.0, Δ^4
    weight, first, square, excess, fourth = 1.0, Δ, Δ^2, 0.0, Δ^4
    images = first_images(Δ, L, c)
    for n in 1:MAX_IMAGES
        up, down = images.up, images.down
        X₊, X₋ = Δ + n * L, Δ - n * L
        # the excess is summed as nL(Δ + nL) image by image: the difference ⟨X²⟩ - Δ⟨X⟩ of two
        # nearly equal moments loses its digits when the other images are faint
        sums = (weight, first, square, excess, fourth)
        next = sums .+ (up + down, up * X₊ + down * X₋, up * X₊^2 + down * X₋^2, n * L * (up * X₊ - down * X₋), up * X₊^4 + down * X₋^4)
        next == sums && break
        weight, first, square, excess, fourth = next
        images = next_images(images)
    end
    return first / weight, square / weight, excess / weight, fourth / weight
end

"""
Image sums of the link between two points of the box under the torus propagator over a
time t, with the images n of every coordinate weighted by exp(-(Δₐ + nL)²/4λt):

- `square = Σₐ ⟨(Δₐ + nL)²⟩`, the mean squared length of the link (thermodynamic energy);
- `excess = Σₐ ⟨nL (Δₐ + nL)⟩ = Σₐ [⟨(Δₐ + nL)²⟩ - Δₐ ⟨Δₐ + nL⟩]`, the part of it that the
  virial of the link, Δ·∇ of its action, does not contain (virial energy);
- `spread = Σₐ Var((Δₐ + nL)²)`, the variance of the squared length, which is 4λt² times
  the τ derivative of `square` (specific heat).

`square` and `excess` are the squared minimum-image distance and zero when no other image
contributes.
"""
function link_image_moments(x::AbstractVector{Float64}, y::AbstractVector{Float64}, L::Float64, λ::Float64, t::Float64)
    c = 1 / (4 * λ * t)
    square, excess, spread = 0.0, 0.0, 0.0
    @inbounds for d in eachindex(x, y) # bounds: eachindex checks that x and y share their axes
        Δ = min_image(x[d] - y[d], L)
        _, second, image_excess, fourth = image_moments(Δ, L, c)
        square += second
        excess += image_excess
        spread += fourth - second^2
    end
    return square, excess, spread
end

"""
Largest image index |n| in which a minimum-image coordinate difference can have weight under
a Gaussian exp(-c x²) in a box of side L. The image sums stop at the first n whose two terms
no longer change a total of at least one, and for |Δ| ≤ L/2 those terms,
exp(-cn²L²) 2cosh(2cnLΔ), are largest at |Δ| = L/2, where they are
exp(-cL²n(n-1)) + exp(-cL²n(n+1)). The reach is the last n before that sum falls to 2⁻⁵⁴,
half of the 2⁻⁵³ that a total of at least one can no longer register. It is at least one:
a difference of L/2 has equal weight in two images.
"""
function image_reach(L::Float64, c::Float64)
    a = c * L^2
    for n in 2:MAX_IMAGES
        exp(-a * n * (n - 1)) + exp(-a * n * (n + 1)) <= 2.0^-54 && return n - 1
    end
    return MAX_IMAGES
end

"""
Convolve the distribution `from` of an integer, held on the indices lo:hi, with the
distribution of the image index n of a minimum-image coordinate difference Δ (weights
exp(-c (Δ + nL)²), |n| ≤ `reach`), and write the result to `to`: `to[k + n] = Σ p(n) from[k]`.
Returns the range the result is held on: `(lo - n, hi + n)`, with n the largest image that
has weight, less the entries at either end that are exactly zero. Leaving those out drops
nothing, and it keeps the range of a long convolution to where the distribution is
representable in double precision instead of the full reach of its images. `to` is not
written outside `(lo - n, hi + n)`. No weight is dropped when `reach` is the `image_reach`
of the box.
"""
function spread_over_images!(
        to::AbstractVector{Float64}, from::AbstractVector{Float64}, lo::Int, hi::Int, Δ::Float64, L::Float64, c::Float64, reach::Int,
    )
    checkbounds(from, lo:hi)
    checkbounds(to, (lo - reach):(hi + reach))
    norm = 1 + image_weight(Δ, L, c)
    # bounds: here and below k ∈ lo:hi and k ± n with 1 ≤ n ≤ reach, checked above
    @inbounds for k in lo:hi
        to[k] = from[k] / norm
    end
    n = 0
    images = first_images(Δ, L, c)
    while n < reach
        up, down = images.up, images.down
        norm + up + down == norm && break
        n += 1
        images = next_images(images)
        @inbounds to[hi + n] = 0.0 # bounds: see above
        @inbounds to[lo - n] = 0.0 # bounds: see above
        @inbounds for k in lo:hi # bounds: see above
            to[k + n] += from[k] * up / norm
            to[k - n] += from[k] * down / norm
        end
    end
    start, stop = lo - n, hi + n
    # bounds: start and stop stay within (lo - n):(hi + n), checked above
    @inbounds while start < stop && to[start] == 0.0
        start += 1
    end
    @inbounds while stop > start && to[stop] == 0.0
        stop -= 1
    end
    return start, stop
end

"""
Squared minimum-image distance between two points of the box, and the largest coordinate
of their minimum-image difference in absolute value.
"""
@inline function squared_distance_and_reach(x::AbstractVector{Float64}, y::AbstractVector{Float64}, L::Float64)
    rr, reach = 0.0, 0.0
    @inbounds for d in eachindex(x, y) # bounds: eachindex checks that x and y share their axes
        Δ = min_image(x[d] - y[d], L)
        rr += Δ^2
        # not `max`, whose NaN and signed-zero handling costs a branch: Δ is finite, and
        # abs(Δ) and reach are never -0.0
        reach = ifelse(abs(Δ) > reach, abs(Δ), reach)
    end
    return rr, reach
end

"""Zero displacement, for links whose first particle is not shifted."""
struct NoShift end
Base.getindex(::NoShift, _) = 0.0

"""Largest minimum-image distance from `centre` to a column of `points`."""
Base.@propagate_inbounds function max_distance(points::AbstractMatrix{Float64}, centre::AbstractVector{Float64}, L::Float64)
    @boundscheck (axes(points, 1) == axes(centre, 1) || throw(DimensionMismatch("points and centre must share their first axis")))
    R = 0.0
    @inbounds for i in axes(points, 2) # bounds: i runs over the columns of points; first axes match by check above
        R = max(R, sqrt(squared_distance(view(points, :, i), centre, L)))
    end
    return R
end

"""
Free random walk from column 1 of `walk`: each further column is the previous one plus a
Gaussian step of variance 2λτ per coordinate, the product of free propagators ρ₀(·, ·; τ).
The walk is built in unwrapped coordinates and then wrapped into the box.
"""
function free_walk!(rng::AbstractRNG, walk::AbstractMatrix{Float64}, L::Float64, τ::Float64, λ::Float64)
    Base.require_one_based_indexing(walk)
    σ = sqrt(2λ * τ)
    for i in 2:size(walk, 2), d in axes(walk, 1)
        walk[d, i] = walk[d, i - 1] + σ * normal(rng)
    end
    for i in 2:size(walk, 2), d in axes(walk, 1)
        walk[d, i] = wrap(walk[d, i], L)
    end
    return walk
end

"""
    draw_image(rng, Δ, L, c) -> (n, rng′)

The image n of a coordinate difference, drawn with probability proportional to
exp(-c (Δ + nL)²), and the generator after the draw: `rng` itself for a generator that
advances in place, the successor of a [`CellStream`](@ref). When the other images cannot
change 1 + w (see `image_weight`) they could never be drawn either, and 0 is returned
without consuming a random number.
"""
@inline function draw_image(rng, Δ::Float64, L::Float64, c::Float64)
    others = image_weight(Δ, L, c)
    others == 0.0 && return 0, rng
    u0, rng = draw_uniform(rng)
    u = u0 * (1 + others)
    u <= 1 && return 0, rng
    acc = 1.0
    images = first_images(Δ, L, c)
    for n in 1:MAX_IMAGES
        acc += images.up
        u <= acc && return n, rng
        acc += images.down
        u <= acc && return -n, rng
        images = next_images(images)
    end
    return 0, rng   # u beyond the rounded total
end

"""
    levy_bridge!(rng, bridge, L, τ, λ)

Sample the interior columns of `bridge` (`dim × (m+1)`) as a free-particle Brownian bridge
between its first and last columns, exactly from the product of free propagators
ρ₀(x, x′; τ) ∝ exp(-|x - x′|²/4λτ) on the torus. The last column is first moved to an image
of itself, drawn per coordinate with the weight exp(-(Δ + nL)²/4λmτ) of the m-link free
propagator to that image, so that bridges winding around the box are proposed with their
exact probability; no random number is drawn for a coordinate whose other images have zero
weight. The bridge is built in unwrapped coordinates, and all columns are then wrapped back
into the box.
"""
function levy_bridge!(rng::AbstractRNG, bridge::AbstractMatrix{Float64}, L::Float64, τ::Float64, λ::Float64)
    Base.require_one_based_indexing(bridge)
    dim, npoints = size(bridge)
    npoints >= 2 || throw(ArgumentError("a bridge needs its two end points"))
    # bounds: in all three loops d ∈ 1:dim and i ∈ 1:npoints on a one-based dim × npoints matrix
    c = 1 / (4 * λ * τ * (npoints - 1))
    @inbounds for d in 1:dim
        Δ = min_image(bridge[d, npoints] - bridge[d, 1], L)
        bridge[d, npoints] = bridge[d, 1] + Δ + L * first(draw_image(rng, Δ, L, c))
    end
    @inbounds for i in 2:(npoints - 1) # bounds: see above
        # K links remain from point i-1 to the end: mean ((K-1) xᵢ₋₁ + x_end)/K, variance 2λτ (K-1)/K
        K = npoints - i + 1
        α = (K - 1) / K
        σ = sqrt(2λ * τ * α)
        for d in 1:dim
            bridge[d, i] = α * bridge[d, i - 1] + (1 - α) * bridge[d, npoints] + σ * normal(rng)
        end
    end
    @inbounds for i in 1:npoints, d in 1:dim # bounds: see above
        bridge[d, i] = wrap(bridge[d, i], L)
    end
    return bridge
end

# Iterative sum of squares for small coordinate/gradient vectors; avoids Base.mapreduce_impl's
# recursive pairwise path, which SPIR-V / OpenCL backends forbid in kernels.
@inline function sum_abs2(x::AbstractVector{Float64})
    s = 0.0
    @inbounds for i in eachindex(x)
        # bounds: `i` comes from `eachindex(x)`
        s += abs2(x[i])
    end
    return s
end

# Register-resident coordinate or shift vector for dim <= 3, used inside GPU kernels and
# checkerboard cell updates without stack or heap allocation.
struct RegVec3 <: AbstractVector{Float64}
    x1::Float64
    x2::Float64
    x3::Float64
    dim::Int
end
Base.size(v::RegVec3) = (v.dim,)
Base.IndexStyle(::Type{RegVec3}) = IndexLinear()
@inline function Base.getindex(v::RegVec3, d::Int)
    d == 1 && return v.x1
    d == 2 && return v.x2
    return v.x3
end
