# Simulation cell (`Box`, `Periodic`, `Open`), periodic arithmetic, and free-particle bridges
# (docs/architecture/decisions/0164-box-cells-and-boundaries.md).

"""
    AbstractBoundary

Per-axis boundary condition of a [`Box`](@ref): [`Periodic`](@ref)`(L)` for a periodic axis
of length `L`, or [`Open`](@ref)`()` for an unbounded axis.
"""
abstract type AbstractBoundary end

"""
    Periodic(L)

Periodic boundary condition of length `L` along one coordinate axis, wrapping coordinates into
`[-L/2, L/2)`. Throws an `ArgumentError` unless `0 < L < Inf` with `isfinite(inv(L))`.
"""
struct Periodic <: AbstractBoundary
    length::Float64
    function Periodic(L::Real)
        Lf = Float64(L)
        0.0 < Lf < Inf && isfinite(inv(Lf)) ||
            throw(ArgumentError("Periodic length must be positive and finite with a finite reciprocal, got $L"))
        return new(Lf)
    end
end

"""
    Open()

Open (unbounded) boundary condition along one coordinate axis: coordinates are not wrapped
and carry no periodic images.
"""
struct Open <: AbstractBoundary end

@inline boundary_length(b::Periodic) = b.length
@inline boundary_length(::Open) = Inf
@inline boundary_fold(b::Periodic) = b.length
@inline boundary_fold(::Open) = 0.0
@inline boundary_inverse(b::Periodic) = inv(b.length)
@inline boundary_inverse(::Open) = 0.0

struct ScaledBox end

"""
    Box(axis::AbstractBoundary; dim = 1)
    Box(a1::AbstractBoundary, a2::AbstractBoundary)
    Box(a1::AbstractBoundary, a2::AbstractBoundary, a3::AbstractBoundary)

Simulation cell in `dim` spatial dimensions (`1 <= dim <= 3`) with per-axis boundary
conditions (`Periodic(L)` or `Open()`).

The single-axis form repeats `axis` across all `dim` axes (default `dim = 1`). The two- and
three-argument forms construct 2D and 3D cells with independent per-axis boundaries. Query
properties with `ndims(b)`, [`box_length`](@ref PathIntegralMonteCarlo.box_length),
[`is_periodic`](@ref PathIntegralMonteCarlo.is_periodic),
[`is_all_periodic`](@ref PathIntegralMonteCarlo.is_all_periodic),
[`is_cubic`](@ref PathIntegralMonteCarlo.is_cubic), and
[`volume`](@ref PathIntegralMonteCarlo.volume).
"""
struct Box
    dim::Int
    length::NTuple{3, Float64}   # period per axis; Inf on open axes and beyond dim
    fold::NTuple{3, Float64}     # period on periodic axes, 0.0 on open axes and beyond dim
    inverse::NTuple{3, Float64}  # inv(length) on periodic axes, 0.0 on open axes and beyond dim

    function Box(axis::AbstractBoundary; dim::Integer = 1)
        1 <= dim <= 3 || throw(ArgumentError("Box dimension must be in 1:3, got $dim"))
        d = Int(dim)
        L = boundary_length(axis)
        f = boundary_fold(axis)
        invL = boundary_inverse(axis)
        return new(
            d,
            (L, d >= 2 ? L : Inf, d == 3 ? L : Inf),
            (f, d >= 2 ? f : 0.0, d == 3 ? f : 0.0),
            (invL, d >= 2 ? invL : 0.0, d == 3 ? invL : 0.0),
        )
    end

    function Box(a1::AbstractBoundary, a2::AbstractBoundary)
        return new(
            2,
            (boundary_length(a1), boundary_length(a2), Inf),
            (boundary_fold(a1), boundary_fold(a2), 0.0),
            (boundary_inverse(a1), boundary_inverse(a2), 0.0),
        )
    end

    function Box(a1::AbstractBoundary, a2::AbstractBoundary, a3::AbstractBoundary)
        return new(
            3,
            (boundary_length(a1), boundary_length(a2), boundary_length(a3)),
            (boundary_fold(a1), boundary_fold(a2), boundary_fold(a3)),
            (boundary_inverse(a1), boundary_inverse(a2), boundary_inverse(a3)),
        )
    end

    function Box(::ScaledBox, b::Box, s::Float64)
        0.0 < s < Inf || throw(ArgumentError("box scale factor must be positive and finite, got $s"))
        l1, f1, i1 = scaled_axis_terms(b.length[1], s)
        l2, f2, i2 = b.dim >= 2 ? scaled_axis_terms(b.length[2], s) : (Inf, 0.0, 0.0)
        l3, f3, i3 = b.dim == 3 ? scaled_axis_terms(b.length[3], s) : (Inf, 0.0, 0.0)
        return new(b.dim, (l1, l2, l3), (f1, f2, f3), (i1, i2, i3))
    end
end

@inline function scaled_axis_terms(L::Float64, s::Float64)
    isfinite(L) || return (Inf, 0.0, 0.0)
    p = Periodic(s * L)
    return (boundary_length(p), boundary_fold(p), boundary_inverse(p))
end

Base.ndims(b::Box) = b.dim

function Base.show(io::IO, b::Box)
    print(io, "Box(")
    for d in 1:(b.dim)
        d > 1 && print(io, ", ")
        Ld = @inbounds b.length[d] # bounds: 1 <= d <= b.dim <= 3 enforced by Box constructors
        if isfinite(Ld)
            print(io, "Periodic(", Ld, ")")
        else
            print(io, "Open()")
        end
    end
    print(io, ")")
    return nothing
end

"""
    box_length(b::Box, d::Integer) -> Float64

Period of [`Box`](@ref) `b` along axis `d` (`1 <= d <= ndims(b)`), or `Inf` when axis `d` is
[`Open`](@ref). Throws an `ArgumentError` if `d` is out of range.
"""
function box_length(b::Box, d::Integer)
    1 <= d <= b.dim || throw(ArgumentError("axis $d out of range 1:$(b.dim)"))
    di = Int(d)
    return @inbounds b.length[di] # bounds: 1 <= di <= b.dim <= 3 checked above
end

"""
    is_periodic(b::Box, d::Integer) -> Bool

Whether axis `d` (`1 <= d <= ndims(b)`) of [`Box`](@ref) `b` has [`Periodic`](@ref) boundary
conditions. Throws an `ArgumentError` if `d` is out of range.
"""
function is_periodic(b::Box, d::Integer)
    return isfinite(box_length(b, d))
end

"""
    is_all_periodic(b::Box) -> Bool

Whether every active axis `1:ndims(b)` of [`Box`](@ref) `b` is [`Periodic`](@ref).
"""
@inline function is_all_periodic(b::Box)
    isfinite(b.length[1]) || return false
    b.dim >= 2 && (isfinite(b.length[2]) || return false)
    b.dim == 3 && (isfinite(b.length[3]) || return false)
    return true
end

"""
    is_cubic(b::Box) -> Bool

Whether every active axis `1:ndims(b)` of [`Box`](@ref) `b` is [`Periodic`](@ref) and shares
the same side length.
"""
@inline function is_cubic(b::Box)
    is_all_periodic(b) || return false
    L1 = b.length[1]
    b.dim >= 2 && (b.length[2] === L1 || return false)
    b.dim == 3 && (b.length[3] === L1 || return false)
    return true
end

"""
    volume(b::Box) -> Float64

Volume of [`Box`](@ref) `b`, the product of the active axis lengths; `Inf` if any active axis
is [`Open`](@ref).
"""
@inline function volume(b::Box)
    b.dim == 1 && return b.length[1]
    b.dim == 2 && return b.length[1] * b.length[2]
    return b.length[1] * b.length[2] * b.length[3]
end

# Product of the periodic axis lengths of `b`, 1 when every axis is open.
@inline function periodic_volume(b::Box)
    V = 1.0
    for d in 1:b.dim
        isfinite(b.length[d]) && (V *= b.length[d])
    end
    return V
end

# Shortest periodic axis length of `b`, or `Inf` when all axes are open.
@inline function min_periodic_length(b::Box)
    L = b.length[1]
    b.dim >= 2 && (L = min(L, b.length[2]))
    b.dim == 3 && (L = min(L, b.length[3]))
    return L
end

# Longest periodic axis length of `b`, or `0.0` when all axes are open.
@inline function max_periodic_length(b::Box)
    L = b.fold[1]
    b.dim >= 2 && (L = max(L, b.fold[2]))
    b.dim == 3 && (L = max(L, b.fold[3]))
    return L
end

# Half the shortest periodic axis of `b`, or `Inf` when all axes are open.
@inline function min_periodic_half(b::Box)
    h = b.length[1] / 2
    b.dim >= 2 && (h = min(h, b.length[2] / 2))
    b.dim == 3 && (h = min(h, b.length[3] / 2))
    return h
end

# Scale every periodic axis of `b` by `s > 0`, leaving open axes open.
@inline scale_box(b::Box, s::Float64) = Box(ScaledBox(), b, s)

# Number of periodic active axes of `b` (0..b.dim).
@inline function n_periodic_axes(b::Box)
    n = Int(isfinite(b.length[1]))
    b.dim >= 2 && (n += Int(isfinite(b.length[2])))
    b.dim == 3 && (n += Int(isfinite(b.length[3])))
    return n
end

@inline has_periodic_axis(b::Box) = n_periodic_axes(b) > 0

# Index `d ∈ 1:b.dim` of the `k`-th periodic axis of `b` (`1 <= k <= n_periodic_axes(b)`).
@inline function nth_periodic_axis(b::Box, k::Int)
    seen = 0
    if isfinite(b.length[1])
        seen += 1
        seen == k && return 1
    end
    if b.dim >= 2 && isfinite(b.length[2])
        seen += 1
        seen == k && return 2
    end
    return 3
end

"""
    AbstractSpatialRegion

A spatial region of the simulation cell, used by [`SpatialPartition`](@ref) for Rényi
entanglement entropy estimators ([`SwapEstimator`](@ref), [`RenyiSwap`](@ref)). Built-in
concrete regions are [`HalfSpace`](@ref), [`BoxRegion`](@ref), and [`Shell`](@ref).

A custom subtype implements
[`in_region`](@ref PathIntegralMonteCarlo.in_region)`(region, x, cell::Box) -> Bool`.
"""
abstract type AbstractSpatialRegion end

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
Branch-free per-axis coordinate wrap into `[-len/2, len/2)` on a periodic axis
(`len = fold = L`) and identity on an open axis (`len = Inf, fold = 0.0`). Bit-identical to
`wrap(x, L)` on periodic axes.
"""
@inline function wrap_axis(x::Float64, len::Float64, fold::Float64)
    h = len / 2
    y = x - fold * round(x / len)
    a = y + fold
    return ifelse(y < -h, ifelse(a < -h, -h, a), ifelse(y >= h, -h, y))
end

"""
Map a coordinate into the periodic interval [-L/2, L/2). A coordinate of the interval is
returned as it is, so wrapping is idempotent and never moves a stored bead. The result lies
in the interval for every finite input.
"""
@inline wrap(x::Float64, L::Float64) = wrap_axis(x, L, L)

Base.@propagate_inbounds @inline function wrap(x::Float64, cell::Box, d::Int)
    @boundscheck (1 <= d <= cell.dim || throw(BoundsError(cell.length, d)))
    return @inbounds wrap_axis(x, cell.length[d], cell.fold[d]) # bounds: checked above (or caller invariant)
end

# Whether coordinate `x` is valid on axis `d` of `cell`: finite, and inside `[-L/2, L/2)` when periodic.
@inline function in_cell(x::Float64, cell::Box, d::Int)
    Ld = box_length(cell, d)
    return isfinite(x) && (!isfinite(Ld) || -Ld / 2 <= x < Ld / 2)
end

"""
Branch-free per-axis minimum-image difference: `dx - fold * round(dx * invL)`, which equals
`min_image(dx, L)` bit for bit on a periodic axis (`fold = L, invL = inv(L)`) and returns
`dx` unchanged on an open axis (`fold = 0.0, invL = 0.0`).
"""
@inline min_image_axis(dx::Float64, fold::Float64, invL::Float64) = dx - fold * round(dx * invL)

"""
Minimum-image representative of a coordinate difference. It multiplies by 1/L, which a loop
over coordinates computes once, instead of dividing every difference by L; the nearest
period differs from that of dx/L only where dx is within rounding of a half period, where
both images are a minimum image.
"""
@inline min_image(dx::Float64, L::Float64) = min_image_axis(dx, L, inv(L))

Base.@propagate_inbounds @inline function min_image(dx::Float64, cell::Box, d::Int)
    @boundscheck (1 <= d <= cell.dim || throw(BoundsError(cell.fold, d)))
    return @inbounds min_image_axis(dx, cell.fold[d], cell.inverse[d]) # bounds: checked above (or caller invariant)
end

"""
The minimum-image separation `a - b` in `cell`, as a vector: the argument of
[`pair_gradient_vec`](@ref PathIntegralMonteCarlo.pair_gradient_vec), which keeps the force loops free of a
buffer for it. All components (`1 <= dim <= 3`) are evaluated once, when it is built, and live
in registers.
"""
struct Separation <: AbstractVector{Float64}
    x::Float64
    y::Float64
    z::Float64
    dim::Int
end
Base.@propagate_inbounds Separation(a::AbstractVector{Float64}, b::AbstractVector{Float64}, cell::Box) = separation(a, b, cell, cell.dim)
# For a caller that knows the dimension of `cell` at compile time.
Base.@propagate_inbounds Separation(a::AbstractVector{Float64}, b::AbstractVector{Float64}, cell::Box, ::Val{D}) where {D} = separation(a, b, cell, D)
Base.@propagate_inbounds @inline function separation(a::AbstractVector{Float64}, b::AbstractVector{Float64}, cell::Box, n::Int)
    @boundscheck (axes(a) == axes(b) == (Base.OneTo(n),) || throw(DimensionMismatch("the two vectors must share 1-based axes matching the box dimension")))
    @inbounds begin # bounds: axes match 1:n <= 3 checked above (or caller invariant)
        x = min_image_axis(a[1] - b[1], cell.fold[1], cell.inverse[1])
        y = n >= 2 ? min_image_axis(a[2] - b[2], cell.fold[2], cell.inverse[2]) : 0.0
        z = n == 3 ? min_image_axis(a[3] - b[3], cell.fold[3], cell.inverse[3]) : 0.0
    end
    return Separation(x, y, z, n)
end
Base.size(Δ::Separation) = (Δ.dim,)
Base.IndexStyle(::Type{Separation}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(Δ::Separation, d::Int)
    @boundscheck (1 <= d <= Δ.dim || throw(BoundsError(Δ, d)))
    return d == 1 ? Δ.x : d == 2 ? Δ.y : Δ.z
end

"""The squared length Σ_d Δ[d]² of a separation."""
@inline function squared_norm(Δ::AbstractVector{Float64})
    rr = 0.0
    # bounds: eachindex of Δ
    @inbounds for d in eachindex(Δ)
        rr += Δ[d]^2
    end
    return rr
end

@inline squared_norm(Δ::Separation) = (Δ.x * Δ.x + Δ.y * Δ.y) + Δ.z * Δ.z

"""Squared minimum-image distance |x - y|² between two points in `cell`."""
Base.@propagate_inbounds @inline squared_distance(x::AbstractVector{Float64}, y::AbstractVector{Float64}, cell::Box) = squared_distance(x, y, cell, cell.dim)
Base.@propagate_inbounds @inline squared_distance(x::AbstractVector{Float64}, y::AbstractVector{Float64}, cell::Box, ::Val{D}) where {D} = squared_distance(x, y, cell, D)
Base.@propagate_inbounds @inline function squared_distance(x::AbstractVector{Float64}, y::AbstractVector{Float64}, cell::Box, dim::Int)
    @boundscheck (axes(x) == axes(y) == (Base.OneTo(dim),) || throw(DimensionMismatch("the two vectors must share 1-based axes matching the box dimension")))
    @inbounds begin # bounds: axes match 1:dim <= 3 checked above (or caller invariant)
        dx = min_image_axis(x[1] - y[1], cell.fold[1], cell.inverse[1])
        rr = dx * dx
        if dim >= 2
            dy = min_image_axis(x[2] - y[2], cell.fold[2], cell.inverse[2])
            rr += dy * dy
        end
        if dim == 3
            dz = min_image_axis(x[3] - y[3], cell.fold[3], cell.inverse[3])
            rr += dz * dz
        end
        return rr
    end
end

@inline min_image_inv(dx::Float64, L::Float64, invL::Float64) = min_image_axis(dx, L, invL)

"""
Squared minimum-image distances `out[q] = |a - r[:, j, q]|²` for `q in 1:n`.
Specialised on `cell.dim ∈ 1:3` so the inner coordinate loop is unrolled and LLVM
auto-vectorises across `q` without reassociating any sum.
"""
Base.@propagate_inbounds function slice_squared_distances!(
        out::AbstractVector{Float64}, a::AbstractVector{Float64}, r::AbstractArray{Float64, 3},
        j::Int, cell::Box, n::Int,
    )
    dim = cell.dim
    @boundscheck checkbounds(out, 1:n)
    @boundscheck checkbounds(a, 1:dim)
    @boundscheck checkbounds(r, 1:dim, j, 1:n)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    if dim == 3
        ax, ay, az = @inbounds a[1], a[2], a[3] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            dx = min_image_axis(ax - r[1, j, q], fx, invx)
            dy = min_image_axis(ay - r[2, j, q], fy, invy)
            dz = min_image_axis(az - r[3, j, q], fz, invz)
            out[q] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        ax, ay = @inbounds a[1], a[2] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            dx = min_image_axis(ax - r[1, j, q], fx, invx)
            dy = min_image_axis(ay - r[2, j, q], fy, invy)
            out[q] = dx * dx + dy * dy
        end
    else
        ax = @inbounds a[1] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            dx = min_image_axis(ax - r[1, j, q], fx, invx)
            out[q] = dx * dx
        end
    end
    return nothing
end

"""
Squared minimum-image distances `out[q] = |x[:, p] - x[:, q]|²` for `q in (p + 1):n`.
Specialised on `cell.dim ∈ 1:3` for auto-vectorisation across `q`.
"""
function matrix_squared_distances!(
        out::AbstractVector{Float64}, x::AbstractMatrix{Float64}, p::Int, cell::Box, n::Int,
    )
    dim = cell.dim
    checkbounds(out, 1:n)
    checkbounds(x, 1:dim, 1:n)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    if dim == 3
        px, py, pz = @inbounds x[1, p], x[2, p], x[3, p] # bounds: checked above
        @inbounds for q in (p + 1):n # bounds: checked above
            dx = min_image_axis(px - x[1, q], fx, invx)
            dy = min_image_axis(py - x[2, q], fy, invy)
            dz = min_image_axis(pz - x[3, q], fz, invz)
            out[q] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        px, py = @inbounds x[1, p], x[2, p] # bounds: checked above
        @inbounds for q in (p + 1):n # bounds: checked above
            dx = min_image_axis(px - x[1, q], fx, invx)
            dy = min_image_axis(py - x[2, q], fy, invy)
            out[q] = dx * dx + dy * dy
        end
    else
        px = @inbounds x[1, p] # bounds: checked above
        @inbounds for q in (p + 1):n # bounds: checked above
            dx = min_image_axis(px - x[1, q], fx, invx)
            out[q] = dx * dx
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

function sum_pair_squared_distances_periodic!(
        total::Float64, y::AbstractVector{Float64}, x::AbstractMatrix{Float64}, n::Int, d::Int, L::Float64, invL::Float64,
    )
    checkbounds(y, 1:n)
    checkbounds(x, d, 1:n)
    halfL = L / 2
    sc = ss = 0.0
    @inbounds for p in 1:n # bounds: checked above
        sn, cs = sincos((2π * invL) * x[d, p])
        ss += sn
        sc += cs
    end
    ref = atan(ss, sc) * (L / 2π)
    @inbounds for p in 1:n # bounds: checked above
        y[p] = min_image_axis(x[d, p] - ref, L, invL)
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
    return total
end

"""
    sum_pair_squared_distances!(buf, x, n, cell::Box)

Sum of the squared minimum-image distances over the pairs p < q of the columns 1..n of the
`dim × n` matrix `x` in `cell`, in O(dim n log n) and
exact up to rounding (ADR 0123). The squared minimum-image distance is a sum over axes, and
on a periodic axis f(d) = (d - L round(d/L))² is L-periodic, so the sum is unchanged by a
common shift of the coordinates; on an open axis the sum reduces to `n * Σ_p (x_p - μ)²` about
the sample mean `μ`. `buf` holds at least n entries and is overwritten.
"""
function sum_pair_squared_distances!(buf::AbstractVector{Float64}, x::AbstractMatrix{Float64}, n::Int, cell::Box)
    dim = cell.dim
    checkbounds(buf, 1:n)
    checkbounds(x, 1:dim, 1:n)
    y = view(buf, 1:n)
    total = 0.0
    for d in 1:dim
        L = @inbounds cell.length[d] # bounds: 1 <= d <= dim <= 3
        if !isfinite(L)
            n <= 1 && continue
            s1 = 0.0
            @inbounds for p in 1:n # bounds: checked above
                s1 += x[d, p]
            end
            μ = s1 / n
            c2 = 0.0
            @inbounds for p in 1:n # bounds: checked above
                dx = x[d, p] - μ
                c2 += dx * dx
            end
            total += n * c2
            continue
        end
        invL = @inbounds cell.inverse[d] # bounds: 1 <= d <= dim <= 3
        total = sum_pair_squared_distances_periodic!(total, y, x, n, d, L, invL)
    end
    return total
end

"""
Squared minimum-image distances `out[j] = |a[:, j, ca] - b[:, j, cb]|²` for `j in 1:M`.
Specialised on `cell.dim ∈ 1:3` for auto-vectorisation across `j`.
"""
function worldline_squared_distances!(
        out::AbstractVector{Float64}, a::AbstractArray{Float64, 3}, ca::Int,
        b::AbstractArray{Float64, 3}, cb::Int, cell::Box, M::Int,
    )
    dim = cell.dim
    checkbounds(out, 1:M)
    checkbounds(a, 1:dim, 1:M, ca)
    checkbounds(b, 1:dim, 1:M, cb)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    if dim == 3
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_axis(a[1, j, ca] - b[1, j, cb], fx, invx)
            dy = min_image_axis(a[2, j, ca] - b[2, j, cb], fy, invy)
            dz = min_image_axis(a[3, j, ca] - b[3, j, cb], fz, invz)
            out[j] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_axis(a[1, j, ca] - b[1, j, cb], fx, invx)
            dy = min_image_axis(a[2, j, ca] - b[2, j, cb], fy, invy)
            out[j] = dx * dx + dy * dy
        end
    else
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_axis(a[1, j, ca] - b[1, j, cb], fx, invx)
            out[j] = dx * dx
        end
    end
    return nothing
end

"""
Minimum-image separation components `(sx[j], sy[j], sz[j])` and squared norm `rr[j]` of
`a[:, j, ca] - b[:, j, cb]` for `j in 1:M` and `cell.dim ∈ 1:3`. Separate component vectors
let LLVM prove no aliasing and auto-vectorise across `j`.
"""
function worldline_separations!(
        sx::AbstractVector{Float64}, sy::AbstractVector{Float64}, sz::AbstractVector{Float64}, rr::AbstractVector{Float64},
        a::AbstractArray{Float64, 3}, ca::Int, b::AbstractArray{Float64, 3}, cb::Int, cell::Box, M::Int,
    )
    dim = cell.dim
    checkbounds(rr, 1:M)
    checkbounds(sx, 1:M)
    dim >= 2 && checkbounds(sy, 1:M)
    dim >= 3 && checkbounds(sz, 1:M)
    checkbounds(a, 1:dim, 1:M, ca)
    checkbounds(b, 1:dim, 1:M, cb)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    if dim == 3
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_axis(a[1, j, ca] - b[1, j, cb], fx, invx)
            dy = min_image_axis(a[2, j, ca] - b[2, j, cb], fy, invy)
            dz = min_image_axis(a[3, j, ca] - b[3, j, cb], fz, invz)
            sx[j] = dx
            sy[j] = dy
            sz[j] = dz
            rr[j] = (dx * dx + dy * dy) + dz * dz
        end
    elseif dim == 2
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_axis(a[1, j, ca] - b[1, j, cb], fx, invx)
            dy = min_image_axis(a[2, j, ca] - b[2, j, cb], fy, invy)
            sx[j] = dx
            sy[j] = dy
            rr[j] = dx * dx + dy * dy
        end
    else
        @inbounds for j in 1:M # bounds: checked above
            dx = min_image_axis(a[1, j, ca] - b[1, j, cb], fx, invx)
            sx[j] = dx
            rr[j] = dx * dx
        end
    end
    return nothing
end

"""
Primitive-link geometry `(rr[q], rr′[q], dd[q])` for `a → a′` against `r[:, j, q] → r[:, j+1, q]`
over `q in 1:n` (`cell.dim ∈ 1:3`, non-exact propagator, `j < M`). Specialised on `dim` so LLVM
auto-vectorises across `q`.
"""
function slice_pair_link_geometry!(
        rr::AbstractVector{Float64}, rr′::AbstractVector{Float64}, dd::AbstractVector{Float64},
        a::AbstractVector{Float64}, a′::AbstractVector{Float64}, r::AbstractArray{Float64, 3},
        j::Int, cell::Box, n::Int,
    )
    dim = cell.dim
    checkbounds(rr, 1:n)
    checkbounds(rr′, 1:n)
    checkbounds(dd, 1:n)
    checkbounds(a, 1:dim)
    checkbounds(a′, 1:dim)
    checkbounds(r, 1:dim, j:(j + 1), 1:n)
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    hx, hy, hz = cell.length[1] / 2, cell.length[2] / 2, cell.length[3] / 2
    j′ = j + 1
    if dim == 3
        ax, ay, az = @inbounds a[1], a[2], a[3] # bounds: checked above
        a′x, a′y, a′z = @inbounds a′[1], a′[2], a′[3] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            rx = min_image_axis(ax - r[1, j, q], fx, invx)
            ry = min_image_axis(ay - r[2, j, q], fy, invy)
            rz = min_image_axis(az - r[3, j, q], fz, invz)
            r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
            r′y = min_image_axis(a′y - r[2, j′, q], fy, invy)
            r′z = min_image_axis(a′z - r[3, j′, q], fz, invz)
            Δx = r′x - rx
            Δy = r′y - ry
            Δz = r′z - rz
            Δx = ifelse(abs(Δx) > hx, Δx - copysign(fx, Δx), Δx)
            Δy = ifelse(abs(Δy) > hy, Δy - copysign(fy, Δy), Δy)
            Δz = ifelse(abs(Δz) > hz, Δz - copysign(fz, Δz), Δz)
            rr[q] = (rx * rx + ry * ry) + rz * rz
            rr′[q] = (r′x * r′x + r′y * r′y) + r′z * r′z
            dd[q] = (Δx * Δx + Δy * Δy) + Δz * Δz
        end
    elseif dim == 2
        ax, ay = @inbounds a[1], a[2] # bounds: checked above
        a′x, a′y = @inbounds a′[1], a′[2] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            rx = min_image_axis(ax - r[1, j, q], fx, invx)
            ry = min_image_axis(ay - r[2, j, q], fy, invy)
            r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
            r′y = min_image_axis(a′y - r[2, j′, q], fy, invy)
            Δx = r′x - rx
            Δy = r′y - ry
            Δx = ifelse(abs(Δx) > hx, Δx - copysign(fx, Δx), Δx)
            Δy = ifelse(abs(Δy) > hy, Δy - copysign(fy, Δy), Δy)
            rr[q] = rx * rx + ry * ry
            rr′[q] = r′x * r′x + r′y * r′y
            dd[q] = Δx * Δx + Δy * Δy
        end
    else
        ax = @inbounds a[1] # bounds: checked above
        a′x = @inbounds a′[1] # bounds: checked above
        @inbounds for q in 1:n # bounds: checked above
            rx = min_image_axis(ax - r[1, j, q], fx, invx)
            r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
            Δx = r′x - rx
            Δx = ifelse(abs(Δx) > hx, Δx - copysign(fx, Δx), Δx)
            rr[q] = rx * rx
            rr′[q] = r′x * r′x
            dd[q] = Δx * Δx
        end
    end
    return nothing
end

"""
Link geometry `(rr[k], rr′[k], dd[k])` for `a → a′` against `r[:, j, near[k]] → r[:, j+1, near[k]]`
over `k in 1:n` (`cell.dim ∈ 1:3`, `j < M`). Specialised on `dim` and `exact` with independent SoA
writes so LLVM vectorises across `k` with zero floating-point reassociation.
"""
Base.@propagate_inbounds function indexed_slice_pair_link_geometry!(
        rr::AbstractVector{Float64}, rr′::AbstractVector{Float64}, dd::AbstractVector{Float64},
        near::AbstractVector{Int}, a::AbstractVector{Float64}, a′::AbstractVector{Float64},
        r::AbstractArray{Float64, 3}, j::Int, cell::Box, n::Int, exact::Bool,
    )
    dim = cell.dim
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
    fx, fy, fz = cell.fold
    invx, invy, invz = cell.inverse
    hx, hy, hz = cell.length[1] / 2, cell.length[2] / 2, cell.length[3] / 2
    j′ = j + 1
    if dim == 3
        ax, ay, az = @inbounds a[1], a[2], a[3] # bounds: checked above
        a′x, a′y, a′z = @inbounds a′[1], a′[2], a′[3] # bounds: checked above
        if exact
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_axis(ax - r[1, j, q], fx, invx)
                ry = min_image_axis(ay - r[2, j, q], fy, invy)
                rz = min_image_axis(az - r[3, j, q], fz, invz)
                r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
                r′y = min_image_axis(a′y - r[2, j′, q], fy, invy)
                r′z = min_image_axis(a′z - r[3, j′, q], fz, invz)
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
                rx = min_image_axis(ax - r[1, j, q], fx, invx)
                ry = min_image_axis(ay - r[2, j, q], fy, invy)
                rz = min_image_axis(az - r[3, j, q], fz, invz)
                r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
                r′y = min_image_axis(a′y - r[2, j′, q], fy, invy)
                r′z = min_image_axis(a′z - r[3, j′, q], fz, invz)
                Δx = r′x - rx
                Δy = r′y - ry
                Δz = r′z - rz
                Δx = ifelse(abs(Δx) > hx, Δx - copysign(fx, Δx), Δx)
                Δy = ifelse(abs(Δy) > hy, Δy - copysign(fy, Δy), Δy)
                Δz = ifelse(abs(Δz) > hz, Δz - copysign(fz, Δz), Δz)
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
                rx = min_image_axis(ax - r[1, j, q], fx, invx)
                ry = min_image_axis(ay - r[2, j, q], fy, invy)
                r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
                r′y = min_image_axis(a′y - r[2, j′, q], fy, invy)
                Δx = r′x - rx
                Δy = r′y - ry
                rr[k] = rx * rx + ry * ry
                rr′[k] = r′x * r′x + r′y * r′y
                dd[k] = Δx * Δx + Δy * Δy
            end
        else
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_axis(ax - r[1, j, q], fx, invx)
                ry = min_image_axis(ay - r[2, j, q], fy, invy)
                r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
                r′y = min_image_axis(a′y - r[2, j′, q], fy, invy)
                Δx = r′x - rx
                Δy = r′y - ry
                Δx = ifelse(abs(Δx) > hx, Δx - copysign(fx, Δx), Δx)
                Δy = ifelse(abs(Δy) > hy, Δy - copysign(fy, Δy), Δy)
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
                rx = min_image_axis(ax - r[1, j, q], fx, invx)
                r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
                Δx = r′x - rx
                rr[k] = rx * rx
                rr′[k] = r′x * r′x
                dd[k] = Δx * Δx
            end
        else
            @inbounds @simd for k in 1:n # bounds: all arrays and near[1:n] checked above (or caller @inbounds)
                q = near[k]
                rx = min_image_axis(ax - r[1, j, q], fx, invx)
                r′x = min_image_axis(a′x - r[1, j′, q], fx, invx)
                Δx = r′x - rx
                Δx = ifelse(abs(Δx) > hx, Δx - copysign(fx, Δx), Δx)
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
@inline images_vanish(reach::Float64, L::Float64, c::Float64) = !isfinite(L) || c * L * (L - 2 * reach) > IMAGES_VANISH
@inline images_vanish(reach::Float64, cell::Box, c::Float64) = images_vanish(reach, min_periodic_length(cell), c)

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
    torus_log_propagator(x, y, cell::Box, λ, t) -> Float64

ln of the free propagator in `cell` from `x` to `y`
over an imaginary time `t`, up to the normalisation (4πλt)^(-d/2):
`ln Πₐ Σₙ exp(-(Δₐ + n Lₐ)² / 4λt)` over periodic axes (with `Δₐ` the minimum-image difference
and `n` running over periodic images) and `-Δₐ² / 4λt` on open axes. It is the weight that
every move gives a segment of several links. The result agrees with the exact image sum to a
few units in the last place for every Δ, and it is -|Δ|²/4λt when no other image can change
the sum in double precision (`IMAGES_VANISH`). The sum stops at 64 box lengths: for
`(64 Lₐ)² < 160 λt` the images beyond them still carry weight and are left out. A
[`System`](@ref) admits only periodic axes with `(64 Lₐ)² ≥ 160 λβ`, and no segment of its
paths spans more than β, so its image sums are complete.
"""
@inline function torus_log_propagator(x::AbstractVector{Float64}, y::AbstractVector{Float64}, cell::Box, λ::Float64, t::Float64)
    axes(x) == axes(y) == (Base.OneTo(cell.dim),) || throw(DimensionMismatch("the two vectors must share 1-based axes matching the box dimension"))
    c = 1 / (4 * λ * t)
    rr, images = 0.0, 1.0
    @inbounds for d in 1:(cell.dim) # bounds: axes match 1:cell.dim <= 3 checked above
        len = cell.length[d]
        Δ = min_image_axis(x[d] - y[d], cell.fold[d], cell.inverse[d])
        rr += Δ^2
        isfinite(len) && (images *= 1 + image_weight(Δ, len, c))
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
    fold::Float64
    inverse::Float64
    c::Float64
    radius::Float64
end
function LinkImages(L::Float64, c::Float64)
    if isfinite(L)
        return LinkImages(L, L, inv(L), c, (L - IMAGES_VANISH / (c * L)) / 2)
    end
    return LinkImages(Inf, 0.0, 0.0, c, Inf)
end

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
would be 0/0 where both underflow. On an open axis (`L = Inf`) no images exist and the mean is `Δ`
with zero variance.
"""
@inline function image_link(g::LinkImages, Δ::Float64)
    (; L, c) = g
    isfinite(L) || return Δ, 0.0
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
function link_image_moments(x::AbstractVector{Float64}, y::AbstractVector{Float64}, cell::Box, λ::Float64, t::Float64)
    axes(x) == axes(y) == (Base.OneTo(cell.dim),) || throw(DimensionMismatch("the two vectors must share 1-based axes matching the box dimension"))
    c = 1 / (4 * λ * t)
    square, excess, spread = 0.0, 0.0, 0.0
    @inbounds for d in 1:(cell.dim) # bounds: axes match 1:cell.dim <= 3 checked above
        len = cell.length[d]
        Δ = min_image_axis(x[d] - y[d], cell.fold[d], cell.inverse[d])
        if isfinite(len)
            _, second, image_excess, fourth = image_moments(Δ, len, c)
            square += second
            excess += image_excess
            spread += fourth - second^2
        else
            square += Δ^2
        end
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
Squared minimum-image distance between two points in `cell`, and the largest coordinate of
their minimum-image difference in absolute value.
"""
Base.@propagate_inbounds @inline function squared_distance_and_reach(x::AbstractVector{Float64}, y::AbstractVector{Float64}, cell::Box)
    @boundscheck (axes(x) == axes(y) == (Base.OneTo(cell.dim),) || throw(DimensionMismatch("the two vectors must share 1-based axes matching the box dimension")))
    rr, reach = 0.0, 0.0
    @inbounds for d in 1:(cell.dim) # bounds: axes match 1:cell.dim <= 3 checked above (or caller invariant)
        Δ = min_image_axis(x[d] - y[d], cell.fold[d], cell.inverse[d])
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
Base.@propagate_inbounds function max_distance(points::AbstractMatrix{Float64}, centre::AbstractVector{Float64}, cell::Box)
    @boundscheck (axes(points, 1) == axes(centre, 1) == Base.OneTo(cell.dim) || throw(DimensionMismatch("points and centre must share a 1-based first axis matching the box dimension")))
    R2 = 0.0
    @inbounds for i in axes(points, 2) # bounds: i runs over the columns of points; first axes match 1:cell.dim by check above
        R2 = max(R2, squared_distance(view(points, :, i), centre, cell))
    end
    return sqrt(R2)
end

"""
Free random walk from column 1 of `walk`: each further column is the previous one plus a
Gaussian step of variance 2λτ per coordinate, the product of free propagators ρ₀(·, ·; τ).
The walk is built in unwrapped coordinates and then wrapped into `cell`.
"""
function free_walk!(rng::AbstractRNG, walk::AbstractMatrix{Float64}, cell::Box, τ::Float64, λ::Float64)
    Base.require_one_based_indexing(walk)
    size(walk, 1) == cell.dim || throw(DimensionMismatch("walk rows do not match box dimension"))
    npoints = size(walk, 2)
    σ = sqrt(2λ * τ)
    draw_ahead!(rng, walk, 2:npoints)
    # bounds: one-based cell.dim × npoints matrix; 1 <= i - 1 < i <= npoints and 1 <= d <= cell.dim <= 3
    @inbounds for i in 2:npoints, d in 1:(cell.dim)
        walk[d, i] = walk[d, i - 1] + σ * step_normal(rng, walk, d, i)
    end
    @inbounds for i in 2:npoints, d in 1:(cell.dim)
        walk[d, i] = wrap_axis(walk[d, i], cell.length[d], cell.fold[d])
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

# Draw the interior columns 2:(npoints - 1) of a bridge between its first and last columns.
function sample_bridge_interior!(rng::AbstractRNG, bridge::AbstractMatrix{Float64}, τ::Float64, λ::Float64)
    Base.require_one_based_indexing(bridge)
    dim, npoints = size(bridge)
    draw_ahead!(rng, bridge, 2:(npoints - 1))
    @inbounds for i in 2:(npoints - 1) # bounds: one-based dim × npoints matrix; 1 <= i - 1 < i < npoints and 1 <= d <= dim
        # K links remain from point i-1 to the end: mean ((K-1) xᵢ₋₁ + x_end)/K, variance 2λτ (K-1)/K
        K = npoints - i + 1
        α = (K - 1) / K
        σ = sqrt(2λ * τ * α)
        for d in 1:dim
            bridge[d, i] = α * bridge[d, i - 1] + (1 - α) * bridge[d, npoints] + σ * step_normal(rng, bridge, d, i)
        end
    end
    return bridge
end

"""
    levy_bridge!(rng, bridge, cell::Box, τ, λ)

Sample the interior columns of `bridge` (`dim × (m+1)`) as a free-particle Brownian bridge
between its first and last columns, exactly from the product of free propagators
ρ₀(x, x′; τ) ∝ exp(-|x - x′|²/4λτ) in `cell`. On
each periodic axis the last column is first moved to an image of itself, drawn per coordinate
with the weight exp(-(Δ + nL)²/4λmτ) of the m-link free propagator to that image, so that
bridges winding around the box are proposed with their exact probability; no random number is
drawn for an open axis or for a periodic coordinate whose other images have zero weight. The
bridge is built in unwrapped coordinates, and all columns are then wrapped back into `cell`.
"""
function levy_bridge!(rng::AbstractRNG, bridge::AbstractMatrix{Float64}, cell::Box, τ::Float64, λ::Float64)
    Base.require_one_based_indexing(bridge)
    dim, npoints = size(bridge)
    dim == cell.dim || throw(DimensionMismatch("bridge rows do not match box dimension"))
    npoints >= 2 || throw(ArgumentError("a bridge needs its two end points"))
    # bounds: d ∈ 1:dim <= 3 and i ∈ 1:npoints on a one-based dim × npoints matrix
    c = 1 / (4 * λ * τ * (npoints - 1))
    @inbounds for d in 1:dim
        len = cell.length[d]
        if isfinite(len)
            fold = cell.fold[d]
            Δ = min_image_axis(bridge[d, npoints] - bridge[d, 1], fold, cell.inverse[d])
            n_img = first(draw_image(rng, Δ, len, c))
            bridge[d, npoints] = bridge[d, 1] + Δ + fold * n_img
        end
    end
    sample_bridge_interior!(rng, bridge, τ, λ)
    @inbounds for i in 1:npoints, d in 1:dim # bounds: see above
        bridge[d, i] = wrap_axis(bridge[d, i], cell.length[d], cell.fold[d])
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
Base.@propagate_inbounds @inline RegVec3(x::AbstractVector{Float64}, dim::Int) =
    RegVec3(x[1], dim >= 2 ? x[2] : 0.0, dim == 3 ? x[3] : 0.0, dim)
# The column `(j, p)` of an array of `D` rows, such as the bead of particle `p` on slice `j`.
Base.@propagate_inbounds @inline load_bead(r, j::Int, p::Int, ::Val{D}) where {D} =
    RegVec3(r[1, j, p], D >= 2 ? r[2, j, p] : 0.0, D == 3 ? r[3, j, p] : 0.0, D)
Base.@propagate_inbounds @inline function store_bead!(r, j::Int, p::Int, v::RegVec3, ::Val{D}) where {D}
    r[1, j, p] = v.x1
    D >= 2 && (r[2, j, p] = v.x2)
    D == 3 && (r[3, j, p] = v.x3)
    return nothing
end
@inline squared_norm(v::RegVec3) = (v.x1 * v.x1 + v.x2 * v.x2) + v.x3 * v.x3
# v + g Δ
@inline add_scaled(v::RegVec3, g::Float64, Δ::Separation) =
    RegVec3(v.x1 + g * Δ.x, v.x2 + g * Δ.y, v.x3 + g * Δ.z, v.dim)
# The point `x` shifted by `δ` and wrapped into `cell` of dimension `D`.
@inline wrapped_shift(x::RegVec3, δ::RegVec3, cell::Box, ::Val{D}) where {D} = RegVec3(
    wrap_axis(x.x1 + δ.x1, cell.length[1], cell.fold[1]),
    D >= 2 ? wrap_axis(x.x2 + δ.x2, cell.length[2], cell.fold[2]) : 0.0,
    D == 3 ? wrap_axis(x.x3 + δ.x3, cell.length[3], cell.fold[3]) : 0.0,
    D,
)
