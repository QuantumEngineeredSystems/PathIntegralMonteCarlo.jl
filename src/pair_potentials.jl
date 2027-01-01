"""
    AbstractPairPotential

Isotropic pair potential V(r) of two particles at separation r, from which
[`PairPotentialInteraction`](@ref) computes the pair propagator by matrix squaring and
[`PrimitivePairInteraction`](@ref) builds a primitive pair action. A subtype implements

- `pair_potential(V, r::Float64) -> Float64`: the value V(r), finite for every
  r > [`core_radius`](@ref PathIntegralMonteCarlo.core_radius)`(V)`;
- optionally `core_radius(V) -> Float64`: a radius a > 0 below which V is infinite (a hard
  core), so that the pair propagator vanishes whenever one end of a link lies inside it
  (default `0.0`, no hard core);
- optionally `pair_potential_derivative(V, r::Float64) -> Float64` together with
  `has_gradient(V) = true`: the first radial derivative V′(r) = dV/dr, which enables
  [`CutoffMode`](@ref)`.ShiftedForce` on [`PrimitivePairInteraction`](@ref) and with it
  [`VirialEnergy`](@ref), [`CentroidVirialEnergy`](@ref) and [`TakahashiImada`](@ref);
- optionally `pair_potential_second_derivative(V, r::Float64) -> Float64` together with
  `has_hessian(V) = true`: the second radial derivative V″(r) = d²V/dr², which enables
  [`VirialEnergy`](@ref) and [`CentroidVirialEnergy`](@ref) under [`TakahashiImada`](@ref).
- [`PathIntegralMonteCarlo.parameter_hash`](@ref)`(x, h)` identifies the pair potential in a state file; the generic method
  hashes the fields of the type, so a type whose fields hold values computed from its arguments (a table, a fit)
  stores the `parameter_hash` of those arguments at construction and returns it: no floating-point result enters
  a hash.

`pair_potential` is called for radii above the core radius only, with one exception: in one
dimension without a core it is also called at contact, r = 0, where a potential that
diverges there returns `Inf` (an impenetrable contact). In two and three dimensions a
potential may diverge at the origin without a declared core: it is not called there.

The potential is in the units of the kinetic term λ∇² of the [`System`](@ref): energies
and λ/length² share one unit.
"""
abstract type AbstractPairPotential end

"""
    pair_potential(V::AbstractPairPotential, r::Float64) -> Float64

The value V(r) at separation `r` above the core radius, finite there; in one dimension
without a core also at contact, r = 0, where it may be `Inf`. Required for every
[`AbstractPairPotential`](@ref).
"""
function pair_potential end

"""
    pair_potential_derivative(V::AbstractPairPotential, r::Float64) -> Float64

The first radial derivative V′(r) = dV/dr at separation `r` above the core radius.
Implemented together with `has_gradient(V) = true` to enable
[`CutoffMode`](@ref)`.ShiftedForce` on [`PrimitivePairInteraction`](@ref).
"""
function pair_potential_derivative end

"""
    pair_potential_second_derivative(V::AbstractPairPotential, r::Float64) -> Float64

The second radial derivative V″(r) = d²V/dr² at separation `r` above the core radius.
Implemented together with `has_hessian(V) = true` to enable virial estimators under
[`TakahashiImada`](@ref) with a shifted-force [`PrimitivePairInteraction`](@ref).
"""
function pair_potential_second_derivative end

"""
Throw unless the shifted-force cut of `V` at `rmax` is continuous. A potential defined at every
separation always is; a table is zero above its last point, so with `rmax` beyond it the shift
is taken where `V` has already been set to zero and the cut potential jumps at the end of the
table unless `V` and `V′` vanish there.
"""
check_shifted_force_support(::AbstractPairPotential, ::Float64) = nothing

has_gradient(::AbstractPairPotential) = false
has_hessian(::AbstractPairPotential) = false
repulsion_order(V::AbstractPairPotential) = core_radius(V) > 0.0 ? Inf : 0.0
attraction_order(::AbstractPairPotential) = 0.0

"""
    core_radius(V::AbstractPairPotential) -> Float64

The radius a of a hard core: V(r) = ∞ for r < a, and the pair propagator vanishes for every
link with an end inside the core. Default `0.0`, no hard core.
"""
core_radius(::AbstractPairPotential) = 0.0

"""
    AzizPotential()

The HFDHE2 helium pair potential of Aziz, Nain, Carley, Taylor and McConville,
J. Chem. Phys. 70, 4330 (1979), in kelvin with r in ångström:

    V(r) = ε [A exp(-α x) - F(x) (C₆/x⁶ + C₈/x⁸ + C₁₀/x¹⁰)],   x = r/r_m,
    F(x) = exp(-(D/x - 1)²) for x < D, and 1 otherwise,

with ε = 10.8 K, r_m = 2.9673 Å, A = 0.5448504·10⁶, α = 13.353384, C₆ = 1.3732412,
C₈ = 0.4253785, C₁₀ = 0.1781 and D = 1.241314. For ⁴He the kinetic scale is
λ = ħ²/2m = 6.0596 K Å² ([`System`](@ref) keyword `λ`). V is finite at every r (its value
at contact is εA = 5.9·10⁶ K), so it has no hard core.
"""
struct AzizPotential <: AbstractPairPotential end

function pair_potential(::AzizPotential, r::Float64)
    x = r / 2.9673
    repulsion = 0.5448504e6 * exp(-13.353384 * x)
    D = 1.241314
    # Below x = D/40 the damping exp(-(D/x - 1)²) is below e⁻¹⁵²¹: the dispersion is zero.
    x < D / 40 && return 10.8 * repulsion
    damping = x < D ? exp(-(D / x - 1)^2) : 1.0
    x2 = x^2
    dispersion = damping * (1.3732412 + (0.4253785 + 0.1781 / x2) / x2) / x2^3
    return 10.8 * (repulsion - dispersion)
end

# Fused V(r) and V′(r) from one evaluation of shared terms (such as exp(-αx) and the damping
# factor in AzizPotential). Custom potentials fall back to the two separate methods.
@inline pair_potential_and_derivative(V::AbstractPairPotential, r::Float64) =
    (pair_potential(V, r), has_gradient(V) ? pair_potential_derivative(V, r) : 0.0)

@inline function pair_potential_and_derivative(::AzizPotential, r::Float64)
    rm = 2.9673
    x = r / rm
    α = 13.353384
    repulsion = 0.5448504e6 * exp(-α * x)
    drepulsion = -α * repulsion
    D = 1.241314
    x < D / 40 && return (10.8 * repulsion, (10.8 / rm) * drepulsion)
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    inv_x6 = inv_x2 * inv_x2 * inv_x2
    S = (1.3732412 + (0.4253785 + 0.1781 * inv_x2) * inv_x2) * inv_x6
    dS = -(6 * 1.3732412 + (8 * 0.4253785 + 10 * 0.1781 * inv_x2) * inv_x2) * inv_x6 * inv_x
    if x < D
        u = D * inv_x - 1.0
        F = exp(-u^2)
        dF = (2 * D * u * inv_x2) * F
        disp = F * S
        ddisp = dF * S + F * dS
    else
        disp = S
        ddisp = dS
    end
    return (10.8 * (repulsion - disp), (10.8 / rm) * (drepulsion - ddisp))
end

pair_potential_derivative(V::AzizPotential, r::Float64) = pair_potential_and_derivative(V, r)[2]

function pair_potential_second_derivative(::AzizPotential, r::Float64)
    rm = 2.9673
    x = r / rm
    α = 13.353384
    d2repulsion = α^2 * 0.5448504e6 * exp(-α * x)
    D = 1.241314
    x < D / 40 && return (10.8 / rm^2) * d2repulsion
    inv_x = 1.0 / x
    inv_x2 = inv_x * inv_x
    inv_x6 = inv_x2 * inv_x2 * inv_x2
    S = (1.3732412 + (0.4253785 + 0.1781 * inv_x2) * inv_x2) * inv_x6
    dS = -(6 * 1.3732412 + (8 * 0.4253785 + 10 * 0.1781 * inv_x2) * inv_x2) * inv_x6 * inv_x
    d2S = (42 * 1.3732412 + (72 * 0.4253785 + 110 * 0.1781 * inv_x2) * inv_x2) * inv_x6 * inv_x2
    if x < D
        u = D * inv_x - 1.0
        F = exp(-u^2)
        g = 2 * D * u * inv_x2
        dg = -2 * D * (3 * D * inv_x - 2.0) * inv_x2 * inv_x
        dF = g * F
        d2F = (dg + g^2) * F
        d2disp = d2F * S + 2 * dF * dS + F * d2S
    else
        d2disp = d2S
    end
    return (10.8 / rm^2) * (d2repulsion - d2disp)
end

"""
    HardCorePotential(a)

A hard core: V(r) = ∞ for r < a and 0 beyond, with a > 0 the closest distance of two
particles. That one number is the radius of the core of their relative coordinate
([`core_radius`](@ref PathIntegralMonteCarlo.core_radius)) and the diameter of each particle. With [`PairPotentialInteraction`](@ref) it gives hard spheres of diameter a in
three dimensions, whose s-wave scattering length is a, hard disks in two and hard rods of
length a in one (where [`HardRodInteraction`](@ref) has the exact closed form). A link with
an end beyond `rmax` is free, which for a core leaves out the reflection of links that reach
it from there: take rmax = a + 7√σ, σ = 2λτ, where the default grid gives the excluded volume
of a link within 10⁻⁴ for a ≥ √σ/4; at a + 4√σ it falls short by up to 1 %
(`docs/derivations.md` §20).
"""
struct HardCorePotential <: AbstractPairPotential
    a::Float64
    function HardCorePotential(a::Real)
        0 < a < Inf || throw(ArgumentError("the closest distance a must be positive and finite, got $a"))
        return new(Float64(a))
    end
end

pair_potential(::HardCorePotential, ::Float64) = 0.0
core_radius(V::HardCorePotential) = V.a

"""
    TabulatedPairPotential(r, u; core = 0.0)

Isotropic pair potential V(r) interpolated from tabulated separations `r` and potential values
`u` by a C² not-a-knot cubic spline. Both uniform and non-uniform radial grids are supported:
a uniform grid uses O(1) index lookup (`inv_dr > 0`), and a non-uniform grid uses O(log n)
binary search (`inv_dr == 0`).

Requires `length(r) == length(u) >= 4`, `0 <= r[1] < r[2] < ... < r[end]`, all entries finite,
and `0 <= core < r[end]` (throws `ArgumentError` otherwise).

Inside `[r[1], r[end]]`, `pair_potential`, `pair_potential_derivative` and
`pair_potential_second_derivative` evaluate the cubic spline and its exact first and second
derivatives (`has_gradient` and `has_hessian` are `true`), enabling
[`CutoffMode`](@ref)`.ShiftedForce`, [`VirialEnergy`](@ref), [`CentroidVirialEnergy`](@ref)
and [`TakahashiImada`](@ref). Below `r[1]`, the potential continues by C¹ linear extrapolation
`V(r[1]) + V′(r[1]) * (r - r[1])` so a repulsive inner wall stays repulsive; above `r[end]`,
the potential and its derivatives return `0.0`.
"""
struct TabulatedPairPotential{V <: AbstractVector{Float64}, M <: AbstractMatrix{Float64}} <: AbstractPairPotential
    r::V
    coeffs::M        # 4 × (n - 1) packed (a, b, c, d) spline coefficients per interval (one 32-byte half-cache-line)
    rmin::Float64
    rmax::Float64
    inv_dr::Float64
    core::Float64
    source::UInt64   # `parameter_hash` of the table r, u and core it was fitted to
end

function not_a_knot_spline(r::Vector{Float64}, u::Vector{Float64})
    n = length(r)
    nm1 = n - 1
    m = n - 2
    h = Vector{Float64}(undef, nm1)
    δ = Vector{Float64}(undef, nm1)
    for i in 1:nm1
        hi = r[i + 1] - r[i]
        h[i] = hi
        δ[i] = (u[i + 1] - u[i]) / hi
    end

    # Strictly diagonally dominant (n - 2) x (n - 2) tridiagonal system for M[2:(n - 1)],
    # where M[i] = S″(r[i]) and M[1], M[n] are eliminated via the not-a-knot conditions
    # d[1] == d[2] and d[n - 2] == d[n - 1].
    sub = Vector{Float64}(undef, m)
    diag = Vector{Float64}(undef, m)
    sup = Vector{Float64}(undef, m)
    rhs = Vector{Float64}(undef, m)

    sub[1] = 0.0
    diag[1] = h[1] + 2.0 * h[2]
    sup[1] = h[2] - h[1]
    rhs[1] = (6.0 * h[2] / (h[1] + h[2])) * (δ[2] - δ[1])

    for k in 2:(m - 1)
        sub[k] = h[k]
        diag[k] = 2.0 * (h[k] + h[k + 1])
        sup[k] = h[k + 1]
        rhs[k] = 6.0 * (δ[k + 1] - δ[k])
    end

    sub[m] = h[m] - h[m + 1]
    diag[m] = 2.0 * h[m] + h[m + 1]
    sup[m] = 0.0
    rhs[m] = (6.0 * h[m] / (h[m] + h[m + 1])) * (δ[m + 1] - δ[m])

    # Thomas algorithm (unconditionally stable without pivoting by strict diagonal dominance).
    for k in 2:m
        w = sub[k] / diag[k - 1]
        diag[k] -= w * sup[k - 1]
        rhs[k] -= w * rhs[k - 1]
    end
    M = Vector{Float64}(undef, n)
    M[n - 1] = rhs[m] / diag[m]
    for k in (m - 1):-1:1
        M[k + 1] = (rhs[k] - sup[k] * M[k + 2]) / diag[k]
    end
    M[1] = ((h[1] + h[2]) * M[2] - h[1] * M[3]) / h[2]
    M[n] = ((h[n - 2] + h[n - 1]) * M[n - 1] - h[n - 1] * M[n - 2]) / h[n - 2]

    coeffs = Matrix{Float64}(undef, 4, nm1)
    for i in 1:nm1
        hi = h[i]
        coeffs[1, i] = u[i]
        coeffs[2, i] = δ[i] - (hi / 6.0) * (2.0 * M[i] + M[i + 1])
        coeffs[3, i] = 0.5 * M[i]
        coeffs[4, i] = (M[i + 1] - M[i]) / (6.0 * hi)
    end
    return coeffs
end

function TabulatedPairPotential(r::AbstractVector{<:Real}, u::AbstractVector{<:Real}; core::Real = 0.0)
    n = length(r)
    length(u) == n || throw(ArgumentError("r and u must have the same length, got $n and $(length(u))"))
    n >= 4 || throw(ArgumentError("TabulatedPairPotential requires at least 4 grid points, got $n"))
    rf = Vector{Float64}(undef, n)
    uf = Vector{Float64}(undef, n)
    k = 1
    for (ri, ui) in zip(r, u)
        rf_i = Float64(ri)
        uf_i = Float64(ui)
        isfinite(rf_i) || throw(ArgumentError("tabulated radii must be finite, got r[$k] = $rf_i"))
        isfinite(uf_i) || throw(ArgumentError("tabulated potential values must be finite, got u[$k] = $uf_i"))
        rf[k] = rf_i
        uf[k] = uf_i
        k += 1
    end
    rf[1] >= 0.0 || throw(ArgumentError("tabulated radii must be non-negative, got r[1] = $(rf[1])"))
    for i in 1:(n - 1)
        rf[i + 1] > rf[i] || throw(ArgumentError("tabulated radii must be strictly increasing, got r[$i] = $(rf[i]) >= r[$(i + 1)] = $(rf[i + 1])"))
    end
    core_f = Float64(core)
    0.0 <= core_f < rf[n] || throw(ArgumentError("core radius must satisfy 0 <= core < r[end] ($(rf[n])), got $core"))

    coeffs = not_a_knot_spline(rf, uf)
    rmin = rf[1]
    rmax = rf[n]
    dr = (rmax - rmin) / (n - 1)
    tol = 1.0e-10 * dr
    uniform = true
    for i in 2:(n - 1)
        if abs(rf[i] - (rmin + (i - 1) * dr)) > tol
            uniform = false
            break
        end
    end
    inv_dr = uniform ? inv(dr) : 0.0
    source = parameter_hash((rf, uf, core_f), name_hash("TabulatedPairPotential", UInt64(0)))
    return TabulatedPairPotential(rf, coeffs, rmin, rmax, inv_dr, core_f, source)
end

@inline function spline_interval(V::TabulatedPairPotential, r::Float64)
    n = length(V.r)
    nm1 = n - 1
    r <= V.rmin && return 1
    r >= V.rmax && return nm1
    if V.inv_dr > 0.0
        i = unsafe_trunc(Int, (r - V.rmin) * V.inv_dr) + 1
        return i < 1 ? 1 : (i > nm1 ? nm1 : i)
    end
    lo = 1
    hi = n
    while hi - lo > 1
        mid = (lo + hi) >>> 1
        # bounds: 1 <= lo < mid < hi <= n == length(V.r)
        if @inbounds V.r[mid] <= r
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

@inline function pair_potential(V::TabulatedPairPotential, r::Float64)
    r > V.rmax && return 0.0
    if r < V.rmin
        # bounds: constructor guarantees size(V.coeffs) == (4, length(V.r) - 1) with length(V.r) >= 4
        @inbounds return V.coeffs[1, 1] + V.coeffs[2, 1] * (r - V.rmin)
    end
    i = spline_interval(V, r)
    # bounds: spline_interval returns 1 <= i <= length(V.r) - 1 == size(V.coeffs, 2)
    @inbounds begin
        x = r - V.r[i]
        return muladd(x, muladd(x, muladd(x, V.coeffs[4, i], V.coeffs[3, i]), V.coeffs[2, i]), V.coeffs[1, i])
    end
end

@inline function pair_potential_derivative(V::TabulatedPairPotential, r::Float64)
    r > V.rmax && return 0.0
    if r < V.rmin
        # bounds: constructor guarantees size(V.coeffs) == (4, length(V.r) - 1) with length(V.r) >= 4
        @inbounds return V.coeffs[2, 1]
    end
    i = spline_interval(V, r)
    # bounds: spline_interval returns 1 <= i <= length(V.r) - 1 == size(V.coeffs, 2)
    @inbounds begin
        x = r - V.r[i]
        return muladd(x, muladd(3.0 * x, V.coeffs[4, i], 2.0 * V.coeffs[3, i]), V.coeffs[2, i])
    end
end

@inline function pair_potential_second_derivative(V::TabulatedPairPotential, r::Float64)
    (r > V.rmax || r < V.rmin) && return 0.0
    i = spline_interval(V, r)
    # bounds: spline_interval returns 1 <= i <= length(V.r) - 1 == size(V.coeffs, 2)
    @inbounds begin
        x = r - V.r[i]
        return muladd(6.0 * x, V.coeffs[4, i], 2.0 * V.coeffs[3, i])
    end
end

@inline function pair_potential_and_derivative(V::TabulatedPairPotential, r::Float64)
    r > V.rmax && return (0.0, 0.0)
    if r < V.rmin
        # bounds: constructor guarantees size(V.coeffs) == (4, length(V.r) - 1) with length(V.r) >= 4
        @inbounds return (V.coeffs[1, 1] + V.coeffs[2, 1] * (r - V.rmin), V.coeffs[2, 1])
    end
    i = spline_interval(V, r)
    # bounds: spline_interval returns 1 <= i <= length(V.r) - 1 == size(V.coeffs, 2)
    @inbounds begin
        x = r - V.r[i]
        ai = V.coeffs[1, i]
        bi = V.coeffs[2, i]
        ci = V.coeffs[3, i]
        di = V.coeffs[4, i]
        v = muladd(x, muladd(x, muladd(x, di, ci), bi), ai)
        dv = muladd(x, muladd(3.0 * x, di, 2.0 * ci), bi)
        return (v, dv)
    end
end

has_gradient(::TabulatedPairPotential) = true
function check_shifted_force_support(V::TabulatedPairPotential, rmax::Float64)
    rmax <= V.rmax && return nothing
    v, dv = pair_potential(V, V.rmax), pair_potential_derivative(V, V.rmax)
    (v == 0 && dv == 0) ||
        throw(ArgumentError("CutoffMode.ShiftedForce with rmax = $rmax beyond the end $(V.rmax) of the table, where V = $v and V′ = $dv: the cut potential would jump there; use rmax up to the end of the table or a table that vanishes there"))
    return nothing
end
has_hessian(::TabulatedPairPotential) = true
core_radius(V::TabulatedPairPotential) = V.core

function next_table_line(io::IO)
    while !eof(io)
        s = strip(readline(io))
        if !isempty(s) && !startswith(s, '#')
            return (true, String(s))
        end
    end
    return (false, "")
end

function parse_table_int(tok::AbstractString, label::String)
    v = tryparse(Int, tok)
    v === nothing && throw(ArgumentError("invalid $label in LAMMPS table: \"$tok\""))
    return v
end

function parse_table_float(tok::AbstractString, label::String)
    v = tryparse(Float64, tok)
    v === nothing && throw(ArgumentError("invalid $label in LAMMPS table: \"$tok\""))
    return v
end

function parse_lammps_header(line::String, title::String)
    tokens = split(line)
    n = 0
    has_n = false
    idx = 1
    while idx <= length(tokens)
        key = tokens[idx]
        if key == "N"
            idx + 1 <= length(tokens) || throw(ArgumentError("missing count after N in LAMMPS table section \"$title\""))
            n = parse_table_int(tokens[idx + 1], "N")
            has_n = true
            idx += 2
        elseif key == "R" || key == "RSQ" || key == "FPRIME"
            idx + 2 <= length(tokens) || throw(ArgumentError("missing values after $key in LAMMPS table section \"$title\""))
            v1 = parse_table_float(tokens[idx + 1], "$key low")
            v2 = parse_table_float(tokens[idx + 2], "$key high")
            if (key == "R" || key == "RSQ") && !(isfinite(v1) && isfinite(v2) && v1 < v2)
                throw(ArgumentError("invalid $key bounds ($v1, $v2) in LAMMPS table section \"$title\""))
            end
            idx += 3
        elseif key == "EQ"
            idx + 1 <= length(tokens) || throw(ArgumentError("missing value after EQ in LAMMPS table section \"$title\""))
            parse_table_float(tokens[idx + 1], "EQ")
            idx += 2
        elseif key == "BITMAP"
            idx + 1 <= length(tokens) || throw(ArgumentError("missing value after BITMAP in LAMMPS table section \"$title\""))
            parse_table_int(tokens[idx + 1], "BITMAP")
            idx += 2
        else
            throw(ArgumentError("unrecognized parameter \"$key\" in LAMMPS table section \"$title\""))
        end
    end
    has_n || throw(ArgumentError("missing required N parameter in LAMMPS table section \"$title\""))
    n >= 4 || throw(ArgumentError("LAMMPS table section \"$title\" needs at least 4 entries, got N = $n"))
    return n
end

"""
    read_lammps_table(io_or_path; section = "", core = 0.0) -> TabulatedPairPotential

Read a standard LAMMPS `pair_style table` file or `IO` stream into a
[`TabulatedPairPotential`](@ref). Each section consists of a header keyword line, a parameter
line containing `N <n>` (and optionally `R <rlo> <rhi>`, `RSQ <rlo> <rhi>`, `FPRIME <f1> <f2>`,
`EQ <req>` or `BITMAP <m>`), and `n` data rows of the form `idx r energy force`. Comment lines
starting with `#` and blank lines are skipped.

When `section` is empty (the default), the first section is read; otherwise sections are
scanned until one matching `section` is found. The spline is constructed from the `(r, energy)`
columns so that `pair_potential`, `pair_potential_derivative` and
`pair_potential_second_derivative` are mutually exact derivatives of one C² spline. Throws
`ArgumentError` if the file or section is missing or malformed.
"""
function read_lammps_table(io::IO; section::AbstractString = "", core::Real = 0.0)
    want_any = isempty(section)
    found_any = false
    while true
        found, title = next_table_line(io)
        if !found
            if want_any && !found_any
                throw(ArgumentError("no sections found in LAMMPS table"))
            end
            throw(ArgumentError("LAMMPS table section \"$section\" not found"))
        end
        found_any = true
        has_params, param_line = next_table_line(io)
        has_params || throw(ArgumentError("missing parameter line in LAMMPS table section \"$title\""))
        n = parse_lammps_header(param_line, title)
        if want_any || title == section
            r = Vector{Float64}(undef, n)
            u = Vector{Float64}(undef, n)
            for k in 1:n
                ok, row = next_table_line(io)
                ok || throw(ArgumentError("unexpected end of LAMMPS table in section \"$title\": expected $n rows, got $(k - 1)"))
                cols = split(row)
                length(cols) >= 4 || throw(ArgumentError("expected 4 columns (index r energy force) in LAMMPS table section \"$title\" row $k, got $(length(cols))"))
                parse_table_int(cols[1], "row index")
                r[k] = parse_table_float(cols[2], "radius")
                u[k] = parse_table_float(cols[3], "energy")
                parse_table_float(cols[4], "force")
            end
            return TabulatedPairPotential(r, u; core)
        else
            for k in 1:n
                ok, _ = next_table_line(io)
                ok || throw(ArgumentError("unexpected end of LAMMPS table in section \"$title\": expected $n rows, got $(k - 1)"))
            end
        end
    end
    return
end

function read_lammps_table(path::AbstractString; section::AbstractString = "", core::Real = 0.0)
    isfile(path) || throw(ArgumentError("LAMMPS table file not found: \"$path\""))
    return open(path, "r") do io
        read_lammps_table(io; section, core)
    end
end

"""
    CutoffMode

Truncation mode at `rmax` for [`PrimitivePairInteraction`](@ref),
[`PairPotentialInteraction`](@ref), and [`AnisotropicPairInteraction`](@ref):

- `CutoffMode.Hard`: hard truncation, V(r) for r ≤ rmax and 0 beyond. Because a nonzero step
  at `rmax` carries a Dirac-delta force impulse, virial estimators and [`TakahashiImada`](@ref)
  are not available for `PrimitivePairInteraction` in this mode, and for
  `PairPotentialInteraction` virial estimators require the tabulated pair action to vanish
  continuously at `rmax`.
- `CutoffMode.ShiftedForce`: C¹ shifted-force cutoff,
  V_sf(r) = V(r) - V(rmax) - (r - rmax) V′(rmax) for r < rmax and 0 beyond. Both V_sf and
  its radial derivative V′_sf(r) = V′(r) - V′(rmax) vanish continuously at `rmax`, enabling
  unbiased [`VirialEnergy`](@ref), [`CentroidVirialEnergy`](@ref) and
  [`TakahashiImada`](@ref). For [`PairPotentialInteraction`](@ref) and
  [`AnisotropicPairInteraction`](@ref), the tabulated pair action and its τ-derivatives are
  smoothly tapered to zero at `rmax` so that the exact pair propagator vanishes continuously
  across `rmax` with zero boundary impulse.
- `CutoffMode.TailCorrected`: unshifted potential V(r) for r ≤ rmax together with the exact
  homogeneous long-range tail correction beyond `rmax` in a periodic box of volume V:
  energy tail `ΔU_tail = (N (N - 1) / (2 V)) ∫_{r > rmax} V(r) d^d r` (entering the action
  as `-τ ΔU_tail` per slice) and pressure tail
  `ΔP_tail = -(N (N - 1) / (2 d V²)) ∫_{r > rmax} (r · ∇V(r)) d^d r`. Requires a periodic
  box of finite volume (`Open` axes are refused with `ArgumentError`) and a potential whose
  tail integral converges (`r^d V(r) → 0` as `r → ∞`).
"""
@enumx CutoffMode Hard ShiftedForce TailCorrected

# Validate, include 1.0, deduplicate (within 1e-12 relative) and sort multi-τ multipliers.
function normalize_tau_factors(factors)
    vals = Float64[1.0]
    for f in factors
        ff = Float64(f)
        0.0 < ff < Inf || throw(ArgumentError("tau_factors entries must be positive and finite, got $f"))
        if !any(v -> isapprox(v, ff; rtol = 1.0e-12), vals)
            push!(vals, ff)
        end
    end
    sort!(vals)
    return vals
end

# Unit-sphere surface area S_{d-1} in d = 1, 2, 3 dimensions.
@inline sphere_area(dim::Int) = dim == 1 ? 2.0 : dim == 2 ? 2π : 4π

# Homogeneous tail integrals beyond `rmax` for an isotropic pair potential `V` in `dim` ∈ 1:3:
#   I_U = S_{d-1} ∫_{rmax}^∞ V(r) r^{d-1} dr,
#   I_W = S_{d-1} ∫_{rmax}^∞ r V′(r) r^{d-1} dr.
# Uses the smooth substitution t = rmax / r ∈ (0, 1] with adaptive Gauss-Kronrod quadrature.
# Throws `ArgumentError` if the tail does not converge (r^d V(r) does not vanish as r → ∞).
function isotropic_tail_integrals(V::AbstractPairPotential, rmax::Float64, dim::Int)
    1 <= dim <= 3 || throw(ArgumentError("tail correction needs dim = 1, 2 or 3, got $dim"))
    0.0 < rmax < Inf || throw(ArgumentError("rmax must be positive and finite, got $rmax"))
    # Guard against non-integrable tails (such as 1/r^p with p <= dim): r^d V(r) must decay.
    v_edge = pair_potential(V, rmax)
    isfinite(v_edge) || throw(ArgumentError("pair potential must be finite at rmax = $rmax for tail correction, got $v_edge"))
    r_far = 1.0e4 * rmax
    v_far = pair_potential(V, r_far)
    isfinite(v_far) || throw(ArgumentError("pair potential must be finite at large r for tail correction, got V($r_far) = $v_far"))
    r_far2 = 10.0 * r_far
    v_far2 = pair_potential(V, r_far2)
    isfinite(v_far2) || throw(ArgumentError("pair potential must be finite at large r for tail correction, got V($r_far2) = $v_far2"))
    f_far = abs(v_far) * r_far^dim
    f_far2 = abs(v_far2) * r_far2^dim
    scale_check = max(abs(v_edge) * rmax^dim, 1.0)
    (f_far <= 1.0e-3 * scale_check && (f_far <= 1.0e-30 || f_far2 <= 0.5 * f_far)) ||
        throw(ArgumentError("tail integral ∫_{r > $rmax} V(r) d^$(dim)r does not converge: r^$dim |V(r)| does not vanish at large r"))
    S = sphere_area(dim)
    rmax_d = rmax^dim
    I_U_raw, _ = quadgk(t -> t == 0.0 ? 0.0 : pair_potential(V, rmax / t) / t^(dim + 1), 0.0, 1.0; rtol = 1.0e-12, atol = 1.0e-14)
    isfinite(I_U_raw) || throw(ArgumentError("energy tail integral did not converge to a finite value"))
    I_U = S * rmax_d * I_U_raw
    if has_gradient(V)
        I_W_raw, _ = quadgk(t -> t == 0.0 ? 0.0 : (rmax / t) * pair_potential_derivative(V, rmax / t) / t^(dim + 1), 0.0, 1.0; rtol = 1.0e-12, atol = 1.0e-14)
        isfinite(I_W_raw) || throw(ArgumentError("virial tail integral did not converge to a finite value"))
        I_W = S * rmax_d * I_W_raw
    else
        # Exact integration by parts: ∫_{r > rmax} r V′(r) d^d r = -d I_U - S_{d-1} rmax^d V(rmax).
        I_W = -dim * I_U - S * rmax_d * v_edge
    end
    return I_U, I_W
end

function isotropic_tail_integrals(V::TabulatedPairPotential, rmax::Float64, dim::Int)
    1 <= dim <= 3 || throw(ArgumentError("tail correction needs dim = 1, 2 or 3, got $dim"))
    0.0 < rmax < Inf || throw(ArgumentError("rmax must be positive and finite, got $rmax"))
    rmax >= V.rmax && return 0.0, 0.0
    S = sphere_area(dim)
    I_U_raw, _ = quadgk(r -> pair_potential(V, r) * r^(dim - 1), rmax, V.rmax; rtol = 1.0e-12, atol = 1.0e-14)
    I_W_raw, _ = quadgk(r -> r * pair_potential_derivative(V, r) * r^(dim - 1), rmax, V.rmax; rtol = 1.0e-12, atol = 1.0e-14)
    # Include the distributional step at the table's outer cutoff r = V.rmax so I_W matches
    # the exact divergence-theorem identity -d I_U - S rmax^d V(rmax) even when V(V.rmax) != 0.
    v_outer = pair_potential(V, V.rmax)
    return S * I_U_raw, S * (I_W_raw - V.rmax^dim * v_outer)
end

# Whether `U` carries an active CutoffMode.TailCorrected tail correction (used by Pressure to
# accept unshifted cutoffs whose boundary impulse is carried by ΔP_tail).
has_tail_correction(::AbstractInteraction) = false
has_tail_correction(S::ScaledInteraction) = has_tail_correction(S.interaction)
has_tail_gradient(::AbstractInteraction) = false
has_tail_gradient(S::ScaledInteraction) = has_tail_gradient(S.interaction)

"""
    PairPotentialInteraction(V; rmax, ngrid = 100, nangle = 32, nsquare = 10, cutoff = CutoffMode.Hard, tau_factors = Float64[])

Pair interaction by the isotropic pair potential `V` ([`AbstractPairPotential`](@ref)), in
the pair-product approximation with the pair propagator of V computed by matrix squaring
(Storer, J. Math. Phys. 9, 964 (1968); Klemm and Storer, Aust. J. Phys. 26, 43 (1973);
Ceperley, Rev. Mod. Phys. 67, 279 (1995)). A [`System`](@ref) of dimension 1, 2 or 3
tabulates the pair action u = ln(ρ/ρ₀) of the relative coordinate for its own time step τ
and kinetic scale λ when it is built ([`PairPotentialPropagator`](@ref PathIntegralMonteCarlo.PairPotentialPropagator)).

In two and three dimensions the propagator is expanded in partial waves (cosines of the
angle in two, Legendre polynomials in three); in one it is squared on the line, or on the
half-line beyond a hard core. Each propagator is squared `nsquare` times (at most 20) from
the primitive approximation at τ/2^nsquare, with the free radial propagator exact and, for
a hard core, the image factor of a flat wall (`docs/derivations.md` §20). The error of the
squaring falls by a factor 4 per squaring. The table holds u and ∂u/∂τ on `ngrid` radii
from the core radius to `rmax` and `nangle` values of sin(θ/2), with θ the angle between
the two ends of the link, and interpolates them by cubic Lagrange polynomials. The radial
step (rmax - a)/(ngrid - 1) also sets the quadrature of the last squarings, so it must
resolve the scale on which V varies.

With `cutoff = CutoffMode.TailCorrected`, the homogeneous analytical tail correction beyond
`rmax` is computed at preparation for the simulation cell volume V (`ΔU_tail` and `ΔP_tail`;
requires a periodic cell of finite volume). With non-empty `tau_factors` (for instance
`[1.0, 2.0, 4.0]` for multilevel coarse steps or `[2/3, 1.0, 4/3]` for Chin substeps), the
prepared [`PairPotentialPropagator`](@ref PathIntegralMonteCarlo.PairPotentialPropagator) stores all
requested `f * τ` levels in one concrete struct, reusing dyadic squaring chains without
re-squaring; query any level with [`pair_action_at_tau`](@ref PathIntegralMonteCarlo.pair_action_at_tau).

It prepares into an exact propagator ([`is_exact_propagator`](@ref PathIntegralMonteCarlo.is_exact_propagator)),
so a [`System`](@ref) requires a box of side L ≥ 8√σ with σ = 2λτ, and in one dimension with a
core of radius a also a free length L - 2a ≥ 8√σ beside it, as for hard rods of length a.
"""
struct PairPotentialInteraction{P <: AbstractPairPotential} <: AbstractInteraction
    potential::P
    rmax::Float64
    ngrid::Int
    nangle::Int
    nsquare::Int
    cutoff::CutoffMode.T
    v_rmax::Float64
    dv_rmax::Float64
    tau_factors::Vector{Float64}
end

function PairPotentialInteraction(
        V::AbstractPairPotential; rmax::Real, ngrid::Integer = 100, nangle::Integer = 32, nsquare::Integer = 10,
        cutoff::CutoffMode.T = CutoffMode.Hard, tau_factors = Float64[],
    )
    a = core_radius(V)
    0 <= a < Inf || throw(ArgumentError("the core radius must be non-negative and finite, got $a"))
    a < rmax < Inf || throw(ArgumentError("rmax must be finite and exceed the core radius $a, got $rmax"))
    ngrid >= 6 || throw(ArgumentError("ngrid must be at least 6, got $ngrid"))
    nangle >= 4 || throw(ArgumentError("nangle must be at least 4, got $nangle"))
    0 <= nsquare <= MAX_NSQUARE || throw(ArgumentError("nsquare must lie in 0:$MAX_NSQUARE, got $nsquare"))
    factors = normalize_tau_factors(tau_factors)
    rmax_f = Float64(rmax)
    v_rmax, dv_rmax = 0.0, 0.0
    if cutoff == CutoffMode.ShiftedForce
        has_gradient(V) || throw(
            ArgumentError("CutoffMode.ShiftedForce needs the radial derivative of the pair potential: implement PathIntegralMonteCarlo.pair_potential_derivative and declare PathIntegralMonteCarlo.has_gradient(V) = true"),
        )
        check_shifted_force_support(V, rmax_f)
        v_rmax = pair_potential(V, rmax_f)
        dv_rmax = pair_potential_derivative(V, rmax_f)
        isfinite(v_rmax) && isfinite(dv_rmax) || throw(
            ArgumentError("the pair potential and its derivative must be finite at rmax = $rmax_f, got V = $v_rmax, V′ = $dv_rmax"),
        )
    end
    return PairPotentialInteraction(V, rmax_f, Int(ngrid), Int(nangle), Int(nsquare), cutoff, v_rmax, dv_rmax, factors)
end

"""
    PrimitivePairInteraction(V; rmax, cutoff = CutoffMode.Hard)

Pair interaction by the isotropic pair potential `V` ([`AbstractPairPotential`](@ref)) in the
primitive approximation: the link action is -τ/2 (U(r) + U(r′)), with r and r′ the minimum-image
separations of the two ends of the link, and U = 0 beyond the cutoff `rmax`. Unlike
[`PairPotentialInteraction`](@ref) it needs no table, is correct to first order in τ only,
and is not an exact propagator, so it takes no hard core (`core_radius(V) > 0` throws an
`ArgumentError`) and its range is infinite: pairs are not pruned, and `rmax` is a cut of the
minimum-image distance, not a bound that the box must exceed. V is evaluated at every
separation below `rmax`, contact included, so it must be finite there.

With `cutoff = CutoffMode.Hard` (the default), U(r) = V(r) for r ≤ rmax and 0 beyond. With
`cutoff = CutoffMode.ShiftedForce`, U(r) = V(r) - V(rmax) - (r - rmax) V′(rmax) for r < rmax
and 0 beyond, which is C¹ across `rmax` and enables [`VirialEnergy`](@ref),
[`CentroidVirialEnergy`](@ref) and [`TakahashiImada`](@ref) when `V` implements
[`pair_potential_derivative`](@ref PathIntegralMonteCarlo.pair_potential_derivative) (and
[`pair_potential_second_derivative`](@ref PathIntegralMonteCarlo.pair_potential_second_derivative) for
`TakahashiImada` virials). V(rmax) and V′(rmax) are precomputed at construction. With
`cutoff = CutoffMode.TailCorrected`, U(r) = V(r) for r ≤ rmax and 0 beyond, plus the exact
homogeneous tail correction beyond `rmax` (`ΔU_tail` and `ΔP_tail`), computed during
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction) for a finite periodic box.

It declares bead terms ([`has_bead_terms`](@ref PathIntegralMonteCarlo.has_bead_terms)), so the moves evaluate
U once per pair of beads rather than once for each of the two links that share it.
"""
struct PrimitivePairInteraction{P <: AbstractPairPotential} <: AbstractInteraction
    potential::P
    rmax::Float64
    cutoff::CutoffMode.T
    v_rmax::Float64
    dv_rmax::Float64
    tail_energy::Float64
    tail_virial::Float64
    tail_volume::Float64
    tail_dim::Int
    function PrimitivePairInteraction(
            V::P, rmax::Float64, cutoff::CutoffMode.T, v_rmax::Float64, dv_rmax::Float64,
            tail_energy::Float64 = 0.0, tail_virial::Float64 = 0.0, tail_volume::Float64 = 0.0, tail_dim::Int = 0,
        ) where {P <: AbstractPairPotential}
        return new{P}(V, rmax, cutoff, v_rmax, dv_rmax, tail_energy, tail_virial, tail_volume, tail_dim)
    end
    function PrimitivePairInteraction(V::P, rmax::Float64, cutoff::CutoffMode.T) where {P <: AbstractPairPotential}
        core_radius(V) == 0 ||
            throw(ArgumentError("a hard core has no primitive pair action: use PairPotentialInteraction"))
        0 < rmax < Inf || throw(ArgumentError("the cutoff rmax must be positive and finite, got $rmax"))
        if cutoff == CutoffMode.ShiftedForce
            has_gradient(V) || throw(
                ArgumentError("CutoffMode.ShiftedForce needs the radial derivative of the pair potential: implement PathIntegralMonteCarlo.pair_potential_derivative and declare PathIntegralMonteCarlo.has_gradient(V) = true"),
            )
            check_shifted_force_support(V, rmax)
            v_rmax = pair_potential(V, rmax)
            dv_rmax = pair_potential_derivative(V, rmax)
            isfinite(v_rmax) && isfinite(dv_rmax) || throw(
                ArgumentError("the pair potential and its derivative must be finite at rmax = $rmax, got V = $v_rmax, V′ = $dv_rmax"),
            )
            return new{P}(V, rmax, cutoff, v_rmax, dv_rmax, 0.0, 0.0, 0.0, 0)
        end
        return new{P}(V, rmax, cutoff, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    end
end

PrimitivePairInteraction(V::P; rmax::Real, cutoff::CutoffMode.T = CutoffMode.Hard) where {P <: AbstractPairPotential} =
    PrimitivePairInteraction(V, Float64(rmax), cutoff)

function prepare_interaction(U::PrimitivePairInteraction, dim::Int, τ::Float64, λ::Float64)
    if U.cutoff == CutoffMode.TailCorrected
        U.tail_volume > 0.0 && U.tail_dim == dim && return U
        throw(ArgumentError("CutoffMode.TailCorrected requires a periodic cell of finite volume: call prepare_interaction(U, dim, τ, λ, cell)"))
    end
    return U
end

# Validate the periodic cell of `CutoffMode.TailCorrected` interactions.
function check_tail_box(rmax::Float64, cell::Box)
    is_all_periodic(cell) || throw(ArgumentError("CutoffMode.TailCorrected requires a periodic cell of finite volume, got $cell"))
    L = min_periodic_length(cell)
    2.0 * rmax < L || throw(ArgumentError("CutoffMode.TailCorrected requires rmax < L / 2, got rmax = $rmax and L = $L"))
    return nothing
end

function prepare_interaction(U::PrimitivePairInteraction, dim::Int, τ::Float64, λ::Float64, cell::Box)
    U.cutoff == CutoffMode.TailCorrected || return U
    check_tail_box(U.rmax, cell)
    vol = volume(cell)
    if U.tail_volume > 0.0 && U.tail_dim == dim && isapprox(vol, U.tail_volume; rtol = 1.0e-12)
        return U
    end
    I_U, I_W = isotropic_tail_integrals(U.potential, U.rmax, dim)
    return PrimitivePairInteraction(U.potential, U.rmax, U.cutoff, U.v_rmax, U.dv_rmax, I_U / vol, I_W / vol, vol, dim)
end

has_bead_terms(::PrimitivePairInteraction) = true
has_strength_parameter(::PrimitivePairInteraction) = true
pair_cutoff(U::PrimitivePairInteraction) = U.rmax
has_tail_correction(U::PrimitivePairInteraction) = U.cutoff == CutoffMode.TailCorrected
has_tail_gradient(U::PrimitivePairInteraction) = U.cutoff == CutoffMode.TailCorrected && has_gradient(U.potential)
cutoff_action_scale(U::PrimitivePairInteraction, τ::Float64) = τ * (abs(U.v_rmax) + U.rmax * abs(U.dv_rmax))
interaction_tail_energy(U::PrimitivePairInteraction) = U.tail_energy
interaction_tail_virial(U::PrimitivePairInteraction) = U.tail_virial
has_virial(U::PrimitivePairInteraction) = U.cutoff == CutoffMode.ShiftedForce && has_gradient(U.potential)
has_gradient(U::PrimitivePairInteraction) = U.cutoff == CutoffMode.ShiftedForce && has_gradient(U.potential)
has_hessian(U::PrimitivePairInteraction) = U.cutoff == CutoffMode.ShiftedForce && has_hessian(U.potential)
repulsion_order(U::PrimitivePairInteraction) = repulsion_order(U.potential)
attraction_order(U::PrimitivePairInteraction) = attraction_order(U.potential)

@inline function bead_term(U::PrimitivePairInteraction, rr)
    if U.cutoff != CutoffMode.ShiftedForce
        return rr > U.rmax^2 ? 0.0 : pair_potential(U.potential, sqrt(rr))
    end
    rr >= U.rmax^2 && return 0.0
    r = sqrt(rr)
    return pair_potential(U.potential, r) - U.v_rmax - (r - U.rmax) * U.dv_rmax
end
bead_pair_action(::PrimitivePairInteraction, g, g′, τ) = -τ / 2 * (g + g′)
bead_pair_action_derivative(::PrimitivePairInteraction, g, g′, τ) = -(g + g′) / 2
pair_action(U::PrimitivePairInteraction, rr, rr′, dd, τ, λ) = bead_pair_action(U, bead_term(U, rr), bead_term(U, rr′), τ)
pair_action_derivative(U::PrimitivePairInteraction, rr, rr′, dd, τ, λ) =
    bead_pair_action_derivative(U, bead_term(U, rr), bead_term(U, rr′), τ)

has_gradient(::AzizPotential) = true
has_hessian(::AzizPotential) = true

@inline function pair_virial(U::PrimitivePairInteraction, rr)
    rr >= U.rmax^2 && return 0.0
    r = sqrt(rr)
    v_raw, dv_raw = pair_potential_and_derivative(U.potential, r)
    v = v_raw - U.v_rmax - (r - U.rmax) * U.dv_rmax
    dv = dv_raw - U.dv_rmax
    return v + 0.5 * r * dv
end

# Fused U(r) and U′(r)/r for CentroidVirialEnergy.
@inline function pair_value_and_gradient(U::PrimitivePairInteraction, rr, τ, λ)
    rr >= U.rmax^2 && return (0.0, 0.0)
    r = sqrt(rr)
    v_raw, dv_raw = pair_potential_and_derivative(U.potential, r)
    v = v_raw - U.v_rmax - (r - U.rmax) * U.dv_rmax
    g = rr == 0.0 ? 0.0 : (dv_raw - U.dv_rmax) / r
    return (v, g)
end

@inline pair_value_and_gradient(U::AbstractInteraction, rr, τ, λ) =
    (-pair_action_derivative(U, rr, rr, 0.0, τ, λ), pair_gradient(U, rr))

@inline function pair_gradient(U::PrimitivePairInteraction, rr)
    (rr >= U.rmax^2 || rr == 0.0) && return 0.0
    r = sqrt(rr)
    return (pair_potential_derivative(U.potential, r) - U.dv_rmax) / r
end

@inline function pair_hessian(U::PrimitivePairInteraction, rr)
    rr >= U.rmax^2 && return 0.0
    return pair_potential_second_derivative(U.potential, sqrt(rr))
end

"""
    PairPotentialPropagator

The pair action of a [`PairPotentialInteraction`](@ref) tabulated for one dimension, kinetic
scale λ, and one or more time steps τ, built by
[`prepare_interaction`](@ref PathIntegralMonteCarlo.prepare_interaction). Prepare it once to
share the table between systems with the same dimension, λ, and any tabulated τ; querying
another tabulated τ via [`pair_action_at_tau`](@ref PathIntegralMonteCarlo.pair_action_at_tau)
or preparing for another tabulated τ reuses the stored multi-τ table without re-squaring.
"""
struct PairPotentialPropagator{A <: AbstractArray{Float64, 3}, A4 <: AbstractArray{Float64, 4}, V <: AbstractVector{Float64}} <: AbstractInteraction
    dim::Int
    grid::PairTableGrid
    rmax::Float64    # last radius of the table
    # v = u - ln W at (sin(θ/2), r, r′) on the grid for the primary τ, W the hard-core wall factor
    action::A
    # ∂v/∂τ on the same grid
    derivative::A
    # ∂²v/∂τ² on the same grid (for SpecificHeat)
    second_derivative::A
    # Multi-τ levels (sorted, includes grid.τ); when length(taus) == 1 the 4D arrays are empty (0,0,0,0).
    taus::V
    level_action::A4
    level_derivative::A4
    level_second_derivative::A4
    tail_energy::Float64  # I_U / V (0.0 without CutoffMode.TailCorrected)
    tail_virial::Float64  # I_W / V (0.0 without CutoffMode.TailCorrected)
    tail_volume::Float64       # cell volume the tail was computed for (0.0 without tail correction)
    virial_jump::Float64  # `virial_boundary_jump` of the table, computed once with it
    source::UInt64        # `parameter_hash` of the interaction, dim, τ and λ the table was computed from
    function PairPotentialPropagator(
            dim::Int, grid::PairTableGrid, rmax::Float64, action::A, derivative::A, second_derivative::A,
            taus::V, level_action::A4, level_derivative::A4, level_second_derivative::A4,
            tail_energy::Float64, tail_virial::Float64, tail_volume::Float64,
            virial_jump::Float64, source::UInt64,
        ) where {A <: AbstractArray{Float64, 3}, A4 <: AbstractArray{Float64, 4}, V <: AbstractVector{Float64}}
        return new{A, A4, V}(
            dim, grid, rmax, action, derivative, second_derivative,
            taus, level_action, level_derivative, level_second_derivative,
            tail_energy, tail_virial, tail_volume, virial_jump, source,
        )
    end
    function PairPotentialPropagator(
            source::UInt64, dim::Int, τ::Float64, λ::Float64, a::Float64, Δr::Float64, rmax::Float64,
            action::Array{Float64, 3}, derivative::Array{Float64, 3},
            second_derivative::Array{Float64, 3} = zeros(size(action));
            taus::Vector{Float64} = Float64[τ],
            level_action::Array{Float64, 4} = Array{Float64, 4}(undef, 0, 0, 0, 0),
            level_derivative::Array{Float64, 4} = Array{Float64, 4}(undef, 0, 0, 0, 0),
            level_second_derivative::Array{Float64, 4} = Array{Float64, 4}(undef, 0, 0, 0, 0),
            tail_energy::Float64 = 0.0,
            tail_virial::Float64 = 0.0,
            tail_volume::Float64 = 0.0,
        )
        n = size(action, 2)
        n >= 4 && size(action, 3) == n && size(derivative) == size(action) &&
            size(second_derivative) == size(action) && size(action, 1) >= (dim == 1 ? 2 : 4) ||
            throw(ArgumentError("the tables must be equal in size, square in the radii, with at least 4 radii and enough angles"))
        grid = PairTableGrid(τ, λ, a, Δr, rmax)
        return new{Array{Float64, 3}, Array{Float64, 4}, Vector{Float64}}(
            dim, grid, rmax, action, derivative, second_derivative,
            taus, level_action, level_derivative, level_second_derivative,
            tail_energy, tail_virial, tail_volume, pair_table_jump(grid, rmax, action), source,
        )
    end
end

is_exact_propagator(::PairPotentialPropagator) = true
has_pair_action_second_derivative(::PairPotentialPropagator) = true
has_strength_parameter(::PairPotentialPropagator) = true
has_virial(::PairPotentialPropagator) = true
has_pair_action_virial(::PairPotentialPropagator) = true
has_pair_action_gradients(::PairPotentialPropagator) = true
has_tail_correction(U::PairPotentialPropagator) = U.tail_volume > 0.0
@inline has_tau_table(::Type{<:PairPotentialPropagator}) = true
interaction_tail_energy(U::PairPotentialPropagator) = U.tail_energy
interaction_tail_virial(U::PairPotentialPropagator) = U.tail_virial
# A one-dimensional hard core forbids crossing at any length, so pairs are not pruned there
# (as for `HardRodInteraction`); the potential still ends at rmax, which `System` requires
# below L/2.
interaction_range(U::PairPotentialPropagator) = U.dim == 1 && U.grid.a > 0 ? Inf : U.rmax
potential_range(U::PairPotentialPropagator) = U.rmax
core_radius(U::PairPotentialPropagator) = U.grid.a
@inline link_zero_beyond_range(U::PairPotentialPropagator) = U.grid.a == 0.0

virial_boundary_jump(U::PairPotentialPropagator) = U.virial_jump

propagator_taus(U::PairPotentialPropagator) = U.taus

function tau_level(U::PairPotentialPropagator, τ::Real)
    τf = Float64(τ)
    0.0 < τf < Inf || throw(ArgumentError("τ must be positive and finite, got $τ"))
    l = find_tau_level(U.taus, τf)
    l > 0 && return l
    throw(ArgumentError("PairPotentialPropagator has no tabulated level at τ = $τf (it holds $(length(U.taus)) from $(first(U.taus)) to $(last(U.taus)))"))
end

function switch_tau_level(U::PairPotentialPropagator, l::Int)
    τl = U.taus[l]
    if isapprox(τl, U.grid.τ; rtol = 1.0e-12)
        return U
    end
    act = U.level_action[:, :, :, l]
    der = U.level_derivative[:, :, :, l]
    der2 = U.level_second_derivative[:, :, :, l]
    g = U.grid
    new_grid = PairTableGrid(τl, g.λ, g.a, g.Δr, U.rmax)
    return PairPotentialPropagator(
        U.dim, new_grid, U.rmax, act, der, der2,
        U.taus, U.level_action, U.level_derivative, U.level_second_derivative,
        U.tail_energy, U.tail_virial, U.tail_volume, pair_table_jump(new_grid, U.rmax, act), U.source,
    )
end

# The largest weighted jump of the pair table `action` on `g` at its last radius `rmax` (`virial_boundary_jump`).
function pair_table_jump(g::PairTableGrid, rmax::Float64, action::AbstractArray{Float64, 3})
    n = size(action, 2)
    max_jump = 0.0
    for i in 1:n
        ri = g.a + (i - 1) * g.Δr
        u_edge = action[1, i, n]
        if g.a > 0 && i > 1
            u_edge += wall_log_weight((ri - g.a) * (rmax - g.a) / g.σ)
        end
        jump = abs(u_edge) * exp(-(rmax - ri)^2 / (4 * g.σ))
        jump > max_jump && (max_jump = jump)
    end
    return max_jump
end

function prepare_interaction(U::PairPotentialPropagator, dim::Int, τ::Float64, λ::Float64)
    dim == U.dim || throw(ArgumentError("PairPotentialPropagator was tabulated for dim = $(U.dim); the system has dim = $dim"))
    isapprox(λ, U.grid.λ; rtol = 1.0e-12) || check_table_step("PairPotentialPropagator", U.grid, τ, λ)
    if isapprox(τ, U.grid.τ; rtol = 1.0e-12)
        return U
    end
    if length(U.taus) > 1
        l = find_tau_level(U.taus, τ)
        l > 0 && return switch_tau_level(U, l)
    end
    check_table_step("PairPotentialPropagator", U.grid, τ, λ)
    return U
end

function prepare_interaction(U::PairPotentialPropagator, dim::Int, τ::Float64, λ::Float64, cell::Box)
    Up = prepare_interaction(U, dim, τ, λ)
    if Up.tail_volume > 0.0
        isapprox(volume(cell), Up.tail_volume; rtol = 1.0e-12) ||
            throw(ArgumentError("PairPotentialPropagator tail correction was prepared for the cell volume $(Up.tail_volume); the system has $(volume(cell))"))
    end
    return Up
end

# Smooth C² quintic taper over the outer 15% of [a, rmax] so that u and ∂u/∂τ vanish
# continuously at r = rmax and r′ = rmax with zero boundary impulse for virial estimators.
# Because the window w(r) w(r′) is independent of τ, ∂τ[w(r) w(r′) v] = w(r) w(r′) ∂τ v exactly.
const PAIR_TAPER_FRAC = 0.85

function taper_pair_action!(action::AbstractArray{Float64, 3}, derivative::AbstractArray{Float64, 3}, second_derivative::AbstractArray{Float64, 3}, a::Float64, Δr::Float64, rmax::Float64)
    n = size(action, 2)
    nangle = size(action, 1)
    r0 = a + PAIR_TAPER_FRAC * (rmax - a)
    inv_span = inv(rmax - r0)
    w = ones(n)
    for i in 1:n
        r = a + (i - 1) * Δr
        if i == n || r >= rmax
            w[i] = 0.0
        elseif r > r0
            t = (r - r0) * inv_span
            w[i] = 1.0 - t^3 * (10.0 + t * (-15.0 + 6.0 * t))
        end
    end
    for j in 1:n, i in 1:n
        wij = w[i] * w[j]
        wij == 1.0 && continue
        for k in 1:nangle
            action[k, i, j] *= wij
            derivative[k, i, j] *= wij
            second_derivative[k, i, j] *= wij
        end
    end
    return nothing
end

function prepare_interaction(U::PairPotentialInteraction, dim::Int, τ::Float64, λ::Float64)
    if U.cutoff == CutoffMode.TailCorrected
        throw(ArgumentError("CutoffMode.TailCorrected requires a periodic cell of finite volume: call prepare_interaction(U, dim, τ, λ, cell)"))
    end
    return prepare_pair_propagator(U, dim, τ, λ, 0.0)
end

function prepare_interaction(U::PairPotentialInteraction, dim::Int, τ::Float64, λ::Float64, cell::Box)
    U.cutoff == CutoffMode.TailCorrected || return prepare_pair_propagator(U, dim, τ, λ, 0.0)
    check_tail_box(U.rmax, cell)
    return prepare_pair_propagator(U, dim, τ, λ, volume(cell))
end

function prepare_pair_propagator(U::PairPotentialInteraction, dim::Int, τ::Float64, λ::Float64, tail_volume::Float64)
    1 <= dim <= 3 || throw(ArgumentError("PairPotentialInteraction needs dim = 1, 2 or 3, got $dim"))
    0 < τ < Inf && 0 < λ < Inf || throw(ArgumentError("τ and λ must be positive and finite"))
    a = core_radius(U.potential)
    Δr = (U.rmax - a) / (U.ngrid - 1)
    tail_energy, tail_virial = 0.0, 0.0
    if U.cutoff == CutoffMode.TailCorrected
        I_U, I_W = isotropic_tail_integrals(U.potential, U.rmax, dim)
        tail_energy = I_U / tail_volume
        tail_virial = I_W / tail_volume
    end
    src = tail_volume > 0.0 ? parameter_hash((U, dim, τ, λ, tail_volume), UInt64(0)) : parameter_hash((U, dim, τ, λ), UInt64(0))
    if length(U.tau_factors) == 1
        action, derivative, second_derivative = squared_pair_action(U, dim, 2λ * τ, λ)
        if U.cutoff == CutoffMode.ShiftedForce
            taper_pair_action!(action, derivative, second_derivative, a, Δr, U.rmax)
        end
        return PairPotentialPropagator(
            src, dim, τ, λ, a, Δr, U.rmax, action, derivative, second_derivative;
            taus = Float64[τ], tail_energy, tail_virial, tail_volume,
        )
    end
    taus = [f * τ for f in U.tau_factors]
    lv_action, lv_deriv, lv_deriv2 = squared_pair_action_levels(U, dim, taus, λ)
    if U.cutoff == CutoffMode.ShiftedForce
        for l in eachindex(taus)
            taper_pair_action!(
                view(lv_action, :, :, :, l), view(lv_deriv, :, :, :, l), view(lv_deriv2, :, :, :, l),
                a, Δr, U.rmax,
            )
        end
    end
    primary = find_tau_level(taus, τ)
    primary > 0 || throw(ArgumentError("primary τ missing from tau_factors"))
    return PairPotentialPropagator(
        src, dim, τ, λ, a, Δr, U.rmax,
        lv_action[:, :, :, primary], lv_deriv[:, :, :, primary], lv_deriv2[:, :, :, primary];
        taus, level_action = lv_action, level_derivative = lv_deriv, level_second_derivative = lv_deriv2,
        tail_energy, tail_virial, tail_volume,
    )
end

# ---------------------------------------------------------------------------------------
# Construction by matrix squaring (docs/derivations.md §20)

# Squaring grids keep at most SQUARING_STEP √σₖ between radii at time σₖ, where the
# trapezoidal sum of the Gaussian integrand of one squaring is exact to exp(-2π²/0.25) for
# a free propagator. Bands reach BAND √σₖ, where the free factor exp(-r²/(4σₖ)) is e⁻³⁶,
# and the domain MARGIN √σ beyond rmax, where a wall changes the table by exp(-MARGIN²).
const SQUARING_STEP = 0.5
const BAND = 12.0
const MARGIN = 7.0
# Partial waves are kept while the free channel weighs at least CHANNEL_CUTOFF of the
# lowest one at the largest tabulated z = rmax²/(2σ).
const CHANNEL_CUTOFF = 1.0e-17
# The ratio ρ/ρ₀ is a partial-wave sum that cancels to e⁻ᵗ of its terms on a link with
# free weight e⁻ᵗ below the shortest link between the same radii, t = r r′ sin²(θ/2)/σ, so
# rounding grows as eᵗ 10⁻¹⁶ (10⁻⁵ at t = 20 on the harmonic pair). Entries with t above
# ANGLE_CUTOFF continue linearly in t, with a slope of at most 1, so that ρ does not grow
# with the angle there. The last two entries blend into that continuation over the preceding
# two units of t, so the action and its τ-derivative stay continuous as an entry crosses the
# cutoff.
const ANGLE_CUTOFF = 20.0
const ANGLE_BLEND_START = 18.0
# Entries where ρ/(ρ₀ W) < exp(ACTION_FLOOR), resolved by the sums to no relative
# accuracy, hold ACTION_FLOOR and a zero derivative. Deep overlaps of a soft core then lie
# on a flat plateau of weight e⁻²⁵ per link, above their true weight: a chain started there
# leaves it by diffusion, and the equilibrium distribution, which gives the plateau at most
# that weight relative to a free link, is unaffected at any measurable level.
const ACTION_FLOOR = -25.0
# At 20 squarings the error of the squaring, 4⁻ⁿ of the primitive one (5.6·10⁻⁹ at 12 on
# the harmonic pair), is 10⁻¹³, far below what the interpolation of the table resolves,
# while every further squaring refines the start grid by √2 and adds a stage (a
# three-dimensional table of 71 radii takes 1.1 s at 10 squarings and 23 s at 20).
const MAX_NSQUARE = 20

# Corrections to the trapezoidal weights of the first radii, for an integrand c E(c) with E
# even: exact for odd polynomials up to degree 15 (Euler-Maclaurin, derivations §20). Only
# the two-dimensional channels without a core have such an integrand at the origin.
const ODD_END_CORRECTION = (
    14334414125131 / 91462481510400, -949437300568649 / 16005934264320000, 13043845962023 / 592812380160000,
    -4436541947807 / 640237370572800, 1096193632393 / 640237370572800, -660473357 / 2155681382400,
    80168657839 / 2286562037760000, -61430943169 / 32011868528640000,
)

# One stage of the squaring: time σ, grid step h, number of grid points n, band half-width W
# in grid points, the refinement of the table grid, and the index `centre` of the grid point
# at the core radius a. The grid is a radial one from the core radius (centre 1), or in one
# dimension without a core the whole line from -X to X (a = 0 at the middle point), so that
# grid point p lies at a + (p - centre) h, at contact exactly.
struct SquaringStage
    σ::Float64
    h::Float64
    n::Int
    W::Int
    refine::Int
    centre::Int
end

function squaring_stages(hT::Float64, nT::Int, σ::Float64, K::Int, line::Bool)
    stages = Vector{SquaringStage}(undef, K + 1)
    for k in 0:K
        σk = σ / 2.0^(K - k)
        refine = k == K ? 1 : 2^max(0, ceil(Int, log2(hT / (SQUARING_STEP * sqrt(σk)))))
        h = hT / refine
        n = (line ? 2 : 1) * (nT - 1) * refine + 1
        centre = line ? (nT - 1) * refine + 1 : 1
        stages[k + 1] = SquaringStage(σk, h, n, min(n - 1, ceil(Int, BAND * sqrt(σk) / h)), refine, centre)
    end
    return stages
end

# The start of the squaring reads V on its grid points only through the Boltzmann factor
# B = exp(-τ₀V/2) of each end of a link, and σ₀ ∂B/∂σ₀ = -(τ₀V/2) B (τ₀ ∝ σ₀), which is 0
# where B is (V = Inf). V is cut off at rmax: V(r) for a < r < rmax, V(rmax)/2 on the grid
# point at rmax, where the cut V jumps and the trapezoidal sums of the squaring take the
# mean of the two sides (with V(rmax) whole there the helium table at rmax = 3.5 Å errs by
# 9·10⁻⁴ next to it, against 4·10⁻⁶), and 0 beyond. At the core radius, and at the origin in
# two and three dimensions, V is not read: the start vanishes there through the wall factor
# or the free radial propagator, whatever V is. At contact on the line V(0) is read and may
# be Inf, an impenetrable contact (derivations §20).
function start_factors(U::PairPotentialInteraction, st::SquaringStage, line::Bool, λ::Float64)
    a = core_radius(U.potential)
    τ0 = st.σ / (2λ)
    cut = (U.ngrid - 1) * st.refine   # grid points from the core radius to rmax
    B, dB, d2B = ones(st.n), zeros(st.n), zeros(st.n)
    for p in 1:st.n
        i = abs(p - st.centre)
        i > cut && continue
        if i == 0
            line || continue
            V = pair_potential(U.potential, 0.0)
            (isnan(V) || V == -Inf) && throw(
                ArgumentError("in one dimension without a core the pair potential is read at contact, where it must be finite or Inf, got V(0) = $V; a hard core is declared by core_radius"),
            )
            if U.cutoff == CutoffMode.ShiftedForce && isfinite(V)
                V = V - U.v_rmax + U.rmax * U.dv_rmax
            end
        else
            r = i == cut ? U.rmax : a + i * st.h
            V = pair_potential(U.potential, r)
            isfinite(V) || throw(
                ArgumentError("the pair potential must be finite above its core radius, got V($r) = $V; a hard core is declared by core_radius"),
            )
            if U.cutoff == CutoffMode.ShiftedForce
                V = i == cut ? 0.0 : V - U.v_rmax - (r - U.rmax) * U.dv_rmax
            else
                i == cut && (V /= 2)
            end
        end
        B[p] = exp(-τ0 * V / 2)
        dB[p] = B[p] == 0 ? 0.0 : -τ0 * V / 2 * B[p]
        d2B[p] = B[p] == 0 ? 0.0 : (1 - τ0 * V / 2) * dB[p]
    end
    return B, dB, d2B
end

# The free radial propagator of channel n in `dim` = 2 or 3 dimensions, scaled by
# exp((r - r′)²/(4σ)), with L R⁰ = σ ∂R⁰/∂σ and L² R⁰ = (σ ∂/∂σ)² R⁰.
# R⁰ = φ(z)/√(4πσ) with z = r r′/(2σ), ν = n + (dim - 2)/2 and φ = √(2πz) e⁻ᶻ I_ν(z):
# L R⁰ = -R⁰/2 - c s and L² R⁰ = R⁰/4 + 2 c s + c curv (docs/derivations.md §35).
function free_radial_derivatives(dim::Int, n::Int, r::Float64, r′::Float64, σ::Float64)
    z = r * r′ / (2σ)
    z == 0 && return 0.0, 0.0, 0.0   # ν ≥ 0 here: φ vanishes as √z
    I, slope, curv = scaled_besseli_derivatives(n + (dim - 2) / 2, z)
    c = sqrt(2π * z) / sqrt(4π * σ)
    R = c * I
    return R, -R / 2 - c * slope, R / 4 + 2 * c * slope + c * curv
end

# Number of channels beyond the lowest that carry weight at z = zmax.
function channel_count(dim::Int, zmax::Float64)
    ν0 = (dim - 2) / 2
    lowest = scaled_besseli(ν0, zmax)
    n = 0
    while scaled_besseli(n + 1 + ν0, zmax) >= CHANNEL_CUTOFF * lowest
        n += 1
    end
    return n
end

# Angular weight of channel n at cos θ = x in `dim` = 2 or 3 dimensions, with
# ρ = (r r′)^(-(dim-1)/2) Σₙ wₙ(θ) ρₙ: (2 - δₙ₀) cos(nθ)/(2π) in two dimensions and
# (2n + 1) Pₙ(cos θ)/(4π) in three, by the Chebyshev and Legendre recurrences.
function angular_weight(dim::Int, n::Int, x::Float64)
    if dim == 2
        n == 0 && return 1 / (2π)
        t0, t1 = 1.0, x
        for _ in 2:n
            t0, t1 = t1, 2x * t1 - t0
        end
        return t1 / π
    end
    n == 0 && return 1 / (4π)
    p0, p1 = 1.0, x
    for l in 1:(n - 1)
        p0, p1 = p1, ((2l + 1) * x * p1 - l * p0) / (l + 1)
    end
    return (2n + 1) * p1 / (4π)
end

# Image factor of a hard wall at a for a link from r to r′: W = 1 - exp(-(r - a)(r′ - a)/σ),
# σ ∂ ln W/∂σ (`wall_log_derivative`) and (σ ∂/∂σ)² ln W (`wall_log_second_operator`).
@inline function wall_factor(a::Float64, r::Float64, r′::Float64, σ::Float64)
    x = (r - a) * (r′ - a) / σ
    return -expm1(-x), wall_log_derivative(x), wall_log_second_operator(x)
end

# The propagator of one channel at the start σ₀ = σ/2^K of the squaring, in the band
# storage of `squaring_step!`: the free propagator times the factors B = exp(-τ₀V/2) of both
# ends (`start_factors`, with dB = L B and d2B = L² B, L = σ ∂/∂σ) and, for a hard core,
# the wall factor; D holds L R and D2 holds L² R.
function start_channel!(
        R::Matrix{Float64}, D::Matrix{Float64}, D2::Matrix{Float64}, st::SquaringStage,
        B::Vector{Float64}, dB::Vector{Float64}, d2B::Vector{Float64}, dim::Int, n::Int, a::Float64,
    )
    σ0, h, W = st.σ, st.h, st.W
    fill!(R, 0.0)
    fill!(D, 0.0)
    fill!(D2, 0.0)
    for p in 1:st.n, o in 0:min(W, st.n - p)
        q = p + o
        r, r′ = a + (p - st.centre) * h, a + (q - st.centre) * h
        R0, D0, D20 = dim == 1 ? (1 / sqrt(4π * σ0), -1 / (2sqrt(4π * σ0)), 1 / (4sqrt(4π * σ0))) : free_radial_derivatives(dim, n, r, r′, σ0)
        bp, bq = B[p], B[q]
        dbp, dbq = dB[p], dB[q]
        dbpq = dbp * bq + bp * dbq
        d2bpq = d2B[p] * bq + 2 * dbp * dbq + bp * d2B[q]
        v = R0 * bp * bq
        dv = D0 * bp * bq + R0 * dbpq
        d2v = D20 * (bp * bq) + 2 * D0 * dbpq + R0 * d2bpq
        if a > 0
            w, dlnw, d2lnw = wall_factor(a, r, r′, σ0)
            d2v = d2v * w + 2 * dv * w * dlnw + v * w * (dlnw * dlnw + d2lnw)
            v, dv = v * w, dv * w + v * w * dlnw
        end
        R[W + 1 + o, p], D[W + 1 + o, p], D2[W + 1 + o, p] = v, dv, d2v
        R[W + 1 - o, q], D[W + 1 - o, q], D2[W + 1 - o, q] = v, dv, d2v
    end
    return R, D, D2
end

# One squaring: the radial propagator of stage `old` (band storage R[o, p] = R(p, p + o - W - 1),
# scaled by exp((r - r′)²/(4σ)), with D = L R and D2 = L² R for L = σ ∂/∂σ) to stage `new`,
# whose radii are every m-th of the old ones. With the midpoint m̄ = (r + r′)/2 and q = (c - m̄)²/(2σ):
#   R′ = Σ_c w_c e⁻q x y,
#   D′ = Σ_c w_c e⁻q [x₁ y + x y₁ + q x y],
#   D₂′ = Σ_c w_c e⁻q [x₂ y + 2 x₁ y₁ + x y₂ + 2 q (x₁ y + x y₁) + (q² - q) x y]
# (docs/derivations.md §20, §35).
function squaring_step!(
        Rn::Matrix{Float64}, Dn::Matrix{Float64}, D2n::Matrix{Float64}, new::SquaringStage,
        R::Matrix{Float64}, D::Matrix{Float64}, D2::Matrix{Float64}, old::SquaringStage, w::Vector{Float64},
    )
    W, n, Wn = old.W, old.n, new.W
    m = old.refine ÷ new.refine
    size(R) == size(D) == size(D2) == (2W + 1, n) && length(w) == n && size(Rn) == size(Dn) == size(D2n) == (2Wn + 1, new.n) ||
        throw(ArgumentError("squaring buffers do not match their stages"))
    (new.n - 1) * m + 1 == n || throw(ArgumentError("the new grid is not a subgrid of the old one"))
    # Gaussian factor and its σ-derivative term at c - m̄ = e h/2, e = 2c - p - q in -2W..2W
    G = [exp(-(e * old.h / 2)^2 / (2old.σ)) for e in (-2W):(2W)]
    Q = [(e * old.h / 2)^2 / (2old.σ) for e in (-2W):(2W)]
    fill!(Rn, 0.0)
    fill!(Dn, 0.0)
    fill!(D2n, 0.0)
    for p′ in 1:new.n, o in 0:min(Wn, new.n - p′)
        p = (p′ - 1) * m + 1
        q = p + o * m
        lo, hi = max(1, q - W), min(n, p + W)
        acc, dacc, d2acc = 0.0, 0.0, 0.0
        # bounds: lo ≥ q - W ≥ p - W and hi ≤ p + W, so both band offsets lie in 1:2W+1;
        # 1 ≤ lo ≤ c ≤ hi ≤ n; e + 2W + 1 = 2c - p - q + 2W + 1 lies in 1:4W+1 for such c.
        # No @simd: its reassociation depends on the vector width of the machine, and the
        # rounding of the table must not, so that a seeded chain is the same everywhere.
        @inbounds for c in lo:hi
            op, oq = c - p + W + 1, c - q + W + 1
            x, y = R[op, p], R[oq, q]
            dx, dy = D[op, p], D[oq, q]
            d2x, d2y = D2[op, p], D2[oq, q]
            e = 2c - p - q + 2W + 1
            g = w[c] * G[e]
            qe = Q[e]
            dxy = dx * y + x * dy
            acc += g * x * y
            dacc += g * (dxy + x * y * qe)
            d2acc += g * (d2x * y + 2 * dx * dy + x * d2y + 2 * qe * dxy + (qe * qe - qe) * x * y)
        end
        Rn[Wn + 1 + o, p′], Dn[Wn + 1 + o, p′], D2n[Wn + 1 + o, p′] = acc, dacc, d2acc
        Rn[Wn + 1 - o, p′ + o], Dn[Wn + 1 - o, p′ + o], D2n[Wn + 1 - o, p′ + o] = acc, dacc, d2acc
    end
    return Rn, Dn, D2n
end

# Quadrature weights of the integral over the intermediate point on a squaring grid: the
# trapezoidal rule. It is spectrally accurate where the integrand continues evenly beyond the
# lower end: on the whole line, whose ends lie beyond every band; at a flat wall where V is
# flat (the image solution ρ₀W is odd in c - a, so a product of two is even); at the origin
# in three dimensions for a V even in r. A curved core in two and three dimensions, or a V
# with V′(0) ≠ 0 at the origin, keeps the evenness to a finite order only, and the error is
# algebraic (derivations §20). Two-dimensional channels at the origin have an odd integrand
# and get the end correction.
function radial_weights(st::SquaringStage, dim::Int, a::Float64)
    w = fill(st.h, st.n)
    w[1] = w[end] = st.h / 2
    if dim == 2 && a == 0
        for i in eachindex(ODD_END_CORRECTION)
            i < st.n && (w[i + 1] += st.h * ODD_END_CORRECTION[i])
        end
    end
    return w
end

# The propagator of channel n at σ on the extended table grid, in band storage.
function square_channel(
        stages::Vector{SquaringStage}, B::Vector{Float64}, dB::Vector{Float64}, d2B::Vector{Float64},
        weights::Vector{Vector{Float64}}, dim::Int, n::Int, a::Float64,
    )
    Rs, Ds, D2s = square_channel_snapshots(stages, B, dB, d2B, weights, dim, n, a, Int[length(stages)])
    return Rs[1], Ds[1], D2s[1]
end

# The ratio entry v = ln(F/W), ∂v/∂τ and ∂²v/∂τ² from F = ρ/ρ₀, L F = σ ∂F/∂σ, L² F = (σ ∂/∂σ)² F
# and the wall factor, or the floor where F/W is not resolved.
function ratio_entry(F::Float64, σdF::Float64, L2F::Float64, W::Float64, dlnW::Float64, d2lnW::Float64, σ::Float64, λ::Float64)
    F / W > exp(ACTION_FLOOR) || return ACTION_FLOOR, 0.0, 0.0
    invτ = 2λ / σ
    d1 = σdF / F - dlnW
    d2 = (L2F / F - (σdF / F)^2) - d2lnW
    return log(F / W), invτ * d1, (invτ * invτ) * (d2 - d1)
end

# The tables of v = ln(ρ/(ρ₀ W)), ∂v/∂τ and ∂²v/∂τ² on (sin(θ/2), r, r′) for a System of dimension
# `dim`, σ = 2λτ (derivations §20, §35).
function squared_pair_action(U::PairPotentialInteraction, dim::Int, σ::Float64, λ::Float64)
    a = core_radius(U.potential)
    ngrid = U.ngrid
    hT = (U.rmax - a) / (ngrid - 1)
    nT = ngrid + ceil(Int, MARGIN * sqrt(σ) / hT)
    line = dim == 1 && a == 0
    stages = squaring_stages(hT, nT, σ, U.nsquare, line)
    B, dB, d2B = start_factors(U, stages[1], line, λ)
    weights = [radial_weights(st, dim, a) for st in stages]
    rs = [a + (i - 1) * hT for i in 1:ngrid]
    if dim == 1
        v, dv, d2v = line_action(stages, B, dB, d2B, weights, rs, a, σ, λ)
    else
        v, dv, d2v = partial_wave_action(stages, B, dB, d2B, weights, rs, U.nangle, dim, a, σ, λ, U.rmax)
    end
    line && return v, dv, d2v
    extrapolate_origin!(v, dv, d2v, ngrid)
    return v, dv, d2v
end

# One dimension: the propagator of the relative coordinate is squared on the line (or the
# half-line beyond a hard core), so F = ρ/ρ₀ = √(4πσ) R for the link on one side (angle 1)
# and across contact (angle 2) without a partial-wave sum.
function line_action(
        stages::Vector{SquaringStage}, B::Vector{Float64}, dB::Vector{Float64}, d2B::Vector{Float64},
        weights::Vector{Vector{Float64}}, rs::Vector{Float64}, a::Float64, σ::Float64, λ::Float64,
    )
    R, D, D2 = square_channel(stages, B, dB, d2B, weights, 1, 0, a)
    return line_action_from_snapshot(R, D, D2, stages[end], rs, a, λ)
end

# Assemble `(v, dv, d2v)` on `(sin(θ/2), r, r′)` from accumulated partial-wave sums `S, DS, D2S`
# at squaring stage `st`, with smooth angular continuation past `ANGLE_BLEND_START`.
function assemble_partial_wave_table(
        S::Array{Float64, 3}, DS::Array{Float64, 3}, D2S::Array{Float64, 3},
        st::SquaringStage, rs::Vector{Float64}, ηs::Vector{Float64}, dim::Int, a::Float64, λ::Float64,
    )
    ngrid = length(rs)
    nangle = length(ηs)
    σ = st.σ
    ref = st.refine
    Ws = st.W
    v = zeros(nangle, ngrid, ngrid)
    dv = zeros(nangle, ngrid, ngrid)
    d2v = zeros(nangle, ngrid, ngrid)
    invτ = 2λ / σ
    span = ANGLE_CUTOFF - ANGLE_BLEND_START
    for j in 2:ngrid, i in 2:j
        (j - i) * ref <= Ws || continue
        r, r′ = rs[i], rs[j]
        pref = (4π * σ)^(dim / 2) / (r * r′)^((dim - 1) / 2)
        Wl, dlnW, d2lnW = a > 0 ? wall_factor(a, r, r′, σ) : (1.0, 0.0, 0.0)
        for k in 1:nangle
            t = r * r′ * ηs[k]^2 / σ
            if t >= ANGLE_CUTOFF
                v[k, i, j], dv[k, i, j], d2v[k, i, j] = continued_action(v, dv, d2v, ηs, k - 1, k, i, j, r * r′ / σ, invτ)
                continue
            end
            et_pref = exp(t) * pref
            s_val, ds_val, d2s_val = S[k, i, j], DS[k, i, j], D2S[k, i, j]
            m1 = dim / 2 - t
            F = 1 + et_pref * s_val
            σdF = et_pref * (m1 * s_val + ds_val)
            L2F = et_pref * ((m1 * m1 + t) * s_val + 2 * m1 * ds_val + d2s_val)
            direct, ddirect, d2direct = ratio_entry(F, σdF, L2F, Wl, dlnW, d2lnW, σ, λ)
            if t <= ANGLE_BLEND_START
                v[k, i, j], dv[k, i, j], d2v[k, i, j] = direct, ddirect, d2direct
            else
                continued, dcontinued, d2continued = continued_action(v, dv, d2v, ηs, k - 1, k, i, j, r * r′ / σ, invτ)
                x = (t - ANGLE_BLEND_START) / span
                weight = x^3 * (10 + x * (-15 + 6x))
                dweight = 30x^2 * (1 - x)^2 / span
                d2weight = 60x * (1 - x) * (1 - 2x) / (span * span)
                diff = continued - direct
                ddiff = dcontinued - ddirect
                dt_dτ = -t * invτ
                v[k, i, j] = muladd(weight, diff, direct)
                dv[k, i, j] = (1 - weight) * ddirect + weight * dcontinued - diff * t * dweight * invτ
                d2v[k, i, j] = (1 - weight) * d2direct + weight * d2continued +
                    2 * ddiff * dweight * dt_dτ + diff * (d2weight * dt_dτ^2 + dweight * 2 * t * invτ^2)
            end
        end
    end
    for j in 2:ngrid, i in 1:(j - 1), k in 1:nangle
        v[k, j, i], dv[k, j, i], d2v[k, j, i] = v[k, i, j], dv[k, i, j], d2v[k, i, j]
    end
    return v, dv, d2v
end

# Two and three dimensions: the partial-wave sum of the squared radial propagators at nangle
# values of η = sin(θ/2), as F = 1 + eᵗ (4πσ)^(d/2) (r r′)^(-(d-1)/2) Σₙ wₙ(θ) (Rₙ - Rₙ⁰) with
# t = r r′ η²/σ, snapshotted at each stage index in `snap_stages`.
function partial_wave_action_snapshots(
        stages::Vector{SquaringStage}, B::Vector{Float64}, dB::Vector{Float64}, d2B::Vector{Float64},
        weights::Vector{Vector{Float64}}, rs::Vector{Float64}, nangle::Int, dim::Int, a::Float64, λ::Float64, rmax::Float64,
        snap_stages::Vector{Int},
    )
    ngrid = length(rs)
    m = length(snap_stages)
    ηs = collect(range(0.0, 1.0; length = nangle))
    S_all = [zeros(nangle, ngrid, ngrid) for _ in 1:m]
    DS_all = [zeros(nangle, ngrid, ngrid) for _ in 1:m]
    D2S_all = [zeros(nangle, ngrid, ngrid) for _ in 1:m]
    wn = zeros(nangle)
    σ_min = stages[snap_stages[1]].σ
    for n in 0:channel_count(dim, rmax^2 / (2σ_min))
        Rs, Ds, D2s = square_channel_snapshots(stages, B, dB, d2B, weights, dim, n, a, snap_stages)
        for k in 1:nangle
            wn[k] = angular_weight(dim, n, 1 - 2ηs[k]^2)
        end
        for s in 1:m
            st = stages[snap_stages[s]]
            σs = st.σ
            ref = st.refine
            Ws = st.W
            Rs_s, Ds_s, D2s_s = Rs[s], Ds[s], D2s[s]
            Ss, DSs, D2Ss = S_all[s], DS_all[s], D2S_all[s]
            for j in 1:ngrid, i in 1:j
                off = (j - i) * ref
                off <= Ws || continue
                p = (i - 1) * ref + 1
                R0, D0, D20 = free_radial_derivatives(dim, n, rs[i], rs[j], σs)
                δ = Rs_s[Ws + 1 + off, p] - R0
                dδ = Ds_s[Ws + 1 + off, p] - D0
                d2δ = D2s_s[Ws + 1 + off, p] - D20
                for k in 1:nangle
                    Ss[k, i, j] += wn[k] * δ
                    DSs[k, i, j] += wn[k] * dδ
                    D2Ss[k, i, j] += wn[k] * d2δ
                end
            end
        end
    end
    vs = Vector{Array{Float64, 3}}(undef, m)
    dvs = Vector{Array{Float64, 3}}(undef, m)
    d2vs = Vector{Array{Float64, 3}}(undef, m)
    for s in 1:m
        vs[s], dvs[s], d2vs[s] = assemble_partial_wave_table(S_all[s], DS_all[s], D2S_all[s], stages[snap_stages[s]], rs, ηs, dim, a, λ)
    end
    return vs, dvs, d2vs
end

function partial_wave_action(
        stages::Vector{SquaringStage}, B::Vector{Float64}, dB::Vector{Float64}, d2B::Vector{Float64},
        weights::Vector{Vector{Float64}}, rs::Vector{Float64}, nangle::Int, dim::Int, a::Float64, σ::Float64, λ::Float64, rmax::Float64,
    )
    vs, dvs, d2vs = partial_wave_action_snapshots(stages, B, dB, d2B, weights, rs, nangle, dim, a, λ, rmax, Int[length(stages)])
    return vs[1], dvs[1], d2vs[1]
end

# The entry at angle k, continued linearly in t = c η² from the two preceding angles (b and
# b - 1), with a slope of at most 1, and its first and second τ-derivatives; `dlnt` = -∂ ln t/∂τ = 2λ/σ.
function continued_action(
        v::Array{Float64, 3}, dv::Array{Float64, 3}, d2v::Array{Float64, 3},
        ηs::Vector{Float64}, b::Int, k::Int, i::Int, j::Int, c::Float64, dlnt::Float64,
    )
    b >= 2 || return v[b, i, j], dv[b, i, j], d2v[b, i, j]
    a = b - 1
    f = (ηs[k]^2 - ηs[b]^2) / (ηs[b]^2 - ηs[a]^2)
    Δt = c * (ηs[k]^2 - ηs[b]^2)
    slope = (v[b, i, j] - v[a, i, j]) / (c * (ηs[b]^2 - ηs[a]^2))
    if slope <= 1
        return v[b, i, j] + f * (v[b, i, j] - v[a, i, j]),
            dv[b, i, j] + f * (dv[b, i, j] - dv[a, i, j]),
            d2v[b, i, j] + f * (d2v[b, i, j] - d2v[a, i, j])
    end
    return v[b, i, j] + Δt, dv[b, i, j] - Δt * dlnt, d2v[b, i, j] + 2 * Δt * dlnt^2
end

# ---------------------------------------------------------------------------------------
# Evaluation

const INV_SIX = 1.0 / 6.0

# The four-point stencil of cubic Lagrange interpolation at x (in grid steps from the first
# of n ≥ 4 nodes, clamped to the grid): first node index and the four weights.
@inline function cubic_stencil(x::Float64, n::Int)
    x = clamp(x, 0.0, Float64(n - 1))
    s = clamped_floor(x, 1, n - 3) - 1
    y = x - s
    y1 = y - 1.0
    y2 = y - 2.0
    y3 = y - 3.0
    y23 = y2 * y3
    y01 = y * y1
    return s + 1, (-INV_SIX * y1 * y23, 0.5 * y * y23, -0.5 * y01 * y3, INV_SIX * y01 * y2)
end

# Four-lane linear-indexed tricubic contraction of `table[k:(k+3), i:(i+3), j:(j+3)]` against
# `(wi, wj)` along the unit-stride angular axis: LLVM SLP-vectorises the four consecutive loads
# `table[p + 0..3]` and `muladd` chain across `b in 0:3` into 256-bit AVX2 `vfmadd` instructions
# with exact IEEE-754 arithmetic (no `@fastmath`).
Base.@propagate_inbounds @inline function contract4_tricubic(
        table::AbstractArray{Float64, 3}, ::IndexLinear,
        k::Int, i::Int, j::Int,
        wi::NTuple{4, Float64}, wj::NTuple{4, Float64},
    )
    s1 = size(table, 1)
    s2 = s1 * size(table, 2)
    base0 = k + (i - 1) * s1 + (j - 1) * s2
    wi1, wi2, wi3, wi4 = wi
    a0 = 0.0
    a1 = 0.0
    a2 = 0.0
    a3 = 0.0
    for b in 0:3
        wjb = wj[b + 1]
        jb = base0 + b * s2
        w0 = wjb * wi1
        w1 = wjb * wi2
        w2 = wjb * wi3
        w3 = wjb * wi4
        p0 = jb
        p1 = jb + s1
        p2 = p1 + s1
        p3 = p2 + s1
        a0 = muladd(w0, table[p0], a0)
        a1 = muladd(w0, table[p0 + 1], a1)
        a2 = muladd(w0, table[p0 + 2], a2)
        a3 = muladd(w0, table[p0 + 3], a3)
        a0 = muladd(w1, table[p1], a0)
        a1 = muladd(w1, table[p1 + 1], a1)
        a2 = muladd(w1, table[p1 + 2], a2)
        a3 = muladd(w1, table[p1 + 3], a3)
        a0 = muladd(w2, table[p2], a0)
        a1 = muladd(w2, table[p2 + 1], a1)
        a2 = muladd(w2, table[p2 + 2], a2)
        a3 = muladd(w2, table[p2 + 3], a3)
        a0 = muladd(w3, table[p3], a0)
        a1 = muladd(w3, table[p3 + 1], a1)
        a2 = muladd(w3, table[p3 + 2], a2)
        a3 = muladd(w3, table[p3 + 3], a3)
    end
    return a0, a1, a2, a3
end

Base.@propagate_inbounds @inline function contract4_tricubic(
        table::AbstractArray{Float64, 3}, ::IndexCartesian,
        k::Int, i::Int, j::Int,
        wi::NTuple{4, Float64}, wj::NTuple{4, Float64},
    )
    wi1, wi2, wi3, wi4 = wi
    i1, i2, i3 = i + 1, i + 2, i + 3
    a0 = 0.0
    a1 = 0.0
    a2 = 0.0
    a3 = 0.0
    for b in 0:3
        wjb = wj[b + 1]
        jb = j + b
        w0 = wjb * wi1
        w1 = wjb * wi2
        w2 = wjb * wi3
        w3 = wjb * wi4
        a0 = muladd(w0, table[k, i, jb], muladd(w1, table[k, i1, jb], muladd(w2, table[k, i2, jb], muladd(w3, table[k, i3, jb], a0))))
        a1 = muladd(w0, table[k + 1, i, jb], muladd(w1, table[k + 1, i1, jb], muladd(w2, table[k + 1, i2, jb], muladd(w3, table[k + 1, i3, jb], a1))))
        a2 = muladd(w0, table[k + 2, i, jb], muladd(w1, table[k + 2, i1, jb], muladd(w2, table[k + 2, i2, jb], muladd(w3, table[k + 2, i3, jb], a2))))
        a3 = muladd(w0, table[k + 3, i, jb], muladd(w1, table[k + 3, i1, jb], muladd(w2, table[k + 3, i2, jb], muladd(w3, table[k + 3, i3, jb], a3))))
    end
    return a0, a1, a2, a3
end

# Interpolation of `table` (v, ∂v/∂τ or ∂²v/∂τ²) at one link inside the table, factored as a
# separable 4×4×4 tensor contraction along the unit-stride angular axis (2D/3D) or 4×4 (1D).
Base.@propagate_inbounds @inline function interpolate_link(table::AbstractArray{Float64, 3}, U::PairPotentialPropagator, r::Float64, r′::Float64, rr, rr′, dd)
    g = U.grid
    n = size(table, 2)
    i, wi = cubic_stencil((r - g.a) * g.inv_Δr, n)
    j, wj = cubic_stencil((r′ - g.a) * g.inv_Δr, n)
    if U.dim == 1
        k = rr + rr′ >= dd ? 1 : 2
        @boundscheck checkbounds(table, k, i, j)
        @boundscheck checkbounds(table, k, i + 3, j + 3)
        wi1, wi2, wi3, wi4 = wi
        # bounds: the two corners checked above span the 4×4 radial stencil at angle node k
        @inbounds begin
            i1, i2, i3 = i + 1, i + 2, i + 3
            total = 0.0
            for b in 0:3
                jb = j + b
                rb = muladd(wi1, table[k, i, jb], muladd(wi2, table[k, i1, jb], muladd(wi3, table[k, i2, jb], wi4 * table[k, i3, jb])))
                total = muladd(wj[b + 1], rb, total)
            end
            return total
        end
    end
    rr_prod = r * r′
    η2 = rr_prod > 0.0 ? clamp((dd - (r - r′)^2) / (4.0 * rr_prod), 0.0, 1.0) : 0.0
    nη = size(table, 1)
    k, wk = cubic_stencil(sqrt(η2) * (nη - 1), nη)
    @boundscheck checkbounds(table, k, i, j)
    @boundscheck checkbounds(table, k + 3, i + 3, j + 3)
    # bounds: the two corners checked above span the 4×4×4 stencil
    @inbounds a0, a1, a2, a3 = contract4_tricubic(table, IndexStyle(table), k, i, j, wi, wj)
    wk1, wk2, wk3, wk4 = wk
    return muladd(wk1, a0, muladd(wk2, a1, muladd(wk3, a2, wk4 * a3)))
end

# `u` on `table` at `σ` = 2λτ, for the primary table and for each tabulated level of τ.
@inline function eval_pair_action(U::PairPotentialPropagator, table::AbstractArray{Float64, 3}, σ::Float64, rr, rr′, dd)
    g = U.grid
    inside_core(g, rr, rr′) && return -Inf
    # In one dimension a link that crosses a hard core has zero weight, however long.
    U.dim == 1 && g.a > 0.0 && rr + rr′ < dd && return -Inf
    beyond_table(g, rr, rr′) && return 0.0
    return pair_action_table(U, table, σ, rr, rr′, dd)
end

function pair_action_table(U::PairPotentialPropagator, table::AbstractArray{Float64, 3}, σ::Float64, rr, rr′, dd)
    g = U.grid
    r, r′ = sqrt(rr), sqrt(rr′)
    # bounds: cubic_stencil clamps the indices to a table of at least 4 radii and, above one dimension, 4 angles
    v = @inbounds interpolate_link(table, U, r, r′, rr, rr′, dd)
    g.a > 0.0 || return v
    return v + wall_log_weight((r - g.a) * (r′ - g.a) / σ)
end

# The value enters every move's acceptance as the pair factor exp(Σ_links Δu) of the ratio of
# new to old weights (docs/derivations.md §20): the tabulated u is a fixed function of the
# link, so each move keeps the detailed balance it has for any pair action, and -Inf rejects.
@inline pair_action(U::PairPotentialPropagator, rr, rr′, dd, τ, λ) = eval_pair_action(U, U.action, U.grid.σ, rr, rr′, dd)

# The four-point stencil of cubic Lagrange interpolation and its derivative with respect to x.
@inline function cubic_stencil_and_derivative(x::Float64, n::Int)
    x = clamp(x, 0.0, Float64(n - 1))
    s = clamped_floor(x, 1, n - 3) - 1
    y = x - s
    y1 = y - 1.0
    y2 = y - 2.0
    y3 = y - 3.0
    y23 = y2 * y3
    y01 = y * y1
    w = (-INV_SIX * y1 * y23, 0.5 * y * y23, -0.5 * y01 * y3, INV_SIX * y01 * y2)
    y2_3 = 3.0 * y * y
    dw = (-INV_SIX * (y2_3 - 12.0 * y + 11.0), 0.5 * (y2_3 - 10.0 * y + 6.0), -0.5 * (y2_3 - 8.0 * y + 3.0), INV_SIX * (y2_3 - 6.0 * y + 2.0))
    return s + 1, w, dw
end

# Fused 4-lane linear-indexed tricubic contraction of `table[k:(k+3), i:(i+3), j:(j+3)]` for
# `(v, ∂v/∂r, ∂v/∂r′)` in angular coordinates: loads each 4-element contiguous angular strip
# once across `b in 0:3`, letting LLVM emit 256-bit AVX2 `vfmadd` instructions.
Base.@propagate_inbounds @inline function contract4_tricubic_and_derivs(
        table::AbstractArray{Float64, 3}, ::IndexLinear,
        k::Int, i::Int, j::Int,
        wi::NTuple{4, Float64}, dwi::NTuple{4, Float64},
        wj::NTuple{4, Float64}, dwj::NTuple{4, Float64},
    )
    s1 = size(table, 1)
    s2 = s1 * size(table, 2)
    base0 = k + (i - 1) * s1 + (j - 1) * s2
    wi1, wi2, wi3, wi4 = wi
    dwi1, dwi2, dwi3, dwi4 = dwi
    e0, e1, e2, e3 = 0.0, 0.0, 0.0, 0.0
    r0, r1, r2, r3 = 0.0, 0.0, 0.0, 0.0
    p0_acc, p1_acc, p2_acc, p3_acc = 0.0, 0.0, 0.0, 0.0
    for b in 0:3
        wjb = wj[b + 1]
        dwjb = dwj[b + 1]
        jb = base0 + b * s2
        q0 = jb
        q1 = jb + s1
        q2 = q1 + s1
        q3 = q2 + s1
        t00, t10, t20, t30 = table[q0], table[q0 + 1], table[q0 + 2], table[q0 + 3]
        t01, t11, t21, t31 = table[q1], table[q1 + 1], table[q1 + 2], table[q1 + 3]
        t02, t12, t22, t32 = table[q2], table[q2 + 1], table[q2 + 2], table[q2 + 3]
        t03, t13, t23, t33 = table[q3], table[q3 + 1], table[q3 + 2], table[q3 + 3]
        v0 = wi1 * t00
        v1 = wi1 * t10
        v2 = wi1 * t20
        v3 = wi1 * t30
        v0 = muladd(wi2, t01, v0)
        v1 = muladd(wi2, t11, v1)
        v2 = muladd(wi2, t21, v2)
        v3 = muladd(wi2, t31, v3)
        v0 = muladd(wi3, t02, v0)
        v1 = muladd(wi3, t12, v1)
        v2 = muladd(wi3, t22, v2)
        v3 = muladd(wi3, t32, v3)
        v0 = muladd(wi4, t03, v0)
        v1 = muladd(wi4, t13, v1)
        v2 = muladd(wi4, t23, v2)
        v3 = muladd(wi4, t33, v3)
        dv0 = dwi1 * t00
        dv1 = dwi1 * t10
        dv2 = dwi1 * t20
        dv3 = dwi1 * t30
        dv0 = muladd(dwi2, t01, dv0)
        dv1 = muladd(dwi2, t11, dv1)
        dv2 = muladd(dwi2, t21, dv2)
        dv3 = muladd(dwi2, t31, dv3)
        dv0 = muladd(dwi3, t02, dv0)
        dv1 = muladd(dwi3, t12, dv1)
        dv2 = muladd(dwi3, t22, dv2)
        dv3 = muladd(dwi3, t32, dv3)
        dv0 = muladd(dwi4, t03, dv0)
        dv1 = muladd(dwi4, t13, dv1)
        dv2 = muladd(dwi4, t23, dv2)
        dv3 = muladd(dwi4, t33, dv3)
        e0 = muladd(wjb, v0, e0)
        e1 = muladd(wjb, v1, e1)
        e2 = muladd(wjb, v2, e2)
        e3 = muladd(wjb, v3, e3)
        r0 = muladd(wjb, dv0, r0)
        r1 = muladd(wjb, dv1, r1)
        r2 = muladd(wjb, dv2, r2)
        r3 = muladd(wjb, dv3, r3)
        p0_acc = muladd(dwjb, v0, p0_acc)
        p1_acc = muladd(dwjb, v1, p1_acc)
        p2_acc = muladd(dwjb, v2, p2_acc)
        p3_acc = muladd(dwjb, v3, p3_acc)
    end
    return (e0, e1, e2, e3), (r0, r1, r2, r3), (p0_acc, p1_acc, p2_acc, p3_acc)
end

Base.@propagate_inbounds @inline function contract4_tricubic_and_derivs(
        table::AbstractArray{Float64, 3}, ::IndexCartesian,
        k::Int, i::Int, j::Int,
        wi::NTuple{4, Float64}, dwi::NTuple{4, Float64},
        wj::NTuple{4, Float64}, dwj::NTuple{4, Float64},
    )
    wi1, wi2, wi3, wi4 = wi
    dwi1, dwi2, dwi3, dwi4 = dwi
    i1, i2, i3 = i + 1, i + 2, i + 3
    e0, e1, e2, e3 = 0.0, 0.0, 0.0, 0.0
    r0, r1, r2, r3 = 0.0, 0.0, 0.0, 0.0
    p0_acc, p1_acc, p2_acc, p3_acc = 0.0, 0.0, 0.0, 0.0
    for b in 0:3
        wjb = wj[b + 1]
        dwjb = dwj[b + 1]
        jb = j + b
        t00, t01, t02, t03 = table[k, i, jb], table[k, i1, jb], table[k, i2, jb], table[k, i3, jb]
        t10, t11, t12, t13 = table[k + 1, i, jb], table[k + 1, i1, jb], table[k + 1, i2, jb], table[k + 1, i3, jb]
        t20, t21, t22, t23 = table[k + 2, i, jb], table[k + 2, i1, jb], table[k + 2, i2, jb], table[k + 2, i3, jb]
        t30, t31, t32, t33 = table[k + 3, i, jb], table[k + 3, i1, jb], table[k + 3, i2, jb], table[k + 3, i3, jb]
        v0 = muladd(wi1, t00, muladd(wi2, t01, muladd(wi3, t02, wi4 * t03)))
        v1 = muladd(wi1, t10, muladd(wi2, t11, muladd(wi3, t12, wi4 * t13)))
        v2 = muladd(wi1, t20, muladd(wi2, t21, muladd(wi3, t22, wi4 * t23)))
        v3 = muladd(wi1, t30, muladd(wi2, t31, muladd(wi3, t32, wi4 * t33)))
        dv0 = muladd(dwi1, t00, muladd(dwi2, t01, muladd(dwi3, t02, dwi4 * t03)))
        dv1 = muladd(dwi1, t10, muladd(dwi2, t11, muladd(dwi3, t12, dwi4 * t13)))
        dv2 = muladd(dwi1, t20, muladd(dwi2, t21, muladd(dwi3, t22, dwi4 * t23)))
        dv3 = muladd(dwi1, t30, muladd(dwi2, t31, muladd(dwi3, t32, dwi4 * t33)))
        e0 = muladd(wjb, v0, e0)
        e1 = muladd(wjb, v1, e1)
        e2 = muladd(wjb, v2, e2)
        e3 = muladd(wjb, v3, e3)
        r0 = muladd(wjb, dv0, r0)
        r1 = muladd(wjb, dv1, r1)
        r2 = muladd(wjb, dv2, r2)
        r3 = muladd(wjb, dv3, r3)
        p0_acc = muladd(dwjb, v0, p0_acc)
        p1_acc = muladd(dwjb, v1, p1_acc)
        p2_acc = muladd(dwjb, v2, p2_acc)
        p3_acc = muladd(dwjb, v3, p3_acc)
    end
    return (e0, e1, e2, e3), (r0, r1, r2, r3), (p0_acc, p1_acc, p2_acc, p3_acc)
end

# Fused evaluation of ∂u/∂τ, ∂u/∂r, ∂u/∂r′, ∂u/∂η (and r, r′, η) from the exact analytical
# derivative of the cubic Lagrange interpolant and the hard-core wall factor.
@inline function pair_action_radial_derivatives(U::PairPotentialPropagator, rr, rr′, dd)
    g = U.grid
    r, r′ = sqrt(rr), sqrt(rr′)
    n = size(U.action, 2)
    invΔr = g.inv_Δr
    i, wi, dwi = cubic_stencil_and_derivative((r - g.a) * invΔr, n)
    j, wj, dwj = cubic_stencil_and_derivative((r′ - g.a) * invΔr, n)
    if U.dim == 1
        k = rr + rr′ >= dd ? 1 : 2
        η = 0.0
        nη = 1
        checkbounds(U.action, k, i, j)
        checkbounds(U.action, k, i + 3, j + 3)
        checkbounds(U.derivative, k, i, j)
        checkbounds(U.derivative, k, i + 3, j + 3)
        wi1, wi2, wi3, wi4 = wi
        dwi1, dwi2, dwi3, dwi4 = dwi
        # bounds: the two corners checked above span the 4×4 stencil on both U.action and U.derivative
        @inbounds begin
            i1, i2, i3 = i + 1, i + 2, i + 3
            du_dτ, dudr, dudr′ = 0.0, 0.0, 0.0
            for b in 0:3
                jb = j + b
                wjb = wj[b + 1]
                dwjb = dwj[b + 1]
                a0, a1, a2, a3 = U.action[k, i, jb], U.action[k, i1, jb], U.action[k, i2, jb], U.action[k, i3, jb]
                d0, d1, d2, d3 = U.derivative[k, i, jb], U.derivative[k, i1, jb], U.derivative[k, i2, jb], U.derivative[k, i3, jb]
                ra = muladd(wi1, a0, muladd(wi2, a1, muladd(wi3, a2, wi4 * a3)))
                rda = muladd(dwi1, a0, muladd(dwi2, a1, muladd(dwi3, a2, dwi4 * a3)))
                rd = muladd(wi1, d0, muladd(wi2, d1, muladd(wi3, d2, wi4 * d3)))
                du_dτ = muladd(wjb, rd, du_dτ)
                dudr = muladd(wjb, rda, dudr)
                dudr′ = muladd(dwjb, ra, dudr′)
            end
            dudη = 0.0
        end
    else
        rr_prod = r * r′
        η2 = rr_prod > 0.0 ? clamp((dd - (r - r′)^2) / (4.0 * rr_prod), 0.0, 1.0) : 0.0
        η = sqrt(η2)
        nη = size(U.action, 1)
        k, wk, dwk = cubic_stencil_and_derivative(η * (nη - 1), nη)
        checkbounds(U.action, k, i, j)
        checkbounds(U.action, k + 3, i + 3, j + 3)
        checkbounds(U.derivative, k, i, j)
        checkbounds(U.derivative, k + 3, i + 3, j + 3)
        # bounds: the two corners checked above span the 4×4×4 stencil on both U.action and U.derivative
        @inbounds begin
            e_vec, r_vec, rp_vec = contract4_tricubic_and_derivs(U.action, IndexStyle(U.action), k, i, j, wi, dwi, wj, dwj)
            t0, t1, t2, t3 = contract4_tricubic(U.derivative, IndexStyle(U.derivative), k, i, j, wi, wj)
            wk1, wk2, wk3, wk4 = wk
            dwk1, dwk2, dwk3, dwk4 = dwk
            du_dτ = muladd(wk1, t0, muladd(wk2, t1, muladd(wk3, t2, wk4 * t3)))
            dudr = muladd(wk1, r_vec[1], muladd(wk2, r_vec[2], muladd(wk3, r_vec[3], wk4 * r_vec[4])))
            dudr′ = muladd(wk1, rp_vec[1], muladd(wk2, rp_vec[2], muladd(wk3, rp_vec[3], wk4 * rp_vec[4])))
            dudη = muladd(dwk1, e_vec[1], muladd(dwk2, e_vec[2], muladd(dwk3, e_vec[3], dwk4 * e_vec[4])))
        end
    end
    dudr *= invΔr
    dudr′ *= invΔr
    dudη *= (nη - 1)
    if g.a > 0.0
        x = (r - g.a) * (r′ - g.a) / g.σ
        du_dτ += 2 * g.λ / g.σ * wall_log_derivative(x)
        if x > 0.0
            # d/dx ln(1 - e^{-x}) = e^{-x} / (1 - e^{-x}); overflow-free for all x > 0
            dwdx = exp(-x) / (-expm1(-x))
            dudr += dwdx * (r′ - g.a) / g.σ
            dudr′ += dwdx * (r - g.a) / g.σ
        end
    end
    return du_dτ, dudr, dudr′, dudη, r, r′, η
end

@inline function pair_action_derivative_and_gradients(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
    g = U.grid
    inside_core(g, rr, rr′) && return 0.0, 0.0, 0.0, 0.0
    U.dim == 1 && g.a > 0.0 && rr + rr′ < dd && return 0.0, 0.0, 0.0, 0.0
    beyond_table(g, rr, rr′) && return 0.0, 0.0, 0.0, 0.0
    du_dτ, dudr, dudr′, dudη, r, r′, η = pair_action_radial_derivatives(U, rr, rr′, dd)
    if U.dim == 1 || η <= 1.0e-6 || r <= 0.0 || r′ <= 0.0
        C = 0.0
        A = r > 0.0 ? dudr / r : 0.0
        B = r′ > 0.0 ? dudr′ / r′ : 0.0
    else
        cosθ = 1.0 - 2.0 * η * η
        inv_4η = 0.25 / η
        C = -dudη * inv_4η / (r * r′)
        A = (dudr + dudη * cosθ * inv_4η / r) / r
        B = (dudr′ + dudη * cosθ * inv_4η / r′) / r′
    end
    return du_dτ, A, B, C
end

function pair_action_gradients(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
    _, A, B, C = pair_action_derivative_and_gradients(U, rr, rr′, dd, τ, λ)
    return A, B, C
end

function pair_action_virial(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
    g = U.grid
    inside_core(g, rr, rr′) && return 0.0
    U.dim == 1 && g.a > 0.0 && rr + rr′ < dd && return 0.0
    beyond_table(g, rr, rr′) && return 0.0
    du_dτ, dudr, dudr′, _, r, r′, _ = pair_action_radial_derivatives(U, rr, rr′, dd)
    # η = sin(θ/2) is invariant under uniform scaling (r, r′) → (αr, αr′), so r·∇ᵣu + r′·∇ᵣ′u = r ∂ᵣu + r′ ∂ᵣ′u.
    return -du_dτ - (r * dudr + r′ * dudr′) / (2 * τ)
end

# Scaling derivative r ∂ᵣu + r′ ∂ᵣ′u directly from `pair_action_radial_derivatives` (η is scale-invariant).
function pair_action_scaling(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
    g = U.grid
    inside_core(g, rr, rr′) && return 0.0
    U.dim == 1 && g.a > 0.0 && rr + rr′ < dd && return 0.0
    beyond_table(g, rr, rr′) && return 0.0
    _, dudr, dudr′, _, r, r′, _ = pair_action_radial_derivatives(U, rr, rr′, dd)
    return r * dudr + r′ * dudr′
end

@inline function eval_pair_action_derivative(U::PairPotentialPropagator, table::AbstractArray{Float64, 3}, σ::Float64, rr, rr′, dd)
    g = U.grid
    inside_core(g, rr, rr′) && return 0.0
    U.dim == 1 && g.a > 0.0 && rr + rr′ < dd && return 0.0
    beyond_table(g, rr, rr′) && return 0.0
    return pair_action_derivative_table(U, table, σ, rr, rr′, dd)
end

function pair_action_derivative_table(U::PairPotentialPropagator, table::AbstractArray{Float64, 3}, σ::Float64, rr, rr′, dd)
    g = U.grid
    r, r′ = sqrt(rr), sqrt(rr′)
    # bounds: cubic_stencil clamps the indices to a table of at least 4 radii and, above one dimension, 4 angles
    dv = @inbounds interpolate_link(table, U, r, r′, rr, rr′, dd)
    g.a > 0.0 || return dv
    x = (r - g.a) * (r′ - g.a) / σ
    return dv + 2 * g.λ / σ * wall_log_derivative(x)   # ∂τ ln W, with ∂σ/∂τ = 2λ
end

@inline pair_action_derivative(U::PairPotentialPropagator, rr, rr′, dd, τ, λ) =
    eval_pair_action_derivative(U, U.derivative, U.grid.σ, rr, rr′, dd)

@inline function pair_action_second_derivative(U::PairPotentialPropagator, rr, rr′, dd, τ, λ)
    g = U.grid
    inside_core(g, rr, rr′) && return 0.0
    U.dim == 1 && g.a > 0.0 && rr + rr′ < dd && return 0.0
    beyond_table(g, rr, rr′) && return 0.0
    return pair_action_second_derivative_table(U, rr, rr′, dd)
end

function pair_action_second_derivative_table(U::PairPotentialPropagator, rr, rr′, dd)
    g = U.grid
    r, r′ = sqrt(rr), sqrt(rr′)
    # bounds: as in `pair_action_table`; the constructor makes the tables equal in size
    d2v = @inbounds interpolate_link(U.second_derivative, U, r, r′, rr, rr′, dd)
    g.a > 0.0 || return d2v
    x = (r - g.a) * (r′ - g.a) / g.σ
    invτ = 2g.λ / g.σ
    return d2v + (invτ * invτ) * (wall_log_second_operator(x) - wall_log_derivative(x))
end

# ---------------------------------------------------------------------------------------
# Multi-τ table construction (reusing dyadic 2^k chains without re-squaring) and queries

# Group sorted `taus` into dyadic chains τ_base, 2 τ_base, ..., 2^p τ_base so every power-of-2
# chain is produced by one squaring sequence without re-squaring.
function dyadic_tau_chains(taus::Vector{Float64})
    n = length(taus)
    assigned = falses(n)
    chains = Vector{Vector{Int}}()
    for i in 1:n
        assigned[i] && continue
        chain = Int[i]
        assigned[i] = true
        cur = taus[i]
        while true
            nxt = 0
            target = 2.0 * cur
            for j in (i + 1):n
                if !assigned[j] && isapprox(taus[j], target; rtol = 1.0e-12)
                    nxt = j
                    break
                end
            end
            nxt == 0 && break
            push!(chain, nxt)
            assigned[nxt] = true
            cur = taus[nxt]
        end
        push!(chains, chain)
    end
    return chains
end

# Run one channel through `stages` and snapshot `(R, D, D2)` at every requested stage index
# in `snap_stages` (1-indexed into `stages`), sharing all squaring work across a dyadic chain.
function square_channel_snapshots(
        stages::Vector{SquaringStage}, B::Vector{Float64}, dB::Vector{Float64}, d2B::Vector{Float64},
        weights::Vector{Vector{Float64}}, dim::Int, n::Int, a::Float64, snap_stages::Vector{Int},
    )
    nsnap = length(snap_stages)
    Rs = Vector{Matrix{Float64}}(undef, nsnap)
    Ds = Vector{Matrix{Float64}}(undef, nsnap)
    D2s = Vector{Matrix{Float64}}(undef, nsnap)
    first_stage = stages[1]
    R = zeros(2first_stage.W + 1, first_stage.n)
    D = similar(R)
    D2 = similar(R)
    start_channel!(R, D, D2, first_stage, B, dB, d2B, dim, n, a)
    sidx = 1
    if sidx <= nsnap && snap_stages[sidx] == 1
        Rs[sidx], Ds[sidx], D2s[sidx] = copy(R), copy(D), copy(D2)
        sidx += 1
    end
    for k in 1:(length(stages) - 1)
        new = stages[k + 1]
        Rn, Dn, D2n = zeros(2new.W + 1, new.n), zeros(2new.W + 1, new.n), zeros(2new.W + 1, new.n)
        squaring_step!(Rn, Dn, D2n, new, R, D, D2, stages[k], weights[k])
        R, D, D2 = Rn, Dn, D2n
        if sidx <= nsnap && snap_stages[sidx] == k + 1
            Rs[sidx], Ds[sidx], D2s[sidx] = R, D, D2
            sidx += 1
        end
    end
    return Rs, Ds, D2s
end

function extrapolate_origin!(v::Array{Float64, 3}, dv::Array{Float64, 3}, d2v::Array{Float64, 3}, ngrid::Int)
    for j in [2:ngrid; 1], k in axes(v, 1)
        if ACTION_FLOOR in view(v, k, 2:5, j)
            v[k, 1, j] = v[k, j, 1] = ACTION_FLOOR
            dv[k, 1, j] = dv[k, j, 1] = 0.0
            d2v[k, 1, j] = d2v[k, j, 1] = 0.0
        else
            for T in (v, dv, d2v)
                T[k, 1, j] = T[k, j, 1] = 4T[k, 2, j] - 6T[k, 3, j] + 4T[k, 4, j] - T[k, 5, j]
            end
        end
    end
    return nothing
end

# Extract the 1D table from a single squaring stage snapshot (which may have `st.refine >= 1`).
function line_action_from_snapshot(
        R::Matrix{Float64}, D::Matrix{Float64}, D2::Matrix{Float64},
        st::SquaringStage, rs::Vector{Float64}, a::Float64, λ::Float64,
    )
    ngrid = length(rs)
    σ = st.σ
    W = st.W
    ref = st.refine
    v = zeros(2, ngrid, ngrid)
    dv = zeros(2, ngrid, ngrid)
    d2v = zeros(2, ngrid, ngrid)
    c = sqrt(4π * σ)
    for j in 2:ngrid, i in (a > 0 ? 2 : 1):j
        Wl, dlnW, d2lnW = a > 0 ? wall_factor(a, rs[i], rs[j], σ) : (1.0, 0.0, 0.0)
        p = st.centre + (i - 1) * ref
        off = (j - i) * ref
        if off <= W
            Rp, Dp, D2p = R[W + 1 + off, p], D[W + 1 + off, p], D2[W + 1 + off, p]
            v[1, i, j], dv[1, i, j], d2v[1, i, j] = ratio_entry(c * Rp, c * (Dp + Rp / 2), c * (D2p + Dp + Rp / 4), Wl, dlnW, d2lnW, σ, λ)
        end
        q = st.centre - (j - 1) * ref
        if a == 0 && i > 1 && p - q <= W
            Rp, Dp, D2p = R[W + 1 + q - p, p], D[W + 1 + q - p, p], D2[W + 1 + q - p, p]
            v[2, i, j], dv[2, i, j], d2v[2, i, j] = ratio_entry(c * Rp, c * (Dp + Rp / 2), c * (D2p + Dp + Rp / 4), 1.0, 0.0, 0.0, σ, λ)
        else
            v[2, i, j], dv[2, i, j], d2v[2, i, j] = v[1, i, j], dv[1, i, j], d2v[1, i, j]
        end
    end
    if a == 0
        Rp, Dp, D2p = R[W + 1, st.centre], D[W + 1, st.centre], D2[W + 1, st.centre]
        v[1, 1, 1], dv[1, 1, 1], d2v[1, 1, 1] = ratio_entry(c * Rp, c * (Dp + Rp / 2), c * (D2p + Dp + Rp / 4), 1.0, 0.0, 0.0, σ, λ)
        v[2, 1, 1], dv[2, 1, 1], d2v[2, 1, 1] = v[1, 1, 1], dv[1, 1, 1], d2v[1, 1, 1]
    end
    for j in 2:ngrid, i in 1:(j - 1), k in 1:2
        v[k, j, i], dv[k, j, i], d2v[k, j, i] = v[k, i, j], dv[k, i, j], d2v[k, i, j]
    end
    return v, dv, d2v
end

function squared_pair_action_levels(U::PairPotentialInteraction, dim::Int, taus::Vector{Float64}, λ::Float64)
    a = core_radius(U.potential)
    ngrid = U.ngrid
    nang = dim == 1 ? 2 : U.nangle
    nlevels = length(taus)
    lv_action = zeros(nang, ngrid, ngrid, nlevels)
    lv_deriv = zeros(nang, ngrid, ngrid, nlevels)
    lv_deriv2 = zeros(nang, ngrid, ngrid, nlevels)
    hT = (U.rmax - a) / (ngrid - 1)
    line = dim == 1 && a == 0
    rs = [a + (i - 1) * hT for i in 1:ngrid]
    chains = dyadic_tau_chains(taus)
    for chain in chains
        m = length(chain)
        if m == 1
            idx = chain[1]
            v, dv, d2v = squared_pair_action(U, dim, 2λ * taus[idx], λ)
            lv_action[:, :, :, idx] = v
            lv_deriv[:, :, :, idx] = dv
            lv_deriv2[:, :, :, idx] = d2v
            continue
        end
        # Dyadic chain: τ_base, 2 τ_base, ..., 2^(m-1) τ_base from one squaring sequence.
        σ_max = 2λ * taus[chain[end]]
        K = U.nsquare + (m - 1)
        nT = ngrid + ceil(Int, MARGIN * sqrt(σ_max) / hT)
        stages = squaring_stages(hT, nT, σ_max, K, line)
        B, dB, d2B = start_factors(U, stages[1], line, λ)
        weights = [radial_weights(st, dim, a) for st in stages]
        snap_stages = [U.nsquare + q for q in 1:m]
        if dim == 1
            Rs, Ds, D2s = square_channel_snapshots(stages, B, dB, d2B, weights, 1, 0, a, snap_stages)
            for s in 1:m
                idx = chain[s]
                v, dv, d2v = line_action_from_snapshot(Rs[s], Ds[s], D2s[s], stages[snap_stages[s]], rs, a, λ)
                line || extrapolate_origin!(v, dv, d2v, ngrid)
                lv_action[:, :, :, idx] = v
                lv_deriv[:, :, :, idx] = dv
                lv_deriv2[:, :, :, idx] = d2v
            end
        else
            vs, dvs, d2vs = partial_wave_action_snapshots(stages, B, dB, d2B, weights, rs, U.nangle, dim, a, λ, U.rmax, snap_stages)
            for s in 1:m
                idx = chain[s]
                v, dv, d2v = vs[s], dvs[s], d2vs[s]
                extrapolate_origin!(v, dv, d2v, ngrid)
                lv_action[:, :, :, idx] = v
                lv_deriv[:, :, :, idx] = dv
                lv_deriv2[:, :, :, idx] = d2v
            end
        end
    end
    return lv_action, lv_deriv, lv_deriv2
end

@inline function pair_action_at_level(U::PairPotentialPropagator, l::Int, rr, rr′, dd)
    isempty(U.level_action) && return eval_pair_action(U, U.action, U.grid.σ, rr, rr′, dd)
    checkbounds(U.taus, l)
    checkbounds(axes(U.level_action, 4), l)
    # bounds: l checked above
    @inbounds return eval_pair_action(U, view(U.level_action, :, :, :, l), 2 * U.grid.λ * U.taus[l], rr, rr′, dd)
end

@inline function pair_action_derivative_at_level(U::PairPotentialPropagator, l::Int, rr, rr′, dd)
    isempty(U.level_derivative) && return eval_pair_action_derivative(U, U.derivative, U.grid.σ, rr, rr′, dd)
    checkbounds(U.taus, l)
    checkbounds(axes(U.level_derivative, 4), l)
    # bounds: l checked above
    @inbounds return eval_pair_action_derivative(U, view(U.level_derivative, :, :, :, l), 2 * U.grid.λ * U.taus[l], rr, rr′, dd)
end

function pair_action_at_tau(U::PairPotentialPropagator, rr, rr′, dd, τ::Real, λ::Real)
    isapprox(Float64(λ), U.grid.λ; rtol = 1.0e-12) ||
        throw(ArgumentError("PairPotentialPropagator was tabulated for λ = $(U.grid.λ), got λ = $λ"))
    l = tau_level(U, τ)
    return pair_action_at_level(U, l, rr, rr′, dd)
end

function pair_action_derivative_at_tau(U::PairPotentialPropagator, rr, rr′, dd, τ::Real, λ::Real)
    isapprox(Float64(λ), U.grid.λ; rtol = 1.0e-12) ||
        throw(ArgumentError("PairPotentialPropagator was tabulated for λ = $(U.grid.λ), got λ = $λ"))
    l = tau_level(U, τ)
    return pair_action_derivative_at_level(U, l, rr, rr′, dd)
end
