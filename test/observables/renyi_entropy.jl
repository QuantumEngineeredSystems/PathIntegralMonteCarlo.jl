using LinearAlgebra: Diagonal, I, Symmetric, det, inv, tr
using PathIntegralMonteCarlo, Test
using Random: Xoshiro
using PathIntegralMonteCarlo: AbstractSpatialRegion, in_region, swap_log_weight, record_swap!,
    log_weight, copy_configuration!, log_trial, slice_weights, pool!, check_invariants
using SpecialFunctions: erf

# Exact finite-M 1D single-coordinate Gaussian precision matrix A(k, α) for HarmonicTrap(k)
# on OpenTime with GaussianTrial(α) (α = 0 for ConstantTrial), under Primitive, TakahashiImada
# or Chin (odd M).
function exact_open_ho_precision(M::Int, τ::Float64, λ::Float64, k::Float64, α::Float64, action)
    A = zeros(M, M)
    inv_2λτ = 1.0 / (2.0 * λ * τ)
    for j in 1:(M - 1)
        A[j, j] += inv_2λτ
        A[j + 1, j + 1] += inv_2λτ
        A[j, j + 1] -= inv_2λτ
        A[j + 1, j] -= inv_2λτ
    end
    for j in 1:M
        η = (j == 1 || j == M) ? 0.5 : 1.0
        c0, d0 = if action isa Primitive
            (1.0, 0.0)
        elseif action isa TakahashiImada
            (1.0, 1.0 / 12.0)
        else
            slice_weights(action, j)
        end
        c, d = η * c0, η * d0
        A[j, j] += τ * (c * k + 2.0 * d * τ^2 * λ * k^2)
    end
    A[1, 1] += 2.0 * α
    A[M, M] += 2.0 * α
    return A
end

# Exact finite-M purity and S_2 for two 1D bosons in HarmonicTrap(k) + HarmonicInteraction(κ)
# on OpenTime(GaussianTrial(α)) with odd M, ParticlePartition(1) (docs/derivations.md §58.4).
function exact_two_boson_open_renyi(M::Int, β::Float64, λ::Float64, k::Float64, κ::Float64, α::Float64, action)
    τ = β / (M - 1)
    j_mid = cld(M, 2)
    Σ_u = inv(Symmetric(exact_open_ho_precision(M, τ, λ, k, α, action)))
    Σ_v = inv(Symmetric(exact_open_ho_precision(M, τ, λ, k + 2.0 * κ, α, action)))
    σ_u = sqrt(Σ_u[j_mid, j_mid])
    σ_v = sqrt(Σ_v[j_mid, j_mid])
    purity = (2.0 * σ_u * σ_v) / (σ_u^2 + σ_v^2)
    return (; purity, S2 = -log(purity), σ_u, σ_v)
end

# Exact finite-M partition function of one 1D harmonic oscillator with `n_links` Primitive steps of τ.
function exact_periodic_ho_Z1(n_links::Int, τ::Float64, λ::Float64, k::Float64)
    ω = sqrt(2.0 * λ * k)
    ω̃τ = 2.0 * asinh(0.5 * ω * τ)
    return 1.0 / (2.0 * sinh(0.5 * n_links * ω̃τ))
end

# Exact finite-M periodic 1D thermal S_2(all) for N = 1 and bosonic N = 2 (ParticlePartition(1) and ParticlePartition(2)).
function exact_periodic_ho_renyi_N1(M::Int, β::Float64, λ::Float64, k::Float64)
    τ = β / M
    Z1 = exact_periodic_ho_Z1(M, τ, λ, k)
    Z2 = exact_periodic_ho_Z1(2 * M, τ, λ, k)
    purity = Z2 / (Z1 * Z1)
    return (; purity, S2 = -log(purity))
end

function exact_periodic_ho_renyi_N2(M::Int, β::Float64, λ::Float64, k::Float64)
    τ = β / M
    z1 = exact_periodic_ho_Z1(M, τ, λ, k)
    z2 = exact_periodic_ho_Z1(2 * M, τ, λ, k)
    z3 = exact_periodic_ho_Z1(3 * M, τ, λ, k)
    z4 = exact_periodic_ho_Z1(4 * M, τ, λ, k)
    Z2_β = 0.5 * (z1 * z1 + z2)
    Z2_2β = 0.5 * (z2 * z2 + z4)
    purity_all = Z2_2β / (Z2_β * Z2_β)
    purity_one = (z1 * z1 * z2 + 2.0 * z1 * z3 + z4) / (4.0 * Z2_β * Z2_β)
    return (; purity_all, S2_all = -log(purity_all), purity_one, S2_one = -log(purity_one))
end

# Exact finite-M PeriodicTime spatial Renyi entropy for N = 2 ideal 1D bosons in HarmonicTrap(k)
# with HalfSpace() (x >= 0), computed from the exact finite-M Mehler kernel K(x, x') = <x|G_τ^M|x'>.
function exact_periodic_ho_spatial_N2(M::Int, β::Float64, λ::Float64, k::Float64; rmax::Float64 = 7.0, ngrid::Int = 160)
    τ = β / M
    ω = sqrt(2.0 * λ * k)
    ω̃τ = 2.0 * asinh(0.5 * ω * τ)
    γ = sinh(ω̃τ) / (2.0 * λ * τ)
    θ = M * ω̃τ
    c = cosh(θ)
    s = sinh(θ)
    pref = sqrt(γ / (2.0 * π * s))
    # Midpoint grid strictly symmetric around 0: first n_half points in (-rmax, 0), last n_half in (0, rmax).
    n_half = ngrid ÷ 2
    dx = rmax / n_half
    xs_pos = [(i - 0.5) * dx for i in 1:n_half]
    xs_neg = -reverse(xs_pos)
    K_AA = [dx * pref * exp(-0.5 * γ / s * (c * (x^2 + y^2) - 2.0 * x * y)) for x in xs_pos, y in xs_pos]
    K_BB = [dx * pref * exp(-0.5 * γ / s * (c * (x^2 + y^2) - 2.0 * x * y)) for x in xs_neg, y in xs_neg]
    K_AB = [dx * pref * exp(-0.5 * γ / s * (c * (x^2 + y^2) - 2.0 * x * y)) for x in xs_pos, y in xs_neg]
    K_AB_transposed = transpose(K_AB)
    z1 = exact_periodic_ho_Z1(M, τ, λ, k)
    z2 = exact_periodic_ho_Z1(2 * M, τ, λ, k)
    Z2 = 0.5 * (z1 * z1 + z2)
    trB = tr(K_BB)
    trB2 = tr(K_BB * K_BB)
    p0 = 0.5 * (trB * trB + trB2) / Z2
    ρ1 = (trB .* K_AA .+ K_AB * K_AB_transposed) ./ Z2
    K_AA2 = K_AA * K_AA
    trA2 = tr(K_AA2)
    trA4 = tr(K_AA2 * K_AA2)
    purity = p0 * p0 + tr(ρ1 * ρ1) + 0.5 * (trA2 * trA2 + trA4) / (Z2 * Z2)
    return (; purity, S2 = -log(purity))
end

# Exact finite-M S_2 of ParticlePartition(n) for N ideal 1D bosons in HarmonicTrap(k): the reduced density matrix
# is Σ Z_{N - Σkᵢ} ρ₁^k₁ ⊗ … ⊗ ρ₁^kₙ over kᵢ ≥ 1, symmetrised, and a cycle of its square closes Σ k links of ρ₁.
function exact_periodic_ho_particle_renyi(N::Int, n::Int, M::Int, β::Float64, λ::Float64, k::Float64)
    z(r) = exact_periodic_ho_Z1(r * M, β / M, λ, k)
    Z = [1.0]
    for m in 1:N
        push!(Z, sum(z(l) * Z[m - l + 1] for l in 1:m) / m)
    end
    windings = [c for c in Iterators.product(ntuple(_ -> 1:N, n)...) if sum(c) <= N]
    permutations = [c for c in Iterators.product(ntuple(_ -> 1:n, n)...) if allunique(c)]
    function cycles(next)
        left, found = Set(1:n), Vector{Int}[]
        while !isempty(left)
            cycle = [first(left)]
            while next[last(cycle)] != first(cycle)
                push!(cycle, next[last(cycle)])
            end
            push!(found, cycle)
            setdiff!(left, cycle)
        end
        return found
    end
    closed(w) = sum(prod(z(sum(w[i] for i in cycle)) for cycle in cycles(next)) for next in permutations) / factorial(n)
    weight(w) = Z[N - sum(w) + 1]
    return -log(sum(weight(a) * weight(b) * closed(a .+ b) for a in windings, b in windings) / sum(weight(a) * closed(a) for a in windings)^2)
end

# Exact finite-M S_2 of the half line x >= 0 for the same bosons: Tr(ρ_A²) Z_N² is the coefficient of z₁ᴺ z₂ᴺ of
# 1 / det(1 - K W), with K = z₁ ρ₁ ⊕ z₂ ρ₁ and W the exchange of the two replicas on the half line.
function exact_periodic_ho_half_line_renyi(N::Int, M::Int, β::Float64, λ::Float64, k::Float64; ngrid::Int = 80, rmax::Float64 = 7.0)
    τ, h = β / M, 2.0 * rmax / ngrid
    x = [-rmax + (i - 0.5) * h for i in 1:ngrid]
    half = Diagonal(exp.(-0.25 * τ * k .* x .^ 2))
    ρ = (half * [h / sqrt(4.0 * π * λ * τ) * exp(-(a - b)^2 / (4.0 * λ * τ)) for a in x, b in x] * half)^M
    inside, outside = Diagonal(Float64.(x .> 0)), Diagonal(Float64.(x .< 0))
    W = [outside inside; inside outside]
    phases = cispi.(2 .* (0:(2N + 3)) ./ (2N + 4))
    r = 0.5 / sum(ρ[i, i] for i in 1:ngrid)
    coefficient(f) = real(sum(f(r * a, r * b) * (a * b)^(-N) for a in phases, b in phases)) / (length(phases)^2 * r^(2N))
    swapped = coefficient((z₁, z₂) -> 1 / det(I - [z₁ .* ρ zero(ρ); zero(ρ) z₂ .* ρ] * W))
    unswapped = coefficient((z₁, z₂) -> 1 / (det(I - z₁ .* ρ) * det(I - z₂ .* ρ)))
    return -log(swapped / unswapped)
end

# Exact finite-M free-boson 1D ring partition function Z_1(r β) (exact at every finite M).
function exact_ring_free_Z1(β_eff::Float64, λ::Float64, L::Float64; ncut::Int = 40)
    k0 = 2.0 * π / L
    z = 1.0
    for n in 1:ncut
        z += 2.0 * exp(-β_eff * λ * (n * k0)^2)
    end
    return z
end

function exact_ring_free_renyi_N2(β::Float64, λ::Float64, L::Float64)
    z1 = exact_ring_free_Z1(β, λ, L)
    z2 = exact_ring_free_Z1(2.0 * β, λ, L)
    z4 = exact_ring_free_Z1(4.0 * β, λ, L)
    Z2_β = 0.5 * (z1 * z1 + z2)
    Z2_2β = 0.5 * (z2 * z2 + z4)
    purity = Z2_2β / (Z2_β * Z2_β)
    return (; purity, S2 = -log(purity))
end

# Exact finite-M purity of the half line x >= 0 for ideal bosons in the grand canonical ensemble:
# the state is Gaussian, Tr(ρ_A²) = 1 / det(1 + 2 C_A), with C = zK / (1 - zK) the one-body density
# matrix, K the M-step Primitive propagator on a midpoint grid and z = exp(βμ).
function exact_grand_canonical_half_line(M::Int, β::Float64, λ::Float64, k::Float64, μ::Float64; ngrid::Int = 240, rmax::Float64 = 7.0)
    τ = β / M
    dx = 2.0 * rmax / ngrid
    x = [-rmax + (i - 0.5) * dx for i in 1:ngrid]
    half = Diagonal(exp.(-0.25 * τ * k .* x .^ 2))
    G = half * [dx / sqrt(4.0 * π * λ * τ) * exp(-(a - b)^2 / (4.0 * λ * τ)) for a in x, b in x] * half
    zK = exp(β * μ) * G^M
    C = zK * inv(I - zK)
    A = (ngrid ÷ 2 + 1):ngrid
    purity = 1.0 / det(I + 2.0 * C[A, A])
    return (; purity, S2 = -log(purity), number = tr(C))
end

# Custom spatial region testing the public AbstractSpatialRegion extension interface:
# strip {x : a <= |x[1]| < b}.
struct SymmetricBand <: AbstractSpatialRegion
    a::Float64
    b::Float64
end
PathIntegralMonteCarlo.in_region(r::SymmetricBand, x::AbstractVector{Float64}, ::Box) = r.a <= abs(x[1]) < r.b

struct AnisotropicBump <: PathIntegralMonteCarlo.AbstractAnisotropicPairPotential end
PathIntegralMonteCarlo.anisotropic_pair_potential(::AnisotropicBump, x, y, z) = 0.8 * exp(-(x * x + 2.0 * y * y))

# The precision matrices S_j of the slices of two 1D bosons in HarmonicTrap(k) + HarmonicInteraction(κ):
# the weight of slice j is exp(-xᵀ S_j x / 2) (docs/derivations.md §58.4).
function two_boson_slice_precisions(M::Int, τ::Float64, λ::Float64, k::Float64, κ::Float64, action)
    K = [k + κ -κ; -κ k + κ]
    return map(1:M) do j
        c, d = action isa Primitive ? (1.0, 0.0) : action isa TakahashiImada ? (1.0, 1.0 / 12.0) : slice_weights(action, j)
        τ * c * K + 2.0 * d * τ^3 * λ * K^2
    end
end

# Exact finite-M S_2 of ParticlePartition(1) on PeriodicTime from Gaussian determinants over the 4M coordinates.
function exact_two_boson_periodic_renyi(M::Int, β::Float64, λ::Float64, k::Float64, κ::Float64, action)
    τ = β / M
    S = two_boson_slice_precisions(M, τ, λ, k, κ, action)
    b = 1.0 / (2.0 * λ * τ)
    index(r, j, p) = 2 * ((r - 1) * M + j - 1) + p
    function weight(n_A)
        total = 0.0
        for next1 in ([1, 2], [2, 1]), next2 in ([1, 2], [2, 1])
            A = zeros(4 * M, 4 * M)
            for (r, next) in ((1, next1), (2, next2))
                start = [index(p <= n_A ? 3 - r : r, 1, p) for p in 1:2]
                for p in 1:2
                    chain = [start[p]; [index(r, j, p) for j in 2:M]; index(r, 1, next[p])]
                    for (u, v) in zip(chain[1:(end - 1)], chain[2:end])
                        A[u, u] += b
                        A[v, v] += b
                        A[u, v] -= b
                        A[v, u] -= b
                    end
                end
                ends = [index(r, 1, p) for p in 1:2]
                A[start, start] .+= S[1] ./ 2
                A[ends, ends] .+= S[1] ./ 2
                for j in 2:M
                    beads = [index(r, j, p) for p in 1:2]
                    A[beads, beads] .+= S[j]
                end
            end
            total += 1.0 / sqrt(det(A))
        end
        return total
    end
    return -log(weight(1) / weight(0))
end

# Exact finite-M S_2 of the half line x >= 0 for the same system: the two-particle density matrix on a
# grid of n points per particle, with the h² error of the midpoint rule extrapolated from two grids.
function exact_two_boson_half_line_renyi(M::Int, β::Float64, λ::Float64, k::Float64, κ::Float64, action; rmax::Float64 = 4.5)
    τ = β / M
    S = two_boson_slice_precisions(M, τ, λ, k, κ, action)
    function purity(n)
        h = 2.0 * rmax / n
        x = [-rmax + (i - 0.5) * h for i in 1:n]
        pairs = vec([[a, b] for a in x, b in x])
        T1 = [h / sqrt(4.0 * π * λ * τ) * exp(-(a - b)^2 / (4.0 * λ * τ)) for a in x, b in x]
        T = kron(T1, T1)
        slice(j, share) = [exp(-0.5 * share * (r' * S[j] * r)) for r in pairs]
        ρ = slice(1, 0.5) .* T
        for j in 2:M
            ρ = (ρ .* slice(j, 1.0)') * T
        end
        ρ4 = reshape(ρ .* slice(1, 0.5)', n, n, n, n)
        ρ4 = (ρ4 .+ permutedims(ρ4, (1, 2, 4, 3))) ./ 2
        Z = sum(ρ4[a, b, a, b] for a in 1:n, b in 1:n)
        out, in = 1:(n ÷ 2), (n ÷ 2 + 1):n
        none = sum(ρ4[a, b, a, b] for a in out, b in out) / Z
        one = [2.0 * sum(ρ4[a, b, c, b] for b in out) / Z for a in in, c in in]
        both = reshape(ρ4[in, in, in, in], (n ÷ 2)^2, (n ÷ 2)^2) ./ Z
        return none^2 + tr(one * one) + tr(both * both)
    end
    coarse, fine = purity(20), purity(28)
    return -log(fine + (fine - coarse) * 20^2 / (28^2 - 20^2))
end

@testset "Regions, partitions, and boundary refusals" begin
    cell1 = Box(Periodic(16.0); dim = 1)
    cell2 = Box(Periodic(16.0); dim = 2)

    hs_pos = HalfSpace(1; position = 0.0, above = true)
    hs_neg = HalfSpace(1; position = 0.0, above = false)
    @test in_region(hs_pos, [0.0], cell1)
    @test in_region(hs_pos, [0.5], cell1)
    @test !in_region(hs_pos, [-0.1], cell1)
    @test !in_region(hs_neg, [0.0], cell1)
    @test in_region(hs_neg, [-0.1], cell1)

    br = BoxRegion([-1.0, 0.0], [2.0, 3.0])
    @test in_region(br, [0.0, 1.5], cell2)
    @test !in_region(br, [2.0, 1.5], cell2)
    @test !in_region(br, [0.0, -0.1], cell2)

    sh = Shell([0.0, 0.0]; rmin = 0.5, rmax = 1.5)
    @test in_region(sh, [1.0, 0.0], cell2)
    @test !in_region(sh, [0.2, 0.0], cell2)
    @test !in_region(sh, [2.0, 0.0], cell2)

    band = SymmetricBand(0.2, 1.0)
    @test in_region(band, [-0.5], cell1)
    @test !in_region(band, [0.1], cell1)

    @test_throws ArgumentError HalfSpace(0)
    @test_throws ArgumentError HalfSpace(4)
    @test_throws ArgumentError HalfSpace(1; position = NaN)
    @test_throws ArgumentError BoxRegion(Float64[], Float64[])
    @test_throws ArgumentError BoxRegion([0.0], [0.0, 1.0])
    @test_throws ArgumentError BoxRegion([1.0], [1.0])
    @test_throws ArgumentError BoxRegion([2.0], [1.0])
    @test_throws ArgumentError ParticlePartition(-1)

    # Boundary refusals on systems and RenyiSwap
    s_even_open = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 1)
    @test_throws ArgumentError SwapEstimator(s_even_open, ParticlePartition(1))
    @test_throws ArgumentError RenyiSwap(s_even_open, canonical_moves(s_even_open), ParticlePartition(1))

    s_gc = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = cell1, ensemble = GrandCanonical(0.0; capacity = 4), seed = 2)
    @test_throws ArgumentError SwapEstimator(s_gc, ParticlePartition(1))
    @test_throws ArgumentError RenyiSwap(s_gc, worm_moves(s_gc), SpatialPartition(hs_pos))

    s_open = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 3, initial_extent = 1.0)
    s_other = System(HarmonicTrap(2.0); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 4, initial_extent = 1.0)
    @test_throws ArgumentError SwapEstimator(s_open, ParticlePartition(3))
    @test_throws ArgumentError SwapEstimator(s_open, SpatialPartition(HalfSpace(2)))
    @test_throws ArgumentError SwapEstimator(s_open, SpatialPartition(br))
    @test_throws ArgumentError SwapEstimator(s_open, SpatialPartition(sh))
    @test_throws ArgumentError swap_log_weight(s_open, s_other, ParticlePartition(1))
    # replicas of another temperature or action, under one potential
    for other in ((; β = 2.0), (; β = 1.0, action = TakahashiImada()))
        s_differs = System(HarmonicTrap(1.0); N = 2, M = 5, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 4, initial_extent = 1.0, other...)
        @test_throws ArgumentError swap_log_weight(s_open, s_differs, ParticlePartition(1))
    end
    @test_throws ArgumentError RenyiSwap(s_open, s_open, canonical_moves(s_open), canonical_moves(s_open), ParticlePartition(1))
    @test_throws ArgumentError RenyiSwap(s_open, canonical_moves(s_open), ParticlePartition(0))
    @test_throws ArgumentError RenyiSwap(s_open, canonical_moves(s_open), ParticlePartition(1); log_weights = zeros(3, 5))
    @test_throws ArgumentError estimate(RenyiSwap(s_open, canonical_moves(s_open), ParticlePartition(1)), ParticlePartition(2))
    @test_throws ArgumentError RenyiSwap(s_open, (Displace(0.5), MultiTryDisplace(0.5; trials = 3)), ParticlePartition(1))
    @test_throws ArgumentError RenyiSwap(s_open, (Displace(0.5), Permute(2)), ParticlePartition(1))
    @test_throws ArgumentError RenyiSwap(s_open, canonical_moves(s_open), ParticlePartition(1); log_weights = fill(NaN, 2, 5))

    # A region edge beyond the periodic cell, where no bead is stored
    @test_throws ArgumentError SwapEstimator(s_open, SpatialPartition(BoxRegion([0.0], [10.0])))
    @test_throws ArgumentError SwapEstimator(s_open, SpatialPartition(HalfSpace(; position = -9.0)))

    # The middle slice of Chin is an even one at M = 4k + 3
    s_chin7 = System(HarmonicTrap(1.0); N = 2, M = 7, β = 1.0, cell = cell1, action = Chin(; α = 0.3), time = OpenTime(GaussianTrial(0.5)), seed = 5, initial_extent = 1.0)
    @test_throws ArgumentError SwapEstimator(s_chin7, ParticlePartition(1))

    # Two replicas of one seed are one chain: every swap weight would be 1
    s_twin = deepcopy(s_open)
    @test_throws ArgumentError RenyiSwap(s_open, s_twin, canonical_moves(s_open), canonical_moves(s_twin), ParticlePartition(1))
    est_twin = SwapEstimator(s_open, SpatialPartition(hs_pos))
    @test_throws ArgumentError measure!(s_open, canonical_moves(s_open), s_twin, canonical_moves(s_twin), est_twin; steps = 2, every = 1)
    @test_throws ArgumentError record_swap!(est_twin, s_open, s_twin)

    # GrandCanonical chemical potential mismatch refused by swap_log_weight
    s_gc2 = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = cell1, ensemble = GrandCanonical(0.5; capacity = 4), seed = 20)
    @test_throws ArgumentError swap_log_weight(s_gc, s_gc2, SpatialPartition(hs_pos))

    # Impenetrable hard-core interactions refused by SwapEstimator and RenyiSwap (Ω_A ⊈ Ω_0),
    # while swap_log_weight remains valid pointwise on valid unswapped configurations.
    s_rod1 = System(NoPotential(), HardRodInteraction(0.3); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 21)
    s_rod2 = System(NoPotential(), HardRodInteraction(0.3); N = 2, M = 4, β = 1.0, cell = Box(Periodic(6.0); dim = 1), seed = 22)
    @test_throws ArgumentError SwapEstimator(s_rod1, ParticlePartition(1))
    @test_throws ArgumentError RenyiSwap(s_rod1, canonical_moves(s_rod1), ParticlePartition(1))
    @test swap_log_weight(s_rod1, s_rod2, ParticlePartition(1)) isa Float64

    # Mismatched system validation in record_swap! and measure! (scratch bounds & Hamiltonian checks)
    est_open = SwapEstimator(s_open, ParticlePartition(1))
    s_open_bigM = System(HarmonicTrap(1.0); N = 2, M = 7, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 24, initial_extent = 1.0)
    s_open_bigN = System(HarmonicTrap(1.0); N = 3, M = 5, β = 1.0, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 25, initial_extent = 1.0)
    s_open_2d = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell2, time = OpenTime(GaussianTrial(0.5)), seed = 26, initial_extent = 1.0)
    @test_throws ArgumentError record_swap!(est_open, s_open, s_other)
    @test_throws ArgumentError record_swap!(est_open, s_open_bigM, s_open_bigM)
    @test_throws ArgumentError record_swap!(est_open, s_open_bigN, s_open_bigN)
    @test_throws ArgumentError record_swap!(est_open, s_open_2d, s_open_2d)
    @test_throws ArgumentError measure!(s_open_bigN, canonical_moves(s_open_bigN), deepcopy(s_open_bigN), canonical_moves(s_open_bigN), est_open; steps = 2, every = 1)

    # The swap of particle 1 puts two particles on a node of the trial wavefunction at slice M
    s_j1 = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(JastrowTrial(0.2; power = 4.0, rcut = 6.0)), seed = 27, initial_extent = 1.0)
    s_j2 = System(HarmonicTrap(1.0); N = 2, M = 5, β = 1.0, cell = cell1, time = OpenTime(JastrowTrial(0.2; power = 4.0, rcut = 6.0)), seed = 28, initial_extent = 1.0)
    rj1 = copy(positions(s_j1))
    rj2 = copy(positions(s_j2))
    # Set particle 1 of s_j2 equal to particle 2 of s_j1 at slice M so swapping particle 1 collides at slice M.
    rj1[1, 5, 1] = -0.8
    rj1[1, 5, 2] = 0.5
    rj2[1, 5, 1] = 0.5
    rj2[1, 5, 2] = 1.4
    copy_configuration!(s_j1, rj1, [1, 2])
    copy_configuration!(s_j2, rj2, [1, 2])
    @test swap_log_weight(s_j1, s_j2, ParticlePartition(1)) == -Inf
end

# Displace every bead at random, with the given permutation, so that no slice or link is special.
function scatter_beads!(s, next, seed)
    r = copy(positions(s))
    r .+= 0.3 .* randn(Xoshiro(seed), size(r))
    copy_configuration!(s, r, next)
    return s
end

@testset "Weight-ratio oracle check against exact spliced log_weight to 1e-12" begin
    # 1. OpenTime: compare swap_log_weight against four half-systems of M_half = (M + 1) ÷ 2 beads
    #    with OpenTime(ConstantTrial()) plus the explicit slice-M trial log-ratio.
    r_tab = collect(range(0.0, 5.0; length = 65))
    U_gauss = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 1.5 .* exp.(-0.8 .* r_tab .^ 2)); rmax = 4.0)
    open_cases = (
        ("Open Primitive + HarmonicInteraction + GaussianTrial", HarmonicTrap(1.0), HarmonicInteraction(0.8), Primitive(), GaussianTrial(0.4), 2, 5, 16.0),
        ("Open Primitive + Tabulated + JastrowTrial", HarmonicTrap(1.0), U_gauss, Primitive(), JastrowTrial(0.25; power = 4.0, rcut = 6.0), 2, 5, 16.0),
        ("Open TakahashiImada + HarmonicInteraction + ConstantTrial", HarmonicTrap(1.0), HarmonicInteraction(0.8), TakahashiImada(), ConstantTrial(), 2, 5, 16.0),
        ("Open Chin(0.3) + HarmonicInteraction + JastrowTrial", HarmonicTrap(1.0), HarmonicInteraction(0.8), Chin(; α = 0.3), JastrowTrial(0.2; power = 4.0, rcut = 6.0), 2, 5, 16.0),
    )
    for (label, V, U, act, ψ, dim, M, L) in open_cases
        @testset "$label" begin
            cell = Box(Periodic(L); dim)
            N = 3
            β = 1.6
            s1 = System(V, U; N, M, β, cell, action = act, time = OpenTime(ψ), seed = 101, initial_extent = 1.5)
            s2 = System(V, U; N, M, β, cell, action = act, time = OpenTime(ψ), seed = 102, initial_extent = 1.5)
            scatter_beads!(s1, [1, 2, 3], 103)
            scatter_beads!(s2, [1, 2, 3], 104)

            j_mid = cld(M, 2)
            M_half = M - j_mid + 1
            τ = timestep(s1)
            β_half = (M_half - 1) * τ
            h1_old = System(V, U; N, M = M_half, β = β_half, cell, action = act, time = OpenTime(ConstantTrial()), seed = 1)
            h2_old = System(V, U; N, M = M_half, β = β_half, cell, action = act, time = OpenTime(ConstantTrial()), seed = 2)
            h1_new = System(V, U; N, M = M_half, β = β_half, cell, action = act, time = OpenTime(ConstantTrial()), seed = 3)
            h2_new = System(V, U; N, M = M_half, β = β_half, cell, action = act, time = OpenTime(ConstantTrial()), seed = 4)
            id_next = collect(1:N)

            r1 = positions(s1)
            r2 = positions(s2)
            copy_configuration!(h1_old, r1[:, j_mid:M, :], id_next)
            copy_configuration!(h2_old, r2[:, j_mid:M, :], id_next)

            for n_A in (0, 1, 2, 3)
                r1_sw = copy(r1[:, j_mid:M, :])
                r2_sw = copy(r2[:, j_mid:M, :])
                for p in 1:n_A
                    r1_sw[:, :, p] .= r2[:, j_mid:M, p]
                    r2_sw[:, :, p] .= r1[:, j_mid:M, p]
                end
                copy_configuration!(h1_new, r1_sw, id_next)
                copy_configuration!(h2_new, r2_sw, id_next)
                Δ_oracle = (log_weight(h1_new) + log_weight(h2_new) - log_weight(h1_old) - log_weight(h2_old)) +
                    (
                    log_trial(ψ, r1_sw[:, end, :], cell) + log_trial(ψ, r2_sw[:, end, :], cell) -
                        log_trial(ψ, r1[:, M, :], cell) - log_trial(ψ, r2[:, M, :], cell)
                )
                Δ_got = @inferred swap_log_weight(s1, s2, ParticlePartition(n_A))
                @test Δ_got ≈ Δ_oracle atol = 1.0e-12 * max(1.0, abs(Δ_oracle)) rtol = 1.0e-12
            end
        end
    end

    # 2. PeriodicTime:
    #    (a) Whole-system ParticlePartition(N) against exact doubled 2M-slice PeriodicTime System
    #        (including non-trivial bosonic permutations next!).
    #    (b) Partial ParticlePartition(1) against 3-slice OpenTime(ConstantTrial()) link oracle.
    periodic_cases = (
        ("Periodic Primitive + NoInteraction", HarmonicTrap(1.0), NoInteraction(), Primitive(), 4, Box(Periodic(16.0); dim = 2)),
        ("Periodic TakahashiImada + HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.7), TakahashiImada(), 4, Box(Periodic(16.0); dim = 2)),
        ("Periodic Chin(0.35) + HarmonicInteraction", HarmonicTrap(1.0), HarmonicInteraction(0.7), Chin(; α = 0.35), 4, Box(Periodic(16.0); dim = 2)),
        ("Periodic Primitive + AnisotropicPairPropagator", HarmonicTrap(1.0), AnisotropicPairInteraction(AnisotropicBump(); rmax = 2.5, ngrid = 9), Primitive(), 4, Box(Periodic(16.0); dim = 2)),
        ("Periodic Chin(0.35) + InteractionSum", HarmonicTrap(1.0), InteractionSum(ContactInteraction(1.0; rmax = 1.5, ngrid = 16), HarmonicInteraction(0.7)), Chin(; α = 0.35), 4, Box(Periodic(16.0); dim = 2)),
        ("Periodic Primitive + ContactInteraction, one open axis", HarmonicTrap(1.0), ContactInteraction(1.0; rmax = 1.5, ngrid = 16), Primitive(), 4, Box(Periodic(16.0), Open())),
    )
    for (label, V, U, act, M, cell) in periodic_cases
        @testset "$label" begin
            dim = ndims(cell)
            N = 3
            β = 1.2
            s1 = System(V, U; N, M, β, cell, action = act, seed = 201, initial_extent = 1.2)
            s2 = System(V, U; N, M, β, cell, action = act, seed = 202, initial_extent = 1.2)
            # Non-trivial permutations verify that link 1 -> 2 is independent of next.
            p1, p2 = [2, 3, 1], [1, 3, 2]
            r1 = copy(positions(scatter_beads!(s1, p1, 203)))
            r2 = copy(positions(scatter_beads!(s2, p2, 204)))

            # (a) Whole-system splice into a single 2M-slice PeriodicTime System:
            #     Path order: R_1^(2) -> R_2^(1) .. R_M^(1) --(p1)--> R_1^(1) -> R_2^(2) .. R_M^(2) --(p2)--> R_1^(2).
            #     Relabelling the second half by p1 so link M -> M+1 is the identity gives closing permutation p2 ∘ p1.
            s_dbl = System(V, U; N, M = 2 * M, β = 2.0 * β, cell, action = act, seed = 203)
            r_dbl = zeros(dim, 2 * M, N)
            for p in 1:N
                r_dbl[:, 1, p] .= r2[:, 1, p]
                for j in 2:M
                    r_dbl[:, j, p] .= r1[:, j, p]
                end
                q = p1[p]
                r_dbl[:, M + 1, p] .= r1[:, 1, q]
                for j in 2:M
                    r_dbl[:, M + j, p] .= r2[:, j, q]
                end
            end
            next_dbl = [p2[p1[p]] for p in 1:N]
            copy_configuration!(s_dbl, r_dbl, next_dbl)
            Δ_dbl = log_weight(s_dbl) - log_weight(s1) - log_weight(s2)
            Δ_got_all = @inferred swap_log_weight(s1, s2, ParticlePartition(N))
            @test Δ_got_all ≈ Δ_dbl atol = 1.0e-12 * max(1.0, abs(Δ_dbl)) rtol = 1.0e-12

            # (b) Partial ParticlePartition(1) and ParticlePartition(2) against 3-slice OpenTime link oracle
            #     (slices 1, 2, 3 = X, Y, Y_fixed: link 2 -> 3 and slice 3 cancel identically, leaving half-slice 1 + link 1 -> 2).
            τ = timestep(s1)
            l1_old = System(V, U; N, M = 3, β = 2.0 * τ, cell, action = act, time = OpenTime(ConstantTrial()), seed = 1)
            l2_old = System(V, U; N, M = 3, β = 2.0 * τ, cell, action = act, time = OpenTime(ConstantTrial()), seed = 2)
            l1_new = System(V, U; N, M = 3, β = 2.0 * τ, cell, action = act, time = OpenTime(ConstantTrial()), seed = 3)
            l2_new = System(V, U; N, M = 3, β = 2.0 * τ, cell, action = act, time = OpenTime(ConstantTrial()), seed = 4)
            id_next = collect(1:N)
            r1_3 = zeros(dim, 3, N)
            r2_3 = zeros(dim, 3, N)
            r1_3[:, 1, :] .= r1[:, 1, :]
            r1_3[:, 2, :] .= r1[:, 2, :]
            r1_3[:, 3, :] .= r1[:, 3, :]
            r2_3[:, 1, :] .= r2[:, 1, :]
            r2_3[:, 2, :] .= r2[:, 2, :]
            r2_3[:, 3, :] .= r2[:, 3, :]
            copy_configuration!(l1_old, r1_3, id_next)
            copy_configuration!(l2_old, r2_3, id_next)
            for n_A in (1, 2)
                r1_sw3 = copy(r1_3)
                r2_sw3 = copy(r2_3)
                for p in 1:n_A
                    r1_sw3[:, 1, p] .= r2[:, 1, p]
                    r2_sw3[:, 1, p] .= r1[:, 1, p]
                end
                copy_configuration!(l1_new, r1_sw3, id_next)
                copy_configuration!(l2_new, r2_sw3, id_next)
                Δ_oracle = log_weight(l1_new) + log_weight(l2_new) - log_weight(l1_old) - log_weight(l2_old)
                Δ_got = @inferred swap_log_weight(s1, s2, ParticlePartition(n_A))
                @test Δ_got ≈ Δ_oracle atol = 1.0e-12 * max(1.0, abs(Δ_oracle)) rtol = 1.0e-12
            end
        end
    end

    # 3. SpatialPartition oracle check: matching vs mismatching counts.
    cell1 = Box(Periodic(16.0); dim = 1)
    s1 = System(HarmonicTrap(1.0), HarmonicInteraction(0.6); N = 2, M = 5, β = 1.2, cell = cell1, time = OpenTime(GaussianTrial(0.4)), seed = 301, initial_extent = 1.0)
    s2 = System(HarmonicTrap(1.0), HarmonicInteraction(0.6); N = 2, M = 5, β = 1.2, cell = cell1, time = OpenTime(GaussianTrial(0.4)), seed = 302, initial_extent = 1.0)
    r1 = copy(positions(s1))
    r2 = copy(positions(s2))
    # Force particle 1 in x >= 0 and particle 2 in x < 0 on slice j_mid = 3 in both replicas.
    r1[1, 3, 1] = 0.4
    r1[1, 3, 2] = -0.4
    r2[1, 3, 1] = 0.6
    r2[1, 3, 2] = -0.6
    copy_configuration!(s1, r1, [1, 2])
    copy_configuration!(s2, r2, [1, 2])
    @test swap_log_weight(s1, s2, SpatialPartition(HalfSpace())) ≈ swap_log_weight(s1, s2, ParticlePartition(1)) atol = 1.0e-13
    # Mismatch count: move both particles of s2 into x >= 0 -> -Inf
    r2[1, 3, 2] = 0.3
    copy_configuration!(s2, r2, [1, 2])
    @test swap_log_weight(s1, s2, SpatialPartition(HalfSpace())) == -Inf
end

@testset "Exact product state (S_2 = 0): non-interacting bosons on OpenTime" begin
    λ, k = 0.5, 1.0
    ω = sqrt(2.0 * λ * k)
    α = ω / (4.0 * λ)
    cell1 = Box(Periodic(16.0); dim = 1)
    s1 = System(HarmonicTrap(k); N = 2, M = 5, β = 1.6, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 401, initial_extent = 1.0)
    s2 = System(HarmonicTrap(k); N = 2, M = 5, β = 1.6, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 402, initial_extent = 1.0)
    m1, m2 = canonical_moves(s1), canonical_moves(s2)
    thermalise!(s1, m1; steps = 2_000)
    thermalise!(s2, m2; steps = 2_000)

    # Direct SwapEstimator: ⟨SWAP_A⟩ == 1 identically, S_2 == 0 identically (zero variance!).
    est = SwapEstimator(s1, ParticlePartition(1))
    measure!(s1, m1, s2, m2, est; steps = 4_000, every = 2)
    e = estimate(est)
    @test e.purity ≈ 1.0 atol = 1.0e-14
    @test e.purity_error < 1.0e-14
    @test abs(e.mean) < 1.0e-14
    @test e.error < 1.0e-14

    # Extended-ensemble RenyiSwap: S_2 = 0 within 3.5σ.
    rs = RenyiSwap(s1, canonical_moves(s1), ParticlePartition(1); seed = 403)
    thermalise!(rs; steps = 4_000)
    measure!(rs; steps = 40_000, every = 1)
    er = estimate(rs)
    @test abs(er.mean - 0.0) <= 3.5 * er.error
    @test abs(er.purity - 1.0) <= 3.5 * er.purity_error
    @test check_invariants(rs)
end

@testset "Exact finite-M interacting 2-body harmonic oscillator (OpenTime, ParticlePartition(1))" begin
    λ, k, κ = 0.5, 1.0, 4.0
    β = 1.6
    α = 0.5
    cell1 = Box(Periodic(16.0); dim = 1)

    for (label, M, act, seed) in (
            ("Primitive M=5", 5, Primitive(), 501),
            ("Primitive M=9", 9, Primitive(), 502),
            ("Chin(0.3) M=5", 5, Chin(; α = 0.3), 503),
        )
        @testset "$label" begin
            ref = exact_two_boson_open_renyi(M, β, λ, k, κ, α, act)
            @test ref.S2 > 0.1
            s = System(
                HarmonicTrap(k), HarmonicInteraction(κ);
                N = 2, M, β, cell = cell1, λ, action = act, time = OpenTime(GaussianTrial(α)),
                seed, initial_extent = 1.0,
            )
            rs = RenyiSwap(s, canonical_moves(s), ParticlePartition(1); seed = seed + 10)
            thermalise!(rs; steps = 8_000)
            measure!(rs; steps = 80_000, every = 1)
            est = estimate(rs)
            @test est.error < 0.03
            @test abs(est.mean - ref.S2) <= 3.5 * est.error
            @test abs(est.purity - ref.purity) <= 3.5 * est.purity_error
            @test check_invariants(rs)
        end
    end

    # Also verify direct SwapEstimator agrees with exact finite-M S_2 at moderate coupling (κ = 1.0, M = 5).
    @testset "Direct SwapEstimator on interacting OpenTime M=5" begin
        κ_mod = 1.0
        ref = exact_two_boson_open_renyi(5, 1.2, λ, k, κ_mod, 0.5, Primitive())
        s1 = System(HarmonicTrap(k), HarmonicInteraction(κ_mod); N = 2, M = 5, β = 1.2, cell = cell1, λ, time = OpenTime(GaussianTrial(0.5)), seed = 520, initial_extent = 1.0)
        s2 = System(HarmonicTrap(k), HarmonicInteraction(κ_mod); N = 2, M = 5, β = 1.2, cell = cell1, λ, time = OpenTime(GaussianTrial(0.5)), seed = 521, initial_extent = 1.0)
        m1, m2 = canonical_moves(s1), canonical_moves(s2)
        thermalise!(s1, m1; steps = 4_000)
        thermalise!(s2, m2; steps = 4_000)
        est = SwapEstimator(s1, ParticlePartition(1))
        measure!(s1, m1, s2, m2, est; steps = 60_000, every = 2)
        e = estimate(est)
        @test abs(e.mean - ref.S2) <= 3.5 * e.error
        @test abs(e.purity - ref.purity) <= 3.5 * e.purity_error
    end
end

@testset "Exact finite-T thermal Renyi entropy (PeriodicTime, M = 4, 8)" begin
    λ, k, β = 0.5, 1.0, 1.0
    cell1 = Box(Periodic(16.0); dim = 1)

    for (M, nsteps, err_bound, seed) in ((4, 120_000, 0.04, 601), (8, 300_000, 0.08, 602))
        @testset "N=1 whole-system ParticlePartition(1), M=$M" begin
            ref = exact_periodic_ho_renyi_N1(M, β, λ, k)
            s = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, seed, initial_extent = 1.0)
            moves = (Displace(0.8), Reshape(max(2, M ÷ 2)))
            rs = RenyiSwap(s, moves, ParticlePartition(1); seed = seed + 10)
            thermalise!(rs; steps = 12_000)
            measure!(rs; steps = nsteps, every = 2)
            est = estimate(rs)
            @test est.error < err_bound
            @test abs(est.mean - ref.S2) <= 3.5 * est.error
            @test abs(est.purity - ref.purity) <= 3.5 * est.purity_error
            @test check_invariants(rs)
        end
    end

    @testset "N=2 bosonic finite-T (with Permute) M=4" begin
        M = 4
        ref = exact_periodic_ho_renyi_N2(M, β, λ, k)
        s = System(HarmonicTrap(k); N = 2, M, β, cell = cell1, λ, seed = 610, initial_extent = 1.0)
        moves = canonical_moves(s)

        # one run of ParticlePartition(2) holds the entropy of one particle and the thermal entropy of both
        rs = RenyiSwap(s, moves, ParticlePartition(2); seed = 611)
        thermalise!(rs; steps = 12_000)
        measure!(rs; steps = 260_000, every = 2)
        for (partition, S2) in ((ParticlePartition(1), ref.S2_one), (ParticlePartition(2), ref.S2_all))
            e = estimate(rs, partition)
            @test e.error < 0.04
            @test abs(e.mean - S2) <= 3.5 * e.error
        end
        @test check_invariants(rs)
    end

    @testset "N=2 PeriodicTime + SpatialPartition(HalfSpace())" begin
        M = 4
        ref = exact_periodic_ho_spatial_N2(M, β, λ, k)
        s = System(HarmonicTrap(k); N = 2, M, β, cell = cell1, λ, seed = 620, initial_extent = 1.0)
        moves = canonical_moves(s)
        rs = RenyiSwap(s, moves, SpatialPartition(HalfSpace()); seed = 621)
        thermalise!(rs; steps = 12_000)
        measure!(rs; steps = 160_000, every = 2)
        est = estimate(rs)
        @test est.error < 0.05
        @test abs(est.mean - ref.S2) <= 3.5 * est.error
        @test abs(est.purity - ref.purity) <= 3.5 * est.purity_error
        @test check_invariants(rs)
    end

    @testset "N=2 1D free bosons on a ring with Wind inside RenyiSwap" begin
        L_ring = 4.0
        M = 4
        ref = exact_ring_free_renyi_N2(β, λ, L_ring)
        s = System(NoPotential(); N = 2, M, β, cell = Box(Periodic(L_ring); dim = 1), λ, seed = 630)
        moves = (Displace(0.8), Reshape(2), Permute(2), Wind())
        rs = RenyiSwap(s, moves, ParticlePartition(2); seed = 631)
        thermalise!(rs; steps = 12_000)
        measure!(rs; steps = 260_000, every = 2)
        e = estimate(rs)
        @test e.error < 0.04
        @test abs(e.mean - ref.S2) <= 3.5 * e.error
        @test check_invariants(rs)
    end
end

@testset "Exact entropies of four ideal bosons (PeriodicTime)" begin
    λ, k, β, N, M = 0.5, 1.0, 1.0, 4, 6
    s = System(HarmonicTrap(k); N, M, β, cell = Box(Periodic(20.0); dim = 1), λ, seed = 640, initial_extent = 1.0)
    rs = RenyiSwap(s, canonical_moves(s), ParticlePartition(3))
    thermalise!(rs; steps = 30_000)
    measure!(rs; steps = 400_000, every = 2)
    for n in 1:3
        e = estimate(rs, ParticlePartition(n))
        @test e.error < 0.05
        @test abs(e.mean - exact_periodic_ho_particle_renyi(N, n, M, β, λ, k)) <= 3.5 * e.error
    end
    @test check_invariants(rs)

    S2 = exact_periodic_ho_half_line_renyi(N, M, β, λ, k)
    tuned = RenyiSwap(s, canonical_moves(s), SpatialPartition(HalfSpace()))
    thermalise!(tuned; steps = 60_000)
    # the entropy does not depend on the weights: tilted in the number K of particles on the half line, they test
    # that the moves that change K are decided with the ratio of the weights
    tilt = [-0.5 * K for m in 0:N, K in 0:(2N)]
    tilted = RenyiSwap(s, canonical_moves(s), SpatialPartition(HalfSpace()); log_weights = swap_log_weights(tuned) .+ tilt, seed = 641)
    thermalise!(tilted; steps = 20_000, tune_weights = false)
    for rs in (tuned, tilted)
        measure!(rs; steps = 600_000, every = 2)
        e = estimate(rs)
        @test e.plateau
        @test e.error < 0.05
        @test abs(e.mean - S2) <= 3.5 * e.error
        @test check_invariants(rs)
    end

    # without swaps the chain is held below 4 particles on the half line: the denominator misses the typical numbers, and
    # the entropy comes out too low with every number of swapped pairs and many round trips seen
    held = RenyiSwap(
        s, canonical_moves(s), SpatialPartition(HalfSpace()); seed = 642,
        log_weights = swap_log_weights(tuned) .- [50.0 * (m == 0 && K >= 4) for m in 0:N, K in 0:(2N)],
    )
    thermalise!(held; steps = 20_000, tune_weights = false)
    measure!(held; steps = 300_000, every = 2)
    e = estimate(held)
    @test e.round_trips >= 100 && e.mean < S2 - 5 * e.error
    @test !e.plateau
end

@testset "Exact spatial partition (SpatialPartition: HalfSpace, BoxRegion, Shell, custom)" begin
    λ, k, β, M = 0.5, 1.0, 1.6, 5
    ω = sqrt(2.0 * λ * k)
    α = ω / (4.0 * λ)
    cell1 = Box(Periodic(16.0); dim = 1)
    half_line = SpatialPartition(HalfSpace(1; position = 0.0, above = true))

    @testset "N=1 half-line: exact Tr(ρ_A^2) = 1/2, S_2 = ln 2" begin
        s1 = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 701, initial_extent = 1.0)
        s2 = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 702, initial_extent = 1.0)
        m1, m2 = canonical_moves(s1), canonical_moves(s2)
        thermalise!(s1, m1; steps = 3_000)
        thermalise!(s2, m2; steps = 3_000)

        # Direct SwapEstimator
        est = SwapEstimator(s1, half_line)
        measure!(s1, m1, s2, m2, est; steps = 60_000, every = 2)
        ed = estimate(est)
        @test abs(ed.purity - 0.5) <= 3.5 * ed.purity_error
        @test abs(ed.mean - log(2.0)) <= 3.5 * ed.error

        # Extended-ensemble RenyiSwap
        rs = RenyiSwap(s1, canonical_moves(s1), half_line; seed = 703)
        thermalise!(rs; steps = 6_000)
        measure!(rs; steps = 60_000, every = 1)
        er = estimate(rs)
        @test abs(er.purity - 0.5) <= 3.5 * er.purity_error
        @test abs(er.mean - log(2.0)) <= 3.5 * er.error
        @test check_invariants(rs)
    end

    @testset "N=2 ideal bosons half-line: exact Tr(ρ_A^2) = 3/8, S_2 = ln(8/3)" begin
        s1 = System(HarmonicTrap(k); N = 2, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 711, initial_extent = 1.0)
        s2 = System(HarmonicTrap(k); N = 2, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 712, initial_extent = 1.0)
        m1, m2 = canonical_moves(s1), canonical_moves(s2)
        thermalise!(s1, m1; steps = 3_000)
        thermalise!(s2, m2; steps = 3_000)

        # Direct SwapEstimator
        est = SwapEstimator(s1, half_line)
        measure!(s1, m1, s2, m2, est; steps = 60_000, every = 2)
        ed = estimate(est)
        @test abs(ed.purity - 3.0 / 8.0) <= 3.5 * ed.purity_error
        @test abs(ed.mean - log(8.0 / 3.0)) <= 3.5 * ed.error

        # Extended-ensemble RenyiSwap
        rs = RenyiSwap(s1, canonical_moves(s1), half_line; seed = 713)
        thermalise!(rs; steps = 6_000)
        measure!(rs; steps = 60_000, every = 1)
        er = estimate(rs)
        @test abs(er.purity - 3.0 / 8.0) <= 3.5 * er.purity_error
        @test abs(er.mean - log(8.0 / 3.0)) <= 3.5 * er.error
        @test check_invariants(rs)
    end

    @testset "N=1 Shell region: exact Gaussian probability p = erf(R / (√2 σ))" begin
        R = 0.6
        τ = β / (M - 1)
        Σ = inv(Symmetric(exact_open_ho_precision(M, τ, λ, k, α, Primitive())))
        σ = sqrt(Σ[cld(M, 2), cld(M, 2)])
        p_in = erf(R / (sqrt(2.0) * σ))
        purity_exact = p_in^2 + (1.0 - p_in)^2
        S2_exact = -log(purity_exact)

        sh_part = SpatialPartition(Shell([0.0]; rmax = R))
        s = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 721, initial_extent = 1.0)
        rs = RenyiSwap(s, canonical_moves(s), sh_part; seed = 722)
        thermalise!(rs; steps = 6_000)
        measure!(rs; steps = 60_000, every = 1)
        er = estimate(rs)
        @test abs(er.purity - purity_exact) <= 3.5 * er.purity_error
        @test abs(er.mean - S2_exact) <= 3.5 * er.error
    end

    @testset "Custom AbstractSpatialRegion and BoxRegion" begin
        s1 = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 731, initial_extent = 1.0)
        s2 = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, time = OpenTime(GaussianTrial(α)), seed = 732, initial_extent = 1.0)
        m1, m2 = canonical_moves(s1), canonical_moves(s2)
        thermalise!(s1, m1; steps = 2_000)
        thermalise!(s2, m2; steps = 2_000)
        est_box = SwapEstimator(s1, SpatialPartition(BoxRegion([0.0], [8.0])))
        measure!(s1, m1, s2, m2, est_box; steps = 40_000, every = 2)
        eb = estimate(est_box)
        @test abs(eb.mean - log(2.0)) <= 3.5 * eb.error

        est_custom = SwapEstimator(s1, SpatialPartition(SymmetricBand(0.0, 8.0)))
        measure!(s1, m1, s2, m2, est_custom; steps = 1_000, every = 2)
        @test isfinite(estimate(est_custom).mean)
    end
end

@testset "Exact grand canonical half line: replicas of different particle numbers" begin
    λ, k, β, μ, M = 0.5, 1.0, 4.5, 0.2, 3
    ref = exact_grand_canonical_half_line(M, β, λ, k, μ)
    cell1 = Box(Periodic(16.0); dim = 1)
    build(seed) = System(HarmonicTrap(k); N = 1, M, β, cell = cell1, λ, ensemble = GrandCanonical(μ; capacity = 24), seed, initial_extent = 1.0)
    s1, s2 = build(901), build(902)
    m1, m2 = worm_moves(s1), worm_moves(s2)
    thermalise!(s1, m1; steps = 40_000)
    thermalise!(s2, m2; steps = 40_000)
    est = SwapEstimator(s1, SpatialPartition(HalfSpace()))
    measure!(s1, m1, s2, m2, est; steps = 1_000_000, every = 5)
    e = estimate(est)
    @test e.error < 0.03
    @test abs(e.mean - ref.S2) <= 3.5 * e.error
end

@testset "Exact finite-T entropies of two interacting bosons (PeriodicTime)" begin
    λ, k, κ, M = 0.5, 1.0, 2.0, 4
    cell1 = Box(Periodic(16.0); dim = 1)
    chin = Chin(; α = 0.3)
    cases = (
        ("ParticlePartition(1), Primitive", Primitive(), 2.0, 0.015, ParticlePartition(1), exact_two_boson_periodic_renyi(M, 2.0, λ, k, κ, Primitive())),
        # at this time step the force term of a slice exceeds its potential term
        ("ParticlePartition(1), Chin", chin, 8.0, 0.04, ParticlePartition(1), exact_two_boson_periodic_renyi(M, 8.0, λ, k, κ, chin)),
        ("half line, Primitive", Primitive(), 2.0, 0.015, SpatialPartition(HalfSpace()), exact_two_boson_half_line_renyi(M, 2.0, λ, k, κ, Primitive())),
    )
    for (i, (label, action, β, error_limit, partition, S2)) in enumerate(cases)
        @testset "$label" begin
            s = System(HarmonicTrap(k), HarmonicInteraction(κ); N = 2, M, β, cell = cell1, λ, action, seed = 920 + i, initial_extent = 1.0)
            rs = RenyiSwap(s, canonical_moves(s), partition)
            thermalise!(rs; steps = 20_000)
            measure!(rs; steps = 600_000, every = 2)
            e = estimate(rs)
            @test e.error < error_limit
            @test abs(e.mean - S2) <= 3.5 * e.error
            @test check_invariants(rs)
        end
    end
end

@testset "State of a RenyiSwap and of a SwapEstimator" begin
    cell1 = Box(Periodic(16.0); dim = 1)
    s = System(HarmonicTrap(1.0), HarmonicInteraction(1.0); N = 3, M = 4, β = 1.2, cell = cell1, seed = 911, initial_extent = 1.0)
    half_line = SpatialPartition(HalfSpace())
    guess(partition) = [m == 0 ? 0.0 : -0.5 * m for m in 0:(partition isa ParticlePartition ? partition.count : 3), K in 0:6]
    build(partition = half_line; seed = 912) = RenyiSwap(s, canonical_moves(s), partition; log_weights = guess(partition), seed)
    state(rs) = (io = IOBuffer(); write_state(io, rs); take!(io))

    whole = build()
    thermalise!(whole; steps = 2_000)
    @test swap_log_weights(whole) != guess(half_line)
    measure!(whole; steps = 501)
    checkpoint = state(whole)
    measure!(whole; steps = 1_500)
    @test_throws ArgumentError thermalise!(whole; steps = 100)   # its samples belong to its weights

    # a run resumed from the file is the uninterrupted run
    resumed = build()
    read_state!(IOBuffer(checkpoint), resumed)
    @test check_invariants(resumed)
    @test state(resumed) == checkpoint
    measure!(resumed; steps = 1_500)
    @test state(resumed) == state(whole)

    # another seed or partition is refused and leaves the target as it was
    for other in (build(; seed = 913), build(SpatialPartition(HalfSpace(; position = 0.1))))
        before = state(other)
        @test_throws ArgumentError read_state!(IOBuffer(checkpoint), other)
        @test state(other) == before
    end
    @test_throws ArgumentError write_state(IOBuffer(), (whole,))

    # pooling: one partition, one weight, and a chain once
    first_run, second_run = build(; seed = 914), build(; seed = 915)
    foreach(rs -> measure!(rs; steps = 100), (first_run, second_run))
    pool_state!(first_run, IOBuffer(state(second_run)))
    @test sample_count(first_run) == 200
    @test_throws ArgumentError pool_state!(first_run, IOBuffer(state(second_run)))
    @test_throws ArgumentError pool_state!(build(ParticlePartition(1)), IOBuffer(state(second_run)))

    est = SwapEstimator(s, half_line)
    io = IOBuffer()
    write_state(io, (est,))
    @test_throws ArgumentError read_state!(seekstart(io), (SwapEstimator(s, ParticlePartition(1)),))
    @test_throws ArgumentError pool_state!((SwapEstimator(s, SpatialPartition(HalfSpace(; position = 0.1))),), seekstart(io))
end

@testset "Samplers built from the same two replicas" begin
    cell1 = Box(Periodic(16.0); dim = 1)
    build(seed) = System(HarmonicTrap(1.0); N = 2, M = 4, β = 1.0, cell = cell1, seed, initial_extent = 1.0)
    s1, s2 = build(931), build(932)
    pair(partition) = RenyiSwap(s1, s2, canonical_moves(s1), canonical_moves(s2), partition)
    # they do not move each other's beads
    a, b = pair(SpatialPartition(HalfSpace())), pair(ParticlePartition(1))
    for _ in 1:20
        thermalise!(a; steps = 50)
        thermalise!(b; steps = 50)
        @test check_invariants(a) && check_invariants(b)
    end
end

@testset "Non-positive overlap handling, pooling, and validation" begin
    cell1 = Box(Periodic(16.0); dim = 1)
    s1 = System(HarmonicTrap(1.0); N = 1, M = 5, β = 1.2, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 801, initial_extent = 0.5)
    s2 = System(HarmonicTrap(1.0); N = 1, M = 5, β = 1.2, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 802, initial_extent = 0.5)

    # Zero overlap: force s1 particle in x >= 0 and s2 particle in x < 0 -> every sample is 0.0 -> S_2 = Inf, no NaN!
    r1 = copy(positions(s1))
    r2 = copy(positions(s2))
    r1[1, 3, 1] = 0.5
    r2[1, 3, 1] = -0.5
    copy_configuration!(s1, r1, [1])
    copy_configuration!(s2, r2, [1])
    est_zero = SwapEstimator(s1, SpatialPartition(HalfSpace()))
    for _ in 1:10
        @test record_swap!(est_zero, s1, s2) == 0.0
    end
    ez = estimate(est_zero)
    @test ez.mean == Inf
    @test ez.purity == 0.0
    @test ez.purity_error == Inf
    @test !isnan(ez.mean) && !isnan(ez.error) && !ez.plateau

    # Pooling independent SwapEstimators and RenyiSwap runs
    est_a = SwapEstimator(s1, ParticlePartition(1); stream = 1001)
    est_b = SwapEstimator(s1, ParticlePartition(1); stream = 1002)
    for _ in 1:20
        record_swap!(est_a, s1, s2)
        record_swap!(est_b, s1, s2)
    end
    pool!(est_a, est_b)
    @test sample_count(est_a) == 40
    @test_throws ArgumentError pool!(est_a, est_a)
    @test_throws ArgumentError pool!(est_a, SwapEstimator(s1, SpatialPartition(HalfSpace()); stream = 1003))

    rs_a = RenyiSwap(s1, canonical_moves(s1), ParticlePartition(1); seed = 810)
    rs_b = RenyiSwap(s1, canonical_moves(s1), ParticlePartition(1); seed = 811)
    rs_c = RenyiSwap(s1, canonical_moves(s1), ParticlePartition(1); log_weights = [0.0 0.0 0.0; 0.0 0.0 0.5], seed = 812)
    thermalise!(rs_a; steps = 200, tune_weights = false)
    thermalise!(rs_b; steps = 200, tune_weights = false)
    thermalise!(rs_c; steps = 200, tune_weights = false)
    measure!(rs_a; steps = 400, every = 1)
    measure!(rs_b; steps = 400, every = 1)
    measure!(rs_c; steps = 400, every = 1)
    pool!(rs_a, rs_b)
    @test sample_count(rs_a) == 800
    @test_throws ArgumentError pool!(rs_a, rs_c)
    # the samples of another system
    hotter = System(HarmonicTrap(1.0); N = 1, M = 5, β = 1.1, cell = cell1, time = OpenTime(GaussianTrial(0.5)), seed = 803, initial_extent = 0.5)
    rs_hotter = RenyiSwap(hotter, canonical_moves(hotter), ParticlePartition(1))
    measure!(rs_hotter; steps = 400)
    @test_throws ArgumentError pool!(rs_a, rs_hotter)

    # SpatialPartition value equality for pooling fresh Shell instances
    est_sh1 = SwapEstimator(s1, SpatialPartition(Shell([0.0]; rmax = 1.0)); stream = 2001)
    est_sh2 = SwapEstimator(s1, SpatialPartition(Shell([0.0]; rmax = 1.0)); stream = 2002)
    for _ in 1:10
        record_swap!(est_sh1, s1, s2)
        record_swap!(est_sh2, s1, s2)
    end
    pool!(est_sh1, est_sh2)
    @test sample_count(est_sh1) == 20

    rs_sh1 = RenyiSwap(s1, canonical_moves(s1), SpatialPartition(Shell([0.0]; rmax = 1.0)); seed = 820)
    rs_sh2 = RenyiSwap(s1, canonical_moves(s1), SpatialPartition(Shell([0.0]; rmax = 1.0)); seed = 821)
    thermalise!(rs_sh1; steps = 100, tune_weights = false)
    thermalise!(rs_sh2; steps = 100, tune_weights = false)
    measure!(rs_sh1; steps = 100, every = 1)
    measure!(rs_sh2; steps = 100, every = 1)
    pool!(rs_sh1, rs_sh2)
    @test sample_count(rs_sh1) == 200

    # Four pooled chains where only one chain has positive overlap: leave-one-chain-out falls back cleanly without throwing.
    s1_pos = deepcopy(s1)
    s2_pos = deepcopy(s2)
    r1_pos = copy(positions(s1_pos))
    r2_pos = copy(positions(s2_pos))
    r1_pos[1, 3, 1] = 0.5
    r2_pos[1, 3, 1] = 0.5
    copy_configuration!(s1_pos, r1_pos, [1])
    copy_configuration!(s2_pos, r2_pos, [1])
    s1_zero = deepcopy(s1)
    s2_zero = deepcopy(s2)
    r1_zero = copy(positions(s1_zero))
    r2_zero = copy(positions(s2_zero))
    r1_zero[1, 3, 1] = 0.5
    r2_zero[1, 3, 1] = -0.5
    copy_configuration!(s1_zero, r1_zero, [1])
    copy_configuration!(s2_zero, r2_zero, [1])
    est_deg = SwapEstimator(s1, SpatialPartition(HalfSpace()); stream = 3001)
    for _ in 1:20
        @test record_swap!(est_deg, s1_pos, s2_pos) == 1.0
    end
    for c in 2:4
        est_z = SwapEstimator(s1, SpatialPartition(HalfSpace()); stream = 3000 + c)
        for _ in 1:20
            @test record_swap!(est_z, s1_zero, s2_zero) == 0.0
        end
        pool!(est_deg, est_z)
    end
    edeg = estimate(est_deg)
    @test isfinite(edeg.mean) && isfinite(edeg.error) && !edeg.plateau
end
