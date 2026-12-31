# Numerical validation of docs/derivations.md §6: Permute, including its Σ/Σ′ factor and
# its three-body pair sums with a finite-range pair interaction (#389), leaves the exact
# distribution of two trapped bosons and three ring bosons invariant.
using PathIntegralMonteCarlo, Test
using LinearAlgebra: mul!
include(joinpath(@__DIR__, "..", "helpers", "stationarity.jl"))

# Exact finite-M partition function, energy and exchange probability of three bosons on a 1D
# ring of length L at M = 3 slices with a primitive pair potential U(r) (using translation
# invariance to fix x_{3,1} = 0 and factoring K ⊗ K ⊗ K along the three axes).
function three_bosons_ring_M3_grid(U_prep, L::Float64, λ::Float64, τ::Float64, n::Int)
    x = [((i - 0.5) / n - 0.5) * L for i in 1:n]
    h = L / n
    reach = ceil(Int, 0.5 + sqrt(2800 * λ * τ) / L)
    K = zeros(n, n)
    for j in 1:n, i in 1:n, img in (-reach):reach
        Δ = x[j] - x[i] + img * L
        K[i, j] += exp(-Δ^2 / (4λ * τ)) / sqrt(4π * λ * τ) * h
    end
    Umat = zeros(n, n)
    for j in 1:n, i in 1:n
        Δ = x[i] - x[j]
        Δ -= L * round(Δ / L)
        rr = Δ^2
        Umat[i, j] = -PathIntegralMonteCarlo.pair_action(U_prep, rr, rr, 0.0, τ, λ) / τ
    end
    W = zeros(n, n, n)
    for k in 1:n, j in 1:n, i in 1:n
        W[i, j, k] = exp(-τ * (Umat[i, j] + Umat[i, k] + Umat[j, k]))
    end
    v1 = zeros(n, n, n)
    t1 = zeros(n, n, n)
    t2 = zeros(n, n, n)
    v2 = zeros(n, n, n)
    m1 = zeros(n, n, 3)
    m2 = zeros(n, 3, 3)
    m3 = zeros(3, 3, 3)
    Ksub = zeros(n, 3)
    Z_id = 0.0
    Z_2 = 0.0
    Z_3 = 0.0
    for a1 in 1:n, a2 in 1:n
        wa = W[a1, a2, 1]
        for b3 in 1:n, b2 in 1:n, b1 in 1:n
            v1[b1, b2, b3] = W[b1, b2, b3] * K[a1, b1] * K[a2, b2] * K[1, b3]
        end
        # Apply K along axis 1, then axis 2, then axis 3
        mul!(reshape(t1, n, n * n), K, reshape(v1, n, n * n))
        for b3 in 1:n
            mul!(view(t2, :, :, b3), view(t1, :, :, b3), K)
        end
        mul!(reshape(v2, n * n, n), reshape(t2, n * n, n), K)
        v2 .*= W
        # Evaluate the final link onto the 3 coordinates {1, a1, a2}
        for c in 1:n
            Ksub[c, 1] = K[c, 1]
            Ksub[c, 2] = K[c, a1]
            Ksub[c, 3] = K[c, a2]
        end
        mul!(reshape(m1, n * n, 3), reshape(v2, n * n, n), Ksub)
        for d3 in 1:3
            mul!(view(m2, :, :, d3), view(m1, :, :, d3), Ksub)
        end
        mul!(reshape(m3, 3, 9), transpose(Ksub), reshape(m2, n, 9))
        # m3[d1, d2, d3] with 1 -> 1, 2 -> a1, 3 -> a2
        Z_id += wa * m3[2, 3, 1]
        Z_2 += wa * (m3[3, 2, 1] + m3[1, 3, 2] + m3[2, 1, 3])
        Z_3 += wa * (m3[3, 1, 2] + m3[1, 2, 3])
    end
    Z_tot = n * (Z_id + Z_2 + Z_3) / 6.0
    # PermutationCycles estimates the fraction of particles in cycles of length ≥ 2:
    # 0 for identity, 2/3 for a 2-cycle, 1 for a 3-cycle.
    p_ex = ((2 / 3) * Z_2 + Z_3) / (Z_id + Z_2 + Z_3)
    return (; lnz = log(Z_tot), exchange = p_ex)
end

function three_bosons_ring_M3_reference(U, L::Float64, λ::Float64, β::Float64; n::Int = 12)
    M = 3
    τ = β / M
    ϵ = 1.0e-4 * τ
    U_lo = PathIntegralMonteCarlo.prepare_interaction(U, 1, τ - ϵ, λ, Box(Periodic(L); dim = 1))
    U_hi = PathIntegralMonteCarlo.prepare_interaction(U, 1, τ + ϵ, λ, Box(Periodic(L); dim = 1))
    function at(m)
        lo = three_bosons_ring_M3_grid(U_lo, L, λ, τ - ϵ, m)
        hi = three_bosons_ring_M3_grid(U_hi, L, λ, τ + ϵ, m)
        return (; energy = -(hi.lnz - lo.lnz) / (2ϵ * M), exchange = 0.5 * (lo.exchange + hi.exchange))
    end
    coarse, fine = at(n), at(3n ÷ 2)
    return map((c, f) -> (9f - 4c) / 5, coarse, fine)
end

@testset "Permute leaves the exact distribution invariant" begin
    cases[Permute]()
end

@testset "Three-body Permute with finite-range pair interaction (#389)" begin
    L, λ, β, M = 3.0, 0.5, 1.5, 3
    r_tab = collect(range(0.0, 1.5; length = 40))
    U = PrimitivePairInteraction(TabulatedPairPotential(r_tab, 3.0 .* exp.(-2.0 .* r_tab .^ 2)); rmax = 1.4, cutoff = CutoffMode.ShiftedForce)
    ref = three_bosons_ring_M3_reference(U, L, λ, β; n = 12)
    s0 = System(NoPotential(), U; N = 3, M, β, cell = Box(Periodic(L); dim = 1), λ, seed = 389, initial_extent = 1.0)
    moves = (Permute(2; weight = 6), Reshape(2; weight = 1), Displace(0.8; weight = 1))
    r = Replicas(s0, moves; count = 4)
    thermalise!(r; steps = 10_000)
    E, C = ThermodynamicEnergy(s0), PermutationCycles(s0)
    measure!(r, (E, C); steps = 100_000, every = 10)
    @test agrees(estimate(E), ref.energy)
    @test agrees(estimate(C), ref.exchange)
end
