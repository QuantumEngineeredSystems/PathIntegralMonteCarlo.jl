using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo:
    check_dimension, cloud_size, has_hessian, has_parameter_derivative, hessian!, hessian_parameter_derivative!, is_confining,
    is_rotation_invariant, periods, potential, potential_and_gradient!, potential_and_gradient_parameter_derivative!,
    potential_parameter_derivative, tail_density, virial

@testset "Harmonic trap" begin
    V = HarmonicTrap(2.0)
    @test potential(V, [1.0, 2.0]) ≈ 5.0
    @test virial(V, [1.0, 2.0]) ≈ 10.0
    # one strength per axis, zero for a free one
    slab = HarmonicTrap(0, 0, 3.0)
    @test potential(slab, [1.0, 2.0, 2.0]) == 6.0
    @test map(d -> is_confining(slab, d), (1, 2, 3)) == (false, false, true)
    @test cloud_size(slab, 0.5, 1.0) == cloud_size(HarmonicTrap(3.0), 0.5, 1.0)
    # the widest of the confined axes
    @test cloud_size(HarmonicTrap(4.0, 1.0, 0.0), 0.5, 1.0) == cloud_size(HarmonicTrap(1.0), 0.5, 1.0)
    @test is_rotation_invariant(HarmonicTrap(2, 2)) && !is_rotation_invariant(HarmonicTrap(2, 1))
    @test_throws ArgumentError check_dimension(slab, 2)
    @test_throws ArgumentError HarmonicTrap(NaN)
    @test_throws ArgumentError HarmonicTrap(1.0, Inf)
    @test_throws ArgumentError HarmonicTrap(1.0, 1.0, 1.0, 1.0)
end

# Values and derivatives of a potential at `x`, for a comparison to the last bit.
function potential_values(V, x)
    g, H, dg, dH = zero(x), zeros(length(x), length(x)), zero(x), zeros(length(x), length(x))
    v = potential_and_gradient!(g, V, x)
    dv = potential_and_gradient_parameter_derivative!(dg, V, x)
    return (; value = potential(V, x), virial = virial(V, x), v, g, H = hessian!(H, V, x), dv, dg, dH = hessian_parameter_derivative!(dH, V, x))
end

struct ValueOnly <: PathIntegralMonteCarlo.AbstractPotential end
PathIntegralMonteCarlo.potential(::ValueOnly, x) = x[1]

@testset "A sum of potentials" begin
    # split over its axes the trap is the same trap, bit for bit
    x = [0.37, -0.81]
    axes_sum = PotentialSum(HarmonicTrap(2.0, 0.0), HarmonicTrap(0.0, 2.0))
    @test potential_values(axes_sum, x) == potential_values(HarmonicTrap(2.0, 2.0), x)
    # and so is the chain, with the tail density of the inserted worldlines
    chains = map((HarmonicTrap(1.0), PotentialSum(HarmonicTrap(1.0, 0.0), HarmonicTrap(0.0, 1.0)))) do V
        s = System(V; N = 2, M = 8, β = 1.0, cell = Box(Periodic(16.0); dim = 2), action = Chin(), ensemble = GrandCanonical(0.5; capacity = 8), seed = 5)
        moves = worm_moves(s)
        thermalise!(s, moves; steps = 5_000)
        (copy(positions(s)), map(attempts, moves), tail_density(moves[3], s, x))
    end
    @test chains[1] == chains[2]

    # the terms add up; nested sums are flattened
    trap, lattice = HarmonicTrap(1.5, 0.5), OpticalLattice(-2.0, lattice_angles(1); scale = 0.5)
    waves = StandingWaves(1.5, [0.0, π / 2]; spacing = 3.0)
    V = PotentialSum(PotentialSum(trap, lattice), waves)
    @test V == PotentialSum(trap, lattice, waves)
    values = potential_values(V, x)
    parts = map(T -> potential_values(T, x), (trap, lattice, waves))
    @test values.value === values.v
    for quantity in (:value, :virial, :g, :H)
        @test values[quantity] ≈ sum(p -> p[quantity], parts) rtol = 1.0e-14
    end
    # the parameter is the common scale of the terms
    @test has_parameter_derivative(V)
    @test (potential_parameter_derivative(V, x), values.dv, values.dg, values.dH) == (values.value, values.value, values.g, values.H)

    # confinement and cloud: from the sum of the strengths, axis by axis
    strip = PotentialSum(HarmonicTrap(-1.0, 0.0), HarmonicTrap(1.0, 2.0), lattice)
    @test !is_confining(strip, 1) && is_confining(strip, 2)
    @test cloud_size(strip, 0.5, 1.0) == cloud_size(HarmonicTrap(2.0), 0.5, 1.0)
    @test !is_confining(PotentialSum(lattice, waves), 1) && cloud_size(PotentialSum(lattice, waves), 0.5, 1.0) == Inf
    @test is_rotation_invariant(axes_sum) && !is_rotation_invariant(V)
    # the box must fit the common period, here 2 and 3 along both axes, but not along an axis with a trap
    @test periods(axes_sum) == Float64[]
    @test periods(PotentialSum(lattice, waves)) ≈ [6, 6]
    @test periods(V) == [0, 0]
    eightfold = StandingWaves([1.0 => π .* [cos(θ), sin(θ)] for θ in (0:3) .* (π / 4)])
    @test periods(PotentialSum(HarmonicTrap(0.0, 2.0), eightfold)) == [Inf, 0]
    @test_throws ArgumentError System(PotentialSum(HarmonicTrap(0.0, 2.0), eightfold); N = 1, M = 4, β = 1.0, cell = Box(Periodic(20.0); dim = 2))
    @test nparticles(System(PotentialSum(HarmonicTrap(2.0), eightfold); N = 1, M = 4, β = 1.0, cell = Box(Periodic(20.0); dim = 2))) == 1
    @test periods(PotentialSum(lattice, StandingWaves([1.0 => [π / 3, 0]]))) ≈ [6, 2]
    @test_throws ArgumentError System(PotentialSum(lattice, waves); N = 1, M = 4, β = 1.0, cell = Box(Periodic(4.0); dim = 2))

    @test_throws ArgumentError PotentialSum(trap)
    @test_throws ArgumentError PotentialSum(trap, NoPotential())
    @test_throws ArgumentError check_dimension(V, 3)
    # what one term lacks the sum lacks, and an action that needs it is refused
    partial = PotentialSum(trap, ValueOnly())
    @test !has_hessian(partial) && !has_parameter_derivative(partial)
    @test_throws ArgumentError System(partial; N = 1, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2), action = TakahashiImada())
    s = System(partial; N = 1, M = 4, β = 1.0, cell = Box(Periodic(8.0); dim = 2))
    @test_throws ArgumentError thermalise!(s, (EventChainDisplace(1.0),); steps = 1)
end

@testset "Optical lattices" begin
    for lattice in (lattice_angles(1), lattice_angles(25), lattice_angles(65))
        V = OpticalLattice(3.0, lattice; scale = 0.7)
        @test potential(V, [0.0, 0.0]) ≈ 3.0      # all beams in phase at the origin
    end
    # one beam per Gaussian integer of norm n
    @test length(lattice_angles(1)) == 4
    @test length(lattice_angles(25)) == 12
    @test length(lattice_angles(65)) == 16
    @test sort(lattice_angles(1)) ≈ [-π / 2, 0, π / 2, π]
    @test atan(4, 3) in lattice_angles(25)
    @test_throws ArgumentError lattice_angles(3)
    @test_throws ArgumentError lattice_angles(0)
    # a lattice with a beam at -k for every k is summed over half the beams: same values as
    # the full sum over all beams, here written out for both a paired and an unpaired set
    full(depth, angles, x) = depth * abs2(sum(cis(2π * (sin(a) * x[1] + cos(a) * x[2])) for a in angles)) / length(angles)^2
    x = [0.37, -0.81]
    for angles in (lattice_angles(1), lattice_angles(25), lattice_angles(65), [2π * k / 6 for k in 0:5], [2π * k / 3 for k in 0:2], [0.3, 1.1, 2.9, 4.0])
        V = OpticalLattice(-2.5, angles)
        @test potential(V, x) ≈ full(-2.5, angles, x)
        h = 1.0e-6
        radial = (potential(V, (1 + h) .* x) - potential(V, (1 - h) .* x)) / 2h
        @test virial(V, x) ≈ radial rtol = 1.0e-6
    end
    # which beam sets are recognised as paired, so that the half sum is what the lines above test
    using PathIntegralMonteCarlo: is_inversion_symmetric
    @test all(n -> is_inversion_symmetric(OpticalLattice(1.0, lattice_angles(n); scale = 0.37)), (1, 2, 5, 25, 65, 325))
    @test is_inversion_symmetric(OpticalLattice(1.0, [2π * k / 6 for k in 0:5]))
    @test is_inversion_symmetric(OpticalLattice(1.0, [1.0, -1.0, 0.0, 0.0], [2.0, -2.0, 0.0, 0.0]))
    @test !is_inversion_symmetric(OpticalLattice(1.0, [2π * k / 3 for k in 0:2]))
    @test !is_inversion_symmetric(OpticalLattice(1.0, [0.3, 1.1, 2.9, 4.0]))
    @test !is_inversion_symmetric(OpticalLattice(1.0, [1.0, 1.0, -1.0], [2.0, 2.0, -2.0]))   # odd count
    # opposite only to 5e-13, far beyond rounding: summed in full, not replaced by an exact pair
    @test !is_inversion_symmetric(OpticalLattice(1.0, [1.0, -(1 + 5.0e-13)], [2.0, -2 * (1 + 5.0e-13)]))
    # the constructor copies its wave vectors
    kx, ky = [1.0, 0.5], [0.0, 2.0]
    V = OpticalLattice(1.0, kx, ky)
    before = potential(V, [0.3, 0.2])
    push!(kx, 3.0); push!(ky, 1.0); kx[1] = 7.0
    @test potential(V, [0.3, 0.2]) == before
    hex = OpticalLattice(1.0, [2π * k / 3 for k in 0:2])
    @test potential(hex, [2 / √3, 0.0]) ≈ 1.0
    @test potential(hex, [0.0, 2 / 3]) ≈ 1.0
end

@testset "Lattice periods" begin
    @test periods(NoPotential()) == Float64[]
    @test periods(HarmonicTrap(1.0)) == Float64[]
    # √n along both axes for the lattices of the Integer Lattice Method, divided by the scale
    @test periods(OpticalLattice(1.0, lattice_angles(1))) ≈ [1, 1]
    @test periods(OpticalLattice(1.0, lattice_angles(1); scale = 0.5)) ≈ [2, 2]
    @test periods(OpticalLattice(1.0, lattice_angles(25))) ≈ [5, 5]
    @test periods(OpticalLattice(1.0, lattice_angles(65))) ≈ [√65, √65]
    # the wave vectors 2π(±1, ±1)/√2 differ by multiples of 2π√2: period 1/√2, not √2
    @test periods(OpticalLattice(1.0, lattice_angles(2))) ≈ [1 / √2, 1 / √2]
    # three beams at 120°: periodic along each axis, with periods in an irrational ratio
    @test periods(OpticalLattice(1.0, [2π * k / 3 for k in 0:2])) ≈ [2 / √3, 2 / 3]
    # five beams at 72°: the components differ by the golden ratio, so no period
    @test periods(OpticalLattice(1.0, [2π * k / 5 for k in 0:4])) == [Inf, Inf]
    # two counter-propagating beams along y: constant along x, cos²(2πy) along y
    @test periods(OpticalLattice(1.0, [0.0, π])) ≈ [0, 0.5] atol = 1.0e-12
    @test periods(OpticalLattice(0.0, lattice_angles(25))) == Float64[]
    for lattice in (lattice_angles(25), lattice_angles(65), [2π * k / 3 for k in 0:2]), d in 1:2
        V = OpticalLattice(1.0, lattice; scale = 0.7)
        p = periods(V)[d]
        e = p .* (1:2 .== d)
        x = [0.37, -1.21]
        @test potential(V, x .+ e) ≈ potential(V, x) atol = 1.0e-10
        @test !isapprox(potential(V, x .+ e ./ 2), potential(V, x); atol = 1.0e-6)
    end
end

@testset "Standing waves" begin
    eightfold = StandingWaves(2.5, (0:3) .* (π / 4))
    approximant(p, q) = StandingWaves([2.5 => [π, 0], 2.5 => [0, π], 2.5 => π * p / q .* [1, 1], 2.5 => π * p / q .* [1, -1]])
    # V = V₀ Σ cos²(Gₖ·x) with |Gₖ| = π at 0°, 45°, 90° and 135°, written out
    exact(x) = 2.5 * (cos(π * x[2])^2 + cos(π * x[1])^2 + cos(π * (x[1] + x[2]) / √2)^2 + cos(π * (x[1] - x[2]) / √2)^2)
    for x in ([0.0, 0.0], [0.37, -0.81], [2.3, 1.1])
        @test potential(eightfold, x) ≈ exact(x)
    end
    # the eightfold rotation about the origin maps the pattern onto itself
    R = [cos(π / 4) -sin(π / 4); sin(π / 4) cos(π / 4)]
    @test potential(eightfold, R * [0.37, -0.81]) ≈ potential(eightfold, [0.37, -0.81])
    # no interference: the sum of the waves taken one at a time
    x = [0.37, -0.81]
    @test potential(eightfold, x) ≈ sum(a -> potential(StandingWaves(2.5, [a]), x), (0:3) .* (π / 4))
    # angle 0 points along y, and the wave repeats every spacing: cos²(2πy) for spacing 1/2
    @test potential(StandingWaves(1.0, [0.0]; spacing = 0.5), [0.3, 0.25]) ≈ 0.0 atol = 1.0e-15
    @test potential(StandingWaves(1.0, [0.0]; spacing = 0.5), [0.3, 0.5]) ≈ 1.0
    # periods: the quasicrystal has none, an approximant p/q repeats every q/gcd(2p, q)·a
    @test periods(eightfold) == [Inf, Inf]
    @test periods(approximant(12, 17)) ≈ [17, 17]
    @test periods(approximant(29, 41)) ≈ [41, 41]
    @test periods(approximant(14, 20)) ≈ [10, 10]
    @test periods(StandingWaves([1.0 => [π]])) ≈ [1]
    @test periods(StandingWaves([1.0 => [π], 0.5 => [2π / 3]])) ≈ [3]
    @test periods(StandingWaves([1.0 => [π], 0.5 => [π * √2]])) == [Inf]
    @test periods(StandingWaves([1.0 => [π, 0, 0], 1.0 => [0, 0, 2π]])) ≈ [1, 0, 0.5] atol = 1.0e-12
    @test periods(StandingWaves([0.0 => [π, 0]])) == Float64[]
    for (V, d) in ((approximant(12, 17), 1), (approximant(12, 17), 2), (approximant(14, 20), 1))
        p = periods(V)[d]
        e = p .* (1:2 .== d)
        @test potential(V, x .+ e) ≈ potential(V, x) atol = 1.0e-10
        @test !isapprox(potential(V, x .+ e ./ 2), potential(V, x); atol = 1.0e-6)
    end
    # the box must fit the periods
    @test_throws ArgumentError System(eightfold; N = 1, M = 4, β = 1.0, cell = Box(Periodic(17.0); dim = 2))
    @test_throws ArgumentError System(approximant(12, 17); N = 1, M = 4, β = 1.0, cell = Box(Periodic(16.0); dim = 2))
    @test nparticles(System(approximant(12, 17); N = 1, M = 4, β = 1.0, cell = Box(Periodic(17.0); dim = 2))) == 1
    # one, two and three dimensions; gradient and Hessian against central differences
    h = 1.0e-6
    for (V, x) in (
            (StandingWaves([1.0 => [π], -0.5 => [2π / 3]]), [0.31]),
            (eightfold, [0.37, -0.81]),
            (StandingWaves([1.0 => [π, 0.2, 0], 0.7 => [0, π, 1.1], -0.4 => [0.5, 0.5, π]]), [0.3, -0.2, 0.9]),
        )
        dim = length(x)
        check_dimension(V, dim)
        @test_throws ArgumentError check_dimension(V, dim + 1)
        e(i) = h .* (1:dim .== i)
        g, H = fill(NaN, dim), fill(NaN, dim, dim)
        @test potential_and_gradient!(g, V, x) === potential(V, x)
        @test g ≈ [(potential(V, x .+ e(i)) - potential(V, x .- e(i))) / 2h for i in 1:dim] rtol = 1.0e-7
        @test virial(V, x) ≈ sum(x .* g) rtol = 1.0e-12
        gradient_at(y) = (gy = zeros(dim); potential_and_gradient!(gy, V, y); gy)
        @test hessian!(H, V, x) === H
        @test H ≈ stack((gradient_at(x .+ e(b)) .- gradient_at(x .- e(b))) ./ 2h for b in 1:dim) rtol = 1.0e-6
        @test H == H'
    end
    # the constructor copies its wave vectors
    G = [π, 0.0]
    V = StandingWaves([1.0 => G])
    before = potential(V, x)
    G[1] = 7.0
    @test potential(V, x) == before
    # errors at the boundary
    @test_throws ArgumentError StandingWaves(Pair{Float64, Vector{Float64}}[])
    @test_throws ArgumentError StandingWaves([1.0 => [π, 0], 1.0 => [π]])
    @test_throws ArgumentError StandingWaves([1.0 => Float64[]])
    @test_throws ArgumentError StandingWaves([Inf => [π, 0]])
    @test_throws ArgumentError StandingWaves([1.0 => [NaN, 0]])
    @test_throws ArgumentError StandingWaves(1.0, [0.0]; spacing = 0)
end

@testset "Cloud size" begin
    @test cloud_size(NoPotential(), 0.5, 1.0) == Inf
    @test cloud_size(HarmonicTrap(0.0), 0.5, 1.0) == Inf
    # ⟨x²⟩ = coth(β/2)/2 for ħ = m = ω = 1; the ground-state width at low temperature
    @test cloud_size(HarmonicTrap(1.0), 0.5, 1.0)^2 ≈ coth(0.5) / 2
    @test cloud_size(HarmonicTrap(1.0), 0.5, 100.0)^2 ≈ 0.5
end
