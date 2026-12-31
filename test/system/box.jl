# Simulation cell (`Box`), per-axis boundary conditions (`Periodic`, `Open`), public cell
# queries, boundary validation, and `System` / `system_facts` parity (ADR 0164).
using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: AbstractBoundary, box_length, is_periodic, is_all_periodic, is_cubic, volume, system_facts, parameter_hash, sum_pair_squared_distances!, torus_log_propagator, levy_bridge!
using Random: Xoshiro

@testset "Boundary types and validation" begin
    @test Periodic(4) isa AbstractBoundary
    @test Periodic(4.5) isa AbstractBoundary
    @test Open() isa AbstractBoundary
    @test Periodic(4) === Periodic(4.0)

    for bad in (0, 0.0, -1, -2.5, Inf, -Inf, NaN, 1.0e-310, nextfloat(0.0), prevfloat(inv(floatmax(Float64))))
        @test_throws ArgumentError Periodic(bad)
    end
    small = nextfloat(inv(floatmax(Float64)))
    b_small = Box(Periodic(small))
    @test isfinite(torus_log_propagator([0.0], [0.0], b_small, 0.5, 1.0))
end

@testset "Box constructors, queries, and display" begin
    # 1D isotropic default and explicit dimensions
    b1 = Box(Periodic(5.0))
    @test b1 === Box(Periodic(5); dim = 1)
    @test ndims(b1) == 1
    @test box_length(b1, 1) === 5.0
    @test is_periodic(b1, 1)
    @test is_all_periodic(b1)
    @test is_cubic(b1)
    @test volume(b1) === 5.0
    @test sprint(show, b1) == "Box(Periodic(5.0))"

    b2 = Box(Periodic(4.0); dim = 2)
    @test b2 === Box(Periodic(4.0), Periodic(4.0))
    @test ndims(b2) == 2
    @test box_length(b2, 1) === 4.0 && box_length(b2, 2) === 4.0
    @test is_periodic(b2, 1) && is_periodic(b2, 2)
    @test is_all_periodic(b2)
    @test is_cubic(b2)
    @test volume(b2) === 16.0
    @test sprint(show, b2) == "Box(Periodic(4.0), Periodic(4.0))"

    b3 = Box(Periodic(3.0); dim = 3)
    @test b3 === Box(Periodic(3.0), Periodic(3.0), Periodic(3.0))
    @test ndims(b3) == 3
    @test all(d -> box_length(b3, d) === 3.0 && is_periodic(b3, d), 1:3)
    @test is_all_periodic(b3)
    @test is_cubic(b3)
    @test volume(b3) === 27.0
    @test sprint(show, b3) == "Box(Periodic(3.0), Periodic(3.0), Periodic(3.0))"

    # Rectangular 2D and 3D periodic cells
    rect2 = Box(Periodic(4.0), Periodic(6.0))
    @test ndims(rect2) == 2
    @test box_length(rect2, 1) === 4.0 && box_length(rect2, 2) === 6.0
    @test is_periodic(rect2, 1) && is_periodic(rect2, 2)
    @test is_all_periodic(rect2)
    @test !is_cubic(rect2)
    @test volume(rect2) === 24.0
    @test sprint(show, rect2) == "Box(Periodic(4.0), Periodic(6.0))"

    rect3 = Box(Periodic(2.0), Periodic(3.0), Periodic(5.0))
    @test ndims(rect3) == 3
    @test (box_length(rect3, 1), box_length(rect3, 2), box_length(rect3, 3)) === (2.0, 3.0, 5.0)
    @test is_all_periodic(rect3)
    @test !is_cubic(rect3)
    @test volume(rect3) === 30.0
    @test sprint(show, rect3) == "Box(Periodic(2.0), Periodic(3.0), Periodic(5.0))"

    # Open cells in 1D, 2D, 3D
    for d in 1:3
        bo = Box(Open(); dim = d)
        @test ndims(bo) == d
        @test all(k -> box_length(bo, k) === Inf && !is_periodic(bo, k), 1:d)
        @test !is_all_periodic(bo)
        @test !is_cubic(bo)
        @test volume(bo) === Inf
    end
    @test sprint(show, Box(Open())) == "Box(Open())"
    @test sprint(show, Box(Open(); dim = 2)) == "Box(Open(), Open())"

    # Mixed slab (periodic x, y; open z) and tube (open x, y; periodic z)
    slab = Box(Periodic(4.0), Periodic(6.0), Open())
    @test ndims(slab) == 3
    @test (box_length(slab, 1), box_length(slab, 2), box_length(slab, 3)) === (4.0, 6.0, Inf)
    @test (is_periodic(slab, 1), is_periodic(slab, 2), is_periodic(slab, 3)) === (true, true, false)
    @test !is_all_periodic(slab)
    @test !is_cubic(slab)
    @test volume(slab) === Inf
    @test sprint(show, slab) == "Box(Periodic(4.0), Periodic(6.0), Open())"

    tube = Box(Open(), Open(), Periodic(8.0))
    @test ndims(tube) == 3
    @test (box_length(tube, 1), box_length(tube, 2), box_length(tube, 3)) === (Inf, Inf, 8.0)
    @test (is_periodic(tube, 1), is_periodic(tube, 2), is_periodic(tube, 3)) === (false, false, true)
    @test !is_all_periodic(tube)
    @test !is_cubic(tube)
    @test volume(tube) === Inf
    @test sprint(show, tube) == "Box(Open(), Open(), Periodic(8.0))"

    strip = Box(Periodic(5.0), Open())
    @test ndims(strip) == 2
    @test (is_periodic(strip, 1), is_periodic(strip, 2)) === (true, false)
    @test !is_all_periodic(strip) && !is_cubic(strip) && volume(strip) === Inf
    @test sprint(show, strip) == "Box(Periodic(5.0), Open())"
end

@testset "Box dimension and axis bounds errors" begin
    for bad_dim in (-1, 0, 4, 5, Int128(10)^20)
        @test_throws ArgumentError Box(Periodic(4.0); dim = bad_dim)
        @test_throws ArgumentError Box(Open(); dim = bad_dim)
    end
    @test_throws MethodError Box(5, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    for d in 1:3
        b = Box(Periodic(4.0); dim = d)
        @test_throws ArgumentError box_length(b, 0)
        @test_throws ArgumentError box_length(b, d + 1)
        @test_throws ArgumentError box_length(b, Int128(10)^20)
        @test_throws ArgumentError is_periodic(b, 0)
        @test_throws ArgumentError is_periodic(b, d + 1)
        @test_throws ArgumentError is_periodic(b, Int128(10)^20)
    end

    # Open-axis sum_pair_squared_distances! stays exact and non-negative for shifted clouds
    b_open = Box(Open(); dim = 2)
    x = [1.0e8 + 0.0 1.0e8 + 1.0 1.0e8 + 3.0; -1.0e8 + 0.0 -1.0e8 + 2.0 -1.0e8 + 2.0]
    buf = zeros(3)
    s2 = sum_pair_squared_distances!(buf, x, 3, b_open)
    # Pairwise squared distances: (1^2+2^2) + (3^2+2^2) + (2^2+0^2) = 5 + 13 + 4 = 22
    @test isapprox(s2, 22.0; rtol = 1.0e-12, atol = 1.0e-12)
end

@testset "parameter_hash for Box" begin
    h0 = UInt64(0)
    b_c2 = Box(Periodic(4.0); dim = 2)
    @test parameter_hash(b_c2, h0) === parameter_hash(Box(Periodic(4.0), Periodic(4.0)), h0)
    @test parameter_hash(b_c2, h0) != parameter_hash(b_c2, UInt64(1))
    distinct = (
        Box(Periodic(4.0); dim = 1),
        Box(Periodic(4.0); dim = 2),
        Box(Periodic(4.0); dim = 3),
        Box(Periodic(6.0); dim = 2),
        Box(Periodic(4.0), Periodic(6.0)),
        Box(Periodic(6.0), Periodic(4.0)),
        Box(Periodic(4.0), Open()),
        Box(Open(), Periodic(4.0)),
        Box(Open(); dim = 2),
        Box(Open(); dim = 3),
    )
    hashes = [parameter_hash(b, h0) for b in distinct]
    @test length(unique(hashes)) == length(distinct)
end

@testset "Open, mixed, and arbitrary-dimension geometry primitives" begin
    # Open-axis levy_bridge! keeps the fixed endpoint bit-identical even across large scale gaps
    b_mix = Box(Periodic(8.0), Open())
    bridge = zeros(2, 5)
    bridge[:, 1] .= (1.0, 1.0e16)
    bridge[:, 5] .= (-1.0, 1.0)
    levy_bridge!(Xoshiro(7), bridge, b_mix, 0.1, 0.5)
    @test bridge[2, 5] === 1.0
    @test -4.0 <= bridge[1, 5] < 4.0

    # Open-axis torus_log_propagator reduces to the single-image Gaussian weight
    b_open = Box(Open(); dim = 2)
    @test torus_log_propagator([1.5, -2.0], [0.5, 1.0], b_open, 0.5, 0.5) ≈ -(1.0^2 + 3.0^2) / (4 * 0.5 * 0.5)

    # Scalar-L overloads handle arbitrary dimensions and report DimensionMismatch on axis mismatch
    x4 = [0.0 1.0 2.0; 0.0 0.5 -0.5; 1.0 1.0 1.0; -1.0 0.0 1.0]
    @test isfinite(sum_pair_squared_distances!(zeros(3), x4, 3, 10.0, 4))
    @test isfinite(torus_log_propagator([0.1, 0.2, 0.3, 0.4], [0.0, 0.0, 0.0, 0.0], 10.0, 0.5, 0.5))
    @test_throws DimensionMismatch torus_log_propagator(zeros(4), zeros(5), 10.0, 0.5, 0.5)
end

@testset "System cell accessor, open-axis confinement, and system_facts parity" begin
    for d in 1:3
        b = Box(Periodic(10.0); dim = d)
        s = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = b, seed = d)
        @test cell(s) === b
        @test ndims(cell(s)) == d
        @test size(positions(s), 1) == d
    end

    # Open and mixed cells without confinement along an open axis are refused identically
    # by System and system_facts.
    open_cells = (
        Box(Open()),
        Box(Open(); dim = 2),
        Box(Open(); dim = 3),
        Box(Periodic(10.0), Open()),
        Box(Periodic(10.0), Periodic(10.0), Open()),
        Box(Open(), Open(), Periodic(10.0)),
    )
    for b in open_cells
        for V in (NoPotential(), HarmonicTrap(0.0))
            err_sys = try
                System(V; N = 2, M = 6, β = 1.0, cell = b, seed = 1)
                nothing
            catch e
                e
            end
            err_facts = try
                system_facts(V; N = 2, M = 6, β = 1.0, cell = b, seed = 1)
                nothing
            catch e
                e
            end
            @test err_sys isa ArgumentError
            @test err_facts isa ArgumentError
            @test sprint(showerror, err_sys) == sprint(showerror, err_facts)
        end
    end

    # Accepted periodic, open, and mixed cells with a confining potential match between
    # System and system_facts.
    for b in (
            Box(Periodic(8.0); dim = 1),
            Box(Periodic(12.0); dim = 2),
            Box(Periodic(10.0); dim = 3),
            Box(Periodic(10.0), Periodic(8.0)),
            Box(Periodic(10.0), Periodic(12.0), Periodic(8.0)),
            open_cells...,
        )
        s = System(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = b, seed = 7)
        f = system_facts(HarmonicTrap(1.0); N = 2, M = 6, β = 1.0, cell = b, seed = 7)
        @test cell(s) === b
        @test ThermodynamicEnergy(s) isa ThermodynamicEnergy
        @test ThermodynamicEnergy(f) isa ThermodynamicEnergy
    end
end
