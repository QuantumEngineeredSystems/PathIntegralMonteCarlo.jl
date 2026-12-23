using PathIntegralMonteCarlo, Test
using PathIntegralMonteCarlo: Solo, lane_for, lane_sum, once, share, barrier

# The order of `lane_sum` written out from its definition (docs/architecture/decisions/0136-lane-primitives.md):
# term t of T goes to partial sum mod1(t, V), V = 1 for T ≤ 4 and otherwise the power of two that
# holds T/4 terms, at most 64, added in increasing t; the V partial sums are halved:
# q[v] += q[v + k] for k = V/2, ..., 1.
function ordered_sum(terms::Vector{Float64})
    T = length(terms)
    T == 0 && return 0.0
    V = T <= 4 ? 1 : min(64, nextpow(2, cld(T, 4)))
    q = zeros(V)
    for t in 1:T
        v = mod1(t, V)
        q[v] += terms[t]
    end
    k = V ÷ 2
    while k >= 1
        for v in 1:k
            q[v] += q[v + k]
        end
        k ÷= 2
    end
    return q[1]
end

@testset "lane primitives on one thread" begin
    s = System(HarmonicTrap(1.0); N = 2, M = 8, β = 1.0, L = 8.0, seed = 5)
    ctx = Solo(s)
    # terms of very different size, so that another order of the additions changes the bits
    term(t) = sinpi(0.37t) * 10.0^(3 * (t % 5) - 6) + cospi(0.11t)
    for n in (0, 1, 2, 3, 4, 5, 8, 9, 17, 63, 64, 65, 100, 256, 257, 1000)
        terms = [term(t) for t in 1:n]
        @test lane_sum(t -> terms[t], ctx, n) === ordered_sum(terms)
        for m in (1, 3, 8)
            all_terms = [term(t) for t in 1:(m * n)]
            @test lane_sum(i -> k -> all_terms[(i - 1) * n + k], ctx, m, n) === ordered_sum(all_terms)
        end
        for hit in (1, n)
            n >= 1 || continue
            @test lane_sum(t -> t == hit ? -Inf : term(t), ctx, n) == -Inf
        end
    end

    visited = zeros(Int, 10)
    @test lane_for(ctx, 10) do i
        visited[i] += 1
    end === nothing
    @test visited == ones(Int, 10)

    @test once(() -> 3, ctx, 0) === 3
    @test once(() -> (1, 2.5), ctx, (0, 0.0)) === (1, 2.5)
    done = Ref(0)
    @test once(ctx) do
        done[] += 1
    end === nothing
    @test done[] == 1
    @test share(ctx, (1, 2.5)) === (1, 2.5)
    @test barrier(ctx) === nothing
end
