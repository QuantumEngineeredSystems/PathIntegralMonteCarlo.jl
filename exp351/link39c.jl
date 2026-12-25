include(joinpath(@__DIR__, "cases1d.jl"))
const P = PathIntegralMonteCarlo
c = build_case("hc2")
s = c.mk(5)
R = [1.0207085772150863 0.49847121320281307 -0.2525651603453367 0.21777382500702913; -3.0565849549195816 -3.6343852370187637 -3.4442237067065076 -3.129069856905983;;; 1.8167295441626763 2.0269631091069016 1.5274087931017073 1.8225122623832188; -2.9686219346106704 -3.229508647956213 -3.2610846840689973 -3.409811658974597]
s.r[:, :, 1:2] .= R
ctx = P.ec_context(s.interaction)
n = 100000
svals = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
for (α, dir) in ((1, 1.0),)
    ev = [P.pair_event_distance(s.interaction, s, 1, 2, α, dir, 2.0, s.rng, 1.0, ctx) for _ in 1:n]
    println("α=$α dir=$dir  S ", round.([count(>=(sv), ev) / n for sv in svals], digits = 4))
end
println("perm ", s.next[1:2], "  L=", s.L, " radius ", s.radius[1:2])
using PathIntegralMonteCarlo: ray_coords, min_image_inv, successor
L, invL = s.L, inv(s.L)
for j in 1:4
    p′, j′ = successor(s, 1, j); q′, _ = successor(s, 2, j)
    x0, r0 = ray_coords(s.r, j, 1, 2, 1, 1.0, L, invL, 2)
    x1, r1 = ray_coords(s.r, j′, p′, q′, 1, 1.0, L, invL, 2)
    dd = sum(d -> (min_image_inv(s.r[d, j′, p′] - s.r[d, j, 1], L, invL) - min_image_inv(s.r[d, j′, q′] - s.r[d, j, 2], L, invL))^2, 1:2)
    println("link $j  x0=$x0 r⊥0²=$r0   x1=$x1 r⊥1²=$r1  dd=$dd")
end
