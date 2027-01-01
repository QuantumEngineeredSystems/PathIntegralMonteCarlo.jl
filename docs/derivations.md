# Derivations

This note derives every formula the sampler relies on: the target distribution, the
acceptance probability of each move, the energy estimators and the contact propagator (its
table, τ derivative and validity range, §10), the canonical worm algorithm and its G-sector
estimators (§12), the grand-canonical worm and the compressibility (§12.8), the estimators
per particle in the grand-canonical ensemble (§12.9), the whole worldlines that the worm gains
and loses inside exchange cycles (§12.10), the winding number and the superfluid fractions
(§13 to §15), the error estimate (§16), the fourth-order actions (`TakahashiImada` §17 and
`Chin` §23), the pair propagators for 1D contact, hard rods, inverse-square and general
isotropic potentials (§18 to §20), non-reversible parallel tempering (§21), the Luttinger
parameter from zero modes (§22), side-by-side chains (§24), population annealing (§25),
multi-try and event-chain worldline moves (§26 and §27), checkerboard domain decomposition
and parallel permutations (§28 and §29), 3D Ewald sums for Coulomb and dipolar interactions
(§30), the density imaginary-time correlation function (§31), and the static structure factor
(§32). It starts from the thesis (arXiv:2406.03959, Ch. 4) and states where the code departs
from it. Every result names the test that validates it numerically.

## 1. Target distribution

The box is the torus [-L/2, L/2)^d of side L. There are N particles with M beads each, τ = β/M and
λ = ħ²/2m. A configuration X = (r, P) holds the bead positions r_{p,j} and the permutation
P, stored as `next`. The link leaving bead (p, j) ends at its successor s(p, j): bead
(p, j+1) for j < M, and bead (next[p], 1) for j = M.

The sampled weight is the discretised density matrix in the pair-product form (thesis,
sections "Path Integral Monte Carlo" and "Small-time propagator"):

    π(X) ∝ Π_{p,j} ρ_T(r_{p,j}, r_{s(p,j)}; τ) · Π_{p,j} exp(-τ V(r_{p,j})) · Π_{j} Π_{p<q} exp(u_{pq,j})

where

    ρ_T(x, y; t) = (4πλt)^{-d/2} Π_a Σ_n exp(-(Δ_a + nL)²/(4λt))

is the free propagator on the torus, with Δ the minimum-image difference of x and y and the
sum over the periodic images n of every coordinate. Its n = 0 term is the open-space
propagator ρ₀(x, y; t) = (4πλt)^{-d/2} exp(-|x - y|²/(4λt)). Further,

    u_{pq,j} = pair_action(U, |r|², |r′|², |r - r′|², τ, λ)

is ln(ρ_rel/ρ₀_rel) for the minimum-image relative displacements r and r′ of the pair's
link on slice j.

For bosons every permutation has weight +1, so P is sampled as a variable. Distinguishable
particles are sampled by leaving out `Permute`, which keeps P the identity.

**Periodic images.** ρ_T is the exact free propagator of the periodic box, and it obeys
the Chapman–Kolmogorov identity on the torus: integrating the product of the m links of a
segment over its interior beads gives ρ_T(x, y; mτ). For free particles π is therefore
exact at every M, and the partition function is the sum over the momenta 2πn/L.

The configuration stores wrapped positions only. Which image a link took is not part of
the state: it is summed over in the weight. For a link displacement Δ in one coordinate the
image next to the nearest one lies at L - |Δ| and carries the relative weight
exp(-L(L - 2|Δ|)/(4λτ)), about exp(-L²/(4λτ)) for a typical link (|Δ| of order √(λτ)). In a
box much larger than √(λτ) the sum reduces to its nearest term and ρ_T to the Gaussian of
the minimum-image distance; the code evaluates the other images only when they can change
the result in double precision (§3). When one time step can carry a particle half way
across the box, with probability erfc(L/(4√(λτ))) per link coordinate, the other images
contribute, and three places have to account for them:

- the moves, which draw every new link from the free walk in unwrapped coordinates and wrap
  afterwards, so that a wrapped link has the density ρ_T, images included (§3, §12);
- the weights of segments in the acceptance ratios, which are ρ_T(x, y; mτ) (§6, §12);
- the estimators that depend on the length of a link, which take its average over the
  images given the end points (§8, §9).

Quantities of one slice, such as the potential, the density and the pair distance
(`PairDistance`), are functions of the wrapped positions: the distance between two beads of
the same slice is their minimum-image distance on the torus, and no link enters it. They
need no image average.

A closed path can also wind around the box through many short links, and so can a segment
of several links between two fixed beads: every image n of ρ_T(x, y; mτ) is a different way
round the box, and for mτ of order L²/λ several of them carry weight. Using the nearest
image there instead would never propose a winding segment, and would bias the chain
against winding and long permutation cycles in a box comparable to the thermal wavelength.

**Pair action.** u is a function of the wrapped configuration, read from the four bead
positions of the pair's two links by `link_geometry`. For a primitive pair potential r and
r′ are the minimum-image separations of the pair on the two slices. For a pair propagator
they are the ends of one relative link, as derived below. No move or estimator assigns a
link an image, so the chain samples π with this u exactly at any time step. What the images
of the links decide is how close π comes to the density matrix of the torus, and that
depends on the kind of pair action.

- A primitive pair potential (`HarmonicInteraction`), u = -τ(U(r) + U(r′))/2, depends on the
  separations of single slices only. It is the primitive action of the periodic potential
  U(minimum image of r) and treats the pair exactly as the primitive action treats V: the
  image a link takes does not enter it. The exact finite-M reference is the transfer matrix
  with image-summed links and U of the minimum-image separation.
- An exact pair propagator (`is_exact_propagator`, such as `ContactInteraction`)
  is ρ_rel/ρ₀_rel of one path of the relative coordinate. For two particles p and q with
  minimum-image links Δ_p and Δ_q, the weight of one time step on the torus is, per
  coordinate,

      W = Σ_{n,m} ρ₀(Δ_p + nL) ρ₀(Δ_q + mL) R(x → x + D + (n - m)L),   D = Δ_p - Δ_q,

  with x an image of the separation on the first slice and R the relative factor with
  contact at every multiple of L. The terms with n = m move the centre of mass by a box
  length and share the relative link of the term n = m = 0. π keeps that relative link,
  of displacement D, and evaluates R against one image of contact: `link_geometry` keeps the
  end nearer to contact at its minimum image and reaches the other by D. In one dimension
  this is the image nearest the midpoint of the link, which minimises (x - c)(x′ - c) and
  so maximises the touching probability exp(-(x - c)(x′ - c)/σ) over the images c, with
  σ = 2λτ. In the common case D = r′ - r for the minimum images r, r′ of the separation on
  the two slices, and the link is (r, r′). They differ by a box length when the relative
  coordinate passes the antipode in a way the separations do not show, for instance when
  the particles move apart by more than L/2: then (r, r′) would be a link through contact
  of free weight exp(-(r′ - r)²/(4σ)), while the weight of the two links is that of D.

  Two kinds of terms are left out. (i) The terms n ≠ m. Relative to the term n = m = 0 the
  free weight of an image of one link is at most exp(-L(L - 2|Δ|)/(4λτ)), and that term has
  weight exp(-Δ²/(4λτ)) relative to a link of zero length, so the image weighs at most
  exp(-(L - |Δ|)²/(4λτ)) ≤ exp(-L²/(16λτ)) = exp(-L²/(8σ)) relative to a link of zero
  length; since 0 ≤ R ≤ 1 for a repulsive interaction, this bounds its effect on W. (ii) The
  other images of contact. For any image c other than the nearest, |μ - c| ≥ L/2 for the
  midpoint μ, so the probability that the relative link touches it is
  exp(-((μ - c)² - D²/4)/σ) ≤ exp(-(L² - D²)/(4σ)), and the relative link has free weight
  at most exp(-(Δ_p² + Δ_q²)/(4λτ)) ≤ exp(-D²/(4σ)): the product is at most exp(-L²/(4σ)).
  Per coordinate and link, the left-out weight is therefore below exp(-L²/(8σ)) relative to
  a link of zero length: e⁻⁸ = 3.4·10⁻⁴ at L = 8√σ, the box `System` requires of a pair
  propagator (§18), and 2·10⁻⁸ at L = 12√σ. For a finite range R < L/2 (`interaction_range`) the terms
  (ii) vanish and those of (i) need a link longer than L/2 - R.

  Keeping every term of (i) instead would replace the factor by Σ_k P_k R(x → x + D + kL),
  with P_k the probability under the free link weights, given the four end points, that
  n - m = k: exact for two particles up to (ii). It costs a pair action for every k with
  weight, and the τ-derivative of a logarithm of a sum, on every link the images reach.

In d ≥ 2 the nearer end is chosen by |r| against |r′|, the same rule in every coordinate.
Where |r| = |r′| and D differs from r′ - r the reading jumps, by at most the left-out
weight (ii), and not at all for a propagator of range below L/2, whose action is zero there.

**Validated by** `test/scenarios/free_bosons_periodic.jl` (free particles on a ring whose
links carry image weight, against the momentum sum) and
`test/scenarios/coarse_links_interacting.jl` (a harmonic pair and a stiff trap on rings with
coarse links, against the transfer matrix of π).

## 2. Metropolis–Hastings, the move mixture and tuning

A move proposes X → X′ with density T(X → X′) and accepts with

    A(X → X′) = min(1, π(X′) T(X′ → X) / (π(X) T(X → X′)))

as in the thesis, section "Markov Chain Monte Carlo"

which satisfies π(X) T(X → X′) A(X → X′) = π(X′) T(X′ → X) A(X′ → X).

When several proposal paths lead from X to the same X′ (as in `Permute`, §5), it is enough
that each path k is accepted with its own ratio π(X′) T_k̄(X′ → X)/(π(X) T_k(X → X′)),
where k̄ is the reverse path of k. Then detailed balance holds path by path, and so does
the sum over paths.

`measure!` picks move i with probability wᵢ/Σw, independently of X (`select_and_step!`),
where wᵢ is the `weight` the move was built with.
The kernel Σᵢ (wᵢ/Σw) Kᵢ is a mixture of kernels that each satisfy detailed balance with
respect to π, so it satisfies it too.

Any positive weights give the same stationary distribution, so they are chosen for
efficiency. `Displace` moves all M beads of a cycle, while `Reshape`, `Permute` and the worm
moves act on a window. The default sets give each window move max(1, M/2) attempts per
displacement. This rule is empirical (ADR 0048). The quantity measured is the cost

    cost = ⟨σ²⟩ S × (time per step),

where ⟨σ²⟩ is the mean over replicas of the squared error (`estimate`) of a chain of S steps,
for the energy and for the exchange fraction (`PermutationCycles`). Each configuration runs
192 replicas, each thermalised for 10⁵ steps with the weights under test and measured for
S = 2·10⁵ steps; the time per step is measured separately on one thread, the weights of one
system alternated, as the minimum over rounds. The gain of a weight is the cost at the
previous rule max(1, M/4) divided by its own, so a gain above one reaches a given error
sooner. Gains of every window move at weight M/2 and M, energy / exchange fraction, with
bootstrap errors that include the spread of two timings:

| system | set | M | M/2 | M |
|---|---|---|---|---|
| trap, N = 1, β = 1 | canonical | 10 | 0.96(1) / - | 0.89(1) / - |
| | | 40 | 0.99(3) / - | 0.99(2) / - |
| trap, harmonic pair, N = 2, β = 1 | canonical | 10 | 0.97(2) / 0.99(2) | 0.91(2) / 0.97(1) |
| | | 40 | 0.97(2) / 0.97(2) | 0.96(2) / 0.94(2) |
| free, N = 4, β = 1, L = 4 | canonical | 16 | 1.01(2) / 0.92(2) | 1.03(2) / 0.83(1) |
| trap, harmonic pair, N = 4, β = 4 | canonical | 16 | 1.08(2) / 1.09(2) | 1.09(2) / 1.11(2) |
| | | 64 | 0.97(4) / 0.99(4) | 1.01(4) / 1.02(4) |
| | worm | 16 | 1.06(2) / 1.09(2) | 1.15(2) / 1.21(3) |
| | | 64 | 1.05(3) / 1.03(3) | 1.09(2) / 1.06(2) |
| trap, harmonic pair, N = 24, β = 4 | worm | 16 | 1.27(3) / 1.29(3) | 1.61(4) / 1.65(5) |
| trap, contact, N = 8, β = 2 | canonical | 10 | 1.19(2) / 1.15(2) | 1.27(2) / 1.23(2) |
| | | 20 | 1.12(2) / 1.09(2) | 1.19(2) / 1.14(2) |
| | | 40 | 1.04(2) / 1.05(2) | 1.13(2) / 1.12(3) |
| | worm | 20 | 1.08(2) / 1.07(2) | 1.17(2) / 1.15(2) |
| | | 40 | 1.01(2) / 0.98(2) | 0.97(4) / 0.99(4) |
| square lattice, N = 16, β = 4, L = 8 | canonical | 25 | 1.17(2) / 1.14(3) | 1.25(2) / 1.26(3) |
| | | 50 | 1.09(5) / 1.07(5) | 1.23(3) / 1.19(4) |
| | | 100 | 1.08(2) / 1.10(3) | 1.09(2) / 1.12(2) |
| | worm | 25 | 1.18(2) / 1.20(3) | 1.28(3) / 1.33(3) |
| | | 50 | 1.12(3) / 1.14(3) | 1.18(2) / 1.23(3) |
| square lattice, N = 36, β = 4, L = 12 | worm | 25 | 1.29(3) / 1.27(3) | 1.38(3) / 1.37(3) |
| ring lattice, N = 16, β = 4, L = 10 | canonical | 50 | 1.09(2) / 1.07(3) | 1.15(2) / 1.13(2) |
| | worm | 50 | 1.17(2) / 1.05(3) | 1.23(2) / 1.14(2) |

The trap of one particle has no exchange. The lattices are `OpticalLattice(4.0, ·; scale =
0.5)` with `lattice_angles(1)` (square) and `lattice_angles(25)` (ring).

ADR 0048 reads the table. The cost in steps hardly depends on the weight above M/4, so the
gain is in the time per step: a displacement of a cycle costs 3 to 5 window moves where cycles
are long and every bead has neighbours. Where `Displace` carries the decorrelation, in the
small traps, heavier weights lose. M/2 gains on every lattice, contact gas and many-particle
trap and loses at most 8 %; M gains a further factor of up to 1.3 on many particles but loses
up to 17 % on the free gas. The rule is max(1, M/2). Separate weights per worm move trade one
observable for the other, so all window moves of the worm set share one weight.

The move sizes (the `Displace` step and the `Reshape` window) and the sector weight of
`OpenClose` (§12.4) adapt only inside `thermalise!`. In `measure!` they are fixed, so the measured chain is a homogeneous Markov chain
with the kernels below. `test/moves/moves.jl` checks that the sizes are frozen.

## 3. Free-particle bridge (`levy_bridge!`)

Given end points y₀ and y_m of m links, the free bridge density of the interior is

    B(y₁, …, y_{m-1} | y₀, y_m) = Π_{i=0}^{m-1} ρ₀(y_i, y_{i+1}; τ) / ρ₀(y₀, y_m; mτ)

It is normalised by the Chapman–Kolmogorov identity ∫ ρ₀(x, y; t) ρ₀(y, z; t′) dy =
ρ₀(x, z; t + t′).

The Lévy construction (thesis, section "Reshape update") samples this density one bead at
a time. With K
links left from y_{k-1} to y_m, so K = m - k + 1, the conditional of y_k is

    ρ₀(y_{k-1}, y_k; τ) ρ₀(y_k, y_m; (K-1)τ) / ρ₀(y_{k-1}, y_m; Kτ)

Its exponent in y_k is -|y_k - y_{k-1}|²/(4λτ) - |y_k - y_m|²/(4λ(K-1)τ). Completing the
square gives a Gaussian in each coordinate with

    precision  1/(2λτ) + 1/(2λ(K-1)τ) = K/(2λτ(K-1))  ⇒  variance 2λτ (K-1)/K
    mean       ((K-1) y_{k-1} + y_m)/K

This is the code's α = (K-1)/K, mean α y_{k-1} + (1-α) y_m and σ = √(2λτα). For a sampled
column i (point y_{i-1}), the code's `K = npoints - i + 1` equals m - (i-1) + 1 = K ✓.

The product of the conditionals telescopes: every ρ₀(y_k, y_m; (K-1)τ) cancels the
denominator of the next factor. What remains is B, so the construction samples B exactly.

On the torus the bridge between two beads is a mixture over the images of the end point
(§1): image n of coordinate a has probability exp(-(Δ_a + nL)²/(4λmτ)) / Σ_n′ exp(-(Δ_a +
n′L)²/(4λmτ)), independently for each coordinate because the Gaussian factorises, and given
the image the interior is the bridge B in unwrapped coordinates. The code draws the image
(`draw_image`), moves y_m to it, builds the bridge unwrapped and wraps afterwards. A
wrapped interior is reached from every unwrapped one that differs from it by box lengths,
and summing the unwrapped density over them turns each link factor ρ₀(τ) into ρ_T(τ). The
density of the proposal is then Π ρ_T(τ)/ρ_T(y₀, y_m; mτ), so with fixed end points the
kinetic part of π cancels in the acceptance exactly as for the open-space bridge, also
when single links reach across the box.

The image sum is evaluated relative to the nearest image as 1 + w. With
E = L(L - 2|Δ_a|)/(4λmτ) the nearest other image has relative weight exp(-E) and
w < 2.1 exp(-E). For E > 40 this is below 2⁻⁵³, so 1 + w is exactly 1 in double precision:
the other images cannot change the sum and could never be drawn, and the code evaluates
neither them nor a random number. A box much larger than the paths therefore runs the
nearest-image arithmetic unchanged.

Below E = 40 the images follow from two exponentials. Image n + 1 of Δ ± nL has the weight
of image n times exp(-cL(L ± 2Δ)) exp(-2ncL²), with c = 1/(4λmτ), so the first pair,
exp(-cL(L ± 2Δ)), and the product of its two members, exp(-2cL²), give every further image
by multiplication. For |Δ| ≤ L/2 every factor is at most one, so nothing overflows, and a
factor that underflows belongs to an image that cannot change 1 + w. The ratio between
successive images is itself a running product, so the roundings accumulate twice over and
image n carries a relative error of order n²·2⁻⁵³ (measured: about 0.17 n² units in the last
place), where the exponential of each term had one of order (exponent)·2⁻⁵³. The weight of
image n falls as exp(-cL²n²) at least, so the error of the sum stays at a few units in the
last place; the sum stops after at most 64 images. The segment weight `torus_log_propagator` multiplies the factors 1 + w of its
coordinates and takes one logarithm, none when every factor is one. Against the image sum in
BigFloat it agrees to 8 units in the last place from cL² = 0.01, the smallest spread the
64 images cover, to cL² = 10⁴ and across the crossover at E = 40
(`test/system/torus_propagator.jl`).

The 64 images cover a segment of m links when cL² = L²/(4λmτ) ≥ 40/64², the spread at which
image 64 has relative weight e⁻⁴⁰. The windows of `Reshape`, `Permute` and `Swap` and the gap
of the worm span at most M - 1 links, and the closed loop that starts each worldline spans M,
so no image sum reaches beyond t = β. `System` therefore requires (64 L)² ≥ 160 λβ, that is
L ≥ 0.198 √(λβ), about 1/18 of the thermal wavelength, and every image sum of an admitted box
is complete. A cut-off that grows with t instead would need √(37/cL²) images, and the
rounding of the recurrence grows with their number: 36 units in the last place at
cL² = 10⁻³ and 268 at 10⁻⁴ (ADR 0038). A box much smaller than the thermal wavelength is
the regime of the momentum form of the sum, which no run uses.

The ring-lattice runs of the thesis (Ch. 5: N = 20, M = 200, β = 5, λ = 1/π², L = 8 for the
lattice of norm 25 and L = 10 for norm 65) do evaluate the image sum, because `Reshape`
tunes its window to between 49 and 171 links there. The probability that a bridge
coordinate takes another image stays below 10⁻¹¹, and runs with and without the image sum
agree within the statistical error (#54). Neither box is a multiple of the lattice period,
and `System` rejects both (ADR 0023).

The marginals of B follow from the Brownian bridge. Bead k has mean
y₀ + (k/m)(y_m - y₀), and two beads k ≤ l have covariance 2λτ k(m-l)/m per coordinate.

**Validated by** `test/moves/detailed_balance.jl` ("Lévy bridge samples the free bridge"),
which compares the sampled means and the full covariance matrix with these formulas.

## 4. `Displace`

**Proposal.**
1. Pick a particle uniformly, so its permutation cycle C is chosen with probability |C|/N.
2. Draw δ uniformly from [-Δ, Δ]^d with Δ ≤ L/2.
3. Translate every bead of C by δ, then wrap.

The reverse move picks a particle of the same cycle, with probability |C|/N because the
cycle structure is unchanged, and draws -δ with the same density (2Δ)^{-d}. With Δ ≤ L/2 the
map from δ to a torus translation is one-to-one except on a set of measure zero. Hence
T(X → X′) = T(X′ → X).

**Weight ratio.**
- *Kinetic part.* Every link of a bead in C ends in C, because a cycle is closed under
  `next`. Translating both ends by the same δ leaves every minimum-image displacement
  unchanged, since wrap(x + δ) - wrap(y + δ) ≡ x - y mod 2L. So the kinetic factor is
  unchanged.
- *Pair part.* Pairs with one particle in C and one outside change, and so do the
  potentials of the beads of C. In exact arithmetic every pair link with both particles in
  C is unchanged, for the same reason as the kinetic part. In floating point it is not: the
  shifted and wrapped positions reproduce each separation within C only up to a few units
  in the last place of L. For a smooth pair action that changes u by a rounding error. At a
  step of u it does not: at the hard core u goes from a finite value to -∞, and at the edge
  of a tabulated propagator it goes from its last table value to 0 (ADR 0017). The move
  therefore evaluates these links too, on the wrapped trial positions it will store.

So

    A = min(1, exp(-τ Σ_{p∈C,j} ΔV(r_{p,j}) + Σ_{p∈C, q∉C, j} Δu_{pq,j} + Σ_{p<q ∈ C, j} Δu_{pq,j}))

with Δu the trial action minus the cached one. The last sum is the term the thesis (section
"Center-of-mass update") sets to zero. It is a rounding error except where it crosses a
step, and there a -∞ term makes the proposal impossible. On acceptance the cache takes
exactly the trial values that entered A, so it stays equal, bit for bit, to the action of
the stored positions.

**In the G sector** (§12) `next` is still a bijection, so the cycle C of a particle is
defined as in Z, and the open worldline is part of one cycle. The weight of a G configuration
is the product of §1 over the present beads and links. A translation does not change which
beads and links are present, because the worm (head particle, head slice, gap) is
unchanged. The proposal is the same symmetric one, so

    A = min(1, exp(-τ Σ_{present beads of C} ΔV + Σ_{p∈C, q≠p, j: both links present} Δu_{pq,j}))

where the pairs within C are counted once.

The absent beads of the gap move with their worldline. They carry no weight, but their stored
positions and potentials stay consistent, so the bookkeeping of the cache is the same in both
sectors; the cached pair action of a pair with an absent link is held at zero, so a sum over
the cache that reads it (`cached_window_action`) adds an exact zero.

**Validated by** `test/moves/detailed_balance.jl` ("Displace" dominating the chain, alone and
beside the worm moves, against the exact finite-M energy, ⟨r₁₂²⟩ and P(G)); counting the
potential of the absent beads moves P(G) by 30σ, and the pair action of absent links
⟨r₁₂²⟩ by 6σ to 9σ. `test/moves/displace_cycle_steps.jl` tests the pairs within C; without
the last sum of A the move accepts configurations of zero weight.

## 5. `Reshape`

**Proposal.**
1. Pick p₀ uniformly from 1..N, j₀ from 1..M and m from 2..m̄, where
   m̄ = clamp(slices, 2, M - 1).
2. The window holds the chain beads b_i = (p₀, j₀ + i) for i = 0..m, following `next`
   across slice M.
3. Resample the interior b_1..b_{m-1} from B(· | r_{b₀}, r_{b_m}) (§3), keeping the ends.

Because m ≤ M - 1, the m + 1 beads of the window lie on distinct slices. A pair link
therefore never joins two window beads, and no bead is counted twice.

The reverse move uses the same (p₀, j₀, m), since the permutation is unchanged, and
resamples the old interior. Both selection probabilities are 1/(N M (m̄ - 1)), so

    T(X → X′)/T(X′ → X) = Π ρ₀(new links)/Π ρ₀(old links)

because the normaliser ρ₀(r_{b₀}, r_{b_m}; mτ) is common to both. The ratio π(X′)/π(X)
contains the same kinetic ratio, which cancels. What remains is

    A = min(1, exp(-τ Σ_{interior} ΔV + Σ_{i, q ≠ p(b_i)} Δu))

as in the thesis (section "Reshape update").

The pair sum runs over the m window links against every other particle's link on the same
slice. The particle carrying a window link is skipped, because a particle has no pair link
with itself.

**In the G sector** a window is reshaped only if its m links are all present
(`window_present`); otherwise the move does nothing. The weight of a G configuration is the
product of §1 over the present beads and links, so for such a window the ratio above is
unchanged. The move does not change the worm, so the same windows are refused in X and X′
and the selection probabilities still cancel.

Other window choices could produce the same X′: a window whose interior includes all the
changed beads, with the extra beads resampled onto their old positions. That event has
probability zero, so the reverse path is unique almost surely.

**Validated by** `test/moves/detailed_balance.jl` ("Reshape", with `Reshape` alone, which is
ergodic for one particle, against the exact finite-M energy of the trapped particle).

## 6. `Permute`

**Proposal.**
1. Pick n₁ uniformly and j₀ uniformly. The window is m = clamp(slices, 2, M - 1) links,
   not random.
2. For every particle k, let x_k be bead (k, j₀) and E_k the bead m links further along k's
   chain (`chain_end`). Weight
   w(n₁, k) = ρ₀(x_{n₁}, E_k; mτ) ρ₀(x_k, E_{n₁}; mτ), and Σ(n₁; X) = Σ_k w(n₁, k).
   Here and below a propagator over the m links of a window is the torus propagator ρ_T of
   §1 (`free_log_propagator`), the normalisation of the bridge of §3.
3. Pick n₂ with probability w(n₁, n₂)/Σ(n₁; X). If n₂ = n₁, the attempt counts as rejected.
4. Regrow chain n₁'s interior as a bridge from x_{n₁} to E_{n₂}, and chain n₂'s interior
   from x_{n₂} to E_{n₁}.
5. Exchange the tails beyond the end beads (`exchange_tails!`), so that chain n₁ continues
   along n₂'s old tail and vice versa.

**Forward density** along the path (n₁ picks n₂):

    T = (1/N)(1/M) · w(n₁, n₂)/Σ(n₁; X)
        · Π_{A′} ρ₀ / ρ₀(x_{n₁}, E_{n₂}; mτ) · Π_{B′} ρ₀ / ρ₀(x_{n₂}, E_{n₁}; mτ)
      = Π_{A′∪B′} ρ₀ / (N M Σ(n₁; X))

The two bridge normalisers are exactly the factors of w(n₁, n₂), so they cancel. Dropping
the normalisation (4πλmτ)^{-d/2} from w, as the code does, multiplies every w by the same
constant and leaves w/Σ unchanged.

**Reverse path.** From X′ the reverse path is again n₁ picking n₂. The start beads x_k
are unchanged, and in X′ chains n₁ and n₂ end at E′_{n₁} = E_{n₂} and E′_{n₂} = E_{n₁}.
No other end bead changes: the bead E_k of a chain k ∉ {n₁, n₂} lies on slice j₀ + m, which
is outside both windows' interiors. Regrowing onto the old ends restores X, so

    T(X′ → X) = Π_{A∪B} ρ₀ / (N M Σ(n₁; X′))

**Acceptance.**

    A = min(1, Σ(n₁; X)/Σ(n₁; X′) · exp(-τ ΔΣV + ΔΣu))

The code evaluates Σ(n₁; X′) by substituting E_{n₂} for E_{n₁} and E_{n₁} for E_{n₂} in
the forward weights (the `Ek` line). The pair change includes the link of chain n₁ against
chain n₂, in which both ends move.

The other path, n₂ picking n₁, reaches the same X′. It is its own reverse path with its own
ratio Σ(n₂; X)/Σ(n₂; X′), so §2 covers it.

**Departure from the thesis.** The thesis (section "Permutation update") samples n₂ with
these weights but states the acceptance as min(1, e^{τΔS}), the same as `Reshape`. That
omits Σ(n₁; X)/Σ(n₁; X′). The factor is not one in general, because the end beads of n₁
and n₂ trade places. Without it the exchange probability is biased. The code includes it.

**Validated by** `test/moves/detailed_balance_permute.jl` (with `Permute` at 80 % weight on two
bosons in the trap, with and without a harmonic pair interaction, against the exact
finite-M exchange probability and energy).

### 6.1 Partners within a cutoff

The sums over all N particles make an attempt cost O(N), although ρ₀(x_{n₁}, E_k; mτ) falls
off as exp(-d²/(4λmτ)). The proposal is therefore restricted to the partners

    C(n₁; X) = {k : d_T(x_{n₁}, E_k) ≤ R},    R = c √(2λmτ),

with d_T the distance on the torus and c the keyword `cutoff` of the move (6 by default,
where the dropped ρ₀(x_{n₁}, E_k; mτ) are below e^{-18} of its maximum).

**Proposal.** Steps 2 and 3 of §6 with k ∈ C(n₁; X) only:
Σ_C(n₁; X) = Σ_{k ∈ C(n₁; X)} w(n₁, k), and n₂ is drawn with probability w(n₁, n₂)/Σ_C(n₁; X).
The second factor of w, ρ₀(x_k, E_{n₁}; mτ), is not truncated. An attempt with n₁ ∉ C(n₁; X),
that is d_T(x_{n₁}, E_{n₁}) > R, is rejected before n₂ is drawn.

**The exchange maps the set onto itself.** The beads x_{n₁} and E_k do not move; only the
chains that end on E_{n₁} and E_{n₂} trade places, E′_{n₁} = E_{n₂} and E′_{n₂} = E_{n₁}
(§6). Hence

- k ∉ {n₁, n₂}: E′_k = E_k, so k ∈ C(n₁; X′) exactly when k ∈ C(n₁; X);
- n₁ ∈ C(n₁; X′) because d_T(x_{n₁}, E_{n₂}) ≤ R, which holds since n₂ ∈ C(n₁; X);
- n₂ ∈ C(n₁; X′) because d_T(x_{n₁}, E_{n₁}) ≤ R, which is the condition n₁ ∈ C(n₁; X)
  imposed above.

So C(n₁; X′) = C(n₁; X) as a set of labels, the reverse path (n₁ picking n₂ from X′) exists
for every proposed exchange, and it also passes the condition n₁ ∈ C(n₁; X′).

**Densities.** As in §6 with Σ_C in place of Σ:

    T(X → X′) = Π_{A′∪B′} ρ₀ / (N M Σ_C(n₁; X)),    T(X′ → X) = Π_{A∪B} ρ₀ / (N M Σ_C(n₁; X′)),

with Σ_C(n₁; X′) = Σ_{k ∈ C} ρ₀(x_{n₁}, E′_k; mτ) ρ₀(x_k, E_{n₂}; mτ) over the same set
(`permute_reverse_weights!`).

**Acceptance.**

    A = min(1, Σ_C(n₁; X)/Σ_C(n₁; X′) · exp(-τ ΔΣV + ΔΣu))

A configuration with d_T(x_{n₁}, E_{n₁}) > R is neither left nor entered through the pair
(n₁, j₀): it is not left because the attempt is rejected, and it is not entered because the
proposal that would create it starts from a configuration in which the chosen partner ends
on that bead, at a distance above R, so that it is not in the set. Detailed balance therefore
holds pair by pair for every c > 0. The truncation is a change of the proposal, not of the
target; c sets the cost and the acceptance, not the result.

The set is defined by d_T alone, so it is the same whether it is found through the cell list
or by a scan of the distances of the slice, and a c for which R covers the box gives §6.

**Validated by** `test/moves/detailed_balance_permute.jl` at c = 1 on two bosons, and by
`test/system/cell_list_swap_and_obs.jl`: ideal bosons in a trap with an
interaction of zero strength and finite range, which turns the cell list on, `Permute`
dominating the chain, at c = 1.5 where the propagators dropped at the edge of the set are e^{-9/8}
of their maximum, against the exact finite-M energy and cycle fractions. Without the rejection
of n₁ ∉ C the energy is off by tens of standard errors in that test.

## 7. Pair pruning is exact

A pair term is skipped only when the triangle inequality on the torus bounds the start of
every link of the pair beyond the interaction range R. Under the `interaction_range`
contract such a term is exactly zero (ADR 0004). The sums are therefore unchanged bit for
bit.

Two members p and q of a cycle that `Displace` shifts (§4) keep their separations up to the
rounding of the shift: for a shift of at most s per coordinate, `wrap(x + δ, L)` moves each
coordinate by at most 1.5 units in the last place of L + s away from x + δ (half a unit for
x + δ, half for the subtracted period, after which the difference is exact, half for the
period added back), so the distance of two shifted beads changes by at most 3√d of them. The
move skips the pair when the bounds place it beyond R plus 4√d units in the last place of
L + s, a bound that holds for every step, also one above L/2 before tuning clamps it. Every link of the pair then starts beyond R before and after the shift, so
the trial action and the cached one are both exactly zero.

A pair sum also stops at its first term of `-Inf` (a hard-core overlap, or a link the pair
propagator gives zero weight). The proposal then has π(X′) = 0 whatever the remaining terms
are, so it is rejected exactly as with the full sum, and the Metropolis test still draws its
random number, which keeps the random-draw order (ADR 0033).

**Validated by** `test/moves/pruning.jl` (identical chains with and without pruning) and
`test/moves/moves.jl` ("Hard core is never violated", a dense gas with the largest hard core
the contact interaction accepts, canonical and worm moves).

## 8. Thermodynamic energy (`ThermodynamicEnergy`)

The partition function at fixed M is Z = ∫ dX π(X). Its logarithm has the τ dependence

    ln π = -(dNM/2) ln(4πλτ) + Σ_links Σ_a ln Σ_n exp(-(Δ_a + nL)²/(4λτ)) - τ Σ_{p,j} V + Σ_{j,p<q} u(τ)

The τ derivative of a link term is the average of (Δ_a + nL)²/(4λτ²) over the images,

    ⟨(Δ_a + nL)²⟩ = Σ_n (Δ_a + nL)² exp(-(Δ_a + nL)²/(4λτ)) / Σ_n exp(-(Δ_a + nL)²/(4λτ)),

the squared length of the link given its wrapped end points. With E = -∂ ln Z/∂β and
∂/∂β = (1/M) ∂/∂τ at fixed M:

    E = ⟨ dN/(2τ) - Σ_links Σ_a ⟨(Δ_a + nL)²⟩/(4λτ²M) + ΣV/M - Σ ∂_τ u / M ⟩

This is the docstring of `ThermodynamicEnergy` and `thermodynamic_energy`; the first value
of `link_image_moments` is Σ_a ⟨(Δ_a + nL)²⟩ and reduces to the squared minimum-image
distance when the other images have no weight (§3). The minimum-image distance alone would
overestimate the energy, because the longer images of a link are left out: for one free
particle on a ring with L = 2, β = 1 and M = 16 it gives 0.07175 against the exact 0.06997.
`pair_action_derivative` is ∂_τ u at fixed positions.

For `HarmonicInteraction`, u = -τ(U(r) + U(r′))/2 with U = κr²/2, so ∂_τ u = -(κ/2)(rr + rr′)/2,
as in the code.

**Validated by** every scenario test (exact finite-M energies); the image average by
`test/scenarios/free_bosons_periodic.jl` ("Links that reach across the box").

## 9. Virial energy (`VirialEnergy`)

Let S = -ln π with a primitive pair potential if there is one. Take the identity

    Σ_{p,j} ∫ ∂/∂r_{p,j} · (r_{p,j} e^{-S}) dX = 0

over the box. It holds when the density vanishes at the faces of the box; otherwise the
integral is the boundary term L n(±L/2) of each face, which enters the energy divided by 2τ.
A confining potential (`is_confining`) is necessary for this and not sufficient: the cloud
must also be narrow against the box. `VirialEnergy` therefore requires a confining
potential and a half side L/2 of at least six single-particle cloud sizes (`cloud_size`),
where a Gaussian cloud has fallen to exp(-18) of its central density. For one particle with
k = 10, β = 2, M = 4 in a box of L = 1.6, 2.5 cloud sizes, the estimator without this
condition reads 0.421 against an exact 0.7045, and the boundary term accounts for it. It gives
dNM = ⟨Σ r·∇S⟩.

The kinetic part of S is Σ_links f(D), with f(D) = -Σ_a ln Σ_n exp(-(D_a + nL)²/(4λτ)) for
the coordinate difference D of the two end points (§1). Every bead is the end of two links,
so Σ r·∇ of the kinetic part is Σ_links D·∇f(D), and

    D_a ∂f/∂D_a = D_a ⟨D_a + nL⟩ / (2λτ),

with ⟨·⟩ the image average of §8. The density vanishes at the faces, so a link with weight
has D equal to its minimum-image difference Δ. For the potential, r·∇V, and for the pair,
translation invariance turns r_p·∇_p U + r_q·∇_q U into r_pq·∇U(r_pq), with r_pq the
minimum-image separation when the beads stay within L/4 of the centre of the trap. Hence

    dNM = ⟨ Σ_links Σ_a Δ_a⟨Δ_a + nL⟩/(2λτ) ⟩ + τ⟨Σ_{p,j} r·∇V⟩ + τ⟨Σ_{j,p<q} r_pq·∇U⟩.

The kinetic term of §8 contains ⟨(Δ_a + nL)²⟩ = Δ_a⟨Δ_a + nL⟩ + X_a, with the excess

    X_a = ⟨nL (Δ_a + nL)⟩ = ⟨(Δ_a + nL)²⟩ - Δ_a⟨Δ_a + nL⟩.

Substituting the identity for the first part into §8 cancels dN/(2τ) and gives

    E = ⟨ (1/M) Σ_{p,j} [V + r·∇V/2] + (1/M) Σ_{j,p<q} [U + r·∇U/2] - Σ_links Σ_a X_a/(4λτ²M) ⟩

The excess is zero when a link has no weight in another image, and the estimator is then
the familiar one without a kinetic term. When one time step can carry a particle across the
box it is not: the images n ≠ 0 add to the squared length of the link and not to its virial
Δ·∇f, and leaving X out overestimates the energy (by 0.44 for one particle in the test
below, against an energy of 0.55). `link_image_moments` returns Σ_a X_a with the squared
length, and `virial_energy` evaluates it only when an image of some link can contribute,
the rule of §8, so in a large box the estimator is unchanged bit for bit.

This is exact at finite M for the primitive action. Permutations do not change it, because
every link enters in the same way for any `next`. For a primitive pair potential,
`pair_virial(U, rr)` returns U + r·∇U/2; for κr²/2 that is κr².

An exact pair propagator contributes per relative link instead. Let
`u = ln(ρ_rel/ρ₀_rel)`. Its endpoint-scale derivative is
`(r·∇ᵣ + r′·∇ᵣ′)u`. The scale derivative of the pair part of S is its negative, so
substituting it into the same integration-by-parts identity gives the link contribution

    -∂τ u - (r·∇ᵣ + r′·∇ᵣ′)u/(2τ).

This depends on both endpoints and on the time step. It is exposed separately as
`pair_action_virial(U, rr, rr′, dd, τ, λ)`, rather than overloading the slice-local
`pair_virial(U, rr)`.

For the Lieb-Liniger action, endpoint scaling transforms its dimensionless variables as
`τ → τ/(scale)²` and `g → scale·g`. Thus the endpoint-scale derivative is
`-2τ ∂τu + g ∂g u`, and the link term reduces to `-g ∂g u/(2τ)`. With `w`, `q`, `h` and E
as defined in §18, and F = ρ_rel/ρ₀_rel, the code evaluates
`-g ∂g u/(2τ) = E w(q - 2wh)/(2τF)` without differencing.

For hard rods of length `a`, endpoint scaling corresponds to `τ → τ/(scale)²` and rod length
`a → a/scale`. The link term is `a ∂a u/(2τ)`. For a link on one side of the core,
`u = ln(1 - exp(-b))` with `b = (r-a)(r′-a)/σ`, so the contribution is
`-a(r+r′-2a)/(2τσ (exp(b)-1))`; it is zero for the point hard core `a = 0`.

**Validated by** the harmonic scenario tests, `test/scenarios/coarse_links_interacting.jl`
(coarse links on a ring, where the estimator without the image term reads 0.498 against the
exact 0.350), `test/system/interface.jl` (finite differences of `virial` and `pair_virial`),
and `test/system/coverage_stationarity_propagators.jl` (the exact finite-M energy for contact and hard-rod
propagators).

### 9.1 Centroid virial energy (`CentroidVirialEnergy`)

`VirialEnergy` scales every bead coordinate `r_{p,j}` around the origin, which requires a
confining potential whose density vanishes at the faces of the box. In a periodic box
(`NoPotential` or `OpticalLattice`), scaling `r_{p,j}` crosses the periodic boundary and
introduces a pressure/boundary term. The centroid virial estimator instead scales only the
internal fluctuations of each permutation cycle around its unwrapped Brownian-bridge centroid,
keeping the anchor bead and winding vector fixed.

Decompose the permutation `next` into its `K` disjoint cycles `C = 1, ..., K`, where cycle
`C` contains `l_C` particles and `L_C = l_C M` beads indexed sequentially `k = 0, ..., L_C - 1`.
Where no periodic image of any link has weight (a box of `L >= 8 sqrt(2 lambda tau)` makes this the typical case), each
cycle unwraps uniquely along its minimum-image links `Delta_m = min_image(r_{m+1} - r_m, L)`; the paragraph on links that another image can take below
removes the condition:

    R_0 = r_0,    R_k = R_0 + sum_{m=0}^{k-1} Delta_m,    R_{L_C} - R_0 = W_C L,

with integer winding vector `W_C in Z^d`. Change variables from `(r_0, ..., r_{L_C-1})` and
link images to the periodic anchor `r_0 in [-L/2, L/2)^d`, winding `W_C in Z^d`, and
unconstrained displacements `y_k = R_k - R_0 in R^d` (`k = 1, ..., L_C - 1`, `y_0 = 0`,
`y_{L_C} = W_C L`). The Jacobian is 1 and the domain of `(y_1, ..., y_{L_C-1})` is all of
`R^{d(L_C - 1)}`, so integration by parts has zero boundary terms even in a periodic box.

Subtract the straight-line winding drift to form the periodic bridge fluctuation
`u_k = y_k - (k / L_C) W_C L` (which satisfies `u_0 = u_{L_C} = 0`), its cycle centroid
`u_bar_C = (1 / L_C) sum_{k=0}^{L_C - 1} u_k`, and the bead deviation

    deltaR_k = u_k - u_bar_C.

Notice that `deltaR_k` is independent of `r_0` and cyclically invariant along the cycle
even when `W_C != 0`: shifting the starting bead adds a constant to `u_k` that cancels
in `u_k - u_bar_C`. Under the infinitesimal flow `R_k -> R_k + eps * deltaR_k`:

- `r_0 -> r_0 - eps * u_bar_C` (zero divergence on the periodic torus),
- `y_k -> y_k + eps * u_k` for `k = 1, ..., L_C - 1`, whose divergence is `d(L_C - 1)`.
- For every link `m = 0, ..., L_C - 1`, `deltaR_{m+1} - deltaR_m = u_{m+1} - u_m`, so the
  kinetic derivative is

      sum_{k=0}^{L_C - 1} deltaR_k . grad_{R_k} S_{kin, C}
          = (1 / 2 lambda tau) [ sum_{m=0}^{L_C - 1} (R_{m+1} - R_m)^2 - |W_C L|^2 / L_C ],

  because the cross term `(W_C L / L_C) . sum_m (u_{m+1} - u_m) = 0`.

Summing over all `K` cycles (`sum_C L_C = N M`) and substituting into `ThermodynamicEnergy`
(§8) cancels `dN/(2 tau) - sum |Delta|^2 / (4 lambda tau^2 M)` completely and yields

    E = < dK / (2 beta) - sum_{C=1}^K |W_C L|^2 / (4 lambda beta^2 l_C)
          + (1/M) sum_{p,j} [V(r_{p,j}) + deltaR_{p,j} . grad V(r_{p,j}) / 2]
          + (1/M) sum_{j, p<q} [U(r_{pq,j}) + (deltaR_{p,j} - deltaR_{q,j}) . grad U(r_{pq,j}) / 2] >.

Because the kinetic term depends only on `K` and `W_C`, the `O(M)` kinetic variance of
`ThermodynamicEnergy` is eliminated. Under `TakahashiImada` (§17), replacing `x` by
`deltaR` in the scaling derivative gives the bead term
`V + (tau^2 lambda / 4)|grad V|^2 + deltaR . grad V / 2 + (tau^2 lambda / 12) deltaR . H_V grad V`,
and with coupled pair forces the slice term
`(tau^2 lambda / 12) [3 sum_p |F_p|^2 + sum_p deltaR_p . H_V(x_p) F_p + sum_{p<q} (deltaR_p - deltaR_q) . H_U(r_pq) (F_p - F_q)]`,
where for a radial pair potential `U(r)` with `g_1 = U'(r)/r = pair_gradient` and
`g_2 = U''(r) = pair_hessian`,
`DeltaR . H_U(r) DeltaF = g_1 (DeltaR . DeltaF) + (g_2 - g_1) (DeltaR . r)(DeltaF . r) / r^2`.

**Links that another image can take.** The change of variables above integrates over unconstrained links `Delta_m` in `R^d` with the single Gaussian
`g(Delta_m) = exp(-|Delta_m|^2 / 4 lambda tau)` of each link, the periodic positions `r_k = R_k mod L` entering only through the potential and the pair terms, which are periodic and
continuous in `y` (the external potential, and a primitive pair potential or an interaction that vanishes continuously at its cutoff `rmax < L/2`). The energy per unwrapped path `y`,

    f(y) = d K / (2 beta) - sum_C |W_C L|^2 / (4 lambda beta^2 l_C) + (1/M) sum [V + deltaR . grad V / 2 + ...] ,

with `W_C L = sum_m Delta_m` over the cycle, has the mean `<f(y)> = E` exactly, in a box of any size. The weight on the torus is the sum over the images, `rho_T(Delta) = sum_n g(Delta + n L)`,
so a stored configuration `x` is the wrapped image of a path `y` that it does not determine: `y` has the links `Delta_m^min + n_m L`, with the `n_m` independent
of each other given `x` and distributed by `g(Delta_m^min + n L)`. Three estimators differ in what they do with the `n_m`.

1. *Minimum-image winding* (`n_m = 0`): `f(y^min)` is `f(y)` when no link of `y` is longer than `L/2` and misassigns the winding when one is.
   For one free particle `E = d/(2 beta) - <|W|^2> L^2 / (4 lambda beta^2)` with `W` the true winding, so no term of the winding is missing, and the bias is `(L^2 / 4 lambda beta^2) <|W|^2 - |W^min|^2>`, computed by sampling `y` from the covering space
   (a winding with its Gaussian weight, a Brownian bridge round it). A path with a link beyond `L/2` mostly has its winding reduced by the wrapping, so the bias is positive:
   at `L = 8 sqrt(2 lambda tau)` and `d = 3`, `+1.02e-3 +- 0.06e-3` (`M = 10`, `E = 1.55`), `+0.80e-3 +- 0.05e-3` (`M = 20`), `+0.11e-3 +- 0.02e-3` at `9 sqrt(2 lambda tau)` and `+0.01e-3 +- 0.01e-3` at `10 sqrt(2 lambda tau)`. It falls as `exp(-L^2 / 16 lambda tau)`.
2. *Conditional expectation* (`CentroidVirialEnergy`): `f` is linear in the links, through `deltaR_k` and the winding drift, except for `|W_C L|^2`, so `<f(y) | x>` is `f` at the mean links
   `Delta_m^min + L <n_m>`, with the variance of the images added to the squared winding:

       <|W_C L|^2 | x> = |sum_m (Delta_m^min + L <n_m>)|^2 + L^2 sum_m Var(n_m) .

   The moments are those of `image_link`, per coordinate: closed forms of the weights of `n = +-1` where `c L^2 >= 20` (`c = 1/(4 lambda tau)`), where the weight of every other image is below `2^-53`, and the sum over
   images of `image_moments` below. A link shorter than the radius `vanish_radius(L, c)` has no image of weight above `2^-53` and is taken at its minimum image, which makes the estimator the one of the first item, bit for bit, where no link is longer.
   The windowed variant is bilinear in the links, `(R_{j+W} - R_j) . (R_{j+1} - R_j)`, in which the link from `R_j` to `R_{j+1}` is the first link of the window, so its mean adds the variance of that one link. The estimator is unbiased wherever `<f(y)> = E` is, because
   `<<f(y) | x>> = <f(y)>`.
3. *Derivative of the weight* (`E_ref` of §34, the centroid flow of the image-summed weight): the flow `y -> y + (s - 1) deltaR(y^min)` is discontinuous where a link reaches `L/2`, so the integration by parts has a boundary term
   and `<E_ref> != E`. For one free particle `<E_ref - f(y^min)>` is `-0.047` at `L = 8 sqrt(2 lambda tau)` (`N = 1`), so `E_ref` is not an unbiased energy there; where no image weighs, `E_ref = f(y^min) = <f(y) | x>`.

For exact pair propagators the pair weight of a link reads the relative displacement of the two particles at their minimum-image links (`relative_displacement`), which jumps by `L` where a link of a particle in range of
another reaches `L/2`. The weight is then discontinuous in `y` there, and the integration by parts has a boundary term, suppressed like the weight of a link at `L/2` (`exp(-L^2/16 lambda tau)` per coordinate) times the fraction of pairs in range. The box of
a system with a pair propagator is at least `8 sqrt(2 lambda tau)` (`System`). The size of that boundary term is measured, not derived: the centroid virial minus the thermodynamic energy on the same chain
(the thermodynamic estimator differentiates the weight at fixed positions, so it has no such term) for a two-dimensional soft Gaussian core as `PairPotentialInteraction` with shifted force, `M = 8`, `beta = 1`, `L = 8 sqrt(2 lambda tau)`,
over 24 independent chains each: `(+0.28 +- 0.84)e-4` of the energy at `N = 2` (`5.3e9` samples), `(-0.06 +- 1.3)e-4` at `N = 4` (`1.8e9` samples), consistent with zero, with a two-standard-error bound below half of the `7e-4` that the minimum-image winding costs a free particle at that box
(item 1); the same for the primitive form of the pair potential at five link widths, `N = 3`, `(+0.14 +- 0.78)e-4`. A bias of the pair propagator from this boundary term above `3e-4` of the energy is excluded at two standard errors in these cells.
The boundary term is bounded by these measurements and not shown to vanish: it is below `3e-4` of the energy in the cells above, and nothing is claimed beyond them.

A primitive pair potential that does not vanish before `L/2` has the same discontinuity under an action with coupled pair forces (`TakahashiImada`, and `Chin` where the estimator admits it): the squared total force `|F_p|^2` on a particle jumps where a pair separation crosses `L/2`.
The boundary term is measured, for `HarmonicInteraction` (no cutoff) with `TakahashiImada`, `M = 3`, `beta = 2`, `lambda = 1/2`, as the centroid virial minus the thermodynamic energy on the same chain (12 to 16 chains each), in units of the energy:

| action, `N`, `kappa`, box in link widths | centroid virial minus thermodynamic energy |
|---|---|
| `TakahashiImada`, 3, 1, 4 | `(+3.29 +- 0.02)e-3` |
| `TakahashiImada`, 3, 0.3, 4 | `(+0.80 +- 0.05)e-3` |
| `TakahashiImada`, 3, 0.3, 6 | `(+1.10 +- 0.03)e-3` |
| `TakahashiImada`, 2, 2, 8 | `(-0.9 +- 1.5)e-5` |
| `TakahashiImada`, 3, 2, 8 | `(-0.8 +- 1.6)e-5` |
| `TakahashiImada`, 4, 2, 8 | `(-0.6 +- 1.9)e-5` |
| `TakahashiImada`, 2, 1, 4 | `(-0.3 +- 2.8)e-5` |
| `TakahashiImada`, 2, 0.3, 4 | `(-6 +- 6)e-5` |
| `Primitive`, 4, 2, 8 | `(+2.1 +- 1.7)e-5` |
| `Primitive`, 3, 1, 4 | `(+2.3 +- 2.1)e-5` |
| `Primitive`, 4, 1, 4 | `(+2.8 +- 2.0)e-5` |
| `Primitive`, 3, 0.3, 4 | `(+2.6 +- 4.2)e-5` |
| `Primitive`, 4, 0.3, 4 | `(+6.2 +- 4.0)e-5` |
| `Primitive`, 4, 1, 4, 84 chains, `1.6e10` samples | `(+0.43 +- 0.57)e-5` |
| `Primitive`, 4, 2, 4, 85 chains, `1.6e10` samples | `(+0.07 +- 0.62)e-5` |
| `Primitive`, shifted-force `rmax < L/2` of the same `kappa = 1`, 4, 4, 42 chains, `6.6e9` samples (control) | `(+2.4 +- 2.9)e-5` |

Hence the estimator is exact, by the derivation, for `Primitive` with any primitive pair potential (the pair weight at the minimum image is continuous, its gradient jumps, and the centroid flow of a primitive action has no `|F|^2` term; measured at four link widths: the five first rows, all positive with a weighted mean of `+2.6e-5` at `2.6` standard errors, were a fluctuation, since the two strongest cases at sixteen times the statistics give `(+0.43 +- 0.57)e-5` and `(+0.07 +- 0.62)e-5`, chi-squared per chain 0.88 and 0.95, below `1.6e-5` at two standard errors; the per-configuration check at a pair separation of `0.485 L` and `0.495 L` agrees with the enumeration over the images to `1e-7`, the weight of the images beyond `n = +-1` that it leaves out), and for coupled pair forces with a pair potential that vanishes continuously below `L/2` (no pair crosses `L/2` in range).
In the remaining case, a periodic box with coupled pair forces and an interaction that does not vanish before `L/2`, the package admits `L >= 8 sqrt(2 lambda tau)`, where the measured difference is below `4e-5`, and refuses below it, whatever `N`.
(`N = 2` is clean at four link widths, as `|F_p|^2` is continuous there when the force on one particle is minus the force on the other; the grand canonical ensemble makes `N` a runtime value, so the rule does not use it.)
A trap in a box of `L = 200` is admitted all the same, being far above eight link widths.

**Shifted-force cutoff for primitive pair potentials (`CutoffMode.ShiftedForce`).**
The virial and centroid virial derivations integrate by parts on `exp(-tau U(r))`. A hard
truncation `U(r) = V(r) Theta(rmax - r)` (`CutoffMode.Hard`) has a step discontinuity of size
`-V(rmax)` at `r = rmax`, whose distributional derivative carries a Dirac-delta impulse
`-V(rmax) delta(r - rmax)` that a naive pointwise `V'(r)` omits. For bulk 4He with the Aziz
potential at `rmax = L/2`, that omitted boundary impulse biases the virial energy by roughly
3.9 K per particle.

With `CutoffMode.ShiftedForce`, the truncated potential is instead

    V_sf(r) = V(r) - V(rmax) - (r - rmax) V'(rmax)   (r < rmax),    0   (r >= rmax),

with radial derivative

    V'_sf(r) = V'(r) - V'(rmax)                      (r < rmax),    0   (r >= rmax),

and second radial derivative `V''_sf(r) = V''(r)` for `r < rmax` and `0` beyond. Both `V_sf`
and `V'_sf` vanish continuously at `r = rmax`, so `V_sf` is `C^1` across the cutoff and the
integration by parts has zero boundary impulse under `Primitive`. Under `TakahashiImada`, the
total force `F_p = grad V(x_p) + sum_{q != p} grad V_sf(r_pq)` is continuous (`C^0`) and
piecewise `C^1` across `r = rmax`, so `|F_p|^2` is also continuous and has no Dirac-delta
contribution in its scaling derivative. The pair virial is
`pair_virial(U, r^2) = V_sf(r) + r V'_sf(r) / 2`, the gradient factor is
`pair_gradient(U, r^2) = V'_sf(r) / r`, and the Hessian factor is
`pair_hessian(U, r^2) = V''_sf(r)`.

**Exact pair-product propagators (`ContactPropagator` and `PairPotentialPropagator`).**
For a general rotation-invariant pair-product action
`S_pair = -sum_{p<q} sum_{j=1}^M u(r_{pq,j}, r_{pq,j+1}; tau)`,
where `r = r_{pq,j}` and `r' = r_{pq,j+1}` are the endpoints of the relative link `(j -> j+1)`
(with `(p', j') = successor(s, p, j)` and `(q', j') = successor(s, q, j)`), the centroid flow
`R_{p,j} -> R_{p,j} + eps * deltaR_{p,j}` preserves the cycle winding vector `W_C L` and is
periodic along each cycle (`deltaR_{L_C} = deltaR_0`), so the relative link endpoints shift by
`delta r = deltaR_{p,j} - deltaR_{q,j}` and `delta r' = deltaR_{p',j'} - deltaR_{q',j'}`.
The scaling derivative of `S_pair` is therefore

    dS_pair/d(alpha)|_{alpha=1} = -sum_{p<q} sum_{j=1}^M [ grad_r u . delta r + grad_{r'} u . delta r' ],

and substituting into `ThermodynamicEnergy` (whose pair term is `-(1/M) sum du/dtau`) gives
the exact finite-M link contribution to `CentroidVirialEnergy`:

    -du/dtau - (grad_r u . delta r + grad_{r'} u . delta r') / (2 tau).

Because `u` depends only on the three rotation invariants `rr = |r|^2`, `rr' = |r'|^2`, and
`s = r . r' = (rr + rr' - dd)/2`, its spatial gradients decompose into three scalar
coefficients `(A, B, C)` returned by `pair_action_gradients(U, rr, rr', dd, tau, lambda)`:

    grad_r u = A r + C r',    grad_{r'} u = B r' + C r,

so that `grad_r u . delta r + grad_{r'} u . delta r' = A (r . delta r) + B (r' . delta r') + C (r' . delta r + r . delta r')`
in any dimension without allocating vectors. Under uniform scaling (`delta r = r`, `delta r' = r'`),
this reduces directly to the `VirialEnergy` link term
`pair_action_virial = -du/dtau - (A rr + B rr' + C (rr + rr' - dd)) / (2 tau)`.

- **`ContactPropagator` (2D):** `u = ln(1 + R(r, r') E)` with `E = exp(-((r + r')^2 - dd)/(4 sigma))`
  and `R(r, r')` bilinearly interpolated on the uniform radial grid. Because bilinear
  interpolation is `C^0` and piecewise smooth, differentiating the interpolant analytically
  gives exact partial derivatives `dR/dr`, `dR/dr'` with zero cell-boundary impulses, and
  `g_r = (dR/dr - (r + r') R / (2 sigma)) E / (r F)`, `g_{r'} = (dR/dr' - (r + r') R / (2 sigma)) E / (r' F)`,
  `g_d = R E / (2 sigma F)` with `F = 1 + R E`, yielding `A = g_r + g_d`, `B = g_{r'} + g_d`,
  `C = -g_d`.
- **`PairPotentialPropagator` (1D, 2D, 3D):** `u = v(eta, r, r') + ln W((r - a)(r' - a)/sigma)`
  with `v` interpolated by 4-point cubic Lagrange polynomials (`C^0`, piecewise `C^inf`) in
  `r`, `r'`, and `eta = sin(theta/2) = sqrt((dd - (r - r')^2)/(4 r r'))`, and hard-core wall
  factor `W(x) = 1 - exp(-x)` (when `a > 0`). Analytical differentiation of the cubic stencil
  weights and of `ln W(x)` (using `d/dx ln W(x) = exp(-x)/(1 - exp(-x))`) yields exact
  `du/dr`, `du/dr'`, and `du/d(eta)`. Since `cos(theta) = 1 - 2 eta^2`,
  `C = -(du/d(eta)) / (4 r r' eta)`, `A = (du/dr + (du/d(eta)) cos(theta) / (4 r eta)) / r`,
  and `B = (du/dr' + (du/d(eta)) cos(theta) / (4 r' eta)) / r'` (with `C = 0` in 1D or at
  exact collinearity `eta = 0`). Because `eta` is scale-invariant, `VirialEnergy` simplifies
  to `-du/dtau - (r du/dr + r' du/dr') / (2 tau)`.
- **Outer cutoff boundary (`r = rmax`, `r' = rmax`):** `pair_action` vanishes identically
  beyond `rmax`. Any nonzero step jump at `r = rmax` or `r' = rmax` carries a Dirac-delta
  boundary impulse omitted by pointwise differentiation (for bulk 4He with hard-cut
  `AzizPotential` at `rmax = 3.5 A`, this biases `CentroidVirialEnergy` by ~5 sigma).
  Both `VirialEnergy` and `CentroidVirialEnergy` enforce at construction that the weighted
  boundary discontinuity at `rmax` is below `1e-3`. For `PairPotentialInteraction`,
  `cutoff = CutoffMode.ShiftedForce` applies the `C^1` shifted-force potential `V_sf` in the
  squaring start factors and multiplies the resulting `action` and `derivative` tables by a
  `tau`-independent symmetric `C^2` quintic window `w(r) w(r')` over the outer 15% of
  `[a, rmax]` with `w(rmax) = 0`, guaranteeing `C^0` continuity across `rmax` and exact
  `d/dtau [w(r) w(r') v] = w(r) w(r') dv/dtau`.

- **Windowed centroid virial (`CentroidVirialEnergy(s; window = W)`):** On long bosonic
  exchange cycles of `l_C` particles (`L_C = l_C M` beads), the full-cycle deviation
  `δR_{p,j} = u_{p,j} - ū_C` spans the macroscopic cycle extent `~ √(l_C) λ_th`, which can
  inflate `δR · ∇V` variance in strongly interacting liquids such as superfluid ⁴He. For
  any integer window `1 ≤ W ≤ M`, define instead the translation-invariant `W`-slice
  windowed deviation along the unwrapped cycle (following permutations):

      δR_{k}^{(W)} = R_k - (1/W) Σ_{m=0}^{W-1} R_{k+m}.

  Because `W ≤ M ≤ L_C`, the `W` beads `R_k, ..., R_{k+W-1}` are always distinct, so
  `∇_{R_k} · δR_k^{(W)} = d(1 - 1/W)` and summing over all `N M` beads gives

      dN/(2τ) - (1/(2β)) Σ_k ∇_{R_k} · δR_k^{(W)} = dN/(2Wτ).

  With link vectors `v_k = R_{k+1} - R_k` (minimum-image links where no image weighs, the mean links over the images where one does, §9.1),
  the difference along the cycle is `δR_{k+1}^{(W)} - δR_k^{(W)} = v_k - (R_{k+W} - R_k)/W`.
  Integrating the kinetic action `S_kin = Σ_k |v_k|²/(4λτ)` by parts cancels the `O(1/τ)`
  thermodynamic kinetic sum `Σ_k |v_k|²` identically and yields

      E_cv^{(W)} = dN/(2Wτ) - Σ_k (R_{k+W} - R_k)·v_k / (4λWτ²M)
                   + (1/(2β)) Σ_k δR_k^{(W)} · ∇_{R_k} S_pot + (1/M) Σ ∂_τ U.

  Because the potential, `TakahashiImada`, coupled-force, Ewald, and exact pair-propagator
  gradient terms depend only on `δR_k`, they reuse the exact same formulas as `window = 0`.
  At `W = 1`, `δR_k^{(1)} = 0` and `R_{k+1} - R_k = v_k`, reducing identically to the
  single-image `ThermodynamicEnergy`; at `W = M`, the reference is a per-particle `M`-slice
  centroid even inside multi-particle exchange cycles. Computing `δR_k^{(W)}` with a
  two-cursor sliding window along each cycle takes `O(N M)` time independent of `W` and
  zero extra storage.

**Validated by** `test/observables/centroid_virial.jl` (exact finite-M energies for periodic
free bosons with winding and permutations, winding ring, trapped interacting bosons under
`Primitive` and `TakahashiImada`, periodic `OpticalLattice` under `Primitive` and
`TakahashiImada`, 3D bulk 4He with shifted-force `AzizPotential` at `M = 20, 40, 80` under
`Primitive` and `TakahashiImada`, `cache_pairs = true` vs `false` equivalence, grand-canonical
ensemble with `N = 0`, and replica pooling), `test/observables/windowed_centroid_virial.jl`
(exact finite-M unbiasedness at `window = 1`, intermediate `W`, `window = M`, and `window = 0`
across `Primitive`, `TakahashiImada`, periodic winding, `GrandCanonical`, `ContactInteraction`,
and `KernelEx(CPU())`), `test/observables/propagator_virial.jl` (finite-difference
gradient checks, boundary discontinuity checks, and exact finite-M agreement for 2D
`ContactPropagator`, 3D `HardCorePotential`, and 3D bulk 4He `AzizPotential` under
`PairPotentialPropagator`), and `test/system/interface.jl` (finite-difference checks of
`pair_virial`, `pair_action_virial`, `pair_action_gradients`, `pair_gradient`, and `pair_hessian`).

## 10. Contact propagator

The relative coordinate of two particles diffuses with constant 2λ, so

    ρ₀_rel(r, r′; τ) = exp(-dd/(4σ))/(4πσ),   σ = 2λτ, in two dimensions

and the contact interaction adds the s-wave scattering correction T(r, r′; σ), which depends
on the radii r = |r| and r′ = |r′| only. The pair action is u = ln(1 + T/ρ₀_rel).

**Table form.** T/ρ₀_rel = 4πσ T exp(dd/(4σ)) grows with dd at fixed radii, while T is a
quadrature result with absolute error ε_T = 10⁻⁴ rtol/(4πσ) (`scattering_correction`). Formed
in this order, the ratio carries the error ε_T 4πσ exp(dd/(4σ)): with rtol = 10⁻⁸, σ = 0.1 and
dd = 23.5 that is e⁵⁹ · 10⁻¹², and the code returned u = +27.9 for a repulsive coupling.
A link of that length is proposed when a worm of one link closes (§12). The geometry bounds
dd: the relative link joins two points at radii r and r′, so dd ≤ s with s = (r + r′)². The
table therefore holds

    R(r, r′) = 4πσ exp(s/(4σ)) T(r, r′; σ),    T/ρ₀_rel = R exp(-(s - dd)/(4σ))

which is the ratio for the link through the origin, and the exponential is at most 1 for
every link. Two properties follow. The table error is never amplified by the link length.
And R is a slowly varying function (it changes by a factor 5 between r = r′ = 0.05 and 1 at
g0 = 1, σ = 0.1, where T changes by 10⁵), so bilinear interpolation of R is more accurate than
interpolation of T: against direct quadrature at random ordinary links, the mean error of
e^u falls by factors between 1.4 and 4 on the grids of the tests and workloads.

**Unresolved entries.** R inherits the error ε_T 4πσ exp(s/(4σ)) = 10⁻⁴ rtol exp(s/(4σ)).
Entries with s > s_max = 2σ ln(10⁴/rtol) are set to zero, so that every kept entry has an
error below √(10⁻⁴ rtol) in T/ρ₀_rel, and so below √(10⁻⁴ rtol)/(4πσ) in the propagator. A
dropped entry misses the propagator term |T| = |R| exp(-s/(4σ))/(4πσ), at most
|R| √(10⁻⁴ rtol)/(4πσ), whatever dd. Within one grid cell of s_max the interpolation mixes kept
and dropped entries, which moves the bound to exp(-s_b/(4σ)) with s_b = (√s_max - 2Δr)². Both
errors are of order √(10⁻⁴ rtol) times the peak 1/(4πσ) of the free propagator, 10⁻⁶ for the
default rtol. The function is the same for every move and both directions of a move, so
detailed balance holds for the tabulated π exactly; the cutoff is an error of the pair-product
approximation, not of the sampling.

**Bound.** For the couplings tested every kept R is negative, so u ≤ 0 for every link, as
for a repulsive interaction (`test/system/interactions.jl` checks this over the whole range
(r - r′)² ≤ dd ≤ (r + r′)²).

**Derivative.** With E = exp(-(s - dd)/(4σ)) and ∂R/∂σ tabulated at fixed radii,

    ∂R/∂σ = 4π exp(s/(4σ)) (∂_σT σ + T (1 - s/(4σ)))
    ∂(T/ρ₀_rel)/∂σ = (∂R/∂σ + R (s - dd)/(4σ²)) E
    ∂_τ u = 2λ ∂(T/ρ₀_rel)/∂σ / (1 + R E)

This is `pair_action_derivative(::ContactPropagator)`.

**Negative weights.** The upper-branch propagator ρ₀_rel + T is not positive everywhere. At
fixed radii it is negative for the links with c (1 - cos φ) < ln(-R), where φ is the angle
between r and -r′ and c = r r′/(2σ), which exist when R < -1. These are links that pass
close to the hard core, and `pair_action` gives them zero weight (u = -Inf). The sampled
distribution is then not the upper-branch one, only close to it: below the guard the results
carry a small bias, not none. The weight dropped in this way, relative to the scattering
correction,

    κ = ∫∫ r dr r′ dr′ ∫dθ (ρ₀_rel + T)₋ / ∫∫ r dr r′ dr′ 2π |T|,   a ≤ r, r′ ≤ a + 7√σ

is computed before the table is built (`negative_weight_fraction`), and `prepare_interaction`
throws an `ArgumentError` for κ > 0.05. The integral runs on a radial grid of its own,
r = a + 7√σ u² with 48 midpoints in u, dense near the core where the negative weight lies;
the omitted radii carry a weight below 10⁻⁵, and doubling the points changes κ by less than
10⁻³ of itself. In units of √σ the integrand depends on a only through a/√σ, and so does κ,
whatever `rmax` and `ngrid` of the table:

| a/√σ | 0.026 | 0.068 | 0.14 | 0.19 | 0.25 | 0.30 | 0.36 | 0.37 | 0.40 | 0.55 | 0.61 | 0.93 | 2.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| κ | 3·10⁻⁶ | 6·10⁻⁵ | 9·10⁻⁴ | 0.003 | 0.009 | 0.022 | 0.046 | 0.051 | 0.065 | 0.14 | 0.16 | 0.30 | 0.55 |

κ grows as τ shrinks at fixed a: the zero-range propagator needs a ≪ √(2λτ) as well as
a ≪ ℓ. The thesis ring-lattice runs (g = 2, τ = 0.025, λ = 1/π², so σ = 0.0051) sit at
a/√σ = 0.61, κ = 0.16, and are rejected; the example at g = 1 sits at a/√σ = 0.026.

κ is a heuristic, not a bound on the bias. The exact finite-τ check is the s-wave channel of
the trapped pair: the transfer matrix of the relative coordinate with the tabulated pair
propagator and the primitive trap action, against the Busch levels
(`test/system/contact_propagator.jl`). At σ = 0.05, with the trap's own Trotter shift below
1.3·10⁻⁴:

| a/√σ (κ) | 0.008 (0) | 0.19 (0.003) | 0.30 (0.022) | 0.36 (0.046) |
|---|---|---|---|---|
| E₀ - E₀^exact | -1·10⁻⁵ | +5.6·10⁻⁴ | 0 | -2.3·10⁻³ |
| E₁ - E₁^exact | -1.3·10⁻⁴ | +6.5·10⁻⁴ | +6·10⁻⁵ | -2.9·10⁻³ |

with E₀ ≈ 1.3. The shift is not monotonic in κ, since the hard core raises the levels and the
zero weight lowers them, and it stays at 0.2 % up to the limit. The pair propagator itself
is affected more. The semigroup ∫d²z ρ(x, z; σ) ρ(z, y; σ) = ρ(x, y; 2σ) of the upper branch
holds to 10⁻⁵ for the signed propagator. With zero weight where it is negative, at
a/√σ = 0.36, σ = 0.05 and x = (0.15, 0), y = (-0.1, 0.12), the convolution is 0.031 against
ρ(x, y; 2σ) = 0.014, where the free propagator is 0.66: a factor 2 for a pair that meets near
contact. The level shifts stay at 0.2 % up to the limit, while observables of the pair at
separations below √σ carry errors of order one near it. The limit 0.05 is kept on this
evidence: the level shift does not grow with κ below it, and g0 = 4 at σ = 0.05 (κ = 0.30)
overestimates exchange. A run that measures contact quantities needs κ well below the limit.

**Interpolation near the core.** The first cell of the table, from a to a + Δr, holds the
logarithmic variation of T near the core, which bilinear interpolation does not resolve.
Against direct quadrature over random links with radii below 1 (g0 = 1, σ = 0.1, rmax = 3),
in units of the free peak:

| ngrid | one radius in the first cell | both outside | both above √σ/2 |
|---|---|---|---|
| 32 | 0.21 | 0.011 | |
| 200 | 0.07 | 0.004 | < 10⁻⁴ |

The links with one radius in the first cell are a fraction of order Δr/√σ of the close pairs.
A finer grid near the core would remove the error; it is a limit of the table, not of the
sampling.

**Validity range.** Against the exact trapped pair (Busch spectrum, `test/helpers/contact.jl`)
at σ = 0.05, with ℓ = √2 the relative oscillator length: for a/ℓ ≤ 0.03 (g0 ≤ 2) energy and
exchange agree with the exact result; at a/ℓ = 0.15 (g0 = 4) exchange is overestimated; at
a/ℓ = 0.32 (g0 = 8) the exact Tr(P e^{-βH}) of the upper branch is negative, so no
path-integral weight can represent it. The thesis runs at g0 = 20 (a ≈ 0.73) lie outside
zero-range validity.

**Periodic box.** The table describes one relative link, of displacement D = Δ₁ - Δ₂ from the
end nearer to contact at its minimum image (`link_geometry`, §1). `System` requires
rmax < L/2, so the minimum image of a pair inside the range is unique. Where D differs from
the difference r′ - r of the minimum images on the two slices, the other end lies a box
length from its minimum image, beyond L/2 > rmax, so the link is free, as a pair that moves
apart past the antipode should be. A bead inside the core is the nearer end, read at its
minimum image, so the overlap is always seen.

**Validated by** `test/system/contact_propagator.jl` (the table against independent quadrature,
and the trapped s-wave levels at finite τ), `test/system/interactions.jl` (u ≤ 0, the stretched
link, the derivative, the negative-weight limit and the range),
`test/moves/worm_stretched_links.jl` and the contact scenario tests.

## 11. Exact references

The scenario tests compare with the exact finite-M ring polymer: Gaussian normal modes with
periodic angles for a closed ring and antiperiodic angles for the exchanged relative
coordinate (`test/helpers/references.jl`).

**Validated by** `test/scenarios/reference_energies.jl`. The mode sum equals the direct
ring-polymer determinant and reaches the continuum results as M → ∞.

A potential without a closed form has the transfer matrix as its reference
(`test/helpers/transfer_matrix.jl`). One closed path has Z_M = Tr T^M with
T(x, y) = e^{-τV(x)/2} ρ_T(x, y; τ) e^{-τV(y)/2} and ρ_T the free propagator of one link on
the torus, summed over its periodic images. On a
regular grid the bead integrals become sums that converge faster than any power of the
spacing for a smooth periodic V, once the spacing is below the link width √(2λτ). The energy
of §8 is -(1/M) ∂_τ ln Z_M = -Tr(T^{M-1} ∂_τT)/Tr T^M, whose kinetic term is the squared link
length averaged over the images, and the bead density is T^M(x, x)/Z_M.
Two particles on a ring are one point (x₁, x₂) of a two-dimensional torus whose potential
is V(x₁) + V(x₂) + U(x₁ - x₂), and for bosons the path may close onto the swapped point, which adds
Tr(S T^M) with S the exchange of the coordinates.

**Validated by** `test/scenarios/transfer_matrix_reference.jl` (harmonic ring polymer, free
ring down to four beads, grid convergence, classical limit). It is the reference of the
optical-lattice and harmonic-pair ring scenarios.

## 12. Canonical worm algorithm

The thesis (sections "Worm algorithm" and "Worms algorithm in the Canonical ensemble")
extends the configuration space by open worldlines. Sections 12.1 to 12.6 treat the
canonical variant: N is fixed and the worm moves are Open/Close, Advance/Recede and the worm
Permute. The grand-canonical variant adds Insert/Remove and the chemical potential (§12.8),
and steps of Advance/Recede by a whole worldline (§12.10).

**Extended target.** A G-sector configuration Y = (r, P, h, g) is a Z configuration with a
worm: head bead h = (p_h, j_h) and gap 1 ≤ g ≤ m̄, with m̄ ≤ M - 1 the largest gap of
`OpenClose`. The g links that follow h along the
chain, and the g - 1 beads between them, are absent; the tail t is the bead g links after
h. Absent beads keep their storage (`worm_state`), so N and the shape of r never change. The
weight of Y is the product of §1 over the present beads and links only:

    π(Y) ∝ C · Π_{present links} ρ₀ · Π_{present beads} e^{-τV} · Π_{present link pairs} e^{u}

with a constant C > 0. Any C and any m̄ leave the Z-sector conditional distribution equal to
§1, because Z and G configurations are disjoint and both only say which G configurations
exist and what they weigh. An open worm records its m̄ (`worm_state`), so every move that changes
the gap sees the same limit. Observables of closed configurations are therefore measured in
the Z sector only (`measure!` skips their samples in G), and for them C only controls how
long the chain stays in G. The G-sector estimators of §12.7 divide by C, which makes the
ratio of the two sectors a physical quantity. The code writes

    C = w (4πλm̄τ)^{-d/2} / (N M m̄)

with the dimensionless sector weight w of `OpenClose` and m̄ its largest gap. A potential
factor e^{-τV} per present bead is a choice of the G weight; it leaves the Z sector exact
and gives the same per-bead bookkeeping as the potential cache.

Because g ≤ m̄ < M the absent links lie on distinct slices, at chain positions j_h .. j_h + g - 1
from the head particle: on p_h, and past slice M on next[p_h] (`link_present`). Every pair
sum skips absent links, so a pair term counts only when both links are present.

**Pairing of moves.** Each complementary pair is one move: `OpenClose` opens in Z and closes
in G, `AdvanceRecede` advances or recedes with probability 1/2 each. The move is then picked
with the same probability in both directions and its selection weight cancels. Moves that do
not act in the current sector are skipped (the identity kernel), so the mixture of §2 still
satisfies detailed balance. `Permute` acts in Z only, `AdvanceRecede` and `Swap` in G only,
and `OpenClose`, `Displace` (§4) and `Reshape` (§5) in both.

### 12.1 `OpenClose`

**Open** (Z → G). Pick the head bead uniformly among N·M and g uniformly in 1..m̄, then
remove the g links and g - 1 beads after it. T_open = 1/(N M m̄).

**Close** (G → Z), if g ≤ m̄. Regrow the gap as a free bridge (§3) from head to tail:

    T_close = Π_{gap links} ρ₀(τ) / ρ₀(h, t; gτ)

The pair is unique in both directions: closing Y gives back the X it was opened from, and
opening at h with gap g gives back Y. With W_Z/W_G = Π_{gap} ρ₀ · e^{-τΣV_int} · e^{Σu_gap},

    A_close = min(1, ρ₀(h, t; gτ) e^{-τΣV_int + Σu_gap} / (C N M m̄))
            = min(1, (m̄/g)^{d/2} e^{-|h - t|²/(4λgτ)} e^{-τΣV_int + Σu_gap} / w)

The propagator over the gap is ρ_T of §1, so e^{-|h - t|²/(4λgτ)} stands for the sum over
the images of the tail, Π_a Σ_n e^{-(Δ_a + nL)²/(4λgτ)}; the same holds for the window
propagators χ of `Swap` below.

and A_open is the inverse ratio with the removed beads and links. This is the thesis's
Open/Close acceptance at μ = 0, written with the dimensionless w.

### 12.2 `AdvanceRecede`

The move picks an end of the worm, head or tail, and a direction, advance or recede, each
with probability 1/2, and k uniform in 1..K with K = min(slices, m̄ - 1).

**Advance** by k links, allowed if k < g. At the head, append a free random walk of k steps
of variance 2λτ (`free_walk!`); the k new beads fill the first k absent beads. Its density is
Π_{new links} ρ₀(τ), which equals the thesis's head drawn from ρ₀(h, ·; kτ) followed by a
bridge. At the tail the same walk starts at the tail and runs backwards in imaginary time,
filling the last k absent beads; ρ₀ is symmetric in its end points, so the density is the
same product over the new links.

**Recede** by k, allowed if g + k ≤ m̄. At the head, remove the last k links and beads; the
new head is the bead k links before the old one (on the predecessor of p_h past slice 1). At
the tail, remove the tail and the k - 1 beads after it with their k links; the new tail is
the bead k links after the old one.

The constraints are each other's inverse at either end: advancing by k from gap g gives gap
g - k ≥ 1, from which receding by k needs g ≤ m̄; receding by k from g gives g + k, from which
advancing by k needs k < g + k. K depends on the state only through m̄, which no move of an
open worm changes. Every (end, direction, k) is picked with probability (1/4)(1/K), and

    A_advance = min(1, e^{-τΣV_new + Σu_new}),     A_recede = min(1, e^{τΣV_removed - Σu_removed})

because the walk density cancels the kinetic weight of the new links. In the thesis the two
also carry e^{±kτμ}, which is one at μ = 0. The thesis moves the head only; the tail moves
are its mirror image in imaginary time.

### 12.3 `Swap`

With m = min(slices, M - 1) links, for each particle k ≠ p_h let δ_k be its bead on slice
j_h and α_k the bead m links further on its chain (`chain_end`), with
χ_k = ρ₀(h, α_k; mτ) and Σ = Σ_{k ≠ p_h} χ_k. Pick k = d with probability χ_d/Σ, remove the
path δ_d → α_d, grow a free bridge h → α_d and make δ_d the head (`exchange_tails!` from slice
j_h + 1, so the old gap and tail follow δ_d). The gap g is unchanged.

**Every candidate is valid.** The absent beads lie at chain distances 1..g - 1 < M from h, on
p_h and next[p_h]; the path of a k ≠ p_h covers slices j_h..M of k and slices
1..j_h + m - M < j_h of next[k]. It therefore meets neither an absent bead nor the tail
(distance g < M), and it cannot reach h because m < M. In the new configuration the same
holds for every k ≠ d, the old head included, so the candidate sets are each other's
reverse.

**Densities.** Forward: (χ_d/Σ) · Π_{new} ρ₀ / ρ₀(h, α_d; mτ) = Π_{new} ρ₀ / (c Σ) with c the
normaliser dropped from χ. Reverse, from δ_d picking p_h with α′ = α_d:
Π_{old} ρ₀ / (c Σ′), where Σ′ = Σ_{k ≠ d} ρ₀(δ_d, α′_k; mτ) and α′_k = α_k for k ∉ {p_h, d}
(their end beads are outside the exchanged slices). The weight ratio is
Π_{new} ρ₀ / Π_{old} ρ₀ · e^{-τΔΣV + ΔΣu}, so

    A = min(1, Σ/Σ′ · e^{-τΔΣV + ΔΣu})

as in the thesis. Exactly one link per slice changes (old δ → α against new h → α), so the
pair change has no cross term; the head chain's present links beyond the gap count as
partners.

**Partners within a cutoff.** The sums run over the k with
d_T(h, α_k) ≤ R, R = c √(2λmτ) and c the keyword `cutoff`, as in §6.1. Here the origin of the
set changes with the move: Σ is taken around h and Σ′ around δ_d over
{k ≠ d : d_T(δ_d, α′_k) ≤ R}. The reverse must be able to choose the old head p_h, whose
chain ends on α_d in the new configuration, so an attempt with d_T(δ_d, α_d) > R is rejected.
With that rejection every proposed exchange has its reverse, the densities are those above
with the truncated sums, and the acceptance keeps its form for every c > 0.

### 12.4 Mixing, the largest gap, the sector weight, and the thesis bias

A worm closes when its two ends are within a thermal distance √(4λgτ) of each other and the
regrown beads are accepted. Three properties of the G sector decide how long that takes.

**A short stub leaves the cloud.** A worm with gap g keeps M - g links. In a confining
potential its position is held by e^{-τΣV} over its M - g + 1 beads only, against e^{-βV̄} for a
closed worldline. At g = M - 1 two beads remain, which spread over a region where τV ≈ 1,
far wider than the thermal cloud where βV ≈ 1. Closing from there regrows a whole worldline
at a potential the Z sector almost never visits, so it is refused, and the weight of these
configurations grows with M. With m̄ = M - 1 and a tail that does not move, in the trap
(four bosons with a harmonic pair interaction, β = 2, M = 16), the mean stay in G rises from
8 steps for a tail within 0.5 of the centre to 10³ steps for a tail between 2.5 and 3, and
single stays of 2·10⁴ to 4·10⁴ steps occur. The largest gap m̄ bounds the stub from below: every worm keeps M - m̄ links.

**Both ends move.** In G the head moves by `AdvanceRecede` and `Swap`. A tail that could
not move would have to be found again by the head, wherever `Swap` has taken it. With
`AdvanceRecede` acting at the tail as well, the gap travels along the worldline in both
directions.

**The rest of the configuration keeps relaxing.** `Reshape` acts on every window away from
the gap and `Displace` on every cycle, in both sectors. Without them the worldlines that
carry the two ends are frozen for as long as the worm is open: a worm opened before the
configuration has thermalised, with its ends on worldlines that are still far apart, then
stays open until the sector weight has fallen by tens of orders of magnitude. `Reshape` alone
relaxes the shape of the worldlines but not the positions of the cycles. For 24 trapped
bosons with a harmonic pair interaction (β = 4, M = 16, 256 chains of 10⁵ thermalisation
steps), `Displace` in G lowered the number of further thermalisations that the chains needed
before their weight settled from 392 to 95, and the cost of the exchange fraction from 2.1 to
1.4; on the other systems of the table below it changed no cost by more than twice its
error.

**Choice of m̄.** Cost in steps, Var(replica mean) × steps over 160 replicas of 2·10⁵ steps
after 10⁵ thermalisation steps, of the energy and of the exchange fraction (the fraction of
particles in cycles of length two or more, `PermutationCycles`), for the default worm set
with the largest gap as a fraction of M, and the longest stay in G over all replicas. Each
cost has a relative error of about 11 %.

| system | M | energy: m̄ = M/4 | M/2 | 3M/4 | M - 1 | exchange: M/4 | M/2 | 3M/4 | M - 1 | longest stay: M/2 | M - 1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trap, harmonic pair, N = 4, β = 4 | 16 | 367 | 332 | 283 | 338 | 4.6 | 7.4 | 9.1 | 10.5 | 1195 | 3860 |
| | 64 | 2160 | 1690 | 1910 | 2260 | 6.4 | 5.6 | 9.0 | 14.7 | 1017 | 22070 |
| trap, harmonic pair, N = 24, β = 4 | 16 | 10100 | 10300 | 11000 | 16500 | 1.5 | 1.4 | 2.6 | 3.4 | 2125 | 4829 |
| trap, contact, N = 8, β = 2 | 20 | (a) | 6790 | 5710 | 6430 | 15.1 | 9.9 | 7.8 | 9.6 | 1067 | 15693 |
| | 40 | 22200 | 16300 | 19400 | 14900 | 10.7 | 9.9 | 9.0 | 11.8 | 1581 | 40210 |
| square lattice, N = 16, β = 4, L = 8 | 25 | 14300 | 12800 | 10600 | 7360 | 10.0 | 8.1 | 5.9 | 5.7 | 697 | 258 |
| | 50 | 28800 | 19200 | 17900 | 16900 | 10.7 | 6.4 | 5.8 | 5.2 | 585 | 307 |
| square lattice, N = 36, β = 4, L = 12 | 25 | 89000 | 59600 | 56100 | 52100 | 14.9 | 12.6 | 10.0 | 8.7 | 1719 | 900 |

(a) One chain reached a link whose displacement relative to its partners is about 5 (dd ≈ 25
against 2λτ = 0.1). The tabulated contact pair action gives it ln ρ_pair between +28 and +40
per pair, where a repulsive interaction has ln ρ_pair ≤ 0, because T/ρ₀ is evaluated far
outside the accuracy of T (issue #15); the energy of that chain dominated the variance
(2·10⁶).

In the traps, m̄ = M - 1 costs 1.4 to 2.6 times more for the exchange fraction of the
harmonic systems, the median stay in G grows from 5 steps to 9 (N = 4) and from 13 to 76
(N = 24), and single stays of 1.6·10⁴ to 4·10⁴ steps occur in three of the five rows; the
delocalised stub is the equilibrium of that G sector and not a transient. m̄ = M/4 gains in one entry (exchange at
N = 4, M = 16) and loses in others. On the lattices, whose potential is bounded and leaves no
cloud to escape from, the order reverses: M - 1 has the lowest costs, by factors of 1.1 to
1.7 for the energy and 1.2 to 1.4 for the exchange fraction against M/2, and stays in G
1.9 to 2.7 times shorter. `worm_moves` therefore takes m̄ = M/2 for a `is_confining` potential
and m̄ = M - 1 otherwise.

**Sector weight.** At a fixed weight w the chain samples the G and the Z sector with
P(G)/P(Z) = w r, with r = Z_G/Z_Z the ratio of the sector partition functions at w = 1. The
fraction of the `OpenClose` attempts that find a worm open is P(G), since the move is selected
with the same probability in both sectors. The weight that gives P(G) = G_TARGET = 1/2 is
w* = G_TARGET/(1 - G_TARGET) / r = 1/r, and the tuning estimates r.

*Estimator.* For any weight, E[1_G/w] = r/(1 + wr) and E[1_Z] = 1/(1 + wr), so

    r = E[1_G/w] / E[1_Z]

whatever w is. The tuning therefore counts every Z attempt as 1 and every G attempt as 1/w, with
the w that acted, adds the counts of all attempts of the thermalisation, and takes r̂ = g/z,
the ratio of the two sums. After every window of 100 attempts it sets w = 1/r̂. No window is
singled out, so a stay in a sector that lasts many windows enters as the share of the attempts
that it is.

*Convergence.* Each term 1_G/w - r 1_Z has zero mean in the stationary state of the chain at
the weight that acted, so the sum S_K = Σ (1_G/w - r 1_Z) over K attempts is a sum of terms of
zero mean, whatever the weights were. The weights change after every window by a relative
amount of order 1/K, since one window adds a share 1/K of the sums: the kernels of the chain
vary slowly. The chain is ergodic at every fixed w, uniformly on a compact range of w, so the
law of large numbers of Markov chains with slowly varying kernels (the standard condition of
adaptive Markov chain Monte Carlo is a diminishing change per step) gives S_K/K → 0. With
z/K → P(Z) > 0 this is r̂ → r, and w → w*. The long stays do not enter the argument: they
change the rate at which S_K/K tends to zero, not the limit. The variance of r̂ is that of a
ratio of sums over the regeneration cycles of the chain, one stay in each sector, which begin
when a worm opens. With g_i and z_i the sums over cycle i of the n completed ones, and
r̂ = Σ g_i/Σ z_i,

    var(ln r̂) = Σ (g_i - r̂ z_i)² / (Σ g_i)² ,

and the stays enter through the cycles, so the uncertainty falls with their number whatever
their length. Over 40 seeds of two trapped bosons with a harmonic pair interaction (κ = 200,
β = 1, M = 10) the spread of ln r̂ is 0.23, 0.10 for 2·10⁴ and 8·10⁴ thermalisation steps,
against the mean of this estimate, 0.19 and 0.096; at κ = 2000, where a stay lasts tens of
windows and the 40 seeds are 24, the spread is 0.43 and 0.21 for 2·10⁵ and 8·10⁵ steps against
0.41 and 0.20.

*Two safeguards that leave the limit alone.* First, a sector that the tuning has not left
yet gives z = 0 or g = 0. The estimate then counts at least a fraction 1/4 of the attempts
in each sector, z ≥ a/4 and g ≥ a/(4w) with a the number of attempts. Without the floor a
stay in one sector multiplies w by the number of attempts of every window, about 10² for as long
as it lasts: in 24 trapped bosons with a harmonic pair interaction (β = 4, M = 16) the weight fell
from 1 to 10⁻¹⁹ within the first 50 windows, with the first stay. With it the sums grow as
K^4 over K windows of one stay, a factor 10⁸ for 10² windows, and a first weight off by 10¹² is
left after about 10³ windows. Once both sectors hold their share, which is 1/2 at w*, the floor
does nothing. Second, the attempts of a chain that has not equilibrated at the
weights that acted, a worm opened in the initial configuration, enter the sums with a weight
1/w that the stay does not justify, and one such term outweighs all later windows. The sums
therefore hold the last two epochs only: windows 2^j to 2^(j+1) and the running one, with the
first epoch of 16 windows, so that they forget the first part of the thermalisation once it has
run twice as long. At least half of the windows are in the sums at every moment, and the
limit is unchanged because the weights converge.

*Settling.* At the end of every `thermalise!` the weight is r̂ over the completed cycles of the
sums, which holds no stay that was still going on. The tuning is settled when these cycles number
at least 30 and the uncertainty of ln r̂ is at most 0.3, a factor of 1.35 in w, which leaves
P(G) within 0.08 of its target, 0.3/4. The tuning keeps the weight of its last window, and the
next `thermalise!` resumes from it, so a thermalisation cut into several calls is the same chain
as one call. Otherwise `measure!` refuses to start and says how many cycles are missing. From a
first weight of 10¹² on one trapped particle the criterion needed 1.5·10⁵ steps; from a weight
within a factor 10³ of the tuned one it needs the time of 30 stays in each sector: 4·10⁴ steps
for 24 trapped bosons with a harmonic pair interaction (w ≈ 1.3·10⁻³), 5·10³ to 2·10⁴ for two
bosons at κ = 2 to 200, and 2·10⁵ to 5·10⁵ at κ = 2000.

The target of one half is taken from the same cost measure, with the default m̄ of each
system (160 replicas as above):

| system | M | energy: target 1/3 | 1/2 | 2/3 | 0.8 | exchange: 1/3 | 1/2 | 2/3 | 0.8 |
|---|---|---|---|---|---|---|---|---|---|
| trap, harmonic pair, N = 4, β = 4 | 16 | 345 | 332 | 325 | 449 | 8.1 | 7.4 | 6.9 | 7.2 |
| | 64 | 1940 | 1690 | 1680 | 2670 | 8.2 | 5.6 | 6.1 | 7.9 |
| trap, harmonic pair, N = 24, β = 4 | 16 | 10300 | 10300 | 8090 | 9950 | 2.8 | 1.4 | 1.5 | 1.3 |
| trap, contact, N = 8, β = 2 | 20 | 6820 | 6790 | 7750 | 9160 | 12.1 | 9.9 | 7.5 | 9.3 |
| | 40 | 17100 | 16300 | 22500 | 19200 | 15.3 | 9.9 | 7.7 | 10.1 |
| square lattice, N = 16, β = 4, L = 8 | 25 | 11300 | 7360 | 9810 | 11900 | 9.3 | 5.7 | 5.6 | 6.1 |
| | 50 | 17100 | 16900 | 16900 | 15400 | 7.1 | 5.2 | 4.1 | 5.5 |
| square lattice, N = 36, β = 4, L = 12 | 25 | 53400 | 52100 | 53600 | 46500 | 12.5 | 8.7 | 10.0 | 9.2 |

From 1/3 to 1/2 the exchange fraction gains in every row, by factors of 1.1 to 2.0, and the
energy does not lose. Beyond one half nothing gains consistently: 2/3 lowers the exchange
cost by up to 1.3 in three rows and raises it by up to 1.15 in three, raises the energy cost
by 1.3 to 1.4 in two rows and lowers it by 1.3 in one, and 0.8 raises the energy cost by up
to 1.6 in the trap. The median and the 99th percentile of the stays in G grow with the
target (in the trap of four bosons at M = 16 from 5 and 78 steps at 1/2 to 6 and 118 at 2/3
and 9 and 197 at 0.8). The target stays at one half.

**What remains.** Stays in G are still broad. With the defaults, over 256 runs of 2·10⁵
steps per system, the median stay is 5 to 6 steps (13 for 24 bosons), the 99th percentile 66
to 111 (173 and 210 for the systems of 36 and 24 particles), and the longest about 300 on
the lattices of 16 particles, 900 to 1600 in the other systems up to 36 particles and
4·10³ for 24 bosons. The binning error of the G-sector fraction of a single chain is
therefore still not trusted, and the tests estimate that fraction from independent
replicas. A `Swap` at the tail, the mirror image of `Swap` in imaginary time, was
implemented and measured against `Swap` at twice its weight, which spends the same attempts:
neither the stays nor the costs changed by more than about twice their errors (ADR 0020), so
it is not part of the move set.

The thesis found the energy biased once Advance/Recede joined Open/Close (section "Worms
algorithm" of the implementation chapter). The acceptances above agree with the thesis at
μ = 0, so the formulas were not the cause. The worm code in this repository's history
(`src/updates/worms/`, deleted in commit 6e20104) cannot be rerun, and it is not certain that
it produced the thesis tables. Two defects are visible in it. Its canonical restriction
compared the time slices of head and tail (`advance-recede.jl`), with `mod(jₘ, M)` deciding
whether the head passed the tail; with the default step limit of N·M slices a step of M or
more slices could pass it unnoticed and change N. Its pair action, `interaction_action!` on
a `Float64` accumulator, could not change the accumulator and so did nothing. Here the
restriction is the gap condition 1 ≤ g ≤ M - 1, symmetric by construction, and the
implementation is validated directly.

**Validated by** `test/moves/detailed_balance_worm.jl`: each worm move, `Reshape` and
`Displace` dominating the chain, against the exact energy of a trapped particle and the exact
G-sector probability on the torus of §12.5 and on a ring under a shifted trap (in the
unshifted trap no recede is refused, since its ratio e^{τΣV} is at least one, so only the
shifted cases test the bead ranges of either end); `Swap` dominating against the exact
exchange of two bosons. Mutants that drop (m̄/g)^{d/2} from Close or Σ/Σ′ from `Swap`,
double the walk variance at an end, drop the potential of the new beads, charge the old
tail's potential to a tail advance (74σ and 5σ) or a tail recede one place too far (11σ),
reverse the tail walk, or let `Reshape` cross the gap each fail. `test/moves/pruning.jl` and
`test/moves/worm.jl` check pruning and the sector bookkeeping.

### 12.5 Weight of the G sector

The fraction of the chain spent in G is fixed by the extended target alone, so it tests the
normalisation of every worm move and not only the Z-sector marginal. The gaps of the worm
are 1 ≤ g ≤ m̄, the largest gap of `OpenClose`, whichever moves are present.

For ideal particles the sums over configurations factorise over permutation cycles. A
closed cycle of k particles is a ring of kM links with partition function z_k, and the
Z sector sums to N! Z_N with the recursion Z_n = (1/n) Σ_{k=1}^{n} z_k Z_{n-k} of §11. In G
the cycle that holds the head lacks g links and g - 1 beads; it is an open chain of kM - g
links and kM - g + 1 beads with weight

    W_k(g) = ∫ Π_{present links} ρ₀(τ) Π_{present beads} e^{-τV}

integrated over all its beads, head and tail included. There are N M choices of the head
bead, (N - 1)!/(N - k)! ways to complete the head's cycle to length k, and the remaining
N - k particles sum to (N - k)! Z_{N-k}. Hence

    P(G)/P(Z) = C · N M · (N - 1)! Σ_g Σ_k W_k(g) Z_{N-k} / (N! Z_N)
              = w (4πλm̄τ)^{-d/2} / (N m̄) · Σ_{g=1}^{m̄} Σ_{k=1}^{N} W_k(g) Z_{N-k} / Z_N

with C of the extended target. Particles kept distinguishable (no `Swap` and no `Permute`)
have only k = 1, and Z_{N-1}/Z_N becomes 1/z_1: the ratio is then the one-particle ratio
whatever N, because the N head particles share the factor 1/N of C.

On the torus without a potential every link is the image-summed ρ_T of §1, which integrates
to one over the box, so W_k(g) = L^d for every k and g while
z_k = (Σ_m e^{-kβλ(2πm/L)²})^d, and

    P(G)/P(Z) = w (4πλm̄τ)^{-d/2} L^d / N · Σ_k Z_{N-k} / Z_N

With a potential that is a sum over the coordinates, z_k and W_k(g) are products over the
dimensions of the traces and of the end-summed powers of the one-coordinate transfer matrix
T = ρ_T(τ) e^{-τV}: z_k = (Tr T^{kM})^d and W_k(g) = (∫ e^{-τV(x)} (T^{kM-g} 1)(x) dx)^d. For
the harmonic trap in a box the potential acts on the wrapped coordinate, V = x²/2 on
[-L/2, L/2), and the matrix is built on a grid. In an unbounded trap the chains are Gaussian
and W_k(g) is a tridiagonal determinant per dimension.

A change of the definition of C changes the prefactor in these expressions and nothing
else.

**Which systems allow a precise test.** The spread of independent replicas is an error bar
of the G fraction only if the time spent in G has a finite variance. A G configuration Y
leaves G through Close, which regrows the gap as a bridge b and accepts with min(1, 1/R),
where

    R(Y, b) = C N M m̄ e^{τΣV_int} / ρ₀(h, t; gτ)

is the ratio of the Open that restores Y from the closed configuration X = Y ∪ b (pair terms
omitted for ideal particles). If only Close moved Y, the chain would stay in Y for a geometric
time of mean 1/E_b[min(1, 1/R)]. Seen from a random time in G, the mean sojourn is the second
moment of the sojourns per entry divided by the first, so the variance is finite when
E_G[1/E_b[min(1, 1/R)]] is. Since π_Z R = π_G × (bridge density) up to a constant, and by
Jensen's inequality 1/E_b[1/R] ≤ E_b[R], a sufficient condition is

    E_Z[R²] ∝ E_{G × bridge}[R] < ∞ .

Moves that change Y inside G are left out of this argument; the condition is meant as a
sufficient criterion, and it is not a necessary one.

In the unbounded trap log R is, up to a constant, the quadratic form x·Bx/2 in the beads of
X, with B = τ on the g - 1 beads of the gap plus (2λgτ)^{-1} on the head-tail difference,
against the Z action x·Ax/2. The moment E_Z[R²] is finite only if A - 2B is positive
definite. The kinetic term breaks that for short gaps, because the head-tail difference of
a free Z ring has variance 2λτ g(M - g)/M, which needs g > M/2; the potential term breaks it for
long gaps when the removed beads sit far out in the trap (one bead alone needs τ² < 2 in
units of the trap). For one particle at β = 1, M = 10 every gap except g = 5 fails, and for
every 4 ≤ M ≤ 10 and 0.5 ≤ τ ≤ 2 some gap fails. In that regime replica means of the G
fraction are skewed: at 200 replicas they scattered by -8 to +5 of their nominal errors
around the exact value.

On a torus R is bounded. The image sum ρ_T(h, t; gτ) is smallest at a separation of L/2 along
every axis and the potential is bounded by V_max on the cell, so

    1/A_close ≤ R_max = max_g w (g/m̄)^{d/2} ρ̃_g(L/2)^{-d} e^{τ(g-1)V_max},
    ρ̃_g(u) = Σ_n e^{-(u + nL)²/(4λgτ)} .

Every Close attempt then succeeds with probability at least 1/R_max, the stay in G is
bounded by a geometric law, and every moment is finite. The bound is a useful criterion only
when R_max is moderate: it grows as e^{dL²/(16λτ)} in the free case, so the box must be of the
size of the cloud and the time step not too fine. The precise tests use the unit trap on a
torus of side 3 at β = 3, M = 6 (R_max = 52 at w = 1, with V_max = dL²/8 in the corners of
the cell) and free bosons on a torus of side 2.5 at β = 1, M = 4 (R_max = 22 at w = 0.5). A
free torus of side 4 at M = 16 has R_max ~ 5·10²⁵, where the bound guarantees nothing.

**Validated by** `test/moves/worm_ring_trap.jl` (the G-sector fraction of one to three
particles, bosons and distinguishable, in the trap on the torus and free, at sector weights
0.05 to 1), `test/helpers/stationarity.jl`, and `test/moves/worm_references.jl`, which checks
the references of `test/helpers/worm_references.jl`. `examples/thesis_worm_energies.jl`
runs the thesis benchmark of §12.4.

### 12.6 Head-to-tail distribution

The distribution of the worm's ends tests the G-sector conditional itself, beyond its total
weight. For ideal particles the G configurations of §12.5 with gap g and a head cycle of k
particles have the weight W_k(g) Z_{N-k}, whatever C, so the gap distribution is

    P(g | G) = Σ_k W_k(g) Z_{N-k} / Σ_{g′,k} W_k(g′) Z_{N-k} ,

with g′ over 1..m̄. It does not depend on w, and on m̄ only through the range of the gaps. Given g and k, the head and the tail
are the ends of an open chain of ℓ = kM - g links, so along each axis their displacement is
distributed as the finite-M density matrix of that chain, ∝ ∫ e^{-τV(h)} T^ℓ(h, t) with the
transfer matrix T of §12.5. The observable is the Fourier moment

    c_q(g) = ⟨cos(2πq(h_a - t_a)/L)⟩_g = Σ_k W_k(g) Z_{N-k} c_q^{(ℓ)} / Σ_k W_k(g) Z_{N-k}

with c_q^{(ℓ)} the moment of one open chain. It is bounded, and its period L makes it the same
for every image of the displacement. Free particles on a torus have c_q^{(ℓ)} = e^{-λℓτ(2πq/L)²};
in the unbounded trap the chain is Gaussian with the end-to-end variance uᵀA⁻¹u, u = e₁ - e_n,
of its tridiagonal precision matrix, and c_q^{(ℓ)} = e^{-(2πq/L)² uᵀA⁻¹u/2}. On the torus of the
tests at q = 1 the moments lie between 0.03 and 0.34 and fall with the number of bosons,
because longer head cycles carry longer chains.

`test/helpers/worm_references.jl` gives P(g | G) and c_q(g) (`head_tail_reference`), and
`test/moves/worm_references.jl` checks them against the Gaussian chains on a wide ring and
against the free closed forms.

**Validated by** `test/moves/worm_ring_trap.jl`: P(g | G) and c_q(g) of one to three bosons
in the trap and free on the torus of §12.5, against the exact values over 24 replicas.

### 12.7 G-sector estimators

The ratio of the G and Z sectors is the Green's function, once the constant C is divided
out. We first derive the relation and then the estimators.

**The ratio of the sectors.** Write G(x, y; t) = ⟨ψ†(y, t) ψ(x, 0)⟩ for 0 < t < β, with
ψ†(y, t) = e^{tH} ψ†(y) e^{-tH}: a particle is removed at x at time 0 and restored at y at
time t, and the other N - 1 particles propagate in between. In first quantisation
Z_N G(x, y; t) = Tr[e^{-(β-t)H_N} ψ†(y) e^{-tH_{N-1}} ψ(x)] is a path integral over N - 1
closed worldlines and one open worldline that ends at x at time 0 and starts at y at time t.
The G configurations of §12 with head h at x, tail t at y and gap g are exactly its
discretisation at t = gτ: the head is the last bead before the gap, the tail the first after
it, and the g links and g - 1 beads in between are absent. Summing the extended weight of §12
over the G configurations with gap g and fixed ends, the N choices of the head particle cancel
the 1/N! of the bosonic sum, and the M choices of the head slice are equal by translation in
imaginary time. Hence

    P(G, g, h ∈ dx, t ∈ dy) / P(Z) = C M G_M(x, y; gτ) dx dy ,

which defines the finite-M Green's function G_M. For ideal particles it is
G_M(x, y; gτ) = Σ_k ρ_ℓ(x, y) Z_{N-k}/Z_N with ρ_ℓ the open chain of ℓ = kM - g links of
§12.5 between the fixed ends, so ∫∫ G_M = Σ_k W_k(g) Z_{N-k}/Z_N. Summing over g reproduces
P(G)/P(Z) of §12.5, and at t = 0 the same sum with ∫ dx over the diagonal would give
Σ_k z_k Z_{N-k}/Z_N = N, the normalisation of the one-body density matrix. The relation
holds for every sector weight w and every largest gap m̄; only the range of the gaps
depends on m̄.

Two conventions of G_M follow from the extended weight. First, the head and the tail carry
the full bead weight e^{-τV}, so the open chain is e^{-τV(x)} ⟨x| (e^{-τK} e^{-τV})^ℓ |y⟩,
which is e^{-τ[V(x) + V(y)]/2} times the symmetric Trotter form ⟨x| (e^{-τV/2} e^{-τK} e^{-τV/2})^ℓ |y⟩
of the textbook estimator. Second, t ≥ τ: the smallest gap is one link. Read as they are, both
bias the density matrix at order τ, whatever the order of the action. The estimators therefore
correct the ends (§52): at every gap they take the ends from the full to the symmetric half
weight, which gives the symmetric Green's function G_M^sym(x, y; gτ), and at g = 1 they also
close the missing link, which gives the equal-time density matrix ρ₁^(M)(x, y) = G_M^sym(x, y; 0).

**Estimator.** A sample is taken at every scheduled step in either sector. A closed
configuration contributes b = 1, an open one a = f(h, t, g)/(C M) and b = 0, where f is the
quantity estimated. The ratio of the means is

    ⟨a⟩ / ⟨b⟩ = Σ_g ∫∫ f(x, y, g) G_M(x, y; gτ) dx dy ,

and with the corrected ends of §52 in place of h and t it is the same integral of G_M^sym, or
of ρ₁^(M) for the closed link,

an unbiased ratio of two averages over one chain, whose error the `RatioAccumulator` gives
by the delta method with blocking (§16). C is that of the sector weight of the current
`measure!` call, which is frozen there. Calls with different weights pool correctly, because
each sample estimates P(Z) G_M in its numerator and P(Z) in its denominator. The largest gap,
however, fixes which gaps exist, so `measure!` refuses a worm opened with another m̄ and an
estimator built with another `OpenClose` than the one it runs with.

- **`GreensFunction`**: f = [g = g′] cos(k·(h - t))/L^d for each g′ = 1..m̄, and for t = 0 the
  same with the link of g = 1 closed, at each momentum
  k = 2πn/L of the torus with an integer vector n, |n| ≤ n_max. This is
  G(k, g′τ) = L^{-d} ∫∫ e^{-ik·(x - y)} G_M^sym(x, y; g′τ) dx dy = ⟨a_k†(g′τ) a_k(0)⟩ for the
  plane wave a_k = L^{-d/2} ∫ e^{-ik·x} ψ(x) dx of the box. The imaginary part,
  L^{-d} ∫∫ sin(k·(x - y)) G_M^sym, vanishes: for a real Hamiltonian the cyclic trace gives
  G_M^sym(x, y; t) = G_M^sym(y, x; t), so the integrand is odd under x ↔ y. The cosine has the period L
  along every axis, so the displacement needs no choice of image. The estimator averages f
  over the shell of the vectors n of equal |n|, which contains -n with n, and reports one value
  per shell; k = 0 is the uniform mode a₀ = L^{-d/2} ∫ ψ. At k ≠ 0 f is averaged over regrown
  ends as below. The data that the k = 0 sums and the n(r) histogram hold do not
  give G at k ≠ 0: the former keep no displacement, and the latter only the radial distance
  at g = 1, binned. G(k, t) is therefore one accumulator over the shells, of which the uniform
  mode is the first row. With `MomentumGrid()` every vector n of the cube |n_a| ≤ n_max is a
  row of its own, with the same sample loop: on a lattice the vectors of one shell, such as
  (1, 0) and (0, 1) of a rectangular cell or (5, 0) and (4, 3) of a square one, are
  inequivalent, and their mean is not the momentum distribution in any direction.

  For ideal bosons on a head cycle of k′ particles the displacement is that of an open chain
  of ℓ = k′M - g links, so G(k, gτ) = Σ_{k′} W_{k′}(g) Z_{N-k′} ⟨cos(k·(h - t))⟩_ℓ / (Z_N L^d). For a
  potential that is a sum over the coordinates and even in each, the moment is the product
  Π_a c_{|n_a|}^{(ℓ)} of the one-coordinate moments of §12.6, whose sine parts vanish, and on
  the free torus c_q^{(ℓ)} = e^{-λℓτ(2πq/L)²} gives

      G(k, gτ) = Σ_{k′} e^{-λk²(k′β - gτ)} Z_{N-k′}/Z_N = e^{λk²gτ} n_k ,

  with n_k the canonical occupation of the mode k. At k = 0 it is n₀ = Σ_{k′} Z_{N-k′}/Z_N at
  every g, as below. G(k, 0) is the momentum distribution n_k.
- **`CondensateFraction`**: f = 1/L^d on the closed link of g = 1, with b = N instead of 1 for a
  closed configuration, which is G(0, 0)/N. On a torus the occupation
  of the zero-momentum mode per particle is the condensate fraction of the finite box. It is
  also (1/N) ∫ n(r) dr over the box with n of the next item, and in the thermodynamic limit,
  where n(r) tends to a constant at long range, that constant. A confining potential has no
  zero-momentum mode, so the estimator is refused there.
- **`OneBodyDensityMatrix`**: f = [|h - t| ∈ bin] / v_bin on the closed link of g = 1, with b = N,
  averaged over regrown ends as below, with the minimum-image
  distance and v_bin the volume of the spherical shell of the bin, which gives the shell
  average of n(r) = (1/N) ∫ ρ₁^(M)(x + r, x) dx. Every shell lies in the minimum-image cell
  when r_max ≤ L/2, which the constructor requires. In units of the density n(0) = 1 at every M.
  For free bosons on the ring n(r) = (L/N) Σ_k ρ_T(r; kβ) Z_{N-k}/Z_N, whose
  shell integrals are sums of error functions over the images.
- **`RegionDensityMatrix`**: the density matrix projected on K disjoint regions A_k (the cells
  of a grid, or shells such as the sites and rings of a lattice), in the orthonormal basis of
  their normalised indicator functions φ_k = 1_{A_k}/√|A_k|. For k ≤ l,
  f = [φ_k(h) φ_l(t) + φ_l(h) φ_k(t)]/2 on the closed link of g = 1, with b = N, which gives

      ρ_kl/⟨N⟩ = ∫∫ φ_k(x) ρ₁^(M)(x, y) φ_l(y) dx dy / ⟨N⟩.

  The symmetrisation is exact and lowers the variance of the off-diagonal elements: ρ₁^(M) is
  symmetric in x and y (§52). A worm whose ends lie in regions k ≠ l
  therefore adds half its weight to element (k, l) of the packed upper triangle, and one with
  both ends in region k its full weight to (k, k); an end outside every region adds nothing.
  At gap one, `RegionDensityMatrix` averages this same symmetrised product over the
  independently regrown head and tail candidates with weights aᵢbⱼ. Since the indicator
  factors depend on one end each, the conditional average is exactly the regrowth estimator
  derived below; the shared denominator and symmetrisation are unchanged.
  The matrix is positive semidefinite in expectation, its elements are ratios with the
  shared denominator of `OneBodyDensityMatrix`, and the off-diagonal element of two regions
  measures their phase coherence, |ρ_kl| ≤ √(ρ_kk ρ_ll) by Cauchy-Schwarz.

  For the restricted oscillator functions, which are not orthonormal in the finite box, let
  S_kl = ∫ φ_k(x) φ_l(x) dx and A_kl = ∫∫ φ_k(x) ρ₁^(M)(x, y) φ_l(y) dx dy/⟨N⟩. The
  occupations are the generalized eigenvalues of A v = λ S v, equivalently the eigenvalues
  of S^{-1/2} A S^{-1/2}; this makes them independent of the chosen coordinates in the same
  function span (ADR 0077).

  Its largest eigenvalue λ₀ is that of ρ₁^(M)/⟨N⟩ within the span of the
  regions. By the Rayleigh-Ritz principle it is at most the largest eigenvalue of the full
  ρ₁^(M)/⟨N⟩, the Penrose-Onsager fraction at finite M, and converges to it from below as the
  cells shrink. The trace of ρ₁^(M)/⟨N⟩ is one, so no fraction exceeds one. On a torus
  without a potential ρ₁^(M) depends on x - y only, so the matrix of a grid of cells commutes with
  the translations of the grid, the uniform vector is an eigenvector with eigenvalue G(0, 0)/N,
  the condensate fraction of `CondensateFraction`, and no other exceeds it, since the
  zero-momentum mode is the most occupied. `natural_orbital` reports λ₀ per particle; the tests
  compare it with the exact finite-M matrix and its eigenvalue.

  `occupations` applies the same jackknife separately to every eigenvalue in descending
  order. `coherence(ρ, k, l)` applies it to ρ_kl/√(ρ_kk ρ_ll); this reader is undefined when
  either diagonal occupation is zero, and its error requires the coherence to be a smooth
  function of the matrix.

  λ₀ is a nonlinear function of the elements, so its error is not that of one ratio. The
  largest eigenvalue of a noisy symmetric matrix exceeds that of its mean by
  Σ_{j≠0} ⟨|δρ_{0j}|²⟩/(λ₀ - λ_j) to second order, a bias of order 1/n. `natural_orbital`
  takes the delete-one-block jackknife over the k complete blocks of §16: with θ the largest
  eigenvalue of the ratios of all k blocks and θ₍ₗ₎ that with block l left out,

      λ₀ ≈ k θ - (k - 1) θ̄,    error² = (k - 1)/k Σ_l (θ₍ₗ₎ - θ̄)²,

  θ̄ the mean of the θ₍ₗ₎. The correction removes the bias of order 1/n, and for a linear
  function the error equals the batch-means error of §16 to first order. The k
  eigendecompositions cost O(k K³) once per reading, nothing per sample.

**End regrowth.** At a G sample with gap g let h be the head, h⁻ the bead before it, t the
tail and t⁺ the bead after it. The head has one present link, h⁻ → h on slice j_h - 1, and the
tail one, t → t⁺ on slice j_h + g (mod M); the g absent links between them couple the two ends
to nothing. The pair action couples links of one slice only, and the two present links share a
slice only at g = M - 1. Hence, unless g = M - 1 and either a pair interaction is present or
the open chain is the one link t → h (a head cycle of one particle, h⁻ = t), the extended weight
of §12 given every other bead is a product, and h and t are independent with the densities

    π_h(x) ∝ ρ_T(h⁻, x; τ) w_h(x),    w_h(x) = e^{-τV(x)} Π_q e^{u(h⁻ → x, link of q)} ,
    π_t(x) ∝ ρ_T(x, t⁺; τ) w_t(x),    w_t(x) = e^{-τV(x)} Π_q e^{u(x → t⁺, link of q)} ,

with the pair action u against the present link of every other particle q on the same slice,
and V the effective potential W under `TakahashiImada`. At g = 1 a `System` has M ≥ 3, so the
condition always holds there.

The estimator replaces f(h, t) by its average over K + 1 candidates of each end. Candidate 0 is
the stored end, x₀ = h; candidates 1..K are drawn from ρ_T(h⁻, ·; τ), a free Gaussian step of
variance 2λτ per axis wrapped into the box. The joint density of the candidates is
π_h(x₀) Π_{i≥1} ρ_T(h⁻, x_i). Given the unordered set {x₀, .., x_K}, the probability that the
stored end is x_i is therefore

    π_h(x_i) Π_{j≠i} ρ_T(h⁻, x_j) / Σ_l π_h(x_l) Π_{j≠l} ρ_T(h⁻, x_j) = w_h(x_i) / Σ_l w_h(x_l) = a_i ,

because the common factor Π_j ρ_T(h⁻, x_j) cancels. Hence E[f(h, t) | set] = Σ_i a_i f(x_i, t), and
the same holds for the tail with weights b_j. The two ends are independent given the rest, so

    f̃ = Σ_{i,j} a_i b_j f(x_i, y_j)

has the expectation of f(h, t) in the G sector for every K, and replaces f in the estimator
without a change of normalisation. The estimators then multiply a_i and b_j by the ratio of the
weight that they need to the one that is sampled (§52), and at t = 0 draw one closing link from
each candidate. The weights a_i and b_j lie in [0, 1]; an importance weight
w(x_i)/w(h) relative to the stored end alone would be unbounded where w(h) is small. K = 0 is
the stored ends. Where the condition fails the estimator keeps the stored ends: whether it
holds depends on g, the slices, the permutation and the interaction, all of which the
expectation conditions on, so the mixture stays unbiased. Each regrowth costs 2K Gaussian
steps in d dimensions and 2(K + 1) evaluations of V and of N - 1 pair actions.

**Which estimators gain.** f̃ is the conditional expectation of f over the ends, so it lowers
the variance by the part that the ends alone carry, and not at all where f does not depend
on them.

- **n(r)**: f̃ bins all (K + 1)² head-tail distances of the closed link with the weights a_i b_j.
- **G(k, gτ)** at k ≠ 0 and every gap: f = cos(k·(h - t)), and

      f̃ = Σ_{i,j} a_i b_j cos(k·(x_i - y_j)) = Re[(Σ_i a_i e^{ik·x_i}) (Σ_j b_j e^{ik·y_j})^*] ,

  so the cost is linear in K per momentum vector: one complex exponential per axis and
  candidate, n_max products for the other harmonics, and one product over the axes per
  candidate and vector. One set of candidates serves every row of the sample, a shell or a
  vector of the grid.
- **G(0, gτ) and `CondensateFraction`**: f = 1/L^d does not depend on the ends, so the
  estimate is (Σ_i a_i)(Σ_j b_j)/L^d. For a free system the weights of §52 sum to one, so
  `CondensateFraction` and `GreensFunction` with n_max = 0 read neither the ends nor the plane
  waves and draw nothing. With n_max > 0 the uniform mode is computed with the other shells from
  the candidates and equals the n_max = 0 value to 10⁻¹² relative. With a potential or an
  interaction the sums are those of the half weights and of the closing link, and the regrowth
  averages them over the candidates. Without a potential and without coupled forces the bead
  weight D of an end is constant, the pair action cancels from Σ_i a_i = D^{-1/2}, and G(0, gτ)
  reads the stored ends alone; only the closing link at t = 0 is regrown.

**Gain.** ADR 0047 (n(r)) and ADR 0049 (G(k, gτ)) record the measurements behind K = 4,
the default of both. On short chains the efficiency at fixed error grows about eightfold for
n(r) and tenfold for G(k ≠ 0, gτ), at 1.1 to 1.3 times the run time. The gain falls with M: a
candidate lies within √(2λτ) per axis of the neighbouring bead, which spans fewer bins as τ
shrinks, and the share of G samples with gap 1 falls with the number of gaps. For G it grows
with |k|, because the phase of a high harmonic is decorrelated by one link, and falls with the
length of the open chain, whose end links carry a smaller part of the displacement; on a long
chain the regrowth breaks even at the lowest shell and wins above it. With a pair interaction
the gap M - 1 is not regrown and pays the run time alone.

The draws take the observer stream the estimator is handed (the stream of its position in the
tuple of observables, keyed by its chain), never the generator of the moves, so measuring with
K > 0 leaves the chain as it is on every executor. A bias check over 1002
replicas at K = 4 finds every value of G within 1.6 errors of the exact finite-M one (ADR
0049).

The replica spread is an error bar of these ratios on the systems of §12.5 on which Close is
bounded, for the same reason as for the G fraction.

**Validated by** `test/observables/greens_function.jl`, `one_body_density_matrix.jl`, `end_regrowth_harmonic.jl`, `end_regrowth_contact.jl` and `worm_estimators_contract.jl`: G(k, gτ), the condensate fraction
and n(r), with the end regrowth at K = 4, of one to three bosons in the trap on the torus of
§12.5, free on rings and tori, in a periodic well (which separates the gaps and the two axes
of the grid), with pair interactions and under `TakahashiImada`, against
`test/helpers/worm_references.jl` over 24 replicas.
`test/observables/region_density_matrix.jl` compares `RegionDensityMatrix` and its largest
eigenvalue with the exact finite-M matrix of ideal bosons (`region_matrix_reference`) on cells
and shells, canonical and grand canonical; on the free ring and torus the eigenvalue equals
`CondensateFraction` chain by chain.

### 12.8 Grand-canonical ensemble: Insert, Remove and the compressibility

**Target.** With `GrandCanonical(μ; capacity)` the particle number N varies in 0..capacity.
The labelled Z-sector weight of §1 becomes

    π(X, N) ∝ e^{βμN} / N! · Π_{links} ρ_T · Π_{beads} e^{-τV} · Π_{pairs} e^{u}

and a G configuration with n stored worldlines, the open one included, carries
e^{βμn}/n! · C(n) · (the product over its present beads and links), with C(n) of §12 at
N = n. The G sector holds n slots whatever the gap, so the factor e^{βμn} does not change
along a worm: `Swap`, `Displace`, `Reshape` and the steps of `AdvanceRecede` by k < M links
keep n and their acceptances are those of §4, §5, §12.2 and §12.3; its steps by a whole
worldline change n by one (§12.10). The thesis instead weighs each present link with e^{τμ},
which puts e^{±kτμ} into Advance/Recede; both are valid G weights, as §12 shows for any choice
that leaves the Z sector alone, and ours keeps every canonical move unchanged. A G-sector
estimator that needs the thesis's weight multiplies by e^{-τμg}. Open/Close keep n, so μ
cancels from them.

**Labels.** The weight of a configuration does not depend on which labels its worldlines
carry, and every move picks particles uniformly or by their positions, so the chain on
labelled configurations lumps onto configurations of unlabelled worldlines. A class of n
distinct worldlines has n! labelled members, and its weight is e^{βμn} times the product,
without the 1/n!. Insert puts the new worldline in slot N + 1, and Remove deletes slot p and
moves slot N into it (`remove_worldline!`): from any member of a class each reaches exactly
one member of the target class, so in the lumped chain each is the other's unique inverse,
and detailed balance is checked with the unlabelled weights.

**Insert** (Z, N → G, N + 1), with probability 1/2 when `OpenClose` acts in Z (Open takes the
other half). Pick the tail slice j_t uniformly among M, the gap g uniformly in 1..m̄ and the
tail position x from a density q on the box, then draw the M - g links of the new worldline as
a free walk from x (`free_walk!`), which ends at the head on slice j_t + M - g. The g - 1 beads
between head and tail are absent. The proposal density is

    T_insert = (1/2) (1/M) (1/m̄) q(x) Π_{new links} ρ_T(τ),

since the wrapped walk has the image-summed link density of §1.

**Tail density.** Any q that is positive on the whole box, exact to sample and exact to
evaluate gives a valid pair of moves, because q enters T_insert and nothing else; it changes
only how often an insert lands where it is accepted. q depends on x alone, not on the
configuration, so Remove evaluates it at the tail of the worldline it deletes without
reconstructing anything. By default (`AnalyticTail`) the potential type chooses it at compile time;
`AdaptiveTail` learns it on a grid (§43). The analytic choices are:

- q(x) = L^{-d}, uniform, for every potential that does not say where the particles are.
  Drawn as x_a = wrap(L(u_a - 1/2)) with u_a uniform in [0, 1).
- In a `HarmonicTrap` or a `PotentialSum`, the Gaussian of standard deviation σ_a along axis a
  about the origin wrapped into the box,

      q(x) = Π_a (2πσ_a²)^{-1/2} Σ_n e^{-(x_a + nL_a)²/(2σ_a²)},

  with σ_a = min(s_a, L_a) and s_a the one-particle cloud size of the trap with the strength k_a of
  the axis. In a sum k_a is the sum of the strengths of its trap terms, and s_a the smallest of the
  clouds of that trap and of the other confining terms. A
  normal draw y_a of standard deviation σ_a wrapped into the box, x_a = wrap(y_a), has exactly
  this density: every y_a = x_a - nL lands on x_a, so the density of x_a is the sum over the
  images n. Nothing is truncated or redrawn, so no correction enters. The image sum is that of
  the torus propagator (§1, `image_weight`) with c = 1/(2σ_a²); σ_a ≤ L_a keeps the images it leaves
  out below the double-precision resolution of the sum. A periodic axis with k_a ≤ 0 has an infinite
  cloud, so σ_a = L_a, and q is uniform to a relative 2e^{-2π²}, about 10⁻⁸, per coordinate.

The thermal cloud is the marginal of one bead of a single particle in the trap in the
continuum limit, which is what a worldline of its own, the inserted one, follows in an ideal
gas. Then e^{-τΣV_new}/q(x) is close to constant over the draws and the insert acceptance does
not fall with the volume L^d of the box, as it does for the uniform q.

**Remove** (G, N + 1 → Z, N), with probability 1/2 when `OpenClose` acts in G (Close takes
the other half), if the open worldline is a particle of its own, `next[p_h] = p_h`; otherwise
the attempt is the identity. It deletes that worldline: T_remove = 1/2. Removing the inserted
worldline gives back X, and inserting a worldline of its own of gap g at the tail of Y gives
back Y, so the pair is unique in both directions.

**Acceptance.** The new worldline brings M - g links and M - g + 1 beads, and the walk density
cancels its kinetic weight:

    A_insert = min(1, e^{βμ} C(N + 1) M m̄ / q(x) · e^{-τΣV_new + Σu_new})
             = min(1, w e^{βμ} (4πλm̄τ)^{-d/2} / ((N + 1) q(x)) · e^{-τΣV_new + Σu_new})

and A_remove is the inverse ratio at N + 1 stored worldlines, with the removed beads and
links, q at the removed tail and the m̄ the worm recorded. For the uniform q the factor
1/q(x) is L^d. The 1/(N + 1) is that of C; with labelled weights it
would arise from the 1/N! together with a uniform choice of the new label, which the
lumping makes unnecessary. An insert into a full system (N = capacity) is the identity: the
target is restricted to N ≤ capacity, and no transition crosses the restriction.

N = 0 is a valid Z configuration. `Displace`, `Reshape` and Open act on it as the identity,
and Insert leaves it.

**Compressibility.** In the grand-canonical ensemble ∂⟨N⟩/∂μ = β⟨δN²⟩, so

    κ_T = (1/n²) ∂n/∂μ |_{β,V} = β V ⟨δN²⟩ / ⟨N⟩²,   n = ⟨N⟩/V,

with V the product of the periodic sides of the cell: n is the number per area in a slab, per length in a
tube, and ⟨N⟩ itself in a cell without a periodic side, where V = 1.

`Compressibility` accumulates N² and N jointly (`RatioAccumulator`) and estimates
κ_T = βV(⟨N²⟩ - ⟨N⟩²)/⟨N⟩² from the two means. Its error is that of the linearised series
c_a N² + c_b N with c_a = βV/⟨N⟩² and c_b = -2βV⟨N²⟩/⟨N⟩³, the gradient of κ_T in the two
means, under the blocking of §16.

**G-sector estimators.** The ratio of §12.7 holds sector by sector in n: a G configuration
of n stored worldlines has the weight e^{βμn} C(n) times that of the canonical extended
ensemble of n particles, and `measure!` divides each open sample by the C(n) M of its own n.
Summing over n,

    ⟨a⟩ / ⟨b = 1⟩ = Σ_n P(n) Σ_g ∫∫ f G_{M,n} ,   P(n) = e^{βμn} Z_n / Σ_m e^{βμm} Z_m ,

the average over the particle number of the canonical estimate, with G_{M,n} the Green's
function of n particles propagated with H. `GreensFunction` is this average unchanged: the
grand-canonical Green's function ⟨ψ†(y, t) ψ(x, 0)⟩ propagated with K = H - μN is
e^{-μt} times it, because ψ lowers N by one for the time t. A quantity per particle is not
an average of per-particle samples: dividing each open sample by its own n would give
Σ_n P(n) G_n/n, which is not the fraction ⟨n₀⟩/⟨N⟩ of the ensemble. `CondensateFraction` and
`OneBodyDensityMatrix` therefore take b = N for a closed configuration, so the denominator
is ⟨N⟩ and

    n₀/N = Σ_n P(n) G_n(0) / Σ_n P(n) n ,   n(r) = Σ_n P(n) ∫ ρ₁,ₙ^(M)(x + r, x) dx / Σ_n P(n) n .

In the canonical ensemble b = N is a constant and both reduce to §12.7. The pair
distribution, the cycle distribution and the winding superfluid fraction divide by a
function of N as well; §12.9 gives them the same form.

**Exact references.** P(N) ∝ e^{βμN} Z_N on N = 0..capacity, with the canonical finite-M
Z_N and E_N of §11: from the cycle recursion for ideal bosons in the trap and on the ring,
and for two bosons with a harmonic pair interaction from the separation into centre of mass
and relative coordinate (Z_2 = (Z_id + Z_ex)/2). ⟨N⟩, κ_T and ⟨E⟩ = Σ_N P(N) E_N follow.

**Validated by** `test/moves/detailed_balance_grand_canonical.jl`, `OpenClose` dominating:
⟨N⟩, κ_T and the energy of ideal bosons in a trap and in a large box, under `TakahashiImada`
at τ = 2 (where the correction (τ²/24)x² of an inserted worldline is large), with a harmonic
pair, and free on a ring, against the exact values, P(N) by Hotelling's test. Every factor of
A_insert and A_remove, removed or altered one at a time, fails one of these (q without its
image sum: ⟨N⟩ 7.4 against 4.1). No exact grand-canonical reference exists for a pruned
interaction, so `test/moves/grand_canonical.jl` covers it through `check_invariants` while N
runs through 0..capacity. `test/observables/worm_estimators_grand_canonical.jl` compares the
G-sector estimators of free bosons on a ring with the P(n) averages of the canonical
references of §12.7.

### 12.9 Estimators per particle in the grand-canonical ensemble

**Ratio of averages.** `PairDistance`, `PermutationCycles` and `WindingSuperfluidFraction`
estimate a quantity per particle or per pair, a/b with b a function of N: b = M N(N - 1)/2
for the pairs of all slices, b = N for the particles, b = 2dλβN for the superfluid fraction.
In the grand-canonical ensemble the estimate is ⟨a⟩/⟨b⟩, a ratio of two ensemble averages,
not the average ⟨a/b⟩ of the per-sample ratios. The reason is that the physical quantity is
a ratio of two extensive averages of the ensemble. The fraction of the particles in cycles
of length k is the mean number of such particles over the mean number of particles; the
superfluid fraction is the superfluid density over the density; the mean square pair
distance is the second moment of the two-body density ρ₂(r₁, r₂), whose integral is
⟨N(N - 1)⟩. The average of the per-sample ratios instead weighs every configuration alike
whatever its N, Σ_N P(N) a_N/b_N, which is no property of the ensemble, and it is undefined
where b vanishes (N = 0, or N < 2 for the pairs). The two agree when N does not fluctuate:
in the canonical ensemble, and in the thermodynamic limit, where δN/N → 0. In the finite
ensemble restricted to N ≤ capacity, which the sampler samples exactly, only the ratio of
averages is the thermodynamic quantity, as for `CondensateFraction` in §12.8.

**Winding superfluid fraction.** The derivation of §14 carries over with the grand
potential Ω in place of F. With the walls moving at v, a configuration of N particles and
winding W carries the phase e^{i m v·WL/ħ} and the weight e^{βμN} of the ensemble, so

    e^{-β(Ω_v - Ω_0)} = ⟨e^{i m v·WL/ħ}⟩ ,    β ∂²Ω_v/∂v² |_{v=0} = (m²L²/ħ²) ⟨W²⟩/d

with the average over the grand-canonical ensemble. The normal mass is ∂²Ω_v/∂v² at fixed
μ, and the total mass is m⟨N⟩, hence

    ρ_s/ρ = L² ⟨W²⟩ / (2 d λ β ⟨N⟩) .

At fixed N it is the canonical F_v, and the two derivatives agree to O(v²): Ω_v is the
Legendre transform of F_v, ∂Ω_v/∂v = ∂F_v/∂v at the stationary N, and the correction from
the change of that N with v carries ∂²F/∂v∂N, which vanishes at v = 0 since F_v is even in v.
The local profile of §14 is a ratio of sums over the samples already, so in the
grand-canonical ensemble it is ρ_s(r)/ρ(r) with

    ρ_s(r) = (L/(2dλβ)) ⟨W · Σ_l X_l δ(r - r_l)⟩ ,    ρ(r) = ⟨Σ_beads δ(r - r_b)⟩ / M ,

both grand-canonical averages. The sum rule of §14 holds configuration by configuration, so
∫ρ_s(r) dr = L²⟨W²⟩/(2dλβ) = ⟨N⟩ ρ_s/ρ and ∫ρ(r) dr = ⟨N⟩: the profile weighted by the
density averages to the global fraction.

**Cycles and pairs.** The fraction of the particles in cycles of length k is ⟨n_k⟩/⟨N⟩,
with n_k the number of particles in cycles of length k; Σ_k n_k = N, so the fractions add up
to one, and the exchange fraction is 1 - ⟨n_1⟩/⟨N⟩. `distribution` divides the counts
summed over the samples by their sum, which is this ratio in both ensembles; the lengths run
to the capacity. The mean square pair distance is ⟨Σ_j Σ_{p<q} r²_{pq}⟩/⟨M N(N - 1)/2⟩, and
the pair-distance distribution, the histogram summed over the samples divided by its sum,
is ⟨histogram⟩/⟨pairs below rmax⟩: the distribution of the distance in the two-body density
of the ensemble, conditioned on r < rmax as in the canonical ensemble. A configuration with
N particles thus counts with its N, or with its N(N - 1)/2 pairs.

**One mechanism, both ensembles.** Each sample is the pair (a, b). The grand-canonical
estimators accumulate the two series in a `RatioAccumulator` and estimate ⟨a⟩/⟨b⟩ with the
error of the linearised series (a - Rb)/⟨b⟩ (§16). In the canonical ensemble b is a
constant, ⟨a⟩/⟨b⟩ = ⟨a/b⟩ and the linearised series is a/b - R: a `BinningAccumulator` of a/b
gives the same mean and error, and keeps the canonical numbers bit for bit, which a ratio
of two sums would change by rounding. The ensemble type selects the accumulator when the
observable is built (`per_particle_accumulator`), and an observable built for one ensemble
refuses a system of the other. An empty configuration adds a = b = 0 to both series; when
⟨b⟩ = 0, `estimate` throws.

**Exact references.** P(N) ∝ e^{βμN} Z_N on N = 0..capacity as in §12.8, with the canonical
finite-M values of each N. For ideal bosons on a ring, n_k of N particles averages to
z_k Z_{N-k}/Z_N, and ⟨W²⟩_N is the twisted-boundary sum of §13, so
⟨n_k⟩ = Σ_N P(N) z_k Z_{N-k}/Z_N and ⟨W²⟩ = Σ_N P(N) ⟨W²⟩_N. For bosons in the harmonic
trap with the pair potential κr²/2, Σ_{p<q}|x_p - x_q|² = N Σ_p |x_p|² - N²|X|², so N bosons
are N ideal bosons at ω′ = √(1 + Nκ) whose centre-of-mass ring, closed under every
permutation, has ω = 1: Z_N is the ideal-boson recursion at ω′ times z_cm(1)/z_cm(ω′)
(`pair_ladder`, the primitive counterpart of `ti_pair_ladder`). The
canonical ⟨r²⟩ per pair and exchange fraction of N = 2 and 3 then give
⟨r²⟩ = (P(2) r²₂ + 3P(3) r²₃)/(P(2) + 3P(3)) and the exchange fraction
(2P(2)p₂ + 3P(3)f₃)/⟨N⟩. The pair-distance distribution takes the same weights. In one
dimension x_p - x_q at one slice is a Gaussian mixture over the permutation classes. For
N = 2 the relative coordinate (mass 1/2) is periodic or antiperiodic. For N = 3 the Jacobi
modes q₁ = (x₁ - x₂)/√2 and q₂ (mass 1) are periodic for the identity, and a cycle of three
turns the (q₁, q₂) plane by ±2π/3, which keeps the covariance isotropic, so
Var(x_p - x_q) = 2v(2π/3) with v(φ) the variance of a ring twisted by φ. A transposition
makes the mode along its own pair antiperiodic and the one across it periodic; a given pair
is that pair with probability 1/3 and lies at 60° to it otherwise, with variances 2v(π) and
(v(π) + 3v(0))/2 (`trapped_pair_mixture`). The distribution of the distance below a is then
Σ_N P(N) N(N - 1)/2 F_N(a) normalised, F_N the probability of |x_p - x_q| < a in the
mixture of N. For ideal bosons on a ring in a periodic potential the local winding fraction is the ratio of the superfluid weight and the bead density summed over the
samples, so with the canonical Z_N ρ_s,N(x) and Z_N ρ_N(x) of §14, which carry the common
factor Z_N, it is Σ_N e^{βμN} Z_N ρ_s,N(x) / Σ_N e^{βμN} Z_N ρ_N(x) integrated over each bin,
and the global fraction Σ_N e^{βμN} Z_N ∫ρ_s,N / Σ_N e^{βμN} N Z_N
(`grand_canonical_winding_profile`).

**Validated by** `test/observables/per_particle_grand_canonical.jl` (exchange, winding and
cycle fractions on a ring and ⟨r²⟩ in a trap against the exact ratio of averages, which the
average of per-sample ratios misses by 6 to 34 errors), `test/distributions/pair_distance.jl`
(the pair-distance distribution, which refuses the per-sample weights at p ~ 10⁻¹³) and
`test/scenarios/lattice_ring_superfluid.jl` (the local winding fraction of up to three bosons
on a ring with two wells, which refuses the per-sample average at 11 errors).

### 12.10 Grand-canonical ensemble: a whole worldline at either end of the worm

**Why.** Insert and Remove (§12.8) change N only through a worm that is a worldline of its own,
`next[p_h] = p_h`. Every accepted insert is matched by an accepted remove, so the rate of
changes of N is at most the fraction P(own | G) of G configurations of that kind, a property
of the target. In a degenerate cloud the worm mostly sits in a long exchange cycle and that
fraction is small (0.085 at ⟨N⟩ = 20, 0.034 at ⟨N⟩ = 43 in the contact clouds of ADR 0046).
The steps below add or remove a worldline wherever the worm is. In those clouds they raise the efficiency at fixed
error of ⟨N⟩ by about 2.6 at ⟨N⟩ = 43 and 1.8 at ⟨N⟩ = 20 with the move set of 0046, and lose
nothing at ⟨N⟩ = 2.3 (docs/architecture/decisions/0055-advance-recede-by-a-whole-worldline.md).

**The step.** In the grand-canonical ensemble `AdvanceRecede` picks, after the end (head or
tail) and the direction (advance or recede) with probability 1/2 each, the step k uniformly
among 1..K and M, each with probability 1/(K + 1), K = min(slices, m̄ - 1). For k ≤ K it is
the step of §12.2. For k = M:

- **Advance** at the head: a free walk of M steps (`free_walk!`) from the head, forwards in
  imaginary time; its M beads lie on the M slices after the head, one each, and the last is the
  new head, on the head's slice. At the tail: the same walk from the tail backwards; the last
  bead is the new tail, on the tail's slice. The gap g and its slices are unchanged, the open
  worldline gains M links and M beads, and the number of stored worldlines grows from n to
  n + 1. Refused (the identity) at n = capacity.
- **Recede** at the head: the M links before the head and the M beads ending at the head
  leave, and the bead M links before the head becomes the head. At the tail: the M links
  after the tail and the M beads starting at the tail leave, and the bead M links after the
  tail becomes the tail. n falls by one. Allowed only when the cycle that holds the worm spans
  two particles or more, `next[p_h] ≠ p_h`.

**Validity of recede.** If the worm's cycle spans k ≥ 2 particles, the open chain from tail
to head has kM - g ≥ 2M - g > M links, so the M removed links are present, the M removed beads
do not include the other end, and the shorter chain keeps (k - 1)M - g ≥ M - g ≥ 1 links. If
k = 1, removing M links would remove the worm itself; that transition is Remove's. An advance
from a cycle of k gives one of k + 1 ≥ 2, so every advance can be receded, and a recede from
k gives k - 1 ≥ 1 particles, from which the advance is always proposed below the capacity: the
two are each other's inverse at the same end. Their selection probability,
(1/4) · 1/(K + 1), is the same in both directions, because K depends on the state only through
m̄, which no move of an open worm changes.

**Storage.** M consecutive beads of a chain lie on M distinct slices, so they fill one
worldline's worth of storage, spread over the two particles whose chain they cross. Let
(a, σ - 1) be the bead before the first added or removed one, σ ∈ 2..M + 1: the head for an
advance at the head, the bead before the tail at the tail. Advancing inserts a particle
q = n + 1 after a: q takes the beads, links and successor that a had from slice σ on, a takes
the first M - σ + 1 new beads on its slices σ..M, q the other σ - 1 on its slices 1..σ - 1, and
next[a] = q (`splice_worldline!`). Receding is the inverse (`excise_worldline!`): a takes the
beads and successor of b = next[a] from slice σ on and b leaves; the last particle then takes
b's label (`relabel_last!`, as in Remove). A worm head among the moved beads keeps its
position in the chain and changes its label with them. Only labels change besides the added
or removed beads, so by the lumping of §12.8 the pair is unique in both directions on
configurations of unlabelled worldlines: from any labelled member of a class the advance with
a given walk reaches one member of the target class, and the recede from any member of that
class reaches one member of the first.

**Acceptance.** The G weight of n stored worldlines is e^{βμn} C(n) × (the product over present
beads and links), and C(n + 1)/C(n) = n/(n + 1), the only n-dependence of C (§12). The added
links carry Π ρ_T(τ), which the walk proposes with exactly that density (§1, §12.2), so with
the potential and pair action of the M new beads and links,

    A_advance = min(1, e^{βμ} n/(n + 1) · e^{-τΣV_new + Σu_new}),
    A_recede  = min(1, e^{-βμ} n/(n - 1) · e^{τΣV_removed - Σu_removed}),

with n the stored worldlines before the step and V the bead potential of the action (W under
`TakahashiImada`, §17). Neither w nor m̄ enters: both are the same before and after. Σu runs
over the pairs of a new link with every present link on its slice, other links of the open
cycle included; two new links never share a slice. The factor n/(n + 1) is that of C, not a
labelling factor: in labelled weights the extra 1/(n + 1) of the 1/n! of §12.8 cancels against
the n + 1 labels the new worldline could take.

**Interaction with the other worm moves.** Each component of the mixture keeps detailed
balance with respect to the same extended target, so the order and weights of the moves do
not matter. Insert and Remove (`OpenClose`) connect Z and G configurations whose worm is a
worldline of its own, and a whole-worldline step connects G configurations of n and n ± 1
that differ by a segment of M links of the worm's cycle; the transitions are disjoint, and an
advance at the tail of an own worldline produces a cycle of two, not an Insert. The capacity
restricts the target to n ≤ capacity in both sectors, and a refused advance is the identity,
as a refused insert is (§12.8). The canonical ensemble keeps K choices of k and draws the
same random numbers as before.

**Validated by** `test/moves/detailed_balance_grand_canonical.jl` ("AdvanceRecede by whole
worldlines": ⟨N⟩, κ_T and the energy of ideal, Takahashi-Imada and interacting bosons, with
the shift each dropped factor causes) and `test/moves/grand_canonical.jl` (`check_invariants`
after every step, which a wrong relabelling fails).

## 13. Winding number (`WindingNumber`)

Follow a permutation cycle of k particles through its kM links in unwrapped coordinates,
adding the displacement of each link in turn. The walk ends on a periodic image of its
first bead, so the displacements of the cycle add up to a lattice vector of the torus.
Summed over all cycles of a closed path, W_a = (1/L) Σ_links (displacement)_a is the
winding number: how many times the paths go round the box in coordinate a.

**W is not a function of the configuration.** The configuration stores wrapped beads, and
the weight of a link is the sum over its images (§1). The link l with minimum-image
displacement Δ_l in coordinate a went to the image n with probability

    p_l(n) = exp(-(Δ_l + nL)²/(4λτ)) / Σ_n′ exp(-(Δ_l + n′L)²/(4λτ))

independently of every other link and coordinate, because π is a product over links and the
image sum of each factor is a product over coordinates. The winding of the path is then

    W_a = W⁰_a + Σ_l n_l ,      W⁰_a = (1/L) Σ_l Δ_l

with W⁰ the integer winding of the path that takes the nearest image of every link. Any
average of a function of W is the average over configurations of its conditional
expectation over the n_l, which the estimators evaluate in closed form:

    E[W_a² | X] = (W⁰_a + Σ_l ⟨n_l⟩)² + Σ_l Var(n_l)
    P(W_a = w | X) = (δ_{W⁰_a} ∗ p_1 ∗ p_2 ∗ … )(w)

with ⟨n_l⟩ = (⟨X_l⟩ - Δ_l)/L and Var(n_l) = Var(X_l)/L² from the moments of the link
displacement X_l = Δ_l + n_lL that the energies use (`image_moments`), and ∗ the convolution
over the integers (`spread_over_images!`). `estimate` averages Σ_a E[W_a² | X], and `distribution`
the conditional distribution, over the samples. Averaging over the images instead of
drawing them leaves the mean unchanged and can only lower the variance.

In a box much larger than √(λτ) every p_l is one at n = 0 in double precision, W = W⁰, and
a sample is the integer winding of the stored path. The code finds the longest link
coordinate while it sums the displacements and takes that branch when no image can
contribute (`images_vanish`, the rule of §3), so the image terms cost nothing there.

The convolution is carried on W - W⁰ and is exact. Each link moves it by at most the image
reach r of the box, the largest |n| whose weight can change a sum of at least one in double
precision (`image_reach`): the image terms n are largest at |Δ| = L/2, where they are
exp(-cL²n(n-1)) + exp(-cL²n(n+1)) with c = 1/(4λτ). The N M links of one coordinate
therefore keep W - W⁰ within ± N M r, and the buffers of `WindingNumber` have that length,
so no partial sum leaves them. After each link the entries at either end that are exactly
zero are dropped from the range carried, which leaves every sum unchanged bit for bit. The
range then follows the spread of the distribution where it is representable in double
precision, of order √(N M) windings, instead of growing by the reach of every link, and a
sample costs of order (N M)^{3/2} rather than (N M)² operations. Only at the end are the windings outside -wmax..wmax left out, so the
reported P(W) does not depend on wmax beyond that conditioning. A fixed window around
-wmax..wmax would not do: partial sums of the link images leave it and come back, and on a
ring with L²/(4λτ) = 2 and M = 256 a margin of 8 windings lost about 1 % of P(-2) for
wmax = 2.

The nearest-image winding alone is biased when links carry image weight. For one free
particle on a ring with L = 2, β = 1 and M = 4 (5 % per link) it reads ⟨W²⟩ = 0.171 and
P(0) = 0.83, where the exact values are 0.215 and 0.787.

Two properties follow.

- `Displace` translates a whole cycle, keeps every Δ_l and so keeps the conditional
  distribution of W (§4).
- The distribution of W changes through segments redrawn between fixed beads: `Reshape`,
  `Permute` and the closing moves of the worm draw the image of the end point with its
  exact weight (§3), so no dedicated winding move is needed.

W belongs to closed paths; `measure!` samples it in the Z sector only.

**Exact reference.** For ideal bosons a cycle of k particles is one free path of length kβ.
A twist φ of the boundary condition along one coordinate multiplies a path of winding W by
e^{iφW} and shifts the momenta of that coordinate to (2πm + φ)/L, so

    z_k(φ) = [Σ_m exp(-kβλ((2πm + φ)/L)²)] · [Σ_m exp(-kβλ(2πm/L)²)]^{d-1}

and the canonical recursion Z_n(φ) = (1/n) Σ_k z_k(φ) Z_{n-k}(φ) gives the characteristic
function ⟨e^{iφW_a}⟩ = Z_N(φ)/Z_N(0). Its Fourier coefficients are the probabilities P(W_a).
For one particle this is P(W) ∝ exp(-W²L²/(4λβ)), the Poisson resummation of z_1(φ). Free
links are exact at any M (§1), so the reference does not depend on M
(`free_boson_winding` in `test/helpers/references.jl`).

**Validated by** `test/scenarios/free_bosons_periodic.jl` (⟨W²⟩ and P(W) of up to four
bosons with every move set, down to boxes where the images ±2 of a link carry weight; the
images ±1 alone fail by eight times the tolerance) and `test/observables/winding.jl` (integer
and image-averaged samples, invariance under `Displace`, and the reported range).

## 14. Winding superfluid fraction (`WindingSuperfluidFraction`)

Let the walls of the box move with a small velocity v. The normal component follows them
and the superfluid stays at rest, so the superfluid fraction is the part of the mass that
does not respond: ρ_s/ρ = (∂²F_v/∂v²)/(Nm) with F_v the free energy in the frame of the
walls (Pollock and Ceperley, Phys. Rev. B 36, 8343 (1987)). In that frame the density matrix
is the one at rest with a phase: a path that ends at an image of its start, displaced by
LW, carries the factor e^{i m v·LW/ħ}. Hence

    e^{-β(F_v - F_0)} = ⟨e^{i m v·WL/ħ}⟩ ,    β (F_v - F_0) = (m²L²/2ħ²) ⟨(v·W)²⟩ + O(v⁴)

and, with ⟨(v·W)²⟩ = v²⟨W²⟩/d for a cubic box and λ = ħ²/2m,

    ρ_s/ρ = m L² ⟨W²⟩ / (ħ² β d N) = L² ⟨W²⟩ / (2 d λ β N)

with W the winding vector of §13. This is the docstring of `WindingSuperfluidFraction`. W enters
through ⟨W²⟩ alone, so every sample is the conditional mean square E[W² | X] of §13, with
the images of the links summed over; in a box much larger than √(λτ) it is the squared
integer winding of the stored path. The
phase factor is the twist φ = m v L/ħ of §13, so the estimator is the curvature of
ln Z_N(φ) at φ = 0 and the exact reference of §13 applies unchanged.

The estimator needs the translation of the walls to be a symmetry of the paths' boundary
condition only: an external potential that is periodic in the box moves with the walls and
is allowed, and then ρ_s/ρ is below one even at zero temperature. A confining potential
keeps the paths away from the boundary, every W is zero and the estimator returns zero
whatever the system does; the constructor rejects it. A trapped system needs the area
estimator of the non-classical moment of inertia instead (§15).

In an optical lattice the walls carry the lattice, so ρ_s/ρ is the superfluid stiffness of
the bosons in the lattice in units of the free mass: m/m* at zero temperature for ideal
bosons, with m* the effective mass at the bottom of the lowest band. ⟨W²⟩ is summed over the
d box axes, so the estimator is the trace of the superfluid tensor divided by d. The lattice
must fit the box a whole number of times; otherwise the potential has a seam at the box
edge, and the paths that wind cross it.

In a finite box the fraction is positive at every temperature. For one free particle on a
ring, ⟨W²⟩ follows from P(W) ∝ exp(-W²L²/(4λβ)): the fraction tends to one for
4λβ ≫ L² and vanishes as exp(-L²/(4λβ)) for a large ring.

**Local superfluid density.** Draeger and Ceperley (Phys. Rev. Lett. 90, 065301 (2003))
split the area estimator of a droplet (§15) by where the paths carry it,
ρ_s(r) ∝ ⟨A A(r)⟩ with A(r) = ½ Σ_k r_k × r_{k+1} δ(r - r_k), each term placed at its first
bead. The winding estimator splits the same way, and we derive that split here; it is the
winding analogue of their area form, not a formula of their paper. Write LW = Σ_l X_l as the
sum of the link displacements X_l, each link placed at its first bead r_l. The phase of the
moving frame is then a sum over links, and the part of ∂²F_v/∂v² that a link at r carries is
the correlation of its displacement with the total winding:

    ρ_s(r) = (m L/(ħ²β d)) ⟨W · Σ_l X_l δ(r - r_l)⟩ = (L/(2dλβ)) ⟨W · Σ_l X_l δ(r - r_l)⟩ ,

with ∫ρ_s(r) dr = L²⟨W²⟩/(2dλβ) = N ρ_s/ρ, the global fraction of the box times N. As for
W², the image of each link is summed over given the beads. The links are independent given
the beads, so with μ_a = E[W_a | X] and the image moments ⟨X_la⟩, Var(X_la) of §13,

    L E[W_a X_la | X] = Σ_m E[X_ma X_la | X] = L μ_a ⟨X_la⟩ + Var(X_la) ,

because E[X_m X_l] = ⟨X_m⟩⟨X_l⟩ for m ≠ l, and Σ_m ⟨X_ma⟩ = L μ_a. Each sample adds
Σ_a (L μ_a ⟨X_la⟩ + Var(X_la))/(2dλβ) for every link to the bin of its first bead, and 1/M
for every bead to the density of the same bin. Summed over the links the first is
Σ_a (L²μ_a² + Σ_l Var(X_la))/(2dλβ) = L² E[W² | X]/(2dλβ), N times the global sample, and
the second is N; this holds in every configuration, to rounding, since Σ_l ⟨X_la⟩ is L μ_a
up to the rounding of the minimum-image sum. `WindingSuperfluidFraction(s, Cells(nbins))`
accumulates both, with the global sample taken from the same sums in the same order as
`WindingSuperfluidFraction(s)`, and `distribution` returns their ratio,
ρ_s(r)/ρ(r), on the grid of `Density`: the local fraction weighted by the density and
averaged over the box is the global fraction. In a box where no link has image weight,
⟨X_la⟩ = Δ_la, the variances vanish and μ is the integer winding W⁰, and the weight of a
link is L W⁰·Δ_l/(2dλβ).

Placing a link at its first bead is a convention, as for the area estimator of §15: placing
it at its second bead, or at its midpoint, changes the profile on the scale of a link and
leaves its integral. The local values can be negative. In a uniform system the profile is
flat at the global fraction by translation invariance, which the reference of free bosons
tests. Under the Takahashi-Imada action (§17) the beads are binned at the shifted positions
that `Density` reads, so the sum rule with `Density` holds there as well; the global fraction
needs no correction under that action, and the order in τ of the local profile is not
established.

**Exact local reference.** For one particle on a ring of length L in a potential V(x), the
transfer matrix T(x, y) = e^{-τV(x)/2} ρ_T(x, y) e^{-τV(y)/2} of §11, with the link weighted
by its displacement X = y - x + nL in each image, T₁, or by X², T₂, gives

    L E[W X_l δ(x - x_l)] = [T₁ Σ_{a=0}^{M-2} T^a T₁ T^{M-2-a} + T₂ T^{M-1}](x, x)/Z ,

the first term pairing link l with every other link and the second with itself. The M links
are equivalent, so ρ_s(x) = M L E[W X_l δ(x - x_l)]/(2λβ), and the bead density is
T^M(x, x)/Z.

For N ideal bosons the permutation splits into cycles, and a cycle of k particles is one ring
of kM links with the transfer matrix T. Given the permutation the cycles are independent, and
the winding of a cycle has zero mean, since reversing that cycle alone keeps the weight and
changes the sign of its winding. Hence a link correlates only with the winding of its own
cycle: E[W · X_l δ(x - x_l)] = E[W_c · X_l δ(x - x_l)] for the cycle c of link l, where the
cross terms E[W_{c′}] E[X_l δ(x - x_l)] vanish. For one cycle of k particles the correlation
of its winding with a link at x is G_k(x)/L, with

    G_k(x) = [T₁ Σ_{a=0}^{kM-2} T^a T₁ T^{kM-2-a} + T₂ T^{kM-1}](x, x) ,

and the canonical cycle expansion, Z_n = (1/n) Σ_k Tr(T^{kM}) Z_{n-k}, weights the cycles of
length k by Z_{N-k}/Z_N, as it weights the bead density of one slice,
ρ(x) = Σ_k Z_{N-k} T^{kM}(x, x)/Z_N. Each cycle of k particles has k links on each of the M
slices, so

    ρ_s(x) = (M/(2λβ)) Σ_{k=1}^N Z_{N-k} G_k(x)/Z_N ,

which for N = 1 is the formula above. Its integral is N times the global fraction, and with
V = 0 it reproduces the momentum sum of §13 for N = 1, 2 and 3 and a flat profile, to 10⁻¹⁰.
On a grid the sums converge faster than any power of the spacing, and the bin integrals are
exact for the band-limited interpolant (`winding_profile` and `bin_average` in
`test/helpers/transfer_matrix.jl`). With one particle the profile cannot tell the links of
different particles apart; with several it can.

**Validated by** `test/scenarios/free_bosons_periodic.jl` (the global and local fraction of
ideal bosons, with image weight on every link, where the squared nearest-image winding would
read 0.686 for one particle), `test/scenarios/lattice_ring_superfluid.jl` (the local fraction
on a ring with two wells against the exact profile) and `test/observables/winding.jl` (the
prefactor, the rejection of a trap, and the sum rule with `Density` configuration by
configuration).

## 15. Rotational superfluid fraction (`RotationalSuperfluidFraction`)

Let the system rotate slowly with angular velocity ω about the axis through the origin
normal to the plane of the first two coordinates. The normal component turns with it and the
superfluid does not, so the superfluid fraction is the non-classical part of the moment of
inertia, ρ_s/ρ = 1 - I/I_cl, with I = (1/β) ∂² ln Z(ω)/∂ω² at ω = 0 for Z(ω) = Tr e^{-β(H - ωL_z)},
and I_cl = m⟨Σ_i r⊥,i²⟩ the classical moment of inertia (Sindzingre, Klein and Ceperley,
Phys. Rev. Lett. 63, 1601 (1989)).

**The rotating path integral.** e^{τωL_z} turns a point by the imaginary angle -iτω. Put
one such factor on every link: the free propagator of the link from r to r' becomes
ρ₀(r, R r'), and with r·R r' = cosh(τω) r·r' + i sinh(τω) (r × r')·ẑ in the plane, the log of
the weight of the link changes by

    f_l(ω) = [(cosh τω - 1) r_l·r_{l+1} + i sinh(τω) (r_l × r_{l+1})·ẑ] / (2λτ)

in the in-plane coordinates. With F = Σ_l f_l, ∂² ln Z/∂ω² = ⟨F''⟩ + ⟨F'²⟩ - ⟨F'⟩² at ω = 0,
F'(0) = i Σ_l (r_l × r_{l+1})·ẑ/(2λ) = iA/λ with A = ½ Σ_l r_l × Δr_l the area the paths
sweep, ⟨A⟩ = 0 because reversing every path is a symmetry of π, and F''(0) = (τ/2λ) Σ_l r_l·r_{l+1}.
Hence

    I = -⟨A²⟩/(λ²β) + (1/(2λM)) ⟨Σ_l r_l·r_{l+1}⟩ .

With m = 1/2λ, I_cl = (1/(2λM)) ⟨Σ_beads r⊥²⟩ is the bead average, and Σ_l r_l² = Σ_l r_{l+1}²
over the links of closed paths, so

    ρ_s/ρ = 1 - I/I_cl = ⟨Σ_l |Δr⊥,l|²/(4λM) + A²/(λ²β)⟩ / ⟨Σ_beads r⊥²/(2λM)⟩ .

This is the docstring of `RotationalSuperfluidFraction`. The ratio of the two averages is
accumulated by `RatioAccumulator`, whose error is that of the linearised series
(a - R b)/⟨b⟩ under the same blocking as `BinningAccumulator`.

**Exact at finite M.** For a potential symmetric under the rotation, L_z commutes with V
and with the kinetic energy, so the rotated links make Z_M(ω) = Tr[ρ_τ^M e^{βωL_z}] with ρ_τ
the primitive one-step operator: the estimator is the curvature of the free energy at the
bead count of the run, not only in the limit τ → 0. The link term Σ|Δr⊥|²/(4λM) is what makes
it so. It tends to Nτ for free links and vanishes as τ → 0, where the estimator becomes the
area formula 4m²⟨A²⟩/(βħ²I_cl) of the literature, but at finite M it is not small. For one
particle in the 2D trap at β = 1 and M = 10 it is 0.0412 ± 0.0002 of the exact fraction
0.1476, and the area formula alone reads 0.1059 ± 0.0009 on the same chain, 48σ below; for
three bosons at β = 2 and M = 16 the area formula reads 0.568 ± 0.007 against 0.672. For a potential that is not symmetric the
estimator is the curvature of the discretised Z_M(ω) of the same rotated links.

**The box.** The derivation is for a trap in free space: the rotation turns the free
propagator of each link, and the area and r⊥ are measured from the trap centre. The run
samples the torus, and the two coincide when (i) no bead comes near the box edge, so that
the stored coordinates are the unwrapped ones, the trap has no seam and r × Δr is the area
of the path, and (ii) no link has weight in another image (§1, `images_vanish`), so that
the torus propagator of every link is the free one in double precision. For a trapped cloud
far smaller than the box both hold: (ii) needs |Δ| < L/2 - 20/(cL) for every link,
c = 1/(4λτ), which links of length √(2λτ) meet unless the box is a few thermal steps wide,
and (i) is the stronger condition. Then the estimator is exact as it stands, and the image
moments that the energies use (§8) would return the minimum-image values bit for bit; there
is nothing to average. When (i) fails, the rotation about the trap centre is not a symmetry
of the sampled system, which is a lattice of traps with seams, and no image average repairs
the estimator. The constructor therefore requires, besides a confining potential and at
least two dimensions, a half side L/2 of at least six single-particle cloud sizes
(`cloud_size`), the margin of the virial estimator (§9). This is necessary and not
sufficient, since a repulsive interaction widens
the cloud beyond that size. For one particle at β = 1, M = 10 (cloud ⟨x²⟩ = 1.08
per coordinate), boxes of L = 13, 40 and 400 give bit-identical chains and the exact
fraction within 1.3σ, while L = 6 reads 0.192 ± 0.0015 and L = 4 reads 0.373 ± 0.003
against 0.1476. A system in a periodic box takes the winding estimator (§14).

A trapped system has a
positive fraction without exchange: one quantum particle in its ground state does not
respond to the rotation, so I/I_cl = 2βħΩ n(n+1)/(2n+1) with n the Bose factor of the trap,
which tends to zero at low temperature.

**Local fraction.** Write the numerator as a sum over links, each link l adding
|Δr⊥,l|²/(4λM) + A a_l/(λ²β), with a_l = ½ r_l × Δr_l its share of the area, and the
denominator as a sum over beads of r⊥²/(2λM). Binning both by the distance r⊥ of the first
bead of the link gives the local fraction ρ_s(r)/ρ(r) of `distribution`. Weighted by the
denominator its average is the global fraction whenever every bead lies within `rmax`. The
split is a choice: a link could equally be binned at its other end, and the local values
can be negative. Only the weighted average is the response to a rotation (Kwon, Paesani and
Whaley, Phys. Rev. B 74, 174522 (2006), for the area part).

**Exact reference.** For ideal bosons a cycle of k particles is a ring of n = kM beads.
In the plane, u = x + i·y is one complex ring whose closing link is turned by the angle
-ikβω, so its modes are e^{iθ_j} with θ_j = (2πj - ikβω)/n and

    z_k(ω) = Π_j 1/(2cosh φ - 2cos θ_j) = 1/(2cosh(nφ) - 2cosh(kβω)) ,   2cosh φ = 2 + τ²Ω²

for the trap frequency Ω, times the ring of the third coordinate in three dimensions. The
recursion Z_n = (1/n) Σ_k z_k Z_{n-k} and its second derivative, with z_k''(0) =
2k²β² z_k(0) z_k^plane(0), give I = Z_N''/(βZ_N); the cycle-weighted bead variance gives
I_cl (`trapped_bosons_rotation` in `test/helpers/references.jl`). The closed form is checked
against a finite difference of the product over the modes and against the continuum value
for one particle (`test/scenarios/reference_energies.jl`).

**Validated by** `test/scenarios/harmonic_trap_rotation.jl` (one to three particles in two
and three dimensions) and `test/observables/rotation.jl` (accepted systems, one bin, and
independence of the box).

## 16. Error estimate and effective sample size (`estimate`)

The samples x₁ … xₙ of an observable are correlated. With sample variance σ² and integrated
autocorrelation time τ_int (in samples), the variance of their mean is

    Var(x̄) = (σ²/n) · s,    s = 1 + 2 Σ_{k≥1} (1 - k/n) ρ(k) ≈ 2τ_int,

where ρ is the normalised autocorrelation and s the statistical inefficiency. Blocking
(Flyvbjerg and Petersen, J. Chem. Phys. 91, 461 (1989)) averages blocks of 2^(l-1) samples:
once a block is much longer than τ_int, the block means are independent and the naive
standard error of the k block means, √(σ_l²/k), reaches the plateau √Var(x̄). `estimate`
takes the largest naive error over the levels with at least 32 blocks, level 1 included.

The effective sample size is the number of independent samples with the same error,

    n_eff = σ²/error² = n/s,

between 0 and n because error ≥ σ/√n. A run not longer than a few τ_int reaches no plateau;
its largest level has 32 to 63 blocks, each about as long as the run divided by that number,
and its error is the error of 32 to 63 nearly independent block means at most. Its n_eff is
therefore near 32 to 64, whatever the true s, while a converged run reports n/s. A small
n_eff is the signal that the error cannot be trusted; it is not a correction of the error.

A mode slower than the longest admitted block, about n/32 samples, is invisible to the error and
to n_eff: both are read from the blocks it does not resolve, so it lowers them together. The
levels with k = 2 to 31 blocks still carry it. For a stationary series on its plateau the
block means of a level are nearly independent with the variance σ_l², and the unbiased variance
of k of them follows σ_l² χ²(k - 1)/(k - 1). With n the number of samples, b the block length of the level and e the reported error, the squared standard
error of the mean of all n samples that the level reads is e_l² = σ_l² b/n: the k blocks cover b k ≤ n samples, and σ_l²/k
alone would exceed it by n/(b k), between 1 and 2. Then e_l²/e² is a χ²(k - 1)/(k - 1) variable of mean 1 up to the
bias of the maximum in e, as an approximation: the blocks are Gaussian and independent only when they are
longer than the autocorrelation time, and the 32 blocks the plateau is read from are not independent of it. Its Wilson-Hilferty normal score

    z_l = [ (e_l²/e²)^(1/3) - (1 - 2/(9ν)) ] / √(2/(9ν)),    ν = k - 1,

is approximately standard normal, with ν capped at 31: a stated tolerance, which gives a pooled level the sensitivity of the level of a single chain,
since the plateau is a maximum over levels of few blocks and sits about 19 % below the error where blocks are about 5 τ long, a gap that a level of many pooled blocks, uncapped,
scores as a slow mode (AR(1) of τ = 100, 16 chains of 20000 samples: 19.6 % flagged uncapped, 6.1 % capped; 38.5 % and 2.2 % at 32767). The excess is `slow_excess` = max(0, max_l z_l) over those
levels, and `estimate` states `plateau` when it is at most 2.5 and n_eff is at least 200. For one chain and for 2 or 3 pooled chains the levels with 2R to 32R - 1 blocks of all chains
are read in the same way, with the plateau error taken over the levels of at least 32R blocks (4 or more chains are tested differently, below).
The level with two blocks compares the mean of the first half with that of the second (the
Geweke comparison of segments, with the error of the blocks in place of a spectral estimate on
each segment), the others the means of thirds, quarters and so on, up to the largest whole
powers of two. A drift or a transient raises e_l with the block length instead of leaving it at
its plateau. The threshold is set on stationary AR(1) series: it is exceeded in 0 to 1.7 % of
them at n_eff above 200, for run lengths of 2·10⁴ and 32767 samples (τ = 1 and 10), for one chain (0.3 % at τ = 100 and n_eff below the floor, 0.2 to 0.5 % at τ = 1 and 10; the tables are in ADR 0139). Pooled chains of 4 or more are read by the tests below. The test uses the same
variances as the error, so it costs nothing beyond the estimate, and its power is limited by
the few degrees of freedom of the coarse levels (ADR 0139).

Pooled chains carry stronger tests, since their means are independent. Let chain i hold n_i samples with mean m_i, N = Σ n_i and
m̄ the mean of all samples. For R independent chains of one distribution whose means have the variances v/n_i,

    Var(m̄) = T/((R - 1) N),    T = Σ n_i (m_i - m̄)²,

estimates Var(m̄) = v/N without bias, and T/v is χ²(R - 1) for normal means: with z_i = √n_i (m_i - μ)/√v, T/v = Σ z_i² - (Σ √n_i z_i)²/N
is a projection of rank R - 1. Here v = n_i Var(m_i) is the variance per sample of a chain, 2τ_int σ² for a chain much longer than τ
and less for a shorter one. This is `replica_error`. It needs no model of the correlation inside a chain, but it is the error of the
pool only if every chain starts from a draw of the target distribution or has forgotten its start: chains stuck near different
starting values scatter, but about the mean of their starts. The error of the estimate is the larger of it and the blocked error of
the pooled blocks, since for R = 4 the scatter alone covers 61 % for ±1 standard error (P(|t₃| ≤ 1) = 0.609) and the blocked error is
the better of the two where the blocks are long. The larger of the two is biased high, by 11 to 16 % at R = 4 and 2 to 3 % at
R = 256 (ADR 0141).

The drift of the pool is read from the same independence. Per chain and level l the accumulator keeps the mean y of the first block
(of b = 2^(l-1) samples, from the start of the chain, about the shift of the chain); with the sum of the chain's deviations it gives
the contrast of the first block against the rest,

    d_i = y - (Σ_k (x_k - shift) - b y)/(n_i - b) = (n_i y - Σ_k (x_k - shift))/(n_i - b).

For a stationary chain E[d_i] = 0 for any τ, and once b is longer than the correlation time Var(d_i) = v w_i with
w_i = 1/b + 1/(n_i - b); for chains independent of each other the d_i are independent, and a chain that continues across calls of
`measure!` has the same first block as one that did not stop. Against the comparison of the first block with the second, the rest
holds n_i - b instead of b samples, so the contrast has the smaller variance, and every sample of the chain enters it, whatever n_i.
With R_l chains of at least 2b samples at level l, weights u_i = 1/w_i, the weighted mean d̄ = Σ u_i d_i/Σ u_i and
s² = Σ u_i (d_i - d̄)²/(R_l - 1),

    t = d̄ / √(s²/Σ u_i)

is Student's t with ν = R_l - 1 degrees of freedom for normal contrasts of the variances v w_i; for chains of equal length it is the
plain t of the d_i. With b shorter than the correlation time the w_i are approximate for chains of unequal length (four chains of
which one is ten times shorter, τ = 10, and chains of 3000 to 20000 samples: the null rates are in ADR 0141). A bias that all chains
share (a transient of a common start, a drift) makes the d_i one-signed, so that d̄ grows against s/√R_l as √R; how far d̄ stands out
of the scatter of one d_i depends on τ through v. `estimate` reads two long levels: the longest at which the chains holding two
blocks carry at least half of all samples, where b lies between n/4 and n/2 for chains of n samples, and the one below. A chain
with fewer than 2b samples is left out of a level, and a level of fewer than R_min = 4 chains is not read: R_min = 4 is the least
with a usable t, the two-sided 1 % point is 5.84 at ν = 3 and 9.92 at ν = 2. When neither long level is read (`chains = 0`) the
pooled blocks are tested as for the R chains that hold two blocks of the longest level, with the levels of 2R to 32R - 1 blocks
above: a chain too short to be read neither enters the contrast nor changes the levels. The t is scored as the normal variable z
with z² = (ν - 1/2) ln(1 + t²/ν), the normal score of the t-variable (within 3 % of the normal quantile of the same tail from ν = 3:
1.92 against 1.96 at t = 3.182, 2.51 against 2.576 at t = 5.841); the score of the long levels is the larger of the two, `Inf`
when every d_i is the same and non-zero (no scatter), and 0 when all are 0.

The long levels dilute a transient shorter than the run. A start x₀ off target, decaying as x₀ e^(-k/τ), shifts the first block
by x₀ τ/b for b ≫ τ, against a scatter of √(2τ/b) per chain, so that t ≈ x₀ √(R τ/(2b)): at b = n/4 the contrast loses √(n/(4τ))
against a level of b ≈ τ. The bias it leaves in the mean of the pool is x₀ τ/n against an error √(2τ/(nR)), the ratio
x₀ √(Rτ/(2n)), which grows with R; a test of the long levels alone misses it once R is large (AR(1) of τ = 100, x₀ = 1, chains of
20000 samples, R = 256: `plateau` true in 78 % of the series with a coverage of 0.57). `estimate` therefore also reads the short
levels, every level of b ≥ 2 below the long ones that 4 chains hold. For b ≪ τ the first block is about x₀ and t ≈ x₀ √R, so the
best contrast over levels has √(2n/τ) times the bias over the error, and with a threshold near 3 no level sees a bias below about
3/√(2n/τ) errors: 0.5 at n = 20 τ, 0.15 at n = 200 τ (the limit in ADR 0141). The first block of a short level holds few samples and need not be
normal; for a rare event of a 0/1 observable it is 0 in most chains, the d_i are then nearly equal and s² collapses. The scatter
of a short level is therefore read as max(s², b s_l²/4), s_l² the variance of the pooled block means of the level: once b is short
against the chain, Var(d_i) = Var(y) + Var(rest) - 2 Cov(y, rest) ≈ b Var(y) w_i up to O(τ/n), so b s_l² is the per-sample scale of
the contrasts that s² estimates, and the floor binds for a normal null only when s² is below a quarter of it (14 % of the series
at R = 4, 0.2 % at R = 16). With the largest score z over the L short levels read, the short score is √(max(z² - 2 ln L, 0)): with
the tail p(z) ≈ 2φ(z)/z, the normal score z' of L p(z) satisfies z'² = z² - 2 ln L + 2 ln(z/z'), so √(z² - 2 ln L) ≤ z', a
Bonferroni bound, and conservative since neighbouring levels share samples. The drift score is the larger of the long and the
short score. Reading all levels under one bound is not adopted: at R = 4 the score of t₃ grows as √(ln t), and the bound of 13
levels needs t ≈ 17 where 5.8 sufficed, which loses the long drifts that the long levels see (ADR 0141).

The scatter of the chain means is also read against the chains' own blocks. At level l the block means of chain i, k_i of them,
have the sum of squares q_i about their own mean; pooled over the chains with k_i ≥ 2, s_w² = Σ q_i/ν_w with ν_w = Σ (k_i - 1), and
b s_w² estimates v once b is longer than the correlation time, as the error of a single chain does. Then

    F = [T/(R - 1)] / (b s_w²)

is F(R - 1, ν_w) for independent chains started in the target, the ratio of the between-chain and within-chain variances of
Gelman and Rubin's diagnostic. `estimate` reads the longest level with ν_w ≥ 32 and scores F by the Wilson-Hilferty transformation
of both χ² variables (Paulson),

    z = [(1 - 2/(9ν₂)) F^(1/3) - (1 - 2/(9ν₁))] / √(2/(9ν₁) + F^(2/3) · 2/(9ν₂)),    ν₁ = R - 1,  ν₂ = min(ν_w, 31),

which is the score `chi_score` of F for ν₂ → ∞. The cap is the stated tolerance of the levels above: b s_w² is low by a relative
O(τ/b) for blocks a few times the correlation time, and with ν_w in the thousands that bias alone would be scored (4096 chains of 64
samples of AR(1) with ϕ = 0.5: `plateau` false in 16 % uncapped and 3.5 % capped). Chains frozen at different values have s_w = 0 and
z = ∞. Chains much shorter than τ give the same verdict when their starts are drawn from the target, since s_w² is then far below v:
the data cannot tell such a pool from one that has not mixed. `slow_excess` of a pool of R ≥ 4 is the largest of the score of the long levels
(or the pooled-block score when they did not run), the short score and z, compared with 2.5 as for the other levels; its null rate on
stationary AR(1) chains of 20000 samples is 1.9 to 5.1 % for R = 4 to 256 and τ = 1 to 1000 (8.0 % at τ = 1000 and R = 4, chains of
20 τ; ADR 0141). The power on a shared transient of one standard deviation decaying in a tenth of the run, AR(1) noise of τ = 100,
chains of 20000: `plateau` is true in 65 % of series at R = 4, 6.8 % at 8 and 0 % from 16. With every chain started at x₀ = 0.5 to 2
standard deviations (τ = 10 to 1000, R = 16 to 1024), `plateau` is true in more than 10 % of the series only at bias / error 0.03 and
0.10, with coverage 0.76 and 0.79 among them; at n = 20 τ, x₀ = 0.5 and R = 16 (bias 0.32 errors, below the limit of 0.5 above) it
passes in 9.8 % of the series at a coverage of 0.39 among them. The chains are the objects pooled: the accumulator holds
the whole blocking hierarchy of each chain (deviations, squares, counts, the pending block and the first block per level and the two
sums, 5·40 + 2 numbers per chain, no series), `pool!` adds the chains of another accumulator as new chains, and `measure!` of
`Replicas` hands replica i the hierarchy of chain i and takes it back, so a chain measured in several calls is one chain whose
blocks span the calls and the estimate of k calls is that of one call over the same samples, to rounding. The pooled level l is
derived at read time by merging the chains' levels (each in its own shift, then reshifted), and a spread of means of segments of one
chain, which are correlated, never enters. Chains of different lengths enter T with their n_i. A ratio of averages is read through
the linearised series (a - r b)/b̄, whose chain means, contrasts and within-chain sums of squares are the same combination of those
of a, b and a + b, as its block variances are.

Every level accumulates deviations from the first sample, so the variances carry no
cancellation between a large mean and small fluctuations, and a constant series has the
variances 0 exactly. There n_eff is defined as 0: the run holds no information about its
error, and the error 0 is not a perfect measurement.

A ratio of two averages, R = ⟨a⟩/⟨b⟩ (§15), takes the error of the linearised series
(a - R b)/⟨b⟩ by the same blocking, with Var(a - R b) = Var(a) - 2R Cov(a, b) + R² Var(b) at
each level. Its n_eff is σ²/error² of that series, the same definition: the error of R and
its n_eff describe one series, and with a constant b they are exactly those of a/b.

**Validated by** `test/observables/estimate.jl` and `test/observables/calibration.jl`: the
pulls are calibrated where n_eff is a few hundred, and far too wide where it is below 40.

**Errors of a histogram (`distribution`).** Every point of a histogram or profile is a ratio
of two averages, Rᵢ = ⟨aᵢ⟩/⟨bᵢ⟩: the samples of a bin over a normalisation that is the sample
count (`Density`, `ParticleNumber`), the total of the histogram per sample
(`PairDistance`, `PermutationCycles`, `WindingNumber`), the count or the particle number of
the closed samples (`GreensFunction`, `OneBodyDensityMatrix`, §12.7), or a density of the same
bin (the local superfluid fractions, §14 and §15). The error of Rᵢ is that of the linearised
series (aᵢ - Rᵢ bᵢ)/⟨bᵢ⟩, as above. Blocking every point at every level would cost a push per
point and sample, whether or not the sample reached the point, and 160 numbers per point. The
histogram is instead summed into 64 consecutive blocks of equal length: when all are complete,
neighbours are merged in pairs and the length doubles (batch means with a doubling block
length). The run then ends with k complete blocks, 32 ≤ k ≤ 63, each of m = n/k samples, and
a block being filled, of length f m with 0 ≤ f < 1. With Aᵢₗ and Bᵢₗ the sums of block l, Rᵢ
the ratio of the sums over every sample and zₗ = Aᵢₗ - Rᵢ Bᵢₗ, the zₗ sum to zero over all
blocks. Once m is much longer than τ_int, zₗ is independent across blocks with variance
proportional to the block length, σ_b² for a complete block and f σ_b² for the one being
filled, and

    σ_b² ≈ [Σ_{l ≤ k} zₗ² + z_{k+1}²/f] / (k' - 1),    error(Rᵢ)² = (k + f) σ_b² / (Σₗ Bᵢₗ)²,

with k' = k + 1 blocks when f > 0 and k' = k otherwise: the weighted variance of k' block
sums of known relative lengths, about their mean, which is zero. The mean and the error rest
on the same samples: dropping the block being filled from the error alone would report a
point reached only there with error zero. A block being filled that is shorter than τ_int
has a variance below f σ_b², so its weight 1/f overstates its spread, never understates it.
This is the coarsest level of the blocking above, the one with 32 to 63 blocks, which the
blocked error of a scalar also includes in its maximum: once n/k is much longer than τ_int the
block means are independent and the pulls follow Student's t with k - 1 degrees of freedom,
of variance (k - 1)/(k - 3), 1.03 to 1.07, or about k degrees of freedom with a block
being filled. A sample costs its additions to the current block
and nothing else, so the hot path is that of a histogram of means; merging costs 64 histograms
once per doubling. The run cannot tell from the block means alone whether n/k exceeds τ_int,
so no effective sample size is reported per point; the scalar `estimate` of the same chain
states it. A point whose denominator sums to zero, a bin no sample reached, reports zero
with error zero.

Validated by `test/observables/distribution_errors.jl`: the pulls are calibrated, while
the error of independent samples is far too small.

**A function of several points (jackknife).** The largest eigenvalue of `RegionDensityMatrix`
(§12.7) is a nonlinear function f(R) of all points. Its error comes from the same k complete
blocks by the delete-one-block jackknife: θ₍ₗ₎ = f(R₍ₗ₎) with R₍ₗ₎ the ratios of the other
k - 1 blocks, error² = (k - 1)/k Σ_l (θ₍ₗ₎ - θ̄)², and the bias-corrected estimate
k f(R) - (k - 1) θ̄. The samples of the block being filled are left out, so that every block
deleted is of the same length. For f = Rᵢ the error agrees with the batch-means error above to
first order. Validated by the mean square pull of the jackknife errors of 24 replicas in
`test/observables/region_density_matrix.jl`, 0.6 to 1.6 per case.

**Tests read from blocks (histograms and the jackknife, ADR 0147).** A histogram keeps the
block sums Z_l of the numerators and denominators of each point and no level finer than its
blocks, so the tests of a scalar are read from the block series of the linearised series of a
point, z_l = A_{il} - Rᵢ B_{jl}, or for a function f of the points from its pseudo-values
p_l = k θ - (k - 1) θ₍ₗ₎, which are the block means of the linearised series of f to first order.
Treating the k complete blocks as the samples of one chain, merging 2^{m-1} consecutive blocks
gives level m with k_m = ⌊k/2^{m-1}⌋ blocks, and the slow test is that of one chain above:
e_m² = Var_m 2^{m-1}/k against the plateau e_1², scored as χ²(k_m - 1)/(k_m - 1) for every level
with 2 ≤ k_m < 32. Pooled chains add their blocks index by index, so block l holds the l-th
stretch of every chain: a drift or transient they share moves the first merged blocks of all of
them together, and the slow test of the added blocks sees it.

For chains, every chain c keeps the sums a_c, b_c of every point and its samples n_c (the first
chain is the remainder of the blocks). The chain mean of the linearised series of point i is
m_c = (a_{ci} - Rᵢ b_{cj})/n_c · n/b_j, whose spread T = Σ_c n_c m_c² is the T of a scalar
(above), and the error is at least √(T/((R - 1) n)) for R ≥ 4. For a function f, deleting chain c
gives θ₍c₎ = f(R₍c₎), and to first order θ - θ₍c₎ = g·(a_c - R b_c)/(b - b_c) for the gradient g,
so m_c = (θ - θ₍c₎)(n - n_c)/n_c is the chain mean of its linearised series with the mean
denominator of the other chains in place of that of all, equal to first order. The added blocks
do not hold the within-chain variance about each chain's own mean, but they need not: an offset
δ_c of chain c adds b δ_c to its block l for every l, so it adds the same constant to every added
block and leaves their spread alone. The ratio of T/(R - 1) to n e_m², e_m the error that level m
implies, is then F(R - 1, k_m - 1) for chains that agree and blocks longer than the correlation
time. Added blocks have k_m - 1 degrees of freedom whatever R, where the chains of a scalar add
theirs, so the level is the longest of 8 to 15 blocks (`REFERENCE_BLOCKS`): blocks four to eight
times the base length, whose relative bias O(τ/b) the score would otherwise read as a disagreement.
The scores of the P points with fluctuations of one histogram (or the elements of a vector f)
combine as √(z_max² - 2 ln P), the bound used for the short levels of the drift test.

What the blocks cannot give, the drift test of each chain and a floor of effective samples, is
read from thirteen scalar series, the projections y_t^{(q)} = Σ_k w_k^{(q)} a_{tk} (and Σ_j b_{tj} for the
denominators) of every S-th sample t of each chain, S = 64⌈P/64⌉, with the weights of point k at
the grid position (i₁, i₂, i₃) of the histogram's shape: 1; the centred coordinate
u_d = (i_d - (n_d + 1)/2)/n_d of each axis; v_d = u_d² - (n_d² - 1)/(12 n_d²), whose mean over the
axis is zero; the mixed moment u_d u_e of each pair of axes, whose mean over the grid is zero; the
alternating sign (-1)^(i₁ + i₂ + i₃); and a pseudo-random sign s_k. Each is linear in the sample, so a stationary
histogram gives stationary projections with every chain whole, and the tests of a scalar (drift
test, scatter against the chains' own blocks, slow levels, floor on the effective samples of its
blocked error) apply to each unchanged. A slow change Δ of the histogram moves projection q by
Σ_k w_k^{(q)} Δ_k. The weights 1, u and v are the first three moments of a profile: a change of its
total weight, a shift of its centre (Σ_k u_k Δ_k = N δx/n for N counts shifted by δx bins) and a
change of its width move them by the full amount, wherever the profile lies and whatever its
symmetry, where a combination of a few fixed points sees a change only at those points. The mixed
moments complete the second order: a tilt of an anisotropic profile, which turns its principal axes
at fixed width along every axis of the grid, moves u₁u₂ by the full amount and no other moment. The sum of
the denominators sees a drift of the normalisation that leaves the numerators alone. The
alternating sum sees a change of opposite sign on neighbouring points, which the moments, smooth
over the grid, do not. The signed sum sees a change orthogonal to the low moments with a weight of
size ‖Δ‖₂, against noise of size ‖σ‖₂ over all points. A change beyond second order at fixed lower
moments (a Gaussian profile flattening towards a Thomas-Fermi one of the same width, the peaks of a
pair correlation sharpening at fixed first and second moments) moves only the two signed sums, so
one chain sees it diluted by the noise of every point; the scatter of R ≥ 4 chains, tested point by
point, sees it at its own size. A projection that is constant in exact arithmetic varies by its
rounding only: a sum of P terms rounds by at most (P - 1) ε Σ_k |w_k a_{tk}| (ε the spacing of
Float64 at 1), which for terms of one sign is (P - 1) ε |y_t|. A projection whose blocked error is
below P ε times the root mean square of its samples does not fluctuate (a total weight fixed by
construction, or an axis of one point) and tells nothing; it is left out. The bound is set by rounding,
not by a fraction of the mean: a projection that fluctuates by δ about a mean m ≫ δ is kept once
its error exceeds P ε |m|, 2 × 10⁻¹⁶ P of the mean. When a point fluctuates and no projection
does, nothing tests the chains, and the histogram fails. The scores of the projections that fluctuate combine as those of the points, and every
one of them must meet the floor.
The writers of the points add the read sample to a spare column of the blocks, `end_sample!`
reads its projections from there, exact sums of that sample alone, and moves it to the block being
filled: the writers (concurrent on a device) do nothing more for the projections, and a chain
measured in several calls reads the same samples with the same values as in one, since the next
read sample of a chain follows from its sample count, which every call starts from. A pass over the
P points every S samples costs a bounded time per sample. Keeping every S-th sample leaves the
modes of correlation time τ ≫ S as they are and counts the effective samples of the floor in read
samples, n/S at most: a pool needs at least 200 S samples over its chains to pass it.

**Sampling interval (`sampling_interval`).** Let a stationary series have variance σ² and
autocorrelation ρ(t) = e^{-t/τ} at a lag of t steps, and let it be sampled every k steps over
a run of T steps, n = T/k samples. The samples form a series with lag-one correlation
r = e^{-k/τ}, whose mean has the variance

  Var = (σ²/n) (1 + r)/(1 - r) = σ² (k/T) coth(k/2τ).

A step costs one unit and a sample c units, so the run takes T(1 + c/k). The product of
variance and run time, the inverse efficiency, is

  F(k) = σ² (1 + c/k) k coth(k/2τ) = σ² (k + c) coth(k/2τ).

For k ≪ τ, coth(k/2τ) ≈ 2τ/k + k/6τ, so F ≈ σ²(2τ + 2τc/k + k²/6τ + ...): the cost of the
samples falls as c/k and the information lost between them grows as k². Setting the
derivative to zero gives k³ = 6cτ², so k* = (6cτ²)^{1/3}, valid while k* ≪ τ, that is
c ≪ τ/6. For k ≫ τ the samples are independent and F ≈ σ²(k + c) grows with k: when a
sample costs more than the autocorrelation time, k* is of order τ ln(c/τ). F has a single
minimum on k ≥ 1 below c + 20τ, which a ternary search over the integers finds.

`thermalise!` estimates τ as the integrated autocorrelation time of the thermodynamic
energy, P/(2 n_eff) for n_eff effective samples (above) over the P steps of its second half,
and takes c as one sweep, S = N M/m for the default window m: an observable that reads the
whole configuration evaluates the terms of every bead once, as S steps of the window moves
do. An error of a factor of two in c moves k* by 2^{1/3}, and F is flat near its minimum: for
the helium case of ADR 0079, c = 66 and τ = 2600 steps, F(2k*)/F(k*) = 1.04 and
F(k*/2)/F(k*) = 1.03. One sample of the energy there costs about 19 steps, measured from
its share of the profile at k = 10, so taking c as one sweep places k at 1.5 times the
optimum of the true cost, 0.6 % above the minimum.

## 17. Fourth-order action (`TakahashiImada`)

The primitive action of §1 comes from exp(-τH) ≈ exp(-τV/2) exp(-τT) exp(-τV/2) with
T = -λ∇², which leaves an error of order τ² in every observable. The cost of every move and
observable is linear in M, so a higher order in τ buys speed directly.

**Commutator.** For a local potential, [V, [T, V]] = 2λ|∇V|².

**Takahashi–Imada.** Replacing V by the effective potential

    W_τ(x) = V(x) + (τ²λ/12) |∇V(x)|²

in the primitive action makes the partition function correct to order τ⁴:
Tr[(exp(-τT) exp(-τW_τ))^M] = Z + O(τ⁴). Only the potential term of π changes, so every
move of §4 to §6 and §12 is unchanged with V replaced by W_τ, and so is the potential cache.

For N particles V is the total potential energy Σ_p V(x_p) + Σ_{p<q} U(x_p - x_q) and the
gradient is taken with respect to all coordinates:

    W_τ = V + (τ²λ/12) Σ_p |F_p|²,    F_p = ∇V(x_p) + Σ_{q≠p} ∇U(x_p - x_q)

With a pair potential the correction is a sum of squared total forces, so it is not a sum
over pairs: moving one bead changes F_q of every particle on its slice. Without a pair
potential, or with a pair-product action in place of U (§10), F_p = ∇V(x_p).

The factorisation is fourth order for the trace only: a plain average of an observable over
the chain is still second order. Every estimator below is a derivative of ln Z with respect
to a parameter or a source, taken on the fourth-order Z, and is therefore fourth order.
They are written for one particle in an external potential, with g = ∇V and G = |∇V|², so
W_τ = V + (τ²λ/12) G; with a pair potential g becomes the total force F_p above and G the
sum Σ_p |F_p|².

*Thermodynamic energy.* E = -∂ ln Z/∂β at fixed M as in §8, with
∂(τW_τ)/∂τ = V + (τ²λ/4) G:

    E = ⟨ dN/(2τ) - Σ⟨|Δ + nL|²⟩/(4λτ²M) + (1/M) Σ [V + (τ²λ/4) G] - (1/M) Σ ∂_τ u ⟩

The kinetic term, the image average of §8, and the pair term are those of §8 and are not
changed by the factorisation, which acts on the bead factors alone.

*Virial energy.* The identity of §9 holds for any potential term, here W_τ: the link part
of r·∇S is that of §9 and the bead part is τ r·∇W_τ. Eliminating the kinetic term from the
thermodynamic estimator as in §9 gives

    E = ⟨ (1/M) Σ [V + (τ²λ/4) G + ½ r·∇V + (τ²λ/12) r·Hg] - Σ_links Σ_a X_a/(4λτ²M) ⟩

where H is the Hessian of V and ∇G = 2Hg. It needs r·Hg from the potential: k²|r|² for the
trap. Its expectation equals that of the thermodynamic estimator exactly, as in §9. As in §9
it needs a confining potential, and the pair term of §9 is unchanged where a pair virial
exists. With a pair potential the squared force is that of the whole slice, and the estimator
has the extra term derived under "Total force of a pair potential" below.

*Coarse links.* The image treatment of §8 and §9 is a property of the link factors ρ_T and
the factorisation one of the bead factors, so the two compose without a cross term: the
kinetic term of the thermodynamic estimator and the excess X of the virial estimator are
those of the primitive action, and the bead terms are the ones above. Tested on a ring
where the other images of the links change the exact energy by 0.144 (below).

*Potential and kinetic energy.* With the source ηV, W_τ gains η[V + (τ²λ/6) G], so

    ⟨V⟩ = ⟨ (1/M) Σ [V + (τ²λ/6) G] ⟩,    ⟨T⟩ = E - ⟨V⟩ - ⟨U⟩

*One-body position observables* (density, moments). With the source ηA(x), W_τ gains
η[A + (τ²λ/6) g·∇A] + O(η²), so ⟨A⟩ = ⟨A + (τ²λ/6) g·∇A⟩. To the same order this is A at
the shifted bead

    x̃ = x + (τ²λ/6) ∇V(x)

so a histogram is fourth order when it bins x̃ instead of x, with no extra variance. The
source enters the bead factors only, so the estimator holds unchanged when the links reach
across the box (§1): the images a link takes do not appear in it. The shifted bead is
wrapped into the box, which is exact for an observable that is periodic in the box (a
density histogram, a function of the minimum-image pair separation); for one that is not,
such as a moment about the centre of a trap, it needs the shifted beads to stay inside the
box, as the virial estimator needs of the beads themselves.

*Two-body position observables* (pair distance, pair distribution). The source
η Σ_{p<q} B(x_p - x_q) is a potential, and the cross term of |∇_p(ΣV + ηΣB)|² is
(τ²λ/6) η Σ_{p<q} (g_p - g_q)·∇B. Hence B is taken at x̃_p - x̃_q: the same shifted beads.

*Permutation statistics* (cycle lengths, exchange fraction). Z = Σ_σ Z_σ with
Z_σ = Tr[P_σ exp(-βH)], and P_σ commutes with every factor, so each Z_σ is fourth order.
The fraction of configurations with a given cycle structure is Z_σ/Z and needs no
correction.

*Winding number and superfluid fraction in the periodic box.* The winding sectors are a
decomposition of the trace by the topology of the paths, Z = Σ_W Z_W, which the
factorisation does not touch, so ⟨W²⟩ needs no correction.

*Area estimator of the superfluid fraction in a trap.* A rotation adds -ωL_z to T. As
[L_z, V] is a function of position, [V, [L_z, V]] = 0 and W_τ does not depend on ω, so the
area estimator keeps its form.

*Specific heat.* With ε the thermodynamic estimator above, C = β²[⟨ε²⟩ - ⟨ε⟩² - ⟨∂ε/∂β⟩] and
∂ε/∂β = (1/M) ∂ε/∂τ at fixed positions:

    ∂ε/∂τ = -dN/(2τ²) + Σ|Δ|²/(2λτ³M) + (τλ/2M) Σ G - (1/M) Σ ∂²_τ u

*G-sector observables* (one-body density matrix, Matsubara Green's function). These are
matrix elements between different end points, not traces, so the factorisation gives them
to order τ² only. The worm moves still sample the Z sector of the fourth-order π exactly.

*Interface.* The action and the estimators need from a potential V and its gradient g at
the same point, and the virial estimator also the Hessian H. The first is one call,
`potential_and_gradient!`, which writes g and returns V: for the optical lattice both are
sums over the same phases kⱼ·x, so one pass of `sincos` over the beams gives the
amplitudes and their gradients together. A bead under the action then costs one evaluation
of the beams, as under the primitive action. The Hessian is `hessian!`, the full d × d
matrix, from which the estimator forms r·Hg. A potential declares the two with
`has_gradient` and `has_hessian`; `System` checks the first and `VirialEnergy`
the second at construction, so a missing derivative is an `ArgumentError` there.

**Total force of a pair potential.** With a pair potential U in the primitive approximation
(`HarmonicInteraction`) the potential term of slice j is

    τ [ Σ_p V(x_p) + Σ_{p<q} U(x_p - x_q) ] + τ (τ²λ/12) Σ_p |F_p|²,
    F_p = ∇V(x_p) + Σ_{q≠p} ∇U(x_p - x_q)

The first bracket is the primitive action as it stands: V per bead and the pair potential
as the link action -τ/2 (U(r) + U(r′)) of §10. The last term is new. Expanding the square
gives products ∇U(x_p - x_q)·∇U(x_p - x_r) of three particles, so it is a function of the
whole slice and neither a sum over beads nor a sum over pairs of links. The separation
x_p - x_q is taken at its minimum image, as in the pair action.

*In the G sector.* π_G is a choice (§12), and the choice here is that the force term of a
slice runs over its present beads: an absent bead exerts no force and carries none, and the
head and the tail are present beads like any other. In the Z sector every bead is present
and the term is the one above.

*Moves.* Every move of §4 to §6 and §12 changes a set of beads: it moves them (Displace,
Reshape, Permute, Swap), creates them (closing a worm, advance, inserting a worldline or
advancing by a whole worldline of §12.8 and §12.10) or removes them (opening a worm, recede,
removing a worldline or receding by a whole one). Its acceptance gains the factor

    exp( -τ (τ²λ/12) Σ_j [ Σ_p |F_p|²_new - Σ_p |F_p|²_old ] )

over the slices j of those beads, with both sums over the beads present on the slice before
and after. Nothing else changes: the proposals do not depend on the potential term, and a
relabelling of particles (the exchanged tails of Permute and Swap) leaves a sum over the
beads of a slice as it is. A window is shorter than M, so a move meets each slice once, with
one changed bead, or two for Permute; Displace changes the beads of one cycle on every
slice. A whole worldline of M beads adds or deletes one bead on every slice, so every slice
of an insertion, a removal or a whole-worldline step enters the factor with the bead of the
new particle N + 1 (or of the particle that leaves) as the one changed bead. The labels play
no role: the force term is a function of the set of positions of a slice, so the relabelling
of §12.8 leaves it as it is.

*End regrowth.* The estimators of §12.7 that redraw the head and the tail from the free link
weigh a candidate end by its conditional weight, the weight of the configuration as a function
of that bead. The end is a bead of its slice, so the weight carries the force term of §17
for that slice with the candidate at its place, besides V and the pair action of its link.

*Estimators.* As stated above, with g → F_p and G → Σ_p |F_p|²: the thermodynamic energy
takes (τ²λ/4) Σ_p |F_p|² per slice, and `Density` and `PairDistance` read the bead of
particle p at x_p + (τ²λ/6) F_p. The virial estimator needs the scaling derivative of
Σ_p |F_p|², the next paragraph.

*Virial energy.* The identity of §9 holds for any potential term, here the slice term
τ 𝒱_j + τ c Φ_j, with 𝒱_j = Σ_p V(x_p) + Σ_{p<q} U(x_p - x_q) the total potential energy of
slice j, c = τ²λ/12 and Φ_j = Σ_p |F_p|² = |∇𝒱_j|², since F_p = ∂𝒱_j/∂x_p. The link part of
Σ r·∇S is that of §9, and the slice part is τ D𝒱_j + τ c DΦ_j with D = Σ_p x_p·∇_p the
scaling of the 3N-vector of the slice. With H the Hessian of 𝒱_j, ∇Φ_j = 2H F, so

    DΦ_j = 2 Σ_{p,q} x_p·H_pq F_q.

The blocks are H_pp = ∇∇V(x_p) + Σ_{q≠p} ∇∇U(r_pq) and H_pq = -∇∇U(r_pq) for p ≠ q, with
r_pq = x_p - x_q at its minimum image (under the conditions of §9), and ∇∇U is even in r.
Collecting the pair terms,

    Σ_{p,q} x_p·H_pq F_q = Σ_p x_p·∇∇V(x_p) F_p + Σ_{p<q} r_pq·∇∇U(r_pq)(F_p - F_q) ≡ Q_j

because x_p·∇∇U F_p + x_q·∇∇U F_q - x_p·∇∇U F_q - x_q·∇∇U F_p = r_pq·∇∇U (F_p - F_q). For
an isotropic U the Hessian acts on its argument as ∇∇U(r) r = U″(r) r, so
r_pq·∇∇U(r_pq) w = U″(r_pq) r_pq·w: one scalar, `pair_hessian(U, rr)`, per pair. The
elimination of the kinetic term from the thermodynamic estimator, as in §9, uses
Σ_j [τ D𝒱_j + τ c DΦ_j]/(2τ) = Σ_j [½ D𝒱_j + c Q_j] and gives

    E = ⟨ (1/M) Σ_j [ 𝒱_j + (τ²λ/4) Φ_j + ½ D𝒱_j + (τ²λ/12) Q_j ] - Σ_links Σ_a X_a/(4λτ²M) ⟩

with D𝒱_j = Σ_p x_p·∇V(x_p) + Σ_{p<q} r_pq·∇U(r_pq) as in §9, which is the bead term
V + ½ x·∇V and the pair term U + ½ r·∇U (`pair_virial`) of the primitive action. The term
(τ²λ/4) Φ_j is that of the thermodynamic estimator, and Q_j the new one: with a pair potential
the force in Q_j is the total force F_p, not ∇V(x_p), and the pair Hessian enters. Without a
pair potential Q_j = Σ_p x_p·∇∇V ∇V and the estimator is the one above. For the harmonic trap
(k = 1) and U = κ r²/2, ∇∇V = 1 and U″ = κ. The estimator is exact at finite M, its
expectation equal to that of the thermodynamic estimator. It needs `hessian!` of the potential
and `pair_hessian` of the pair potential, and the box conditions of §9.

The estimator is evaluated per slice from the cached forces, and its cost is N Hessians of V
and N(N - 1)/2 pair Hessians per sample, with the same pair loop as the pair virial of §9
and as the forces of a slice.

*Exact reference.* For N particles in the trap V = k r²/2 with U = κ r²/2,
Σ_{p<q} |x_p - x_q|² = N Σ_p |x_p|² - N² |X|² with the centre of mass X. The potential
energy is diagonal in the centre of mass, at ω² = k, and in the N - 1 other modes of a
slice, at ω′² = k + Nκ, and F_p = ω′² x_p - Nκ X is diagonal in the same modes. Each mode is
therefore an oscillator under the action with its own scale 1 + τ²λω²/6. A permutation acts
within the slice and leaves X alone, so the centre of mass is a closed ring of M beads under
every permutation, and N bosons are N ideal bosons in a trap of frequency ω′ with the
centre-of-mass mode replaced: the cycle fractions are those of the ideal bosons at ω′, and
the energy is theirs plus E(ω) - E(ω′) of one ring of M beads per dimension. For three
bosons at β = 4, κ = 2 the exact energy converges as τ⁴ (order 3.99 between M = 64 and 128).
Three particles are the smallest system in which F_p holds two pair terms.

*Cost.* The force term of a slice costs N evaluations of ∇V and N(N - 1)/2 of ∇U, against
N pair actions for a changed link. A move that changes one bead of a slice does not
re-evaluate them: the forces of the other beads change by the pair gradient of the moved bead
at its old and new position, F_q′ = F_q + ∇U(x_q - x_p′) - ∇U(x_q - x_p), and F_p′ is
evaluated afresh, so the change of Σ|F|² costs 2N pair gradients and one evaluation of ∇V
(ADR 0068). The forces of every slice are cached for this. An accepted move marks the slices it
changed as stale and the next read of one recomputes it from the positions, so that the cache
never differs, bit for bit, from the value recomputed from the positions.

**Anisotropic pair potentials (ADR 0135).** Nothing in the derivation above uses that ∇U(r)
lies along r. The force on particle p is F_p = ∂𝒱_j/∂x_p for the total potential energy
𝒱_j of slice j, and for a pair potential U(x_p - x_q) of the separation its part is the vector
gradient ∇U(r_pq) with r_pq = x_p - x_q: the force on p from q is ∇U(r_pq) and that on q is
-∇U(r_pq), as the gradient of a function of the difference. For an isotropic U the gradient
is U′(r) r/r, written `pair_gradient(U, rr)` r with `pair_gradient = U′(r)/r`; for an
anisotropic U (the Ewald interactions of §30 and any `is_anisotropic` interaction) it is the
vector (∂_x U, ∂_y U, ∂_z U) of `pair_value_and_gradient_vec`. One function,
`pair_gradient_vec(U, Δ, rr)`, returns it for both, and the forces of a slice, their update
when one bead moves (F_q′ = F_q + ∇U(x_q - x_p′) - ∇U(x_q - x_p)) and the derivative ∂_θ F_p
of the parameter derivatives of §33 (∂_θ F_p = Σ_q ∂_θ ∇U(r_pq), with
Σ_p F_p·∂_θ F_p = Σ_{p<q} (F_p - F_q)·∂_θ ∇U(r_pq)) are built from it. The factor of a
move, the thermodynamic energy (τ²λ/4) Σ_p |F_p|² per slice (TakahashiImada), the weights
(c_j, d_j) of Chin and the shifted beads of the position estimators are unchanged. The expressions use that U is even, U(-Δ) = U(Δ): the force on q from p is -∇U(x_p - x_q) and also
∇U(x_q - x_p) only then, and the update of a moved bead takes the second form. A periodic
Ewald interaction is a periodic function of the separation, so its gradient is periodic and
the minimum image only selects the representative. The gradient of the dipolar interaction
with a hard core jumps at the core, where the weight is zero, and its force term is not
defined there, so `has_vector_gradient` is false for `rcore > 0` and the fourth-order actions
refuse it.

The force term is non-negative, exp(-τ (τ²λ/12) Σ_p |F_p|²) ≤ 1, so it bounds a pair
potential whose primitive weight has no bound: the attractive channel -2D/r³ of aligned
dipoles gives exp(2τD/r³), not integrable at r → 0, while |F|² ~ 36D²/r⁸ makes the weight of
the fourth-order action vanish faster than the potential grows. A slice bounds the channel only
if it carries the force term. Under TakahashiImada every slice does (d = 1/12). Under Chin the
odd slices carry d = 2α/9 and the even ones d = 2(1 - α)/9, so d = 0 on the odd slices at
α = 0 and on the even ones at α = 1: a pair that collapses on a slice without the term has the
primitive weight exp(τ c_j 2D/r³) and the partition function diverges (measured: N = 2, D = 1,
axis z, M = 4, β = 2, α = 0 gives r ~ 1e-4 and E ~ -1e11, while α = 0.5 gives E ≈ 4.09). An
interaction declares such a channel with `has_unbounded_attraction`, and `Chin` refuses it for
α = 0 and α = 1 at construction, so the condition is 0 < α < 1 at both ends. The primitive
action carries no force term at all and has the same divergence: with two beads of a pair at
separation r on one slice, ∫ d³r exp(2τD/r³) over a ball about r = 0 diverges along the axis,
whatever the other slices and the links (the links are bounded by one), so Z = ∞ at every finite M
and `Primitive` refuses such an interaction at construction, on the facts of the system. A sum of
interactions carries the trait when an attractive divergence is not bounded by another term: a hard
core (`core_radius(S) > 0`) excludes $r \to 0$ altogether, and otherwise an attractive singularity
of order $p_{\text{attr}}$ (`attraction_order`, $3$ for coreless `EwaldDipolar`) is bounded when
another term carries an isotropic repulsive divergence of strictly higher order $p_{\text{rep}} > p_{\text{attr}}$
(`repulsion_order`, e.g., $1$ for `EwaldCoulomb` or $12$ for a short-range $r^{-12}$ repulsion). A
zero-scaled term (`ScaledInteraction(U, 0)`) contributes order $0$, and a user interaction that
overrides `has_unbounded_attraction` without declaring `attraction_order` is treated conservatively
as order $\infty$. These refusals are physical: the weight that would be sampled does not exist.

*The Hessian tensor in the virial estimators.* The virial estimators of §9 and §9.1 need
r_pq·∇∇U(r_pq)(F_p - F_q) in Q_j, and δR_pq·∇∇U(r_pq)(F_p - F_q) for the centroid flow: the Hessian
tensor of U acting on two vectors. For an isotropic U, ∇∇U(r) = g 1 + (h - g) r r/r² with
g = U′/r (`pair_gradient`) and h = U″ (`pair_hessian`), so r·∇∇U w = h r·w and the scalar `pair_hessian`
suffices. For an anisotropic U the tensor has no such form, and the interaction provides its six
components (`pair_hessian_vec`, declared by `has_vector_hessian`; §30.5 for the Ewald sums). The
estimators then read u·∇∇U(r_pq) w = Σ_ab u_a H_ab w_b at the minimum-image separation, with the
same pair loop. Its parameter derivative ∂_θ∇∇U is the tensor of the base interaction times the
factor of a linear coupling (§33). An anisotropic interaction without the tensor is refused.

*Exact reference.* The pair potential U(r) = Σ_a κ_a r_a²/2 has the non-radial gradient
(κ_a r_a). With V = k|x|²/2, R = (x₁ + x₂)/2 and r = x₁ - x₂, V(x₁) + V(x₂) = k R² + k r²/4 and

    |F₁|² + |F₂|² = 2k²R² + k²r²/2 + 2|∇U(r)|² + 2k ∇U(r)·r,

so each axis is two independent chains, one for R (kinetic scale λ/2) and one for r (kinetic
scale 2λ), with the bead potential c_j A x² + d_j τ²λ B x², A_R = k, B_R = 2k², A_r = k/4 + κ_a/2
and B_r = 2(k/2 + κ_a)². The exchange of two bosons closes the chain of r onto -r and leaves
R alone. For a pair potential that is not quadratic the chain of r is one three-dimensional
transfer matrix on a grid. The energy is -(1/M) ∂_τ ln Z_M at fixed M
(`test/helpers/anisotropic_pair.jl`).

**Chin action.** A genuine fourth-order factorisation (Chin and Chen 2002; Sakkos,
Casulleras and Boronat 2009) splits one step into three kinetic links of lengths t₁τ, t₁τ,
2t₀τ with potential weights v₁, v₂, v₁ and commutator terms in the potential, with
t₁ = 1/2 - t₀, v₁ = 1/(6(1 - 2t₀)²), v₂ = 1 - 2v₁ and
u₀ = [1 - 1/(1 - 2t₀) + 1/(6(1 - 2t₀)³)]/12. Its beads are of three kinds and its links of two
lengths, so the bridge sampler, the permutation weights, the worm moves and every observable
would depend on the slice index.

**Exact comparison.** For the harmonic oscillator every factor is a Gaussian, and
Z = 1/√(-det(Sᴹ - 1)) with S the product of the 2 × 2 shear matrices of one step. With
ħ = m = ω = 1 the beads needed for a given relative error of the energy are

| β | error | primitive | Takahashi–Imada | Chin (t₀ = 0.1215, a₁ = 0.33) | Chin (t₀ = 0.0724, a₁ = 0) |
|---|---|---|---|---|---|
| 2 | 10⁻³ | 21 | 4 | 3 | 6 |
| 2 | 10⁻⁵ | 203 | 10 | 6 | 18 |
| 10 | 10⁻³ | 112 | 16 | 12 | 27 |
| 10 | 10⁻⁴ | 354 | 29 | 18 | 48 |
| 10 | 10⁻⁵ | 1118 | 52 | 27 | 84 |

(Chin counts all three kinds of bead.) The measured order is 2.00 for the primitive action
and 4.00 for Takahashi–Imada and for the Chin action at generic parameters; the first Chin
column is the parameter set tuned for the oscillator.

For ⟨x²⟩ at β = 10 the plain average is second order under all three, also under Chin when
taken at one kind of bead, because no bead sits at the symmetric point of its step. The
shifted-bead estimator under Takahashi–Imada is fourth order and reaches 10⁻³ with 8 beads,
against 112 for the primitive action.

**Exact checks of the estimators.** Each line is the relative error against the exact
value for harmonic systems at M = 8 and M = 32, and the order measured between M = 32 and 64
(β = 10 unless stated):

| quantity | action and estimator | M = 8 | M = 32 | order |
|---|---|---|---|---|
| specific heat | primitive | 2.6·10² | 2.6·10¹ | 1.96 |
| specific heat | Takahashi–Imada, formula above | 4.7·10¹ | 2.8·10⁻¹ | 3.97 |
| ⟨x⁴⟩ | Takahashi–Imada, plain average | 3.9·10⁻¹ | 3.2·10⁻² | 1.98 |
| ⟨x⁴⟩ | Takahashi–Imada, shifted bead | 1.5·10⁻³ | 5.5·10⁻⁷ | 5.80 |
| exchange probability of two bosons, β = 2 | primitive | 8.1·10⁻⁴ | 5.1·10⁻⁵ | 2.00 |
| exchange probability of two bosons, β = 2 | Takahashi–Imada, no correction | 1.7·10⁻⁶ | 6.6·10⁻⁹ | 4.00 |
| ⟨r²⟩ of a harmonically bound pair, κ = 2 | total force, shifted beads | 3.2·10⁻² | 3.0·10⁻⁵ | 5.87 |
| ⟨r²⟩ of the same pair | trap corrected, pair primitive | 2.7·10⁻¹ | 4.1·10⁻² | 1.90 |
| energy of the same pair | trap corrected, pair primitive | 4.0·10⁻¹ | 5.4·10⁻² | 1.91 |
| moment of inertia, rotating 2D trap, β = 4 | primitive | 4.3·10⁻² | 2.7·10⁻³ | 2.00 |
| moment of inertia, rotating 2D trap, β = 4 | Takahashi–Imada, W independent of ω | 3.5·10⁻⁴ | 1.4·10⁻⁶ | 4.00 |

The virial and potential-energy estimators agree with the derivatives of ln Z to 10⁻⁴⁴,
the working precision. The specific heat is small at β = 10, which is why its relative
errors are large; the order is what the line shows. The two "pair primitive" lines confirm
that correcting only the external potential leaves a primitive pair potential at second
order.

**Choice.** Takahashi–Imada with the estimators above. It gets most of the reduction in
beads, changes only the potential term, and keeps uniform links. It needs the gradient of
the external potential.

**Implementation.** The action is a type parameter of `System`: `Primitive` (the default,
§1) or `TakahashiImada`. One function, `bead_potential`, gives the potential term of a bead,
V for the first and W_τ for the second, and it is the only place where the two differ in
the sampler: every move calls it where §4 to §6 and §12 have V, and the potential cache
holds its values. With the primitive action the code path and the chain are unchanged bit
for bit.

What is implemented corrects the external potential only:

    W_τ(x) = V(x) + (τ²λ/12) |∇V(x)|²

- Without a pair interaction this is the whole correction and Z is fourth order.
- With a pair propagator in place of a pair potential (the contact gas, §10) W_τ is the
  whole correction as well. Split H = A + B with A = Σ_p V(x_p) and B = T + Σ_{p<q} U. The
  Takahashi–Imada argument holds for any A and B: the symmetric product has the error
  τ³(α[A,[A,B]] + β[B,[A,B]]), and since [B,[A,B]] = [H,[A,B]] - [A,[A,B]] the first
  part is a similarity transformation that leaves the trace unchanged to this order, so
  correcting A by (τ²/24)[A,[B,A]] suffices. A pair term U commutes with A (both multiply
  by a function of the positions), so [A,[B,A]] = [A,[T,A]] = 2λΣ_p|∇V(x_p)|², the
  correction W_τ already applies. For two particles the pair propagator is e^{-τB} exactly,
  and the result is fourth order. For three or more particles the pair-product form of
  e^{-τB} has an error of its own, present without the external potential and unchanged by
  the action.

  Measured for two distinguishable particles in the trap with g0 = 2 at β = 1 (deviation
  from the continuum energy 4.559055, `exact_contact_energy`):

  | M | primitive | Takahashi–Imada | Takahashi–Imada, no interaction (exact) |
  |---|---|---|---|
  | 3 | -0.0481 ± 0.0021 | (-5.8 ± 1.6)·10⁻⁴ | -3.0·10⁻⁴ |
  | 4 | -0.0241 ± 0.0024 | (-1.2 ± 1.9)·10⁻⁴ | -0.96·10⁻⁴ |
  | 8 | -0.0059 ± 0.0036 | | -0.06·10⁻⁴ |

  (Primitive: 3·10⁷ steps, table of 320 points; Takahashi–Imada: two chains of 2.4·10⁹
  steps, table of 640 points.) The primitive error falls as τ² (ratio 2.0 ± 0.2 from M = 3
  to 4, against 1.78). With the action the error at M = 3 is 1.2 % of the primitive one and
  exceeds the trap's own fourth-order error by (-2.8 ± 1.6)·10⁻⁴, 1.8 standard errors; at
  M = 4 it is zero within its error. Any τ² term is thus bounded by that excess, below 1 % of
  the primitive error, and the data agree with fourth order, as derived. Accepting the
  combination without a warning is therefore proper. The bound comes from these long runs
  only: the contact test of `test/scenarios/takahashi_imada.jl`, at 10⁷ steps, has an error
  of about 0.004 and separates the action from the primitive one, but it would also pass a
  residual τ² term of up to a third of the primitive error.
- Any other interaction is rejected at construction unless it is a pair potential with its
  gradient. An interaction is accepted when it declares `is_exact_propagator`, that its pair
  action is the exact two-body propagator (`NoInteraction`, `ContactInteraction`), or when it
  declares `has_gradient` and implements `pair_gradient` (`HarmonicInteraction`); the default
  is to refuse, so a user pair potential is not run silently at second order. A pair potential
  in the primitive approximation needs the total force F_p above: correcting the external part
  alone leaves the result at second order (the two "pair primitive" lines of the table).
  Expanded, Σ_p |F_p|² holds three-body terms ∇U(x_p - x_q)·∇U(x_p - x_r), so it fits neither
  the cache of one value per bead nor the cache of one value per pair of links, and it is
  evaluated per slice as stated under "Total force of a pair potential" above (ADR 0066,
  ADR 0068).

The estimators, by observable:

| observable | under `TakahashiImada` | order |
|---|---|---|
| `ThermodynamicEnergy` | V replaced by V + (τ²λ/4)G, from one call of `potential_and_gradient!` per bead | τ⁴ |
| `PermutationCycles` | unchanged | τ⁴ |
| `Density`, `PairDistance` | every bead read at x̃ = x + (τ²λ/6)∇V(x), wrapped into the box | τ⁴ |
| `VirialEnergy` | V + (τ²λ/4)G + ½ r·g + (τ²λ/12) r·Hg per bead, from `potential_and_gradient!` and `hessian!` | τ⁴ |

The shifted bead is exact to first order in the source, which is all a linear response
needs, and its own error is of order τ⁴: A(x̃) = A + (τ²λ/6) g·∇A + O(τ⁴). For the trap
x̃ = (1 + τ²λk/6) x and W_τ = (1 + τ²λk/6) V, so both the weight and the observables stay
Gaussian and every reference of §11 carries over with the frequency √(1 + τ²λk/6) ω. The
dependence of that frequency on τ adds (τ²λk²/6)⟨x²⟩ per coordinate to -∂ ln Z/∂β, which is
the term (τ²λ/4)G - (τ²λ/12)G of the estimator.

**Fourth order beyond the trap.** For one particle in an optical lattice, which is not
Gaussian, the exact finite-M energy is the transfer matrix on a grid
(`test/helpers/transfer_matrix.jl`): Z_M = Tr T^M with T = D K D, K the torus propagator of
one step and D = exp(-τW_τ/2) on the diagonal, and E = -Tr(T^{M-1} ∂_τT)/Tr T^M with
∂_τ(τW_τ) on the diagonal of ∂_τT. For the square lattice of depth 20 and period 2 in the
box L = 2 (one period), β = 0.8, λ = 0.05, with the grid converged to 10⁻⁸ or better:

| M | primitive | Takahashi–Imada |
|---|---|---|
| 4 | -15.708948604 | -15.409132418 |
| 8 | -15.488229900 | -15.406595987 |
| 16 | -15.427340410 | -15.406476149 |
| 32 | -15.411714665 | -15.406469422 |
| 64 | -15.407782160 | -15.406469014 |

The order from three successive M, log₂[(E_M - E_2M)/(E_2M - E_4M)], is 1.86, 1.96, 1.99 for
the primitive action and 4.40, 4.16, 4.04 for Takahashi–Imada (M = 4, 8, 16 up to 16, 32,
64). The lattice energy converges as τ⁴, as the trap's does; Takahashi–Imada at M = 8 is
closer to the limit than the primitive action at M = 64.

**Validated by** `test/scenarios/takahashi_imada.jl`: the exact energy converges with order 4
against 2 for the primitive action; the sampled energies, cycle fractions, pair distance and
density at the shifted beads agree with the exact values at M = 4 to 8, where the primitive
ones do not, in free space, with coarse links on a ring (where nearest-image links would read
the energy 0.144 too high) and in a lattice against the transfer matrix of each action.
`test/system/action.jl` checks what each action accepts and the cache of W_τ, and
`test/system/interface.jl` the gradients.

## 18. One-dimensional contact propagator (`LiebLinigerInteraction`) and hard rods (`HardRodInteraction`)

**Propagator.** Two particles with kinetic scale λ interacting by g δ(x₁ - x₂) have the
relative Hamiltonian H = -D ∂² + g δ(x), x = x₁ - x₂, D = 2λ. Across contact the derivative
jumps, ψ′(0⁺) - ψ′(0⁻) = (g/D) ψ(0) = 2κ ψ(0) with κ = g/(4λ). The Lieb-Liniger coupling of
H = -Σ∂² + 2c Σδ (λ = 1) is c = 2κ = g/(2λ). With σ = Dτ = 2λτ the free relative propagator
is ρ₀(x, x′) = exp(-(x - x′)²/(4σ))/√(4πσ), and the exact one is (Gaveau and Schulman 1986)

    ρ(x, x′) = ρ₀(x - x′) - κ ∫₀^∞ dv e^{-κv} ρ₀(|x| + |x′| + v).

Completing the square, v²/(4σ) + κv with s = |x| + |x′|,

    κ ∫₀^∞ dv e^{-κv} ρ₀(s + v) = (κ/2) e^{κs + κ²σ} erfc(s/(2√σ) + κ√σ).

With w = κ√σ, u = s/(2√σ), z = w + u and κs + κ²σ = z² - s²/(4σ), the ratio to the free
propagator is

    ρ/ρ₀ = 1 - E Q,   Q = √π w erfcx(z),   E = exp(-(s² - (x - x′)²)/(4σ)) = exp(-a),
    a = (|x||x′| + x x′)/(2σ).

E is the probability that the free relative link touches contact (reflection principle):
exp(-|x||x′|/σ) for a link that stays on one side, 1 for a link that crosses. Q is the
fraction of the touching paths that the δ reflects. Since erfcx(z) < 1/(√π z) for z > 0,
Q < w/z ≤ 1, so 0 < ρ/ρ₀ ≤ 1 at finite g: the propagator is positive and the pair action
u = ln(1 - E Q) is never positive. The geometry enters through the squared lengths alone:
2x x′ = |x|² + |x′|² - |x - x′|², so a = |x||x′|/σ when |x|² + |x′|² > |x - x′|² and a = 0
otherwise, decided without forming the small difference s² - (x - x′)² of a crossing link.

**Hard core and hard rods.** As g → ∞, κ ∫ dv e^{-κv} f(s + v) → f(s), so
ρ = ρ₀(x - x′) - ρ₀(|x| + |x′|), the image solution with a node at contact. This limit is
`HardRodInteraction(0)`; `LiebLinigerInteraction` takes finite g only, so that the hard core
has one implementation. Rods of length a exclude |x| < a. Outside the core the relative
coordinate is free, and the face of the core at |x| = a is a node, so the hard-point
solution holds in the distance to the face: for x, x′ on one side, the image of x′ in the
face at a (or -a) is ±(2a - |x′|), and

    ρ(x, x′) = ρ₀(x - x′) - ρ₀(|x| + |x′| - 2a),
    ρ/ρ₀ = 1 - exp(-((|x| + |x′| - 2a)² - (x - x′)²)/(4σ)) = 1 - exp(-b),
    b = (|x| - a)(|x′| - a)/σ,

since on one side |x - x′| = ||x| - |x′||. A link with an end inside the core, or one whose ends
lie on opposite sides, has ρ = 0: the rods can neither overlap nor pass. The side is read from
the squared lengths as for the contact interaction (|x|² + |x′|² > |x - x′|²). At a = 0, b is
|x||x′|/σ and is formed as √(|x|²|x′|²)/σ, the form of the hard point, with one rounding.
The pair action ln(1 - e⁻ᵇ) is never positive, and it enters the acceptance of every move as
the change of the summed pair action, exp(ΔS_pair), so a proposal with a link of zero weight
is rejected.

**Derivative of the rod action.** ∂b/∂σ = -b/σ and ∂σ/∂τ = 2λ, so
∂_τ ln(1 - e⁻ᵇ) = -2λ (b/σ)/expm1(b). A link of zero weight is never sampled, and its
derivative is returned as 0.

**Two rods and the Bose-Fermi mapping.** For two rods 1 - e⁻ᵇ is the ratio of the
determinant ρ₀(x₁, y₁)ρ₀(x₂, y₂) - ρ₀(x₁, y₂)ρ₀(x₂, y₁) of single-particle links (λ each) to
its diagonal term in the shifted coordinates x₁ - a, x₂ (ordered x₁ > x₂), whose exponents
differ by 2(x₁ - a - x₂)(y₁ - a - y₂)/(4λτ) = b: two hard rods are two free fermions in the
distance between the faces at every τ. For N > 2 the pair product Π(1 - e^{-b_ij}) is not
the N × N determinant (Karlin-McGregor), so the gas carries a pair-product error when three
rods meet within √σ; for rods the factor of two non-neighbours, which the neighbours keep
apart by more than a, is not that of hard points either.

**Tonks mapping on a ring.** In the coordinates yᵢ = xᵢ - (i - 1)a of the ordered rods
x₁ < … < x_N < x₁ + L, the hard-rod constraints become y₁ < … < y_N < y₁ + L′, L′ = L - N a,
and the kinetic energy is unchanged: hard points on L′. The ring adds a twist. Taking x₁
round the ring relabels the rods cyclically, (x₂, …, x_N, x₁ + L), which in y is the cyclic
relabelling on L′ followed by a shift of every yᵢ by a. A Slater determinant of plane waves
e^{ikⱼy} picks up e^{iKa}, K = Σkⱼ, from the shift and (-1)^(N-1) from the cyclic
relabelling, so the bosonic periodicity requires

    e^{ikⱼL′} = (-1)^(N-1) e^{-iKa}:   kⱼ L′ = 2π Iⱼ - K a,

with distinct Iⱼ, integer for odd N and half-integer for even N. Summing over j gives
K L′ = 2π ΣIⱼ - N K a, so K = 2π ΣIⱼ/L, and E = λ Σkⱼ². At a = 0 these are free fermions on
L; for a > 0 the energy is not that of hard points on L′, which leave out the twist: for four
rods of length 1 on a ring of 10 at β = 1, λ = 1/2 the exact energy is 3.9080 and that of
four hard points on 6 is 3.8274. For two rods the centre of mass and relative coordinate give
the same spectrum independently: Ψ = e^{iKX} sin(q(x - a)), q(L - 2a) = πj, K = 2πn/L with n of
the parity of j + 1, E = λ(K²/2 + 2q²).

**Box.** The relative coordinate of two rods moves on a ring of length L - 2a between the two
faces of the core. The reading of a pair link (§1) keeps the face nearer to the link and leaves
out the far one, whose image term is ρ₀ of a path reflected there: relative to the free link,
exp(-(L - a - |x|)(L - a - |x′|)/σ), at most exp(-(L - 2a)²/(4σ)) at the antipode. `System`
applies the bound of every pair propagator to this free length, L - 2a ≥ 8√σ, where the term
is below e⁻¹⁶; at a = 0 the bound is the one on L. The images of the two particles' own links
do not depend on a and stay below exp(-L²/(8σ)).

**Derivative of the contact action.** With P = 1 - Q, ∂w/∂σ = w/(2σ), ∂u/∂σ = -u/(2σ),
∂z/∂σ = (w - u)/(2σ), ∂E/∂σ = E a/σ, and q = √π erfcx(z), h = 1 - z q, with q′ = -2h and
h′ = 2z h - q,

    ∂P/∂σ = (w/(2σ)) (h′ - 4u h),   ∂(ρ/ρ₀)/∂σ = E (∂P/∂σ - Q a/σ),
    ∂_τ u = 2λ ∂(ρ/ρ₀)/∂σ / (ρ/ρ₀).

**Gradient of the contact action.** With u = ln F, F = 1 - E Q, ∂E = -E ∂a and
∂Q = w q′ ∂z = -2w h ∂z, for either end ∂u = (E/F)(Q ∂a + 2w h ∂z). Here ∂z/∂x = sgn(x)/(2√σ),
and ∂a/∂x = x′/σ for a link that stays on one side of contact (a = |x||x′|/σ) and 0 for one
that crosses (a = 0). In the form ∇ᵣ u = A r + C r′, ∇ᵣ′ u = B r′ + C r of
`pair_action_gradients` this is A = E w h/(F √σ |x|), B = E w h/(F √σ |x′|) and
C = E Q/(F σ) for a link on one side, C = 0 for a crossing link. u is continuous at contact,
its gradient jumps there, which the integration by parts of §9.1 does not need to resolve.
These make `CentroidVirialEnergy` available for `LiebLinigerInteraction`
(test/observables/propagator_virial.jl: finite differences on both sides of contact and across it).

**Conditioning.** For a crossing link at strong coupling ρ/ρ₀ = P = h + u q, where
h ≈ 1/(2z²) and P ≈ u/z: forming 1 - Q directly loses 2z² ulp. The code forms
ρ/ρ₀ = (1 - E) + E (h + u q) with 1 - E = -expm1(-a), both terms non-negative, and log1p(-E Q)
when E Q < 1/2. h and h′ themselves are differences of nearly equal terms at large z; for
z ≥ 8 they come from the asymptotic series h = Σₙ (-1)ⁿ⁺¹ (2n - 1)!!/(2z²)ⁿ (20 terms, exact
to rounding there, against 512-bit arithmetic) and q = (1 - h)/z. Below 8 the closed form
loses up to 1.5·10⁻¹³ of h and 10⁻¹¹ of h′ (9.6·10⁻¹² at z = 7.97). There q = √π erfcx(z)
is the Chebyshev series of 43 terms in t = (z - 4)/4 on [0, 8], computed in 256-bit
arithmetic and accurate to 1.1·10⁻¹⁵ relative (at z = 7.97),
so that the sampling loop depends on Base alone. The action and its derivative are then
correct to 10⁻¹² and 10⁻¹⁰ relative from z = 0.5 to 100 and up to g = 10¹², where 1 - E Q is
10⁻¹¹.

**Periodic box.** The relative link is that of §1: displacement D = Δ₁ - Δ₂, the
difference of the two particles' minimum-image links, from the end nearer to contact at its
minimum image. In one dimension contact is then the image nearest the midpoint of the link,
the one the link most likely touches, and the reading is continuous: where |x| = |x′| the two
choices are the same link reflected and reversed. Read from the minimum images of the
separation on the two slices instead, two particles that move apart past the antipode would
be read through contact, which a hard core forbids: on a ring of L = 1, A going 0.1 → 0.4
and B going 0 → -0.3 have separations 0.1 and -0.3, but their relative link runs from 0.1
to 0.7 and never touches contact. The left-out terms weigh below exp(-L²/(8σ)) per link
(§1). For two hard-core bosons at β = 1, M = 4, σ = 0.25, the transfer matrix of π on the
torus of (x₁, x₂) lies below the exact energy by 0.49 at L = 4√σ, 0.019 at 6√σ, 1.4·10⁻⁴ at
8√σ and 2·10⁻⁶ at 9√σ. Hence `System` requires L ≥ 8√σ of every pair propagator: there the
bias is below the statistical error of a long run, and below it the bias grows by two orders
of magnitude per 2√σ. Read from the separations on each slice, the sampled energy at 8√σ is
0.029 low.

**Dimension.** The left-out weight per link and coordinate, exp(-L²/(8σ)), does not depend on
the dimension; what it changes does. Two images of a relative link compete only when one
particle moves about L/2 in one time step. In one dimension the two images then pass on
opposite sides of contact, so for a hard core one of them has zero weight and the other
does not. In d ≥ 2 the two images differ in their pair factor only where one of them passes
within reach of contact, about √σ for the scattering correction of `ContactInteraction`
and never beyond its range R < L/2. That costs a further factor of order (√σ/L)^(d-1) and
the strength of the coupling, against a prefactor exp(-L²/(8σ)) that falls by two orders
of magnitude per 2√σ near 8√σ. The bias in d ≥ 2 is therefore expected below the
one-dimensional one at the same L/√σ, and the box that reaches the same accuracy smaller by
about √σ.

The measurement takes two bosons of `ContactInteraction(3)` (a/√σ = 0.25) at β = 1, M = 4,
σ = 0.25, with rmax = 1.9√σ. The reference keeps every image of the two links,
Σ_{n,m} ρ₀(Δ_p + nL) ρ₀(Δ_q + mL) R(r → r + D + (n - m)L), with the pair factor of a link
taken against the one image of contact that holds both of its ends within the range, and 1
where none does (for R < L/2 that is the propagator itself, not an approximation to it).
The two energies come from 10⁷ independent samples of free closed paths of two bosons
(windings and exchange drawn exactly), reweighted to the sampled weight and to the reference,
with a jackknife error over 200 blocks. ADR 0034 records the result: the sampled energy lies
above the reference by 4·10⁻⁶ of itself at 8√σ (1.2·10⁻⁵ with a range up to the antipode),
1.7·10⁻³ at 6√σ, 2.5 % at 5√σ and 47 % at 4√σ, from 6√σ on 6 to 20 times less than the
one-dimensional hard core, so that two dimensions would reach the accuracy of one at about
7√σ. One √σ does not justify a second bound, so the bound of the periodic box above holds in
every dimension. Three-dimensional pair propagators (§19, §20) keep it, measured with a core
in two and three dimensions in §20.

**Start.** Free closed paths of neighbours in a degenerate hard-core gas cross with
certainty, and a redraw never succeeds. When the pair action gives a crossing link zero
weight in one dimension, the worldlines start straight, each at one point, in order at
spacing 2 initial_extent/N, which has positive weight at any density of point particles and
for rods whenever the spacing exceeds a. Every start, ordered or drawn, passes the same check
for links of zero weight, so rods that do not fit (N a ≥ L with the default extent of the
whole box) throw an `ArgumentError` at construction.

**Validated by** `test/system/lieb_liniger.jl` (the pair action against the eigenstate sum
with walls to 10⁻¹² and against 512-bit arithmetic up to g = 10¹², the derivative, u ≤ 0, the
link geometry past the antipode, and the box bound), `test/system/hard_rods.jl` (the rod
action against the eigenstate sum with a wall, the limit g → ∞, the free-length bound and
ordered starts of dense gases), `test/system/coverage_stationarity_propagators.jl` and
`test/scenarios/lieb_liniger_ring.jl` (two bosons against exact finite-M references, four
hard-core bosons against the Bose-Fermi mapping) and `test/scenarios/hard_rods_ring.jl` (two
rods exact at every M, four against the twisted mapping). Those files state the pair-product
error of their many-body comparisons.

### 18.1 Pair gradients of the hard-rod link

For $u = \ln(1 - e^{-b})$ with $b = (|x| - a)(|x'| - a)/\sigma$ on a link with both ends outside the core on one side of contact, $\partial_b u = 1/(e^b - 1) =: 1/E$ and
$\partial_x b = \mathrm{sgn}(x)(|x'| - a)/\sigma$, so $\partial_x u = \mathrm{sgn}(x)(|x'| - a)/(\sigma E)$. Since $x' = \mathrm{sgn}(x)|x'|$ on that side,
$$A = -\frac{a}{\sigma E |x|}, \qquad B = -\frac{a}{\sigma E |x'|}, \qquad C = \frac{1}{\sigma E},$$
reproduce $\nabla u$ in the form of §19.1 (the split between $A$ and $C$ is not unique in one dimension and the centroid virial uses the contraction alone). $A = B = 0$ at $a = 0$.
The weight $1 - e^{-b}$ is continuous and vanishes on the boundary of its support, so the integration by parts of §9.1 has no boundary term. Near the boundary
$\nabla u \sim 1/b$ while the weight is $\sim b$, so the estimator has a logarithmically divergent variance, the same as the link term of `VirialEnergy` (`pair_action_virial` is $\propto 1/E$).

**Boundary terms where the weight jumps.** A truncated weight, $e^{-\tau V}\Theta(r - r_c)$ with $V(r_c)$ finite (the hard core of `EwaldDipolarInteraction` at `rcore > 0`) or the table of a pair
propagator cut at `rmax` with $\rho/\rho_0 \neq 1$ there (`ContactPropagator` at a small `rmax`), jumps across a surface, and the integration by parts of §9.1 acquires the surface term
$\oint W\,(\delta\mathbf R\cdot\hat n)\,dS$ of the beads on that surface. It is the density of pairs at the surface times the jump of the weight, an expectation that is not a function of the
configuration with finite probability, so no sample of the estimator carries it. These cells stay refused as physical.

## 19. Inverse-square pair propagator (`InverseSquareInteraction`)

**Partial waves.** Two particles with kinetic scale λ interacting by V(r) = g/r², g > 0,
have the relative Hamiltonian H = -D∇² + g/r², D = 2λ, in d = 1, 2 or 3 dimensions. With
μ = (d - 2)/2 and R(r) = r^{-(d-1)/2} φ(r) the radial equation of partial wave ℓ reads
-D[φ″ - ((ℓ + μ)² - 1/4 + γ)/r² φ] = Eφ, γ = g/D = g/(2λ): the inverse-square potential adds
to the centrifugal term, so wave ℓ is the free radial problem with the Bessel order ℓ + μ
raised to νℓ = √((ℓ + μ)² + γ). For γ > 0 the propagator is built from the solution regular
at contact, I_ν with ν > 0: the Friedrichs extension, the limit of the potential cut off at
small r, which the Feynman-Kac weight of a repulsive potential describes. The free relative propagator, σ = Dτ = 2λτ, expands with the Gegenbauer addition theorem,
z = |r||r′|/(2σ), c = r̂·r̂′:

    ρ₀(r, r′) = (4πσ)^{-d/2} e^{-(r² + r′²)/(4σ)} e^{zc},
    e^{zc} = Γ(μ)(z/2)^{-μ} Σ_ℓ (ℓ + μ) C_ℓ^μ(c) I_{ℓ+μ}(z),

and ρ is the same sum with I_{ℓ+μ} replaced by I_{νℓ}. The ratio is a function of z and c
alone:

    ρ/ρ₀ = Γ(μ)(z/2)^{-μ} e^{-zc} Σ_ℓ (ℓ + μ) C_ℓ^μ(c) I_{νℓ}(z).

In two dimensions (μ → 0) this is e^{-zc}[I_{ν₀} + 2Σ_{m≥1} T_m(c) I_{νm}], in three
√(π/(2z)) e^{-zc} Σ_ℓ (2ℓ + 1) P_ℓ(c) I_{νℓ}. In one dimension (μ = -1/2) the two waves are
even and odd, e^{zc} = √(πz/2)(I_{-1/2} + c I_{1/2}) with c = sign(x x′), and both get the
order ν = √(1/4 + γ): ρ/ρ₀ = √(πz/2) I_ν(z) e^{-z}(1 + c), which is √(2πz) e^{-z} I_ν(z) on
one side of contact and 0 across it. The particles cannot cross for any g > 0. At γ → 0 it
is 1 - e^{-2z} = 1 - exp(-|x||x′|/σ), the hard core of §18, and not the free propagator: the
even wave jumps from order -1/2 to 1/2. With g = 2λ α(α - 1) this is the Calogero model,
ν = α - 1/2. These are the known propagators of the inverse-square potential (e.g. Khandekar
and Lawande, Phys. Rep. 137, 115 (1986)) in the package's units.

Written with Ĩ_ν = e⁻ᶻ I_ν, every term carries e^{z(1 - c)}, and ρ/ρ₀ depends on the link
through z = √(rr rr′)/(2σ) and z(1 - c) = (dd - (|r| - |r′|)²)/(4σ), both read from the squared
lengths. The repulsion holds 0 ≤ ρ/ρ₀ ≤ 1 (Feynman-Kac, V ≥ 0), and the propagator vanishes
at contact as z^{ν₀ - μ}, so the pair action is `-Inf` there in every dimension.

**Derivative.** With c fixed and z ∝ 1/τ, ∂_τ u = -(z/τ) ∂_z(ρ/ρ₀)/(ρ/ρ₀), and from
I′_ν = I_{ν+1} + (ν/z) I_ν, ∂_z[(z/2)^{-μ} e^{z(1 - c)} Ĩ_ν] = (z/2)^{-μ} e^{z(1 - c)}
[Ĩ_{ν+1} + ((ν - μ)/z - c) Ĩ_ν], term by term.

**Virial.** Under a uniform spatial scaling of both relative-link endpoints by a, c is fixed
and z scales as a². Thus ∂_{ln a}u = 2z∂_z u = -2τ∂_τu. In the virial estimator the exact
pair-link contribution is -∂_τu - (∂_{ln a}u)/(2τ), so it vanishes. This agrees with the
homogeneous-potential virial U + r·∇U/2 = 0 for U = g/r². `pair_action_virial` of the
propagator is therefore zero, and `VirialEnergy` keeps the external-potential term and the
usual periodic-image correction for the free links.

**Summation.** No closed form exists in two and three dimensions: the orders νℓ are not
equally spaced, so neither a recurrence in ℓ nor a generating function sums them. The sum is
evaluated directly. |C_ℓ^μ(c)| ≤ C_ℓ^μ(1) for μ ≥ 0, so wℓ Ĩ_{νℓ} bounds each term (wℓ the
degeneracy weight), and Ĩ_ν ≈ e^{-ν²/(2z)}/√(2πz) for ν² ≪ z² falls faster than wℓ grows once
ℓ + μ > √z. The sum stops at the first term past that point whose bound is at most 10⁻¹⁷ of
the summed bounds, about 9√z terms for large z. At a fixed z, Ĩ_ν(z) underflows to zero at a
finite ν, so the sum also ends where the bounds are subnormal and 10⁻¹⁷ of their sum rounds
to zero, as for a strong coupling near contact (γ = 10⁴ and z = 0.05, where
Ĩ_{ν₀} = 6·10⁻³¹⁹); where every bound is zero the ratio is zero, a link of zero weight. At
z = 245 a pair link costs 12 μs, at z ≈ 10 about 3 μs, against 0.1 μs in one dimension.

**Accuracy.** For c < 0 the terms alternate and their sum cancels: the summed bounds are
e^{z(1 - c)} times the result's scale, so ρ/ρ₀ carries an absolute error of about
ε e^{z(1 - c)}, ε the relative accuracy of the terms. Since dd ≥ 2(|r||r′| - r·r′),
z(1 - c) ≤ dd/(4σ), and the error of ρ = ρ₀ (ρ/ρ₀) is at most ε (4πσ)^{-d/2}
e^{-(|r| - |r′|)²/(4σ)}: about 10⁻¹⁵ of the free peak on any link. Where the rounding exceeds
the true ratio, the evaluated one may fall to zero or below, and the link gets zero weight
(its true weight is below that error); a ratio rounded above 1 is set to 1, and its
τ-derivative to 0, the derivative of the action as evaluated. The same
deterministic function serves every move in both directions, so detailed balance holds
exactly for the evaluated weight. A link through contact between separations of 9.5√σ and
8.9√σ on opposite sides (z = 42, c = -1) is such a link; its free weight is e⁻⁸⁴ of the peak.

**Modified Bessel function.** Ĩ_ν(z) for ν ≥ 0, z > 0 is computed from Base alone, in four
regions chosen against the power series in 512-bit arithmetic:

- ν ≥ 15: Debye's uniform expansion, Ĩ_ν(z) = exp(ν²/(s + z) + ν ln(z/(ν + s)))
  Σ_{k≤15} u_k(p)/ν^k /√(2πs), s = √(ν² + z²), p = ν/s, with the polynomials u_k from their
  recurrence in rational arithmetic; the first omitted term, max_p |u₁₆|/15¹⁶ = 7·10⁻¹⁶, and
  less beyond;
- ν < 15, z > 40: Hankel's expansion Σ_k (-1)^k a_k(ν) z^{-k}/√(2πz), summed past its largest
  term (at most e^{ν²/(2z)} < 17 times the result) until the terms fall below 10⁻¹⁷;
- ν < 15, z < 10⁻⁴: the first two terms of the power series,
  (z/2)^ν e⁻ᶻ [1 + (z/2)²/(ν + 1)]/Γ(1 + ν), whose omitted terms are below 2·10⁻¹⁸ of the sum.
  There the values of Miller's recurrence grow by 2(k + m)/z per order: it loses accuracy
  (6·10⁻¹⁴ relative at z = 10⁻¹²) and overflows near z = 10⁻⁶⁰;
- ν < 15, 10⁻⁴ ≤ z ≤ 40: Miller's backward recurrence over the orders k + m, m = ν - ⌊ν⌋, from
  k = ⌊ν⌋ + ⌈z⌉ + 20, normalised by the Gegenbauer expansion of eᶻ at c = 1,
  Σ_k b_k I_{k+m}(z) = eᶻ (z/2)^m/Γ(1 + m), b₀ = 1, b_k = 2(k + m) Γ(k + 2m)/(k! Γ(1 + 2m)),
  whose terms are all positive. 1/Γ(1 + m) on [0, 1] is a Chebyshev series of 17 terms.

Measured over 0 ≤ ν ≤ 1000 and z from the smallest subnormal number to 1000, every value is
within 5·10⁻¹⁵ of the scale 1/√(2πz) of Ĩ₀, which is the error that enters the propagator.
Below ν = 15 the relative error is within 10⁻¹⁴. From ν = 15 on, the exponent of the Debye
expansion, up to about 700 in magnitude near underflow, carries a rounding error of a few
10⁻¹⁶ of itself: the relative error is within 4·10⁻¹⁴ down to e⁻⁵⁰/√(2πz) and within
2.5·10⁻¹³ down to underflow.

The squared pair table (§20) also needs the slope z d/dz[√z Ĩ_ν]/√z = (1/2 + ν - z) Ĩ_ν +
z Ĩ_{ν+1}, from the same four regions (`scaled_besseli_slope`). The recurrence form cancels to
(ν² + 1/4)/(2z) of its terms at large z, so the slope is the term-by-term derivative where an
expansion applies: Σ_k (-1)^k (-k) a_k(ν) z^{-k}/√(2πz) for Hankel's, and for Debye's, since
z d/dz of its exponent is ν²/(s + z), z d/dz ln √(z/s) = p²/2 and z dp/dz = -p (z/s)²,
Ĩ_ν (p²/2 + ν²/(s + z)) - (z/s)² P Σ_k p d/dp[u_k(p)]/ν^k with P the prefactor
exp(ν²/(s + z) + ν ln(z/(ν + s)))/√(2πs). In the power series
and Miller's region, z ≤ 40, the recurrence form loses at most a factor of order 40, with
Ĩ_{ν+1} = Ĩ_ν f_{n+1}/f_n from the recurrence. Measured against the power series in 512-bit
arithmetic for 0 ≤ ν ≤ 70 and 10⁻⁴ ≤ z ≤ 10⁴, the slope is within 10⁻¹⁴ of 1/√(2πz).

**Periodic box.** The pair link is read against the nearest image of contact (§1, §18), and
the other images of contact are left out. For a contact interaction those carry a weight
below exp(-L²/(8σ)); for g/r² they also carry the tail g/|r - nL|², which is not small. The
sampled interaction is therefore g/r² of the minimum-image separation, not its periodic sum
(in one dimension the sum is the Sutherland potential g(π/L)²/sin²(πx/L)). The tests use a
trap, where the box does not enter, so the reading of a link past the antipode in two and
three dimensions has no exact test with this interaction (ADR 0059).

**Exact finite-M reference.** In a harmonic trap V = r²/2 at λ = 1/2 the weight of two
particles factorises into a centre-of-mass ring polymer and a relative chain with kernel
e^{-τr²/8} ρ(r, r′) e^{-τr′²/8} (§11). In wave ℓ its radial part is a Gaussian times
I_{νℓ}(rr′/(2τ)), and such kernels compose by Weber's integral
∫₀^∞ e^{-pt²} I_ν(at) I_ν(bt) t dt = e^{(a² + b²)/(4p)} I_ν(ab/(2p))/(2p) exactly as the
Gaussian kernels of one dimension do. The eigenvalues are t^{2n + νℓ + 1}, t = e^{-η},
cosh η = 1 + τ²/2, those of the one-dimensional primitive oscillator, t^{n + 1/2}, at the
orders ±1/2 (its even and odd states), and the prefactor, independent of ν, is 1 (Mehler's
formula). Hence Zℓ = t^{M(νℓ + 1)}/(1 - t^{2M}), the identity weighs Σ deg Zℓ, the exchange
Σ (-1)^ℓ deg Zℓ, and the energy is -∂ ln Z/∂β at fixed M. The only time-step error left is
the trap's, and it is part of the reference. In one dimension N Calogero particles in the trap
have E = ω(N/2 + α N(N - 1)/2 + Σⱼ j nⱼ) (the excitations of N free bosons with quanta jω,
j = 1..N); for N > 2 the pair product is not exact at finite τ.

### 19.1 Pair gradients of the link (`pair_action_gradients`)

The centroid virial (§9.1) reads, for a link of the relative coordinate from $\mathbf r$ to $\mathbf r'$ with $rr = |\mathbf r|^2$,
$rr' = |\mathbf r'|^2$ and $dd = |\mathbf r - \mathbf r'|^2$, the coefficients $(A, B, C)$ of
$\nabla_{\mathbf r} u = A\mathbf r + C\mathbf r'$ and $\nabla_{\mathbf r'} u = B\mathbf r' + C\mathbf r$. For $u(z, c)$ with $z = \sqrt{rr\,rr'}/(2\sigma)$ and
$c = (rr + rr' - dd)/(2\sqrt{rr\,rr'})$ the chain rule gives
$$\partial_{rr} z = \frac{z}{2 rr}, \quad \partial_{rr} c = \frac{1}{2\sqrt{rr\,rr'}} - \frac{c}{2 rr}, \quad \partial_{dd} c = -\frac{1}{2\sqrt{rr\,rr'}},$$
and with $A = 2(\partial_{rr} u + \partial_{dd} u)$, $B = 2(\partial_{rr'} u + \partial_{dd} u)$, $C = -2\partial_{dd} u$,
$$A = \frac{z\,u_z - c\,u_c}{rr}, \qquad B = \frac{z\,u_z - c\,u_c}{rr'}, \qquad C = \frac{u_c}{\sqrt{rr\,rr'}},$$
with $u_z$ at fixed $c$ and $u_c$ at fixed $z$. For the inverse-square propagator $F = \rho/\rho_0 = \mathcal A\, e^{z(1 - c)} \sum_\ell w_\ell Q_\ell(c)\,\tilde I_{\nu_\ell}(z)$ (§19), so
$u_z = \partial_z F/F$ is the derivative of `pair_action_derivative` and
$$u_c = \frac{\partial_c F}{F} = -z + \frac{\sum_\ell w_\ell Q'_\ell(c)\tilde I_{\nu_\ell}(z)}{\sum_\ell w_\ell Q_\ell(c)\tilde I_{\nu_\ell}(z)},$$
where $Q'_\ell$ follows the recurrences of the Chebyshev and Legendre polynomials differentiated, $T'_{m+1} = 2T_m + 2cT'_m - T'_{m-1}$ and
$(\ell + 1) P'_{\ell+1} = (2\ell + 1)(P_\ell + c P'_\ell) - \ell P'_{\ell-1}$. In one dimension $u$ depends on $z$ alone ($c = \pm 1$), so $u_c = 0$ and $A = z u_z/rr$, $B = z u_z/rr'$, $C = 0$.
Where $F \geq 1$ the action is held at $0$ and its gradient is $0$ (as `pair_action`).

The weight vanishes at contact for every $g > 0$ and is continuous, so the integration by parts of §9.1 has no boundary term.

**Validated by** `test/system/inverse_square.jl` (Ĩ_ν against the 512-bit power series across
every region boundary and at the extremes of z and ν; the partial waves ℓ ≤ 2 of the pair
action against the eigenvalues t^{2n + νℓ + 1} to 10⁻¹⁰ in one to three dimensions; the sum
against 512-bit arithmetic on links of every direction, where the ratio is at most 0.996
wherever the tolerance is below 1, so the clamp to 1 hides no excess; the sign and
monotonicity of the action, the crossing link, the Calogero closed form at α = 2, the
hard-core limit, subnormal waves at γ = 10⁴, and the derivative) and
`test/scenarios/inverse_square_pair.jl` (two trapped particles in one to three dimensions
against the exact finite-M energy and exchange, the 2D virial energy against the same exact
finite-M reference, three Calogero particles against the continuum).

## 20. Squared pair propagator of an isotropic pair potential (`PairPotentialInteraction`)

**Pair action.** Two particles with kinetic scale λ and pair potential V(r) have the relative
Hamiltonian H = -D∇² + V(r), D = 2λ, in d dimensions. With σ = Dτ the free relative
propagator is ρ₀(r, r′) = (4πσ)^(-d/2) exp(-|r - r′|²/(4σ)), and the pair-product action
of a link is u = ln(ρ/ρ₀) with ρ = ⟨r|e^{-τH}|r′⟩ (Ceperley 1995). The weight of a path is
the product over slices of the free single-particle links, the external potential, and
exp(Σ_{pairs} u) over the relative links; u is a fixed function of the link, so every move
keeps the acceptance it has for any pair action, with the pair factor exp(Σ Δu) of the
changed links in the ratio of new to old weights, and a link with u = -Inf rejected. The
energy estimators read ∂u/∂τ (§8). ρ is computed by matrix squaring (Storer 1968; Klemm and
Storer 1973): ρ(2τ) = ∫ dc ρ(τ; r, c) ρ(τ; c, r′), started from the primitive approximation
at τ₀ = τ/2^K and squared K = `nsquare` times. The primitive error of ρ is O(τ₀²) relative
per link and the composition halves the number of links per squaring, so the error of the
result falls by 4 per squaring (measured below).

**Partial waves.** For d = 2, 3 the propagator of a central potential separates,

    ρ(r, r′) = (r r′)^(-(d-1)/2) Σₙ wₙ(θ) ρₙ(r, r′),   wₙ = (2 - δₙ₀) cos(nθ)/(2π) (d = 2),
    wₙ = (2n + 1) Pₙ(cos θ)/(4π) (d = 3),

with θ the angle between r and r′. Each radial propagator ρₙ squares on its own on
r ∈ (a, ∞), a the core radius (0 without one), with the measure dc: the c^(d-1) of the
volume element cancels against the prefactor (c c)^(-(d-1)/2). The free radial propagator is ρₙ⁰ = (√(r r′)/(2σ)) e^{-(r² + r′²)/(4σ)} I_ν(z),
z = r r′/(2σ), ν = n + (d - 2)/2. The code stores R = ρₙ e^{(r - r′)²/(4σ)}, which for the
free channel is φ(z)/√(4πσ) with φ = √(2πz) e^{-z} I_ν(z) of order 1. In these scaled units
the squaring is

    R′(r, r′) = Σ_c w_c R(r, c) R(c, r′) exp(-(c - m̄)²/(2σ)),   m̄ = (r + r′)/2,

since (r - c)² + (c - r′)² = (r - r′)²/2 + 2(c - m̄)², and its derivative D = σ ∂R/∂σ follows
from the product rule with ∂/∂σ of the Gaussian, D′ = Σ w G [D R + R D + R R (c - m̄)²/(2σ)]
(the new time is 2σ, and σ′ ∂/∂σ′ = σ ∂/∂σ). φ = √(2πz) Ĩ_ν and z φ′ come from the
Bessel function of §19 and its slope, both to 10⁻¹⁴ of φ's scale 1. Channels are kept while φ_ν(zmax) ≥ 10⁻¹⁷ φ_{ν₀}(zmax),
zmax = rmax²/(2σ): 70 channels for helium at τ = 0.025 K⁻¹ and rmax = 6 Å.

In one dimension the relative coordinate is squared on the line [-X, X] without a core, and
on the half-line [a, ∞) with one, since a hard core forbids crossing; the table holds the
link on one side and the link across contact. Without a core, contact is a grid point of the
line and is read directly: a link from contact lies on both sides, so its two entries are
one. Even and odd channels were not used: a
crossing link is their difference, which cancels to e⁻ᵗ of the terms (next paragraph) with
no angle cutoff to rescue it.

**Start.** At σ₀ = σ/2^K each channel starts as its free radial propagator, exact, times
B(r) B(r′) with B = exp(-τ₀V/2), and for a hard core times the image factor of a flat wall,
W = 1 - exp(-(r - a)(r′ - a)/σ₀). W is the exact ratio for a flat wall at a, so the start
puts the node of ρ at r = a and errs only through the curvature of the core, which the
squarings resolve. Near the core the squared propagator then has the node of the hard-sphere
propagator, which the primitive start alone (zero inside, free outside) reaches only as
√τ₀.

**Cutoff.** The start reads V on its grid and cuts it off at rmax: V(r) for a < r < rmax,
V(rmax)/2 on the grid point at rmax, and 0 beyond. The table is therefore the pair action of
V cut off at rmax, whose τ → 0 limit is the primitive action of the cut V, and a tail
correction for V beyond rmax is defined against it. At the jump of the cut V the trapezoidal
sums of the squaring take the mean of the two sides. With V(rmax) whole on that point their
error is first order in the step: the helium table (rmax = 3.5 Å, τ = 0.025 K⁻¹, defaults)
then errs by 9·10⁻⁴ in u at r = r′ = 3.45 Å, against 4·10⁻⁶ with the mean, both measured
against a table of ngrid 301, nangle 48, K = 12. Squaring the full V instead, out to the edge
of the domain, gives u = 0.159 there against 0.109 for the cut V: inside rmax the paths see
part of the tail, which a tail correction would count twice.

**Origin and contact.** V is not read at the core radius, where the wall factor vanishes,
nor at the origin in two and three dimensions, where the free radial propagator does
(φ_ν(0) = 0). A potential that diverges at the origin therefore needs no declared core
there. On the line, contact is a grid point and V(0) is read; V(0) = Inf gives B = 0 there,
and σ₀ ∂B/∂σ₀ = -(τ₀V/2)B is taken as 0 with it. Contact is then impenetrable in the
continuum, but the primitive start lets a link jump between grid points on the two sides.
For g/x² that weight falls by 2^(-ν) per squaring, ν = √(1/4 + g/(2λ)): crossing links read
u ≈ -10 at g/(2λ) = 2 and K = 10, and a steeper divergence leaks less. NaN at contact,
which states nothing about the limit there, and -Inf, whose start weight is unbounded, are
refused.

**Grids.** The table radii rₖ = a + (k - 1)h_T, h_T = (rmax - a)/(ngrid - 1), extend
MARGIN·√σ = 7√σ beyond rmax, where the cut domain changes the table by e⁻⁴⁹. Stage k
(time σₖ = σ/2^(K-k)) uses the table grid refined by the power of 2 that brings its step to
at most 0.5√σₖ, where the trapezoidal sum of a free Gaussian is exact to e^{-2π²/0.25};
the refinements nest, so each squaring keeps every m-th point. Matrices are banded to
|r - r′| ≤ 12√σₖ, beyond which the free factor is e⁻³⁶. The intermediate point is summed by
the trapezoidal rule. It is spectral where the integrand continues evenly beyond the lower
end: on the line (the ends lie beyond every band); at a flat wall where V is flat, since
the image solution ρ₀W is odd in c - a (W itself is not: W(-x) = -eˣW(x)), so a product
of two is even; and at the origin in three dimensions for a V even in r (φ_ν ∝ z^{ν+1/2},
odd powers of c in R, even in R R). A curved core in two and three dimensions, where the
centrifugal term has a slope at a, and a V with V′(0) ≠ 0 at the origin keep that evenness
to a finite order only, and the error is algebraic. At the grid points of the table it
falls by 6 to 7 per halving of the step: 2.7·10⁻⁶, 4.7·10⁻⁷ and 6.5·10⁻⁸ at h = 0.1, 0.05
and 0.025 for hard spheres (a = 0.5, τ = 0.1), the same rate for hard disks and for
e^{-r/0.3} in three dimensions, against rounding at every step for a Gaussian V. That stays
below the interpolation error of the table. In two dimensions without a core R R is odd in
c at the origin (z^{ν+1/2} with integer ν), so the first eight weights take the
Euler-Maclaurin end correction exact for odd polynomials to degree 15.

**Table.** The ratio F = ρ/ρ₀ at a link of radii r, r′ and η = sin(θ/2) is

    F = 1 + eᵗ (4πσ)^(d/2) (r r′)^(-(d-1)/2) Σₙ wₙ(θ) (Rₙ - Rₙ⁰),   t = r r′ η²/σ,

since ρ₀ = (4πσ)^(-d/2) e^{-(r - r′)²/(4σ)} e^{-t}. Differences to the free channel keep the
sum small where V does not reach, but at large t the sum cancels to e⁻ᵗ of its terms, so
rounding grows as eᵗ·10⁻¹⁶ (10⁻⁵ at t = 20 on the harmonic pair). Entries with
t > 20 continue the two preceding angular entries linearly in t with a slope of at most 1,
the slope at which ρ stops falling with the angle; such links have free weight e⁻²⁰ against the
shortest one between the same radii. The table stores v = ln(F/W) with W = 1 -
exp(-(r - a)(r′ - a)/σ) for a core (1 without), smooth at the core where F and W both
vanish, and its τ-derivative ∂v/∂τ = (2λ/σ)(σ∂F/∂σ / F - σ ∂ ln W/∂σ). Entries with
F/W < e⁻²⁵ hold -25 and a zero derivative. Deep overlaps of a soft core then lie on a flat
plateau of weight e⁻²⁵ per link, above their true weight: a chain started there leaves it
by diffusion, and averages are unaffected, since the plateau weighs at most e⁻²⁵ of a free
link. The first radius (the core, or the origin in two and three dimensions, where the
partial waves divide by r) is extrapolated cubically from the next four, and is the floor
where one of them is: a cubic through the floor and the rise of a steep core that the grid
does not resolve overshoots (to +124 for a Lennard-Jones table of step 0.25). For 18 < t < 20,
the action blends into its linear continuation with the quintic smoothstep w = 6x⁵ - 15x⁴ +
10x³, x = (t - 18)/2. Since t ∝ 1/τ, its τ-derivative includes -(v_cont - v_sum)t(2λ/σ) dw/dt.
The zero slope of w at both ends keeps the action and its τ-derivative continuous as an angle
node crosses the cutoff. Away from the blend, the derivative table is the τ-derivative of the
action table to the accuracy of the squaring.

**Lookup.** A link reads u at r = |r|, r′ = |r′| and η² = (|r - r′|² - (r - r′)²)/(4r r′)
from the squared distances: tricubic Lagrange interpolation on (η, r, r′), plus ln W for a
core. In one dimension η selects the side node or the crossing node exactly. An end inside
the core gives -Inf; in one dimension with a core a crossing link gives -Inf at any length,
so the range is Inf there and pairs are not pruned (as for `HardRodInteraction`, §18). The
potential still ends at rmax, which `System` requires below L/2 in every dimension, and on
the line the core of radius a takes 2a from the ring of the relative coordinate, so the box
needs the free-length bound of rods of length a (§18). A link with an end beyond rmax is
otherwise free, so rmax is the range of the interaction (ADR 0004). That differs from the pair
action of the cut V, which the table holds, by the paths of such a link that reach inside
rmax: at most about τ|V(rmax)| next to rmax, falling over √σ beyond it (helium at
rmax = 3.5 Å and τ = 0.025 K⁻¹: 0.088 at r = r′ = 3.52 Å and 0.010 at 4 Å, against
τ|V(rmax)| = 0.16). So V must be negligible at rmax; tail corrections are not applied. The
lookup costs 59 ns without allocation for helium (16 angles).

**Accuracy.** Against the Mehler kernel of the harmonic pair κr²/2 (κ = 2, λ = 1/2,
τ = 0.1, rmax = 3.5, ngrid 71, nangle 17, K = 10, links with r, r′ ≤ 2 and t ≤ 20, where the
cut at rmax weighs below e⁻²²): action error 1.6·10⁻⁷, 2.7·10⁻⁶ and 1.9·10⁻⁶ in one, two
and three dimensions, derivative 5·10⁻⁶, 5·10⁻⁴ and 3·10⁻⁴. Against the inverse-square pair
g/r², whose partial waves are free radial propagators of order
ν = √((n + (d - 2)/2)² + g/(2λ)) (g = 2, λ = 1/2, τ = 0.1, rmax = 3.5, ngrid 71, nangle 33,
links with r, r′ in [0.5, 2] and t ≤ 2): action error 4.2·10⁻⁵, 4.8·10⁻⁵ and 4.7·10⁻⁵,
derivative 2.2·10⁻⁴, 6.7·10⁻⁴ and 2.2·10⁻⁴. Closer to the origin u falls as ln r, which the
cubic interpolation from the first radius does not follow, and at larger t u varies faster
with the angle than the grid resolves (1.6·10⁻² at t = 9.5 with 17 angles, 2.8·10⁻³ with 33).
At the nodes the error falls by 4 per squaring, from 3.6·10⁻⁴ at K = 4 to 5.6·10⁻⁹ at
K = 12 in one dimension. Hard rods in one dimension match the image solution
ln(1 - e^{-(r - a)(r′ - a)/σ}) to 10⁻¹², since the wall start is exact there. Hard spheres
(a = 0.5, τ = 0.1) against a table of ngrid 200, nangle 48, K = 12: action error 3.5·10⁻⁴
where the weight exceeds 10⁻³ (1.9·10⁻⁶ of the free peak in ρ) at the defaults, 4.6·10⁻⁵ at
ngrid 150, nangle 48. Helium (HFDHE2, τ = 0.025 K⁻¹, rmax = 6 Å) against ngrid 300,
nangle 48, K = 12, on links with r, r′ in [1.5, 6] Å and u > -10: maximum error 5.8·10⁻⁴
and rms 9·10⁻⁵ up to t = 10 at the defaults (5.4·10⁻³ and 3·10⁻⁴ at nangle 16). Towards
the angle cutoff the error grows, since u varies fastest with the angle there: 3·10⁻³ up to
t = 15 and 0.16 between 17.5 and 20, which is 1.4·10⁻⁵ of the free weight e⁻ᵗ. Rounding in the cancelling partial-wave sum leaves an absolute error
of ρ/ρ₀ of up to 3·10⁻⁵ near the angle cutoff (measured as the change of the helium table
under a reassociated sum), so u itself is resolved only where ρ/ρ₀ is well above that:
to 7·10⁻⁵ where u > -5 and to 2·10⁻³ where u > -10. The sums run in a fixed order, so the
table is the same on every machine and a seeded chain is reproducible.

**Physical check.** Two hard spheres of radius a = 0.5 in a trap of frequency 1 (λ = 1/2):
the s-wave levels of the relative transfer matrix with the squared action and the primitive
trap action, against the finite-difference levels of -u″ + r²u/4 = E u, u(a) = 0, lie below
by 9.2·10⁻⁴ (ground) and 1.9·10⁻³ (first excited) at τ = 0.1, by 2.3·10⁻⁴ and 4.7·10⁻⁴ at
τ = 0.05 and by 6·10⁻⁵ and 1.2·10⁻⁴ at τ = 0.025, a τ² convergence; the extrapolation of
τ = 0.1 and 0.05 is within 4·10⁻⁶ of the exact levels. Refining the table (ngrid 200,
nangle 64, or K = 13) changes the levels by below 10⁻⁶. Two hard disks of the same radius in
two dimensions, against -u″ + (r²/4 - 1/(4r²))u = E u, lie below by 8.9·10⁻⁴ and 1.9·10⁻³ at
τ = 0.1 and by 2.2·10⁻⁴ and 4.7·10⁻⁴ at τ = 0.05, and the extrapolation is within 3·10⁻⁶.

**Range of a hard core.** For a hard core the range costs more than the grid. A link from
r′ near the core to r beyond rmax keeps about the flat-wall factor
1 - exp(-(r - a)(r′ - a)/σ), which the lookup sets to 1, so rmax = a + c√σ needs c well above
the length of a link. Measured on hard spheres (λ = 1/2, σ = 1) by the excluded volume of a
link, V_ex = ∫d³r ⟨1 - e^u⟩ over free relative links r → r′ (30.7 σ^{3/2} at a = √σ, against
the core volume 4.19), the table at the defaults falls short of a table with
rmax = a + 9√σ, ngrid 301, nangle 64, K = 12 by 0.2 % to 1.1 % of V_ex at c = 4 and by
0.02 % to 0.1 % at c = 5, for a/√σ from 3 down to 0.25. That reference moves by at most
3.4·10⁻⁶ of V_ex at ngrid 451, nangle 96, K = 13 and by 8·10⁻⁸ at rmax = a + 11√σ. At c = 7
the cut is below the grid error, and the defaults (ngrid 100, nangle 32) give
∫d³r ⟨|Δe^u|⟩ = 7.4·10⁻⁵, 4.2·10⁻⁵, 1.7·10⁻⁵, 2.4·10⁻⁶ and 1.7·10⁻⁶ of V_ex at a/√σ = 0.25,
0.5, 1, 2 and 3; ngrid 48, nangle 16 gives 1.1·10⁻³ at 0.25 and 3.5·10⁻⁵ at 3. For two
bosons in the unit trap (β = 1, M = 10, σ = 0.1) the energy at c = 7 and the defaults lies
within 2.4·10⁻⁶ of that reference (at most 1.2·10⁻⁵ of the interaction energy) for a/√σ from
0.25 to 3, and the exchange probability within 10⁻⁶.

**Initial configuration.** Free closed paths of a degenerate gas are wider than the spacing
and overlap a core of comparable size with certainty: 128 hard spheres at na³ = 0.1 and β = 4
(λ = 1/2, M = 40) found no placement in 10⁴ draws per worldline. With a core in two and three
dimensions `System` therefore starts every worldline straight at a uniform random point and
redraws one that has a link of zero weight against those placed before it. Straight
worldlines overlap only where their points lie within the core, so the start places any
density that random sequential addition reaches (tested at na³ = 0.1 for N = 64 and 128).
In one dimension the ordered start of §18 is kept. The start is the initial state of the
chain, not a move, so it enters no acceptance; the moves relax the straight worldlines
during thermalisation.

**Cost.** Construction is dominated by the last squarings of every channel at the table
step: about 0.3 s for the helium workload (ngrid 40, nangle 16, K = 8), 0.5 s for the harmonic
tables of the tests, 1.1 s for helium at the defaults with rmax = 6 Å, on one core. It runs once
per `System` and can be shared by preparing the interaction once
(`PairPotentialPropagator`).

**Box.** Only on the line does the free length L - 2a enter (above), since a core there
forbids crossing at any length and the far face of its image is left out. In two and three
dimensions the range is
rmax < L/2, so a link sees one image of the core, the one its reading holds, and the bound on
L alone suffices whatever the core. Measured as in §18 (two bosons, β = 1, M = 4, σ = 0.25,
free paths on the torus reweighted to the sampled weight and to the weight with every image
of both links, 4·10⁶ samples, ngrid 40, nangle 16, rmax = a + 4√σ or 0.48 L where smaller),
the sampled energy minus the reference, relative to the energy:

| a/√σ | d | L = 6√σ | L = 8√σ | L = 10√σ |
|------|---|---------|---------|----------|
| 0.25 | 3 | (5.0 ± 0.1)·10⁻⁴ | (2.5 ± 0.9)·10⁻⁶ | (1.3 ± 0.6)·10⁻⁸ |
| 1    | 3 | (1.28 ± 0.04)·10⁻³ | (3.5 ± 3.4)·10⁻⁶ | (1 ± 25)·10⁻⁸ |
| 2    | 3 | (8.5 ± 0.6)·10⁻⁴ | (-6.6 ± 4.4)·10⁻⁶ | (2.9 ± 2.4)·10⁻⁸ |
| 3    | 3 |  | (-2.1 ± 3.3)·10⁻⁶ | (-2.7 ± 3.6)·10⁻⁸ |
| 0.25 | 2 | (1.50 ± 0.06)·10⁻³ | (2.2 ± 0.6)·10⁻⁵ | |
| 1    | 2 | (8.6 ± 1.0)·10⁻⁴ | (6.7 ± 10.8)·10⁻⁶ | |
| 2    | 2 | (2.4 ± 1.4)·10⁻⁴ | (-1.9 ± 1.0)·10⁻⁵ | |
| 3    | 2 |  | (1.3 ± 9.7)·10⁻⁶ | (-3.7 ± 5.1)·10⁻⁸ |

At fixed L the bias does not grow with the core, down to L - 2a = 2√σ at a/√σ = 3 and
L = 8√σ, and at L = 2a + 8√σ it is below 10⁻¹² in three dimensions for a/√σ = 2 and 3.

**Validated by** `test/system/pair_potential_propagator.jl` (the harmonic pair against the
Mehler kernel and the inverse-square pair against its Bessel propagator, action and
derivative; a Lennard-Jones potential without a declared core; the cut-off; hard rods against
the image solution; the derivative table; HFDHE2; the s-wave spectrum of two trapped hard
disks and spheres; the box checks; dense hard-sphere starts),
`test/scenarios/pair_potential_pair.jl` (two bosons in a one-dimensional trap, a soft Gaussian
pair and hard rods, each move dominating) and `test/system/coverage_stationarity_tables.jl` (the hard
spheres in a three-dimensional trap), against the exact finite-M transfer matrix of the
relative coordinate with the same table.

## 21. Non-reversible parallel tempering (`Tempering`)

**Target and lifted state.** A tempering ladder of K >= 2 replicas samples the product
distribution

    π(X_1, ..., X_K) = Π_{i=1}^{K} π_i(X_i)

where each replica i has its own inverse temperature β_i (with τ_i = β_i / M at fixed bead
count M), external potential V_i, pair interaction U_i and chemical potential μ_i, on a common
box L, dimension d, kinetic scale λ and stored particle capacity. Following Syed et al.
(J. R. Stat. Soc. B 84, 321 (2022), arXiv:1905.02939), the deterministic even-odd (DEO)
schedule lifts the state to (X, ε) with parity ε ∈ {Even, Odd} and stationary distribution

    π̃(X, ε) = (1/2) π(X).

**Global balance.** One tempering round applies three kernels in sequence:

1. Local exploration L = L_1 ⊗ ... ⊗ L_K, where each L_i runs `swap_every` moves of replica i
   with frozen move sizes (during `measure!`) and leaves π_i invariant, while leaving ε fixed.
   Hence L preserves π̃.
2. Communication C_ε = ⊗_{i ∈ I_ε} S_{i,i+1}, where I_Even = {1, 3, 5, ...} and
   I_Odd = {2, 4, 6, ...} (with i ≤ K - 1). Because the pairs in I_ε are pairwise disjoint,
   the swaps commute and each S_{i,i+1} satisfies detailed balance with respect to
   π_i(X_i) π_{i+1}(X_{i+1}); hence C_ε satisfies detailed balance with respect to π and
   preserves π̃.
3. Deterministic parity flip F: (X, Even) ↦ (X, Odd), (X, Odd) ↦ (X, Even). Because
   π̃(X, Even) = π̃(X, Odd), F preserves π̃.

The composite kernel K = F ∘ C_ε ∘ L therefore satisfies global balance for π̃, and its
marginal on X is π. Because C_Even and C_Odd do not commute, K is non-reversible: an accepted
sequence of swaps carries a configuration ballistically across the ladder in O(K) rounds
instead of the O(K²) diffusive scaling of reversible random-pair parallel tempering.

**Exact swap acceptance ratio.** Proposing to exchange X_a and X_b between adjacent replicas a
and b is symmetric, so the Metropolis acceptance probability is min(1, exp(Δ)) with

    Δ = ln π_a(X_b) + ln π_b(X_a) - ln π_a(X_a) - ln π_b(X_b).

Up to the particle-label factor 1/N! (which cancels because N_a! N_b! = N_b! N_a!), the log
weight of a configuration X = (N, r, P, worm) with gap g (g = 0 in Sector.Z, 1 ≤ g ≤ m̄_k in
Sector.G) and L_X = N M - g present links under replica k is (§1, §12.5, §12.8, §17)

    ln π_k(X) = β_k μ_k N + 1_{g>0} ln C_k(N) - (d/2) L_X ln(4π λ τ_k)
              + Σ_{present links} ln ρ̃_T(r_{p,j}, r_{s(p,j)}; τ_k)
              - τ_k Σ_{present beads} W_k(r_{p,j})
              + Σ_{present pairs, links} u_k(p, q, j)
              - 1_{coupled} (τ_k³ λ / 12) Σ_{j=1}^{M} Σ_{p present} |F_{k,p,j}|².

Here μ_k = 0 in the canonical ensemble, C_k(N) = w_k (4π λ m̄_k τ_k)^{-d/2} / (N M m̄_k) is the
G-sector constant of replica k's `OpenClose` move, ρ̃_T is the image-summed torus propagator
without its (4π λ τ_k)^{-d/2} normalisation (`torus_log_propagator`), W_k is V_k for
`Primitive` and for coupled `TakahashiImada`, or V_k + (τ_k² λ / 12) |∇V_k|² for uncoupled
`TakahashiImada` (`bead_potential`), u_k is the pair action (`pair_action`), and F_{k,p,j} is
the total force on bead (p, j) for coupled `TakahashiImada`.

Substituting ln π_k(X) into Δ gives:

- **Support checks.** If X_b is open (g_b > 0) and replica a has no `OpenClose` or g_b > m̄_a
  (or symmetrically for X_a in replica b), then π_a(X_b) = 0 and Δ = -∞. If any pair link of
  X_b has u_a = -∞ (e.g. a hard-core overlap in replica a), Δ = -∞.
- **Chemical potential.** (β_a μ_a - β_b μ_b)(N_b - N_a).
- **G-sector weight.**
  1_{g_b>0} [ln C_a(N_b) - ln C_b(N_b)] + 1_{g_a>0} [ln C_b(N_a) - ln C_a(N_a)].
  When both configurations are in Z this is zero; when both are in G the N-dependent terms
  cancel and the constant shifts cancel as well, giving zero; when one is in Z and the other
  in G, the ratio C_a / C_b accounts for any difference in tuned sector weight w_k, largest
  gap m̄_k, or time step τ_k. On an accepted swap, each open worm's recorded `limit` is set to
  the receiving replica's m̄_k.
- **Free propagator normalisation.** -(d/2)(L_b - L_a) ln(τ_a / τ_b), which vanishes whenever
  τ_a = τ_b or L_a = L_b (such as canonical Z-sector swaps) and is exact when both β and the
  link count differ.
- **Action fast path.** When β_a = β_b, V_a = V_b and U_a = U_b (for example a μ-only
  grand-canonical ladder), every configuration-dependent action term cancels identically:
  Δ reduces to the chemical potential and G-sector terms in O(1) time, and on acceptance the
  potential, pair-action, worldline-bound and force caches swap directly without recomputation.
  Otherwise only the caches whose parameters differ are recomputed on acceptance: the potential
  cache swaps in place whenever τ_a = τ_b and V_a = V_b, the pair-action cache swaps in place
  whenever τ_a = τ_b and U_a = U_b (and otherwise refreshes symmetrically over p < q), and the
  pruning bounds swap in place whenever both replicas prune (since they depend only on r and L).

**Evaluation by configuration.** Δ groups into one term per configuration,

    Δ = R_{a→b}(X_a) + R_{b→a}(X_b),    R_{k→l}(X_k) = ln π_l(X_k) - ln π_k(X_k),

and each term needs the caches of the replica that holds the configuration and only the
parameters of the other (its β, τ, V, U, μ, action, and the sector weight w_l and largest gap
m̄_l of its `OpenClose`): `log_weight_ratio(s_k, moves_k, s_l, moves_l)`. Every executor evaluates
Δ as this sum, lower rung first (`log_weight_difference`), so a pair whose two replicas sit on
different MPI ranks is decided from the same two numbers, each computed on the rank that holds
its configuration. A ladder of `ScaledInteraction(U, α_k)` rungs at one τ reads
u_l(X_k) = (α_l / α_k) u_k(X_k) from the cached pair sum of X_k when both scales are positive.
The uniform of the Metropolis test of pair (i, i + 1) is block n_i of the Philox stream i under
a key from the ladder seed, with n_i the attempts the pair has drawn so far; the draw does not
depend on the order in which pairs, rounds or ranks are visited (ADR 0150).

**Interaction-strength and generalised parameter ladders (Zhao & Todo, arXiv:2602.05500).**
Strong repulsive interactions suppress particle exchanges and winding-number fluctuations,
slowing single-chain sampling even when β and μ are fixed. Following Zhao & Todo (Phys. Rev. E
113, 065304 (2026), arXiv:2602.05500), an interaction-strength (or external-potential-depth)
ladder holds β, M, L and λ fixed across all K replicas while varying the interaction U_k or
external potential V_k. Because τ_a = τ_b = β/M, the free-particle kinetic action K and
propagator normalisation cancel identically between replicas a and b, and the exact swap log
acceptance ratio reduces to

    ln A = -[(U_a(X_b) + U_b(X_a)) - (U_a(X_a) + U_b(X_b))],

where U_k(X) is the full non-kinetic action of replica k:

    U_k(X) = τ Σ_{present beads} W_k(r_{p,j})
             - Σ_{present pairs, links} u_k(p, q, j)
             + 1_{coupled} (τ³ λ / 12) Σ_{j=1}^{M} Σ_{p present} |F_{k,p,j}|².

This holds identically for `Primitive` (W_k = V_k, no force term), uncoupled `TakahashiImada`
(W_k = V_k + (τ² λ / 12) |∇V_k|²), coupled `TakahashiImada` (W_k = V_k plus the total-force
action), and any exact pair-product propagator (u_k = ln(ρ_k / ρ₀)).

To bridge any interaction U (including parameter-free pair potentials such as `AzizPotential`
or strictly positive-coupling propagators such as `ContactInteraction`, `LiebLinigerInteraction`,
`InverseSquareInteraction` and `HardRodInteraction`) from the non-interacting ideal Bose gas
to the target system within one concrete `System` type, `ScaledInteraction(U, α)` multiplies
the pair action (and its τ-derivative, gradient, Hessian and virial) by α ≥ 0, returning 0 at
α = 0 even inside a hard core of U. Along a ladder 0 = α₁ < α₂ < ... < α_K = 1 sharing one
prepared base interaction at fixed τ:

- The α = 0 rung samples the exact ideal Bose gas (u = 0, core radius 0), where permutation
  cycles and winding numbers mix freely.
- The α = 1 rung samples the exact target interaction U.
- For two rungs with α_a, α_b > 0 sharing the same base interaction u₀ at fixed τ, neither
  configuration can have a hard-core overlap in the other, and the cached pair sums already
  hold u_a(X_a) = α_a S_a and u_b(X_b) = α_b S_b. The pair-action swap contribution therefore
  simplifies to

      Δ_pair = (α_a - α_b)(S_b - S_a)
             = (α_a / α_b - 1) u_b(X_b) + (α_b / α_a - 1) u_a(X_a),

  requiring no `pair_action` evaluations per swap proposal.
- When one rung has α = 0 (say α_a = 0, α_b > 0), u_a(X_b) = 0 identically, while u_b(X_a) is
  evaluated by `cross_pair_action_sum(s_b, s_a)` and returns -∞ (rejecting the swap) whenever
  the ideal-gas configuration violates a hard core of U.

**Round-trip count.** Each slot in 1..K carries a walker label in {Up, Down, Unlabelled},
initialised to Up at slot 1 and Unlabelled elsewhere, and swapped alongside the
configurations. After each swap round, an Up label at slot K flips to Down; a Down label at
slot 1 increments `round_trips` and flips back to Up; an Unlabelled walker arriving at slot 1
is labelled Up. Every increment of `round_trips` therefore records a completed 1 -> K -> 1
traversal of the ladder.

**Communication barrier and the adapted schedule** (Syed et al., arXiv:1905.02939; `adapted_ladder`,
`rejection_rates`, `communication_barrier`). Let the rungs sit at the coordinates x_1, ..., x_K of
any one-parameter family π_x of Hamiltonians, with the swap ratio Δ of §21 for the pair (x_i,
x_{i+1}) and its rejection rate r_i = 1 - E[min(1, e^Δ)], the mean over X_i ~ π_{x_i} and
X_{i+1} ~ π_{x_{i+1}}. The estimator averages the acceptance probability min(1, e^Δ) of every
attempt, not the accept indicator, which is its conditional expectation and has the lower
variance. For small δ = x_{i+1} - x_i, Δ = δ [f(X_{i+1}) - f(X_i)] + O(δ²) with f = ∂_x ln w_x the
derivative of the unnormalised log weight (the normalisations cancel in Δ), so

    r(x, x + δ) = λ(x) δ + O(δ²),    λ(x) = (1/2) E|f(X) - f(X')|,   X, X' ~ π_x iid.

The cumulative barrier is Λ(x) = ∫^x λ and the global barrier Λ = Λ(x_K). A ladder of K rungs has
Λ ≈ Σ_i r_i (exact as δ → 0), which is the estimate `communication_barrier`. For the DEO
schedule with local exploration that decorrelates between swap rounds, a configuration that
starts at rung 1 returns there after a round trip, and the round trips per swap round are
(Syed et al., Prop. 2) 1 / (2 + 2 Σ_i r_i / (1 - r_i)), which tends to 1 / (2 + 2Λ) as K grows
(`predicted_round_trip_rate`). For a fixed K this rate is largest when all r_i are equal, because
Σ r_i / (1 - r_i) is convex in the r_i at fixed Σ r_i. The ladder of equal rejection rates is
x_k = Λ⁻¹((k - 1) Λ_K / (K - 1)) with Λ_K = Σ_i r_i, and `adapted_ladder` computes it from the
measured rates with Λ interpolated linearly through (Λ_k, x_k), Λ_k = Σ_{i<k} r_i. The end points
stay, the order is kept, and a ladder with equal rejection rates is a fixed point whatever the
interpolation, so the iteration moves a ladder only as far as its rates differ.

*Why the frozen chain is exact.* `thermalise!(...; adapt = A)` runs A stages, and after stage a it
replaces the interior points by the x^{(a)} computed from the swap statistics of that stage and
resets the statistics. The adaptation changes the Hamiltonians the chain is evaluated under, so the
states it passes through are not distributed as π_x of the final ladder, and no estimate is taken
from them. After the last move the points x^{(A)} are a fixed number, determined by the history
of the adaptation phase, which `measure!` never touches (it has no keyword to move them, and
`thermalise!` with `adapt > 0` after it is refused). Conditional on x^{(A)}, the sampler of the
second half of `thermalise!` and of `measure!` is the kernel of §21 for the fixed product π =
Π_i π_{x_i^{(A)}}, which satisfies global balance for π̃ whatever its initial state. The state at the
start of the measurement is the output of the earlier stages, so the distribution of the chain
converges to π̃ as that of any equilibrating chain does, and the second half of `thermalise!` on the
final ladder is the burn-in that discards the dependence on the initial state, with move sizes
tuned. Adapting during `measure!` would instead make each kernel depend on the earlier samples, a
non-Markov chain whose stationary distribution is not π, which is the case the rule excludes. A
rung rebuilt at a new coordinate takes over the configuration of the rung it replaces, and the
caches are rebuilt under its own Hamiltonian, so the configurations are legal states of the new
rung (positions and permutation are independent of the coordinate, except that a grand canonical
worm keeps its recorded gap).

*What the schedule optimises.* The rate 1 / (2 + 2 Σ_i r_i / (1 - r_i)) of Syed et al. holds when the
rung at the end of the ladder that the configurations leave and re-enter draws, between swap rounds,
a sample independent of its past and distributed as its target: the walk of a configuration is then
a deterministic drift through the ladder with one fresh draw at each end, and the rejection rates are
the only obstruction. A PIMC rung is a Markov chain of local moves, so the hot rung's samples are
correlated over its own autocorrelation time, and the round trip time is the DEO drift time plus
the time the hot rung needs to decorrelate. `adapted_ladder` minimises the first term alone. It
equalises the rates and so spends rungs where the barrier per unit of the coordinate is largest,
whatever the cost of each rung or the decorrelation it delivers: on a ladder in β over a wide range
it puts most rungs at the hot end, which the cold rung does not need, while the quantity a user reads
is usually the energy or a structure factor of the cold rung. The schedule therefore equals the
cost-optimal ladder only when the hot-end assumption holds and the round trips limit the
cold-rung error. The measured comparison on one particle in two incoherent standing waves is in
ADR 0143: the schedule gains by a factor two to five where the equal ladder has a bottleneck pair and makes no round trip, and loses by a factor three to seven from a geometric ladder that already makes round trips, with the same round trip counts, which the rejection rates do not explain. The objective that accounts for a hot end that is not an independent sampler is #387.

*What a rebuilt rung keeps.* A rung rebuilt at a new coordinate takes over the configuration of
the rung it replaces and the state of its generator, and the ladder keeps its
tuned move sizes, which belong to the move tuples and not to the system. Hence a rebuild leaves the
trajectory of the ladder unchanged when the Hamiltonian does not depend on the coordinate (the
test of `test/system/adaptive_tempering.jl`), and changes it only through the weights. The
statistics restart with the points: the counts, the direction labels and the names of the
configurations are reset, so that a configuration in the middle of a trip when the points move is
not credited with a trip on the new ladder, and the diagnostics describe the ladder as it is.
`adapted_ladder` interpolates linearly in the coordinate it is given: a ladder in β and the same
ladder in ln β give different iterates and the same fixed point.

*A model with a known barrier* (`test/system/adaptive_tempering.jl`). One particle in a one
dimensional trap V = kx²/2 with M = 3 beads is a three-dimensional Gaussian ½ rᵀ A r, A the
circulant of the kinetic links plus τk, with Fourier eigenvalues μ_m = (2 - 2 cos 2πm/M)/(2λτ) +
τk, m = 0, 1, 2 (images vanish at L = 40). Ladders in k at fixed τ and in β = Mτ are both of this
form. For rungs a and b the swap ratio is Δ = (1/2) Σ_m D_m (g_m² / μ_m^a - g'_m² / μ_m^b) with
D_m = μ_m^a - μ_m^b and g, g' independent standard normals. Swap proposals between two
independent Gaussians are symmetric, so P(accept) = P(Δ > 0) + E[e^Δ; Δ < 0] = 2 P(Δ > 0) (the
second term equals P(Δ > 0) under the exchange of the roles of a and b, which flips the sign of Δ).
By the Gil-Pelaez formula P(Δ > 0) = 1/2 + (1/π) ∫_0^∞ Im φ(t) / t dt with
φ(t) = Π_m (1 - i t D_m / μ_m^a)^{-1/2} (1 + i t D_m / μ_m^b)^{-1/2}. This gives the exact rejection
rate of every pair, hence Λ_K, the exact round trip rate of the ladder, and the barrier
Λ = ∫ λ dk as the limit of fine ladders.

**Validated by** `test/system/tempering.jl` (boundary checks, `SerialEx` vs `ThreadedEx`
bit-identity, `check_invariants` across `Primitive`, `TakahashiImada` with coupled and
uncoupled forces, and canonical and grand-canonical ensembles, and exact finite-M stationarity
on grand-canonical μ, canonical β, 1D and 2D harmonic interaction coupling, `ScaledInteraction`
ideal-gas-to-interacting ladders, and external potential depth ladders).

## 22. Luttinger parameter from the zero modes (`luttinger_parameter`)

**Zero-mode form.** At energies far below the Fermi energy a one-dimensional gas on a ring of
length L is a Luttinger liquid with sound velocity v and Luttinger parameter K. Its spectrum
separates into phonons, which do not depend on the particle number N or the winding, and the
zero modes (ħ = 1)

    E(N, m) = (πv/2KL) (N - N₀)² + (2πvK/L) m²,    m ∈ ℤ,

with N₀ fixed by the density of the background and m the quantum number of the current of the
bosons. A boundary twist e^{iθ} shifts m → m + θ/2π, and the grand-canonical weight of N
shifts N₀ to a centre ν that absorbs μ. Summed over the phonons the partition function
factorises into a sum over N and a sum over m. The first is

    P(N) ∝ e^{-a(N - ν)²},    a = πβv/(2KL).

The second is Ξ(θ) ∝ Σ_m e^{-A(m + θ/2π)²} with A = 2πβvK/L, and the Poisson summation
Σ_m e^{-A(m + x)²} = √(π/A) Σ_W e^{-π²W²/A} e^{2πiWx} gives the Fourier series in θ whose
coefficients are the probabilities of the winding number W (the number of times the
worldlines go round the ring):

    P(W) ∝ e^{-bW²},    b = πL/(2Kβv),    A b = π².

N and W are independent in this form, and v cancels in the product:

    K = π/(2√(ab)).

**Validity.** The form needs T ≪ E_F, so that the dispersion is linear, and the cross term between N - ν and m that a curved dispersion adds is dropped. It needs no
condition on the widths of the distributions: a and b of order one or larger are the regime in
which the discreteness matters. When both are small, ⟨δN²⟩ → 1/2a and ⟨W²⟩ → 1/2b, and
π√(⟨W²⟩⟨δN²⟩) → K, the moment form; when either is large it fails, since ⟨δN²⟩ ≈ 2e^{-a} for
integer ν and a ≫ 1. For hard points (the Tonks gas), K = 1 and v = 2πλρ.
The exact distributions of free fermions with the twist θ + π(N - 1) (the boson twist plus the
sign of a cyclic permutation of N fermions), computed in `test/helpers/luttinger.jl`, give for
β = 1.7, L = 3, ⟨N⟩ = 2.9 the fit K = 0.987, 1.3 % below one, and the moment form 0.84. This is
the systematic error of the zero-mode form at that size, not of the estimator.

**Estimator.** Each histogram is conditioned on its range (0..capacity for N, -wmax..wmax for
W), so the likelihood of the probabilities pₙ of the histogram is Σₙ pₙ ln[e^{-a(n-ν)²}/Zₐ,ν] with
Zₐ,ν the sum over that range alone. P(N) is an exponential family with the statistics
(-n², n) and natural parameters (a, 2aν), P(W) with the statistic -W² and the parameter b, so
the log-likelihood is concave and its maximum is where the model's moments equal those of the
histogram. It is found by Newton's method with backtracking on the log-likelihood. The maximum
lies at a = ∞ when N takes at most two values (one for W), and the function
refuses; the canonical ensemble is the case of one value. K is formed from the two fits, and the error
is the delete-one-block jackknife of §16 with block l deleted from both histograms, whose samples are the same and whose blocks therefore
cover the same steps: the error holds the autocorrelation of both and their correlation. As
N and W are independent in the model, its large-sample form is
δK/K = ½ √((δa/a)² + (δb/b)²). The mean is bias-corrected by the jackknife as in §16.

**Validated by** `test/scenarios/luttinger_tonks.jl`: hard points on a ring against the exact
distributions at finite τ, and the moment form that is wrong at the same run.

## 23. Fourth-order action of Chin (`Chin`)

The Takahashi-Imada action of §17 is fourth order for the trace only, because it leaves the
commutator [T, [T, V]] in the effective Hamiltonian and removes it by the cyclic property of the
trace. The factorisation of Chin removes it as an operator, so that one step approximates
exp(-εH) to order ε⁵ as a kernel and not only under the trace. Write C₁ = [T, [T, V]] and
C₂ = [V, [T, V]] = 2λ|∇V|² (§17).

**One step.** With ε = 2τ, the step is

    G = exp(-εP) exp(-εT/2) exp(-εR) exp(-εT/2) exp(-εP),    P = V/6 + ε² g₁ C₂,    R = 2V/3 + ε² g₂ C₂.

*Symmetric composition.* For e^{X/2} e^{Y} e^{X/2} = exp(X + Y + [Y,[Y,X]]/12 - [X,[X,Y]]/24 + O(5)).
The inner factor exp(-εT/2) exp(-εR) exp(-εT/2) has X = -εT, Y = -εR. With the outer step
X = -2εP, Y the logarithm of the inner factor, and a = 1/6, b = 2/3 for the weights of V in P
and R, the terms of third order in ε are

    ε³ [ (b/24 - a/6) C₁ + (b²/12 - ab/6 - a²/6) C₂ ] = ε³ (0 · C₁ + C₂/72)

for a = 1/6, b = 2/3, and the term of first order is -ε(T + V). The weight a = 1/6 is the one
that makes the coefficient of C₁ vanish: the C₁ coefficient is b/24 - a/6 with 2a + b = 1, which
is zero at a = 1/6. Hence

    ln G = -ε (T + V) + (ε³/72) C₂ + O(ε⁵)

(checked numerically against random matrices T and V: the fitted coefficients of ε³ C₁ and
ε³ C₂ are 0 and 1/72 to 10⁻⁵ at ε = 0.01). The gradient terms of P and R add -ε³ (2g₁ + g₂) C₂ to the
exponent, so that

    2 g₁ + g₂ = 1/72    gives    G = exp(-εH) + O(ε⁵).

Only the sum is fixed. The parameter α ∈ [0, 1] splits it as g₁ = α/144 and g₂ = (1 - α)/72,
which keeps both terms non-negative, so that the weight exp(-τ ε² g C₂) of a bead stays bounded.

**Slices.** Consecutive steps share the factor exp(-εP) at their boundary, which merges into
exp(-2εP). With the kinetic links exp(-τT) of size τ = ε/2 the chain has two kinds of slice,
alternating, each carrying exp(-τ U_j) with U_j = c V + d τ²λ|∇V|², the odd slices the merged P and the even slices R:

    odd j:   c = 2/3,  d = 2α/9
    even j:  c = 4/3,  d = 2(1 - α)/9

Explicitly, ε³ C₂ = 16 τ³ λ|∇V|², so that 2ε(V/6 + ε² g₁ C₂)/τ = (2/3) V + 32 g₁ τ²λ|∇V|² and
ε(2V/3 + ε² g₂ C₂)/τ = (4/3) V + 16 g₂ τ²λ|∇V|². With g₁ and g₂ above the gradient weights are
2α/9 and 2(1 - α)/9. The weights of V average to one over a pair of slices, and M must be even
so that the pattern closes on the ring; slice j is odd or even by its bead index, which is also
the parity of every chain position j + i - 1 of a window. The bead count M enters through
the parity and nothing else.

**Weight.** The target distribution of §1 changes in its potential term only: τ Σ V becomes
τ Σ_{j,p} U_j(x_{j,p}). With exact pair propagators (§10, §18) the pair term is part of the
kinetic factor, K = T + U with U commuting with V, so that [V, [K, V]] = [V, [T, V]] and only the
external potential is corrected. With a pair potential U in the primitive approximation
(`HarmonicInteraction`), slice j carries τ [c_j (Σ_p V(x_p) + Σ_{p<q} U(x_p - x_q)) + d_j τ²λ Σ_p |F_p|²]
with the total force F_p = ∇V(x_p) + Σ_{q≠p} ∇U(x_p - x_q) (§17). The pair potential enters each
link j → j + 1 with the alternating end weights -τ/2 (c_j U(r) + c_{j+1} U(r′)), which sums to
-τ Σ_j c_j Σ_{p<q} U(r_{pq,j}) on closed rings, and the squared total force enters each slice
through the force cache (`ForceCache`, ADR 0068) with the slice weight d_j τ³λ.

**Moves.** The acceptance of every canonical move (§4 to §6) and every worm and grand-canonical
move (§12) is that of §1 with ΔV replaced by the change of Σ U_j over the beads that change,
each bead at its own slice, plus the change of -Σ_j d_j τ³λ Σ_p |F_p|² when forces are coupled:
the proposals do not depend on the potential term, and M is even so the parity of any chain
position j + i - 1 equals that of mod1(j + i - 1, M). The potential cache holds U_j at each bead
(or c_j V when forces are coupled).

**Open sector and G-sector estimators.** In the G sector (§12.5, §12.7) a worm with head on slice
j_h and gap g has tail on slice j_t = mod1(j_h + g, M), so its head and tail have the same parity
when g is even and opposite parity when g is odd. Every present bead carries its slice weight
exp(-τ U_j), and with coupled forces every slice j carries exp(-d_j τ³λ Σ_{p present} |F_p|²).
Because M is even, half of the M head slices are odd and half are even, so the open-chain weight
of ℓ = kM - g links averaged over head slice is W_k(g) = ½ (W_k^{odd}(g) + W_k^{even}(g)), and
G_M(x, y; gτ) = ½ (G_M^{odd}(x, y; gτ) + G_M^{even}(x, y; gτ)) remains symmetric under x ↔ y
for every g (time reversal maps odd-to-even chains onto even-to-odd chains). End regrowth (§12.7)
weighs each candidate end by `bead_potential(s, x, k)` on its slice k, the pair action of its
present link, and `-d_k τ³λ Σ_p |F_p|²` when forces are coupled.

**Thermodynamic energy.** E = -∂ ln Z/∂β at fixed M as in §8, with ∂(τ U_j)/∂τ = c_j V + 3 d_j τ²λ|∇V|²:

    E = ⟨ dN/(2τ) - Σ⟨|Δ + nL|²⟩/(4λτ²M) + (1/M) Σ_{j,p} [c_j V + 3 d_j τ²λ G] - (1/M) Σ ∂_τ u ⟩,    G = |∇V|².

With coupled forces the bead term is c_j V, the slice force term is 3 d_j τ²λ Σ_p |F_p|², and
∂_τ u carries the alternating link weights -½ (c_j U(r) + c_{j+1} U(r′)).

**Virial energy.** As in §17 the bead part of r·∇S is τ r·∇U_j, and eliminating the kinetic term
as in §9 gives the bead term c_j V + 3 d_j τ²λ G + (c_j/2) r·∇V + d_j τ²λ r·Hg, with g = ∇V and H
the Hessian of V (∇G = 2Hg). With coupled forces the pair virial on slice j is weighted by c_j
and the force virial adds (τ²λ/M) Σ_j d_j (3 Σ_p |F_p|² + Q_j) with Q_j of §17. Its expectation
equals that of the thermodynamic estimator exactly.

**Harmonic reference.** In the trap V = ω²x²/2 with λ = 1/2 the weight of bead j is harmonic,
U_j = (c_j + d_j (τω)²) ω² x²/2, with a frequency of its own on the odd and the even slices. The ring is a Gaussian
with a two-site cell. With u_j = τ²ω² (c_j + d_j τ²ω²) the modes of the cell angle φ have the
determinant D(φ) = (2 + u₁)(2 + u₂) - 2 - 2 cos φ, where φ = 4πk/M for the closed ring and
(2k + 1) 2π/M for the ring closed onto -x, with k < M/2. Then ln z = -½ Σ_φ ln D, and

    E = (1/2M) Σ_φ [u₁′(2 + u₂) + u₂′(2 + u₁)] / D(φ),    u_j′ = ∂_τ u_j = 2τω² c_j + 4τ³ω⁴ d_j.

The inverse of the 2 × 2 Bloch matrix gives the raw bead variances of the odd and even slices:

    ⟨x_odd²⟩ = (2τ / (mM)) Σ_φ (2 + u₂) / D(φ),    ⟨x_even²⟩ = (2τ / (mM)) Σ_φ (2 + u₁) / D(φ).

For N bosons with pair potential κ r²/2 the centre of mass is a Chin ring at ω = 1 and the N - 1
relative modes are Chin rings at ω′ = √(1 + Nκ), as in §17. For rotation in the plane, the
two-site cell has 2 cosh ψ = (2 + u₁)(2 + u₂) - 2, so the cycle determinant is
2 cosh((kM/2) ψ) - 2 cosh(kβω), matching §15 with cell count kM/2 and effective angle ψ.

**Positions.** Adding a source η A(x) to V enters U_j as η [c_j A + 2 d_j τ²λ F·∇A], where F = ∇V
(or the total force with coupled forces). Thus slice j carries the weight c_j (averaging to 1
over even M) and the shifted bead position

    x̃_{j,p} = x_{j,p} + (2 d_j / c_j) τ²λ F_{j,p},

wrapped into the box. `Density`, `PairDistance`, `StructureFactor` and the local profile of
`WindingSuperfluidFraction` weight slice j by c_j and read `observed_slice(s, j)`. In
`RotationalSuperfluidFraction`, the moment of inertia I of §15 is unchanged (since [L_z, V] = 0),
while the classical moment of inertia I_cl = (1/(2λM)) ⟨Σ_j c_j Σ_p |r̃⊥|²⟩ uses the weighted
shifted beads, so both I and I_cl are fourth order and 1 - I/I_cl is exact at finite M.

**Validated by** `test/scenarios/chin.jl` and `test/scenarios/chin_complete.jl`: τ⁴ convergence of
the exact finite-M energy, shifted variance ⟨x̃²⟩, rotational superfluid fraction and three-boson
interacting energy; one-step operator accuracy against the Mehler kernel; canonical and worm
stationarity (`Displace`, `Reshape`, `Permute`, `OpenClose`, `AdvanceRecede`, `Swap`) each
dominating the chain; `Density`, `PairDistance`, `RotationalSuperfluidFraction` and `StructureFactor`
against exact finite-M references; 2- and 3-boson `HarmonicInteraction` (canonical, worm and
`GrandCanonical`) against exact finite-M references; ring-trap P(G) and `GreensFunction` (with
end regrowth), and free-torus `CondensateFraction`, `OneBodyDensityMatrix` and `RegionDensityMatrix`.

### 23.1 Centroid virial energy under the three actions

For any action whose potential term is $\tau\sum_j [c_j V + d_j\tau^2\lambda(\ldots)]$ with the slice weights $(c_j, d_j)$ of `action_slice_weights` ($(1, 0)$ for `Primitive`, $(1, 1/12)$ for
`TakahashiImada`, $(2/3, 2\alpha/9)$ on odd and $(4/3, 2(1 - \alpha)/9)$ on even slices for `Chin`), the centroid flow $R_k \to R_k + \epsilon\,\delta R_k$ of §9.1 has a divergence and a kinetic derivative that
do not depend on the action, so the identity
$$E_{\mathrm{cvir}} = -\frac1M\Big[\partial_\tau \ln W + \frac{\partial_\epsilon \ln W + J}{2\tau}\Big], \qquad J = d(NM - K),$$
holds per configuration, and only the potential and force terms of $\partial_\tau\ln W$ and $\partial_\epsilon \ln W$ differ. With $g = \nabla V$, $H$ the Hessian of $V$ and $G = |g|^2$,
$$\partial_\tau(\tau U_j) = c_j V + 3 d_j\tau^2\lambda G, \qquad \partial_\epsilon(\tau U_j) = \tau\big[c_j\,\delta R\cdot g + 2 d_j\tau^2\lambda\,g\cdot H\,\delta R\big],$$
so the bead term of the estimator is
$$c_j V + \tfrac{c_j}{2}\,\delta R\cdot g + d_j\tau^2\lambda\,(3G + \delta R\cdot H g).$$
With coupled pair forces the bead holds $c_j(V + \delta R\cdot g/2)$ and the slice carries $\tau^2\lambda\,d_j\,[3\sum_p|F_p|^2 + Q_j]$, $Q_j = \sum_p \delta R_p\cdot\partial_\epsilon F_p$ as in §9.1, and a pair bead term is weighted by $c_j$ as
in `VirialEnergy`; the link of an exact propagator carries no weight. $\sum_j c_j = M$ for even $M$, so the constant self-energy enters as $N M v_{\mathrm{self}}$. This is the form of the virial bead
term of §23 with the bead position replaced by $\delta R$. The three actions are three sets of $(c_j, d_j)$ of one formula (`centroid_virial_potential`, `centroid_force_virial`), and the same holds for the window of ADR 0117,
where only the displacement $\delta R^{(W)}$ and the kinetic term differ. The coupling derivatives of the estimator follow the same weights (§33). Validated by the exact finite-$M$ energy of the trapped harmonic pair under `Chin`
(§23, transfer matrix) at full cycle and at windows $1$, $3$ and $M$, and by the per-configuration identity above against $\partial_\tau$ and $\partial_\epsilon$ of `log_weight` in the derivative matrix (§34).

**Images of the links under `Chin`.** The estimator of §9.1 is the conditional expectation, given the stored positions, of the estimator of the unconstrained links of the covering space. The slice weights enter only the potential and force terms, which are linear in $\delta R$, and $\delta R$ is linear in the unwrapped links (the cycle unwrapping, the subtracted linear winding drift and the centroid, and the window average of §9.1 are linear). The kinetic term, the only place where the squared winding $|W_C L|^2$ occurs, is the free-particle term of the link action, whose weight is $1$ per link for the three actions: $\partial_\tau$ and $\partial_\epsilon$ of the Gaussian link weights carry no $c_j$ or $d_j$. The images of different links are independent given the positions. Hence the conditional expectation takes every link at its mean over the images in the linear terms (the weights $c_j$, $d_j$ factor out of the expectation) and adds the variance of the images to the squared winding of the kinetic term alone, with the weight of §9.1 and no weight of the slice. The potential and the pair terms read the stored positions on the torus (the lattice is commensurate with the box, as for `Primitive`), not the unwrapped path, so they carry no image average of their own. `image_link` and the minimum-image pass are therefore shared by the three actions, and `centroid_virial_potential`, `centroid_force_virial` and `centroid_pair_virial_term` receive $\delta R$ from the same passes.

## 24. Chains side by side (`Chains`)

A `Chains` batch runs R chains of one setup at once, on CPU threads or one GPU work-item per
chain, and each chain is a `System` whose arrays are views into the batch (ADR 0087). Two
things differ from a system of its own: where the random numbers come from, and that the
chains share the draws that do not depend on the configuration. Neither changes what a
chain samples.

**Streams.** Every draw of chain c, or pair of draws, takes one block of Philox4x32-10 (Salmon
et al., SC11), the bijection n ↦ philox((n, c), k) of a 128-bit counter under a 64-bit key k
derived from the seed: the 64-bit block number n is the chain's draw count, the 64-bit stream
label is c, and the shared stream of the choices has the label 0. A block holds two 64-bit
words. A single draw reads the first; a pair reads both, one deviate from each. A uniform is the
top 52 bits of its word as the mantissa of a number in [1, 2), minus one, which is exact. A
normal deviate is drawn by the 256-layer Marsaglia-Tsang ziggurat, an exact rejection sampler of
the normal density: its word gives the layer (8 bits), the sign (1 bit) and the magnitude
(55 bits). A magnitude inside the core of its layer, about 98.9 % of draws, is accepted with one
table lookup and one product. Otherwise the wedge test compares a further uniform with the
density, and the lowest layer samples the tail. That uniform is the second word of the block for
a single draw; a pair, whose second word is the other deviate, takes it from a new block. The
counter of a chain only increases and is stored with the chain, so no word is used for two
deviates, and a chain stopped at counter n continues exactly as if it had not stopped. Integers,
uniforms and normal deviates from the core of a layer are the same bits on every device; the
wedge and the tail evaluate exp and ln, which a GPU does with its own library, so there two
devices can differ in their last bits (see the validation below).

**Shared choices.** At every step all chains read the same values from the shared stream S
for the choices that do not depend on the configuration: the move i (probability wᵢ/Σw,
§2), and the indices of its proposal: the particle whose cycle `Displace` moves (§4), the
window (p₀, j₀, m) of `Reshape` (§5) and the start (n₁, j₀) of `Permute` (§6). Each chain
draws the rest (displacements, bridges, n₂, the Metropolis uniform) from its own stream.

1. *Each chain is stationary given the shared draws.* Fix the shared values c_t of step t.
   The kernel K_{c_t} of a chain is then the kernel of move i_t with its indices fixed, and
   it satisfies detailed balance with respect to π by itself: the reverse proposal has the
   same indices, because `Displace` keeps the cycle of the chosen particle, `Reshape` the
   permutation that defines its window, and `Permute` returns along the same (n₁, j₀); the
   selection probabilities of the indices, which §4 to §6 cancel between the two
   directions, are those of c_t in both. So π K_{c_t} = π for every c_t, and a chain started
   in π stays in π whatever the shared sequence is. Averaged over S, the kernel of step t is
   the mixture Σᵢ (wᵢ/Σw) Kᵢ of §2 with uniform indices, the kernel of a system of its own.
2. *The chains are independent where it matters.* Given S the chains use disjoint streams,
   so they are independent. In equilibrium E[f(X_t^a) | S] = π(f) for every chain a and
   time t (point 1), so for chains a ≠ b

       Cov(f(X_t^a), g(X_u^b)) = E[Cov(f, g | S)] + Cov(E[f | S], E[g | S]) = 0 + 0,

   and the chain means are uncorrelated: the error from their spread is valid. Before
   equilibrium E[f(X_t^a) | S] depends on S, so all chains relax along the same sequence of
   moves and a bias left by too short a thermalisation is common to them; averaging over
   chains does not remove it. The thermalisation of each chain must be long enough by
   itself, as for a system of its own.
3. *What the shared draws may depend on.* The value and the number of the draws from S must
   not depend on the configuration of any chain, or point 1 fails (a choice correlated with
   the state is a state-dependent proposal without its correction). They may depend on fixed
   numbers: N, which is fixed in the canonical ensemble, M, and the move sizes, which are
   frozen in `measure!`. The window length m of `Reshape` is drawn from 2..m̄ with the tuned
   m̄ of each chain, one shared 64-bit value mapped to a range of its own per chain; the range
   sampler takes a second value with probability below m̄/2⁶⁴, so the chains consume S in
   step. The grand-canonical ensemble, where N varies, and the worm moves, whose choices
   depend on the sector, draw everything from the chain's own stream.

**Validated by** `test/moves/chains.jl`: the known-answer vectors of Random123 for
Philox4x32-10; a chain of a batch keeps every invariant of `check_invariants`; a batch
resumed from its counters reproduces an uninterrupted one bit for bit; and the energy of
two trapped particles with a harmonic pair interaction from a batch with shared choices
agrees with the exact finite-M value, as does the batch with choices of its own, and so does
the energy of three trapped bosons with `Permute` dominating the shared schedule.

## 25. Population annealing

Population annealing evolves an ensemble of R canonical replicas along an inverse-temperature
schedule β₀, β₁, ..., β_K at fixed bead count M (time step τ_k = β_k / M) to equilibrate
at β_K and estimate the finite-M partition-function ratio Z_M(β_K) / Z_M(β₀) (ADR 0090).

**Exact finite-M weight ratio.** In the canonical Z sector, the finite-M partition function
is Z_M(β) = (1/N!) Σ_{π ∈ S_N} ∫ dX W_M(X, π; β), with configuration weight

    ln W_M(X, π; β) = -(dNM/2) ln(4πλτ)
                      + Σ_{p=1}^N Σ_{j=1}^M ln ρ̃₀(x_{p,j}, x_{succ(p,j)}; τ)
                      - S_pot(X; τ) + S_pair(X, π; τ),

where ln ρ̃₀ is `torus_log_propagator` (the free propagator on the torus without its
normalisation factor), S_pot(X; τ) = τ Σ_{p,j} V(x_{p,j}) for `Primitive` (with the
additional (τ³λ/12) Σ |∇V|² or (τ³λ/12) Σ_j Σ_p |F_{p,j}|² term for `TakahashiImada`),
and S_pair(X, π; τ) = Σ_j Σ_{p<q} u_pair(p, q, j; τ) is the sum of `pair_action` over all
distinct pairs.

Between stage k - 1 (τ_{k-1} = β_{k-1}/M) and stage k (τ_k = β_k/M), the importance
log-weight of replica c is

    ln w_c = ln W_M(X_c, π_c; β_k) - ln W_M(X_c, π_c; β_{k-1})
           = (dNM/2) ln(τ_{k-1} / τ_k)
             + Σ_{p,j} [ln ρ̃₀(x_{p,j}, x_{succ(p,j)}; τ_k) - ln ρ̃₀(x_{p,j}, x_{succ(p,j)}; τ_{k-1})]
             - [S_pot(X_c; τ_k) - S_pot(X_c; τ_{k-1})]
             + [S_pair(X_c, π_c; τ_k) - S_pair(X_c, π_c; τ_{k-1})].

The normalisation term (dNM/2) ln(τ_{k-1}/τ_k) cancels in expectations at fixed β, but is
required for the partition-function ratio: under the equilibrium distribution
P_{k-1}(X, π) = W_M(X, π; β_{k-1}) / Z_M(β_{k-1}),

    E_{k-1}[w] = (1 / Z_M(β_{k-1})) (1/N!) Σ_π ∫ dX W_M(X, π; β_{k-1}) [W_M(X, π; β_k) / W_M(X, π; β_{k-1})]
               = Z_M(β_k) / Z_M(β_{k-1}).

**Normalisation and free-energy estimator.** With m = max_c ln w_c, the stage normalisation
is computed stably as

    ln Q_k = m + ln((1/R) Σ_{c=1}^R exp(ln w_c - m)).

The telescoping sum Σ_{k=1}^K ln Q_k estimates ln(Z_M(β_K) / Z_M(β₀)), and
Δ(βF) = β_K F_M(β_K) - β₀ F_M(β₀) = -ln(Z_M(β_K) / Z_M(β₀)) is estimated by -Σ_{k=1}^K ln Q_k.

**Resampling and family-size diagnostics.** Given normalised weights p_c = exp(ln w_c - m) /
Σ_a exp(ln w_a - m), systematic resampling draws one U ~ Uniform[0, 1) and selects parent
`parents[i]` as the smallest c with Σ_{a=1}^c p_a ≥ (U + i - 1)/R for i = 1, ..., R.
Tracking the ancestor f ∈ 1..R of each replica from stage 0 yields family counts n_f with
Σ_f n_f = R, the mean-square family size ρ_t = R Σ_f (n_f/R)², and the entropic family
size ρ_s = R exp(Σ_{f: n_f > 0} (n_f/R) ln(n_f/R)), satisfying 1 ≤ ρ_s ≤ ρ_t ≤ R.
After resampling, each replica's configuration caches are refreshed for τ_k and equilibrated
with frozen move sizes (`tune = false`), preserving detailed balance at β_k.

**Validated by** `test/moves/population_annealing.jl`: exact finite-M Δ(βF) and final
equilibrium energy for 1D and 2D harmonic oscillators and a 2D interacting harmonic boson
pair against `harmonic_boson_ladder` and `exact_energy_2`; agreement between
`KernelEx(HostLoop())` and `KernelEx(KernelAbstractions.CPU())`; bit-identical `SerialEx`
and `ThreadedEx` runs with `TakahashiImada`; family-size bounds and identity schedule;
`check_invariants` on all replicas; and boundary `ArgumentError` checks. Grand-canonical
population annealing, per-τ tabulated pair propagators, and `CheckerboardEx` annealing are
derived in §37.

## 26. Multi-Try Metropolis (`MultiTryDisplace`)

`MultiTryDisplace(step; trials = K)` extends `Displace` (§4) with the Multi-Try Metropolis
algorithm of Liu, Liang and Wong (2000) and its parallel formulation of Calderhead (2014).

**Proposal.** Given the current configuration X with target weight π(X):
1. Pick a particle uniformly, selecting its permutation cycle C with probability |C|/N.
2. Draw K independent displacements δ₁, …, δ_K uniformly from [-Δ, Δ]^d with Δ ≤ L/2, giving
   trial configurations Y_k = wrap(X + δ_k) (translating every bead of C by δ_k, leaving all
   other cycles unchanged). Evaluate the relative weight of each trial:

       w(Y_k) = π(Y_k) / π(X) = exp(Δ ln π(Y_k)),

   where Δ ln π(Y_k) is the exact potential, force (under `TakahashiImada`), and pair-action
   change of §4, with w(Y_k) = 0 whenever any link hits a hard-core overlap (Δ ln π(Y_k) = -∞).
   If every w(Y_k) = 0, reject immediately. Otherwise select Y = Y_j with probability

       p_j = w(Y_j) / Σ_{k=1}^K w(Y_k).

   The implementation selects j in a single pass with exact online weighted reservoir sampling
   using `logaddexp` in log-space.
3. Draw K - 1 independent reference displacements δ₁*, …, δ_{K-1}* uniformly from [-Δ, Δ]^d
   around Y, giving X_m* = wrap(Y + δ_m*) for m = 1, …, K - 1, and set X_K* = X (whose
   relative weight is w(X_K*) = 1, Δ ln π(X_K*) = 0). Evaluate w(X_m*) = exp(Δ ln π(X_m*))
   relative to X.
4. Accept Y with probability

       A(X → Y) = min(1, (Σ_{k=1}^K w(Y_k)) / (Σ_{m=1}^K w(X_m*))),

   evaluated in log-space as `metropolis(rng, log Σ_Y - log Σ_X)` without `@fastmath`.

**Detailed balance.** Let T(X, Y) = (2Δ)^{-d} 𝟙(|Y - X|_∞ ≤ Δ) denote the symmetric box
proposal on cycle C, so T(X, Y) = T(Y, X). Because any of the K trial slots can yield the
selected state Y, the joint probability density of selecting cycle C, proposing Y = Y_j along
with auxiliary trials Y_{-j} = {Y_k : k ≠ j} and reference points X_{-K}* = {X_1*, …, X_{K-1}*},
and accepting Y is

    π(X) · (|C|/N) · K T(X, Y) (∏_{k≠j} T(X, Y_k)) · (π(Y) / Σ_{k=1}^K π(Y_k))
         · (∏_{m=1}^{K-1} T(Y, X_m*)) · min(1, (Σ_{k=1}^K π(Y_k)) / (Σ_{m=1}^K π(X_m*)))

    = (|C|/N) · K π(X) π(Y) T(X, Y) (∏_{k≠j} T(X, Y_k)) (∏_{m=1}^{K-1} T(Y, X_m*))
         · min(1 / Σ_{k=1}^K π(Y_k), 1 / Σ_{m=1}^K π(X_m*)),

where the common factor 1/π(X) cancels in both the selection probability and the acceptance
ratio. Because the cycle structure and |C|/N are unchanged by a rigid translation and
T(X, Y) = T(Y, X), exchanging (X, Y_{-j}) ↔ (Y, X_{-K}*) leaves this expression strictly
invariant. Integrating over the auxiliary sets Y_{-j} and X_{-K}* establishes detailed
balance for the marginal transition kernel in both Z and G sectors and in both `Canonical`
and `GrandCanonical` ensembles. When Σ_k w(Y_k) = 0, rejection preserves detailed balance
because the reverse transition from a zero-weight state has π(Y) = 0.

**Validated by** `test/gpu/multitry_exact.jl` and `test/gpu/multitry_agreement.jl`: stationarity with `MultiTryDisplace`
dominating the chain (weight 9) against exact finite-M `exact_energy_2` (`ThermodynamicEnergy`
and `VirialEnergy`), exact numerical agreement between `HostLoop`, 1-thread `KernelEx`, and
workgroup-per-chain `KernelEx` across dense harmonic, pruned `ContactInteraction` + `CellList`,
`HardCorePotential` (`-Inf` rejection), and `TakahashiImada`, plus `write_state`/`read_state!`
round-trip and JET inference checks.

## 27. Rejection-free lifted event-chain worldline move (`EventChainDisplace`)

`EventChainDisplace(chain_length; weight = 1.0)` implements continuous-time lifted Event-Chain
Monte Carlo (Michel, Kapfer and Krauth, J. Chem. Phys. 140, 054116 (2014); Krauth, Front.
Phys. 9, 663457 (2021); ADR 0108, ADR 0157) for closed worldline configurations (`Sector.Z`)
under the `Primitive()` action, both in translation-invariant boxes (`NoPotential()`) and in
external potentials (`HarmonicTrap`, `OpticalLattice`, `StandingWaves` and their `PotentialSum`).

### Lifted state space and kinetic invariance

Let the permutation P decompose the N particles into N_c(P) disjoint cycles C_1, ..., C_{N_c}.
Under `NoPotential()` and `Primitive()`, the target configuration weight in `Sector.Z` is

    π(R, P) ∝ exp(-S_kin(R, P) - Σ_{1 ≤ p < q ≤ N} E_{pq}(R)),

where E_{pq}(R) = -Σ_{j=1}^M u_{pq,j}(R) is the negative pair action summed over all M links
of the pair (p, q).

Displacing an entire permutation cycle C_a rigidly along a unit axis vector v = σ e_α
(α ∈ {1, ..., d}, σ ∈ {-1, +1}) by scalar distance s ≥ 0,

    r_{p,j}(s) = wrap(r_{p,j} + s v, L)    for all p ∈ C_a, j ∈ {1, ..., M},

leaves every kinetic link vector (including the slice-M closing link to P(p) ∈ C_a) and every
intra-cycle separation r_{p,j} - r_{p',j} (p, p' ∈ C_a) strictly invariant. Only inter-cycle
pair energies E_{C_a, C_b}(s) = Σ_{p ∈ C_a} Σ_{q ∈ C_b} E_{pq}(s) (b ≠ a) vary with s, and
because each link depends only on relative coordinates r_{p,j} - r_{q,j},

    ∂_{x_{C_a, v}} E_{pq,j} = -∂_{x_{C_b, v}} E_{pq,j},

where ∂_{x_{C, v}} denotes the directional derivative along rigid translation of cycle C by v.

### Exact global balance with uniform cycle lifting

Extend the state space to (R, P, C_a) with active cycle C_a ∈ {C_1, ..., C_{N_c}}, moving at
unit speed along fixed v and transferring activity to another cycle C_b (b ≠ a) at rate
λ_{C_a → C_b}(R). Define the lifted stationary distribution to be uniform over the N_c(P)
cycles:

    π̃(R, P, C_a) = π(R, P) / N_c(P).

The continuous-time continuity (global balance) equation is

    ∂_{x_{C_a, v}} π̃(R, P, C_a) + Σ_{b ≠ a} [ π̃(R, P, C_a) λ_{C_a → C_b}(R) - π̃(R, P, C_b) λ_{C_b → C_a}(R) ] = 0.

Because 1 / N_c(P) is identical for all cycles C_a and C_b of the same permutation P, it
cancels cleanly, leaving

    -Σ_{b ≠ a} ∂_{x_{C_a, v}} E_{C_a, C_b} + Σ_{b ≠ a} [ λ_{C_a → C_b}(R) - λ_{C_b → C_a}(R) ] = 0.

With the factorised Metropolis rate decomposed per inter-cycle pair and per bead/link factor f,

    λ_{p → q}(R) = Σ_f max(0, ∂_{x_{p, v}} E_{pq,f}(R)),
    λ_{C_a → C_b}(R) = Σ_{p ∈ C_a} Σ_{q ∈ C_b} λ_{p → q}(R),

the antisymmetry ∂_{x_{q, v}} E_{pq,f} = -∂_{x_{p, v}} E_{pq,f} and the identity
max(0, y) - max(0, -y) = y yield

    λ_{C_a → C_b}(R) - λ_{C_b → C_a}(R) = Σ_{p ∈ C_a} Σ_{q ∈ C_b} Σ_f ∂_{x_{p, v}} E_{pq,f} = ∂_{x_{C_a, v}} E_{C_a, C_b}

for every pair of distinct cycles (C_a, C_b). Global balance therefore holds identically for any
permutation cycle structure. Note that selecting the initial particle uniformly among N would
weight cycle C by |C| / N instead of 1 / N_c, violating the cancellation when |C_a| ≠ |C_b|;
`EventChainDisplace` therefore enumerates the N_c cycles of `s.next` and draws the starting
cycle uniformly with probability 1 / N_c. Integrating the lifted Markov semigroup for fixed
displacement ℓ = `chain_length` and discarding the lifting label preserves the marginal
distribution π(R, P), and the move is rejection-free (acceptance probability 1).

### Exact event sampling and periodic wrapping

By memorylessness of the inhomogeneous Poisson process of event times along the ray, capping
each ray segment at s_cap = min(ℓ_rem, L/2) is exact and ensures that each bead's minimum-image
coordinate x_j(s) = wrap(x_{j,0} + s, L) wraps across ±L/2 at most once. On each non-wrapping
segment, every factor proposes an independent event distance s_f:

1. **Analytic inversion (`HarmonicInteraction`, `HardRodInteraction`):** E_{pq,f}(s) is
   quadratic (or a monotone function of a quadratic for 1D hard rods), so drawing
   ΔE ~ Exp(1) and solving ∫ max(0, E'(s)) ds = ΔE has a closed-form solution.
2. **Piecewise-monotone inversion (`PrimitivePairInteraction{AzizPotential}`):** The radial
   potential has a unique minimum r_min ∈ (0, rmax], yielding at most two strictly increasing
   intervals along each bead's chord (repulsive core x ∈ [-h_min, 0] and attractive tail
   x ∈ [h_min, h_max]), inverted to machine precision by safeguarded Newton-bisection. For
   `CutoffMode.Hard`, any upward step discontinuity ΔE_jump > 0 at r = rmax contributes an
   atomic event probability 1 - exp(-ΔE_jump) (triggering at the boundary if ΔE ≤ ΔE_jump,
   otherwise subtracting ΔE_jump from the remaining budget). The energies at the two ends of a
   piece are the limits from inside the support r ≤ rmax, with the squared radius clipped to
   rmax². The step ΔE_jump = τ|V(rmax)| is then counted once, by the jump: an end read at
   r > rmax by rounding would return 0, miss the cut value and count the step twice.
3. **Rigorous local-bound Lewis-Shedler thinning (`PairPotentialPropagator`,
   `ContactPropagator`):** Active links are restricted to the interval intersection where both
   endpoints lie inside (a, rmax], with exact hard-core collision bounds s_core and exact
   upward boundary-jump tests at entry and exit. Inside the active interval, exact analytical
   ray derivatives dE/ds are thinned against provable local upper bounds M_local on
   [s, s + Δs] derived from directional finite differences of the cubic/bilinear table and
   exact core-gap bounds on `wall_log_weight` (or 1 + R G for `ContactPropagator`), giving
   zero discretization error. For `PairPotentialPropagator` the action v is the tensor product of
   4-point cubic Lagrange stencils in the grid coordinates of r, r′ and η, and the rate of a link is
   max(0, -dv/ds) with -dv/ds = -(p′_r r_s + p′_r′ r′_s)/Δr - ∂_η v η_s, r_s = dr/ds = x/r. Along the
   r axis p′_r = ∑ₘ βₘ(y) Dₘ, m = 1, 2, 3, where Dₘ interpolates the node differences Δ_r v over the
   other axes. Those weights sum to 1 and in modulus to at most Λ_r′ Λ_η, so their negative part is at
   most c = (Λ_r′ Λ_η - 1)/2 and every Dₘ lies in [Lo, Hi] = [Δmin - c w₀, Δmax + c w₀], with Δmin and
   Δmax the extreme differences over the nodes that the stencils of the step reach and w₀ = Δmax - Δmin.
   Since ∑ₘ βₘ = 1 (a linear function has the slope of its differences), writing Dₘ = Lo + eₘ or
   Dₘ = Hi - fₘ with eₘ, fₘ ∈ [0, w], w = Hi - Lo, gives Lo - B w ≤ p′_r ≤ Lo + A w and
   Hi - A w ≤ p′_r ≤ Hi + B w, with A = ∑ₘ max βₘ⁺ and B = ∑ₘ max βₘ⁻ over the stencil coordinates the
   step can take; |p′_r| ≤ D Λ_r′ Λ_η max|Δ_r v| with D = max ∑ₘ |βₘ| holds as well, and the tightest
   of these is used. On the middle interval y ∈ [1, 2] of an unclamped stencil β₁, β₃ ∈ [-1/6, 1/3] and
   β₂ ∈ [5/6, 13/12], so A = 7/4, B = 1/3, D = 4/3 and Λ = 5/4; on a stencil clamped at an edge of the
   table y ∈ [0, 3], where A = 19/4, B = 3/2, D = 10/3 and Λ = 1.6312. The ray slope r_s = x/r
   increases with x, so over a step [x, x + Δs] it lies between its values at the two ends, and the
   term -p′_r r_s is bounded by the largest product at the corners of the two intervals. The η term is
   bounded in modulus by D Λ_r Λ_r′ max|Δ_η v| (nη - 1) times the bound of |dη/ds|. The sum of the three
   bounds, clipped at zero, bounds the rate at every point of the step, so the thinning stays exact; on
   a monotone table a link that recedes along a repulsion has a bound of zero and draws no proposal.
   The table is the pair action inside r ≤ r_max and zero beyond,
   so the energy E of a link jumps at the entry s_in and at the exit s_out of its active
   interval, where an end crosses r = r_max. The jump is read as the limit from inside the
   table, E(s_in⁺) and E(s_out⁻), which is the value of E at the boundary with the squared
   radii clipped to r_max². Evaluated at the point itself, rounding of r_⊥² + x² places the
   end beyond r_max in 0.01 to 1.5 % of the reads in 1D and in about 9 % in 2D, where E = 0, and
   the upward jump (ΔE = E(s_in⁺) > 0 at the entry of a repulsive link, ΔE = -E(s_out⁻) > 0 at
   the exit of an attractive one) is lost. At a jump the event occurs with probability
   1 - exp(-max(0, ΔE)), that is when the budget Exp(1) is at most ΔE, and otherwise the budget
   falls by ΔE. Dropping the jump removes events, with the rate of the factor too small and a
   stationary distribution that has too many pairs inside the range of a repulsion, and too
   few inside that of an attraction.

**Images of a link.** A link j of the pair (p, q) joins the separations r = r_p,j - r_q,j and
r′ = r_p′,j′ - r_q′,j′ on two slices through the relative displacement D = Δ_p - Δ_q of the two
link displacements, each taken at its minimum image. The action reads the link from its end
nearer contact, at the minimum image of that end, and puts the other end at D from it
(`link_geometry`): (r, r + D) when |r| ≤ |r′|, (r′ - D, r′) otherwise. For a finite range R < L/2
the link energy is nonzero only where both ends of that reading lie inside R. An end inside R
is the minimum image of its separation, so a reading inside the range has D = r′ - r on every
axis, and a link whose minimum images differ from D by L on some axis has a far end at distance
at least L - R > R: its energy is zero.

Along the ray v = dir e_α the transverse coordinates of r, r′ and D are fixed, so a link with
D_d ≠ r′_d - r_d on an axis d ≠ α has zero energy on the whole segment and no event. This is
possible only when |r_d| + |r′_d| ≥ L - |D_d|, that is in practice when 2R > L/2: for R > L/4
the minimum images of the two ends can lie inside the range on opposite sides of the box while
the link itself crosses the antipode. An event code that reads such a link at the two minimum
images places both ends inside the range and samples events of an energy the action does not
have.

On the axis α the separation of slice j moves as x(s) = x_0 + s, and the segment s ≤ L/2 meets
at most two images of it: x_0 and x_0 - L, x_0 the coordinate of the minimum image along v at
s = 0. Each image k ∈ {0, -L} carries its own link (x_0 + k + s, x_0 + k + D_α + s) with an energy
E_jk(s) that is nonzero only on the active interval where both ends lie inside the range; by
the argument above, the reading of the action equals E_j0 or E_j,-L wherever it is nonzero, and
the two active intervals do not overlap, since an end cannot lie inside R < L/2 at two images at
once. The link energy is therefore the sum E_j = E_j0 + E_j,-L, a sum of two factors with
disjoint supports, and its positive variation along the ray is the sum of theirs. The first
event of the link is the minimum over the two images of independent first events, each image
with its own Exp(1) budget (the stream `link_stream(seed, j, image)` of §27 "Budgets keyed by
candidate"); a budget shared by the two images would make their events comonotone and the
survival of the link exp(-max(V_j0, V_j,-L)) instead of exp(-V_j0 - V_j,-L). Both images of a
partner are evaluated inside one call of `pair_event_distance`, so a partner met at either image
has both, and a second visit returns the same distance because the budgets are keyed by the
candidate. For R > L/4 the cells are at least R wide, fewer than four fit on a side, and the cell
list is not built (`CellList`): the partners come from the scan, which visits each once.

The same holds for every family. The primitive actions (Aziz, harmonic, hard rods) are sums
of bead terms read at the minimum image of one separation, with no link to cross the antipode;
the tabulated pair and contact propagators, and hard cores through them, share the image loop
above; a sum of interactions is a sum of factors with independent keys.

When `CellList` is active, partner search sweeps cell slabs along v within the transverse
interaction tube and stops as soon as the next slab's minimum possible longitudinal approach
exceeds the current earliest event s*.

### Budgets keyed by candidate

The first event of a segment is s* = min over the candidates q (and the members p of the active
cycle, the links j, the terms of a sum) of the first event s_f of each factor f, with independent
Exp(1) budgets; the minimum of independent first events of the factors is the first event of
their product, which is what global balance needs (factorised Metropolis filter, above). Nothing
in this argument fixes where the budgets come from, only that they are independent of each other
and of the past. Drawn in sequence from one generator, the budget of a factor depends on how many
draws the candidates visited before it consumed, which depends on the order of the visit and on
the horizon s_best at which earlier candidates stopped (the slab walk stops early, the scan does
not, a lane of a kernel has its own order). Each path is then a valid chain, but a different one.

Every segment therefore draws one 64-bit key k from the generator of the system. Write
g(x, i) = mix64(x + γ i) for draw i ≥ 1 of the SplitMix64 stream of the seed x, itself a seed. Term t
of a sum has the key g(k, t), the pair (p, q) the seed σ = g(g(k_t, p), q), a link j whose event is an
exact inversion the single budget e(g(σ, j)), and the draws of the thinning on link j and
periodic image i ∈ {0, 1} are the stream of the seed g(σ, 2(j - 1) + i + 1), one index per draw.
A budget e(w) is an Exp(1) deviate that is a function of one word w alone (`keyed_exponential`): the
256-layer Marsaglia-Tsang ziggurat of the density e^{-x}, whose low 8 bits of w choose a layer and
whose top 56 bits give the abscissa. A word accepted at once (98.9 %) costs a table lookup and a
multiply; a refused one goes on with the words g(w, 1), g(w, 2), … of its own stream, through the
wedge test of the layer and the tail beyond R = 7.697, where R plus a fresh deviate is exact because
Exp(1) is memoryless. The ziggurat is an exact rejection sampler of Exp(1), so e(w) of a uniform
word is Exp(1) up to the 56-bit resolution of the abscissa, and the stream g(w, ·) is a function of w,
so the budget stays keyed.
Every index is a small consecutive integer, so no particle number, slice count, term count or draw
count can overflow a field of the index; two streams share a draw only if two of the 64-bit seeds,
each the output of a mix, differ by γ times the difference of two indices in use, a chance of order
(draws per segment)² 2⁻⁶⁴. The draws are then independent uniforms to the quality of SplitMix64, and
a fresh key per segment makes them independent of every earlier segment: the joint law of the
budgets is the one the balance argument assumes. What changes is that the draws of a factor no longer
depend on any other factor. The seed of a pair is computed at its first link that can have an event,
and the draw of a link is skipped where it cannot have one before the horizon (out of range, or a
harmonic, primitive Aziz or tabulated link whose energy only falls on its segment of the ray): such a
link has no event there whatever its budget, and a budget keyed by the link is the same whichever
horizon draws it, so skipping its draw changes no event.

The horizon must not change the event of a factor either. A factor is searched up to the current
s_best only, and its answer must be the same for every horizon h at which its event lies before h:
s_f(h) = s_f(∞) if s_f(∞) < h and s_f(h) ≥ h otherwise. Then the minimum over the candidates, and the
candidate that attains it, are the same in any order and with any early stop that only skips
candidates whose events cannot lie before s_best. The exact inversions satisfy this directly:
the root of ∫ max(0, E') ds = ΔE does not depend on where the search ends, provided the bracket of
the Newton-bisection of the Aziz action is the whole monotone piece [lo, i_hi], not the piece cut at
the horizon. The thinning of the tables walks the active interval [s_in, s_out] of the link with
steps Δs and bounds M_local computed from s_out, never from the horizon, and the horizon only ends
the walk: a candidate point beyond h is no event before h, and a bound over a step that reaches
beyond h is still a bound over the part before it, so the thinning stays exact. The sequence of
candidate points and their acceptances is thus the same for every horizon up to h. The exit jump
at s_out is tested only when s_out < h. The exact inversions first compare the rise of the energy on a
piece with the budget; for a horizon within the precision of the root (the rounding of the energy over
its slope, up to 10⁻⁹ where the Aziz action is flat) that comparison can round either way, so the
identity holds for every horizon beyond s_f by more than that precision, and an event of another
candidate that close to s_f is a tie in floating point: the paths may then part, each a valid chain.

Consequences: the slab walk and the scan find the same event and partner, so the chain does not
depend on the path of the cell queries, while the early stop of the slab walk at the shrinking
horizon stays. The lanes of the workgroup kernel draw the same budgets and find the same partner,
but the kernel evaluates `exp` and `log` with the library of its device (on the PoCL backend of
`KernelAbstractions.CPU()` about one value in ten differs from Julia's in the last bit), so a kernel
chain agrees with the host chain to rounding and parts from it over tens of steps, each a valid
chain. Ties between candidates
(equal s_f) have probability zero except for equal deterministic contact distances, which a
continuous configuration does not produce.

### External potentials and velocity reflection

With an external potential V, the target weight acquires the single-particle factor

    exp(-Σ_{p=1}^N E^ext_p(R)),    E^ext_p(R) = τ Σ_{j=1}^M V(r_{p,j}).

Rigidly translating cycle C_a along v = σ e_α changes E^ext_{C_a} = Σ_{p ∈ C_a} E^ext_p
without an antisymmetric partner cycle, so an external-potential event cannot transfer activity
to another cycle. Instead, extend the lifted state space to (R, P, C_a, σ) with sign
σ ∈ {-1, +1} along the chosen axis α, and stationary distribution uniform over both cycles
and directions:

    π̃(R, P, C_a, σ) = π(R, P) / (2 N_c(P)).

Pair-interaction events preserve σ and lift (C_a, σ) → (C_b, σ) with rate λ_{C_a → C_b}(R, σ)
as above. External-potential factors instead reflect the velocity of the active cycle,
(C_a, σ) → (C_a, -σ), with factorised per-bead (or per-term) rate

    λ^ext_{C_a}(R, σ) = Σ_{p ∈ C_a} Σ_{j=1}^M Σ_f max(0, ∂_{x_{p, σ e_α}} E^ext_{p,j,f}(R)).

The continuity equation at (R, P, C_a, σ) gains the streaming term -π̃ ∂_{x_{C_a, σ e_α}} E^ext_{C_a}
and the reflection balance term

    π̃(R, P, C_a, σ) λ^ext_{C_a}(R, σ) - π̃(R, P, C_a, -σ) λ^ext_{C_a}(R, -σ).

Because π̃(R, P, C_a, σ) = π̃(R, P, C_a, -σ) and ∂_{x_{p, -σ e_α}} E = -∂_{x_{p, σ e_α}} E,
the identity max(0, y) - max(0, -y) = y gives

    λ^ext_{C_a}(R, σ) - λ^ext_{C_a}(R, -σ) = ∂_{x_{C_a, σ e_α}} E^ext_{C_a}(R),

cancelling the external streaming divergence identically alongside every inter-cycle pair term.
Global balance therefore holds for any particle count N ≥ 1 (including N = 1 and single-cycle
permutations N_c = 1, where external reflection alone drives events) and any permutation P.
At the start of a move, the axis α ∈ {1, ..., d}, the cycle C_a ∈ {1, ..., N_c}, and the sign
σ ∈ {-1, +1} are drawn uniformly; integrating the lifted semigroup for total length ℓ =
`chain_length` and discarding (C_a, σ) leaves the marginal π(R, P) invariant with acceptance
probability 1.

In the keyed-budget scheme (ADR 0153, ADR 0157), external factors of particle p use key domain
0, `external_seed(k, p) = g(g(k, 0), p)`, which is strictly disjoint from pair/term keys
(indices ≥ 1). For `NoPotential()` no external draw is performed and the event loop preserves
the exact shortcut and RNG sequence of translation-invariant chains.

The supported external potentials compute `external_event_distance` without discretisation error:

- **`HarmonicTrap(k)`:** On each non-wrapping segment x(s) = x_0 + s of bead j (up to two
  pieces when x crosses ±L/2 for s ≤ L/2), E(s) = (τ k / 2) x(s)² + const. Because
  (+L/2)² = (-L/2)², E(s) is continuous at the periodic wrap ±L/2 for both signs of k; only
  its derivative E′(s) = τ k x(s) changes sign there (no boundary jump in E). For k > 0, E
  rises on x > 0; for k < 0, E rises on x < 0. On each non-wrapping piece, the rising portion
  is inverted in closed form by a single square root.
- **`StandingWaves`:** The potential is a sum of independent cosine terms V(r) = Σ_m A_m cos²(k_m · r)
  = const + Σ_m (A_m / 2) cos(2 k_m · r). Factorising over beads j and waves m gives scalar
  factors E(s) = a cos(ω s + φ) with |a| = τ |A_m| / 2 and ω = 2 σ k_{m,α}. Each half-period
  where E increases contributes a rise of 2|a|, so any budget ΔE ~ Exp(1) decomposes into an
  integer number of full periods plus a single `acos` inversion on the final rising half-period.
- **`PotentialSum`:** For V = Σ_k V_k the weight e^{-τ c_j Σ_k V_k} of a bead is the product of the
  factors of the terms, each with a budget of its own. The active cycle C reflects at the rate

      λ(s) = Σ_{p ∈ C} Σ_j Σ_k τ c_j max(0, σ ∂_α V_k(r_{p,j}(s))),

  with c_j the slice weight of the action (1 under `Primitive`), so its survival is the product of
  the survivals of the terms and the first event of all terms is the event of the sum. Each factor
  balances the reversed ray on its own, max(0, x) - max(0, -x) = x, and the sum over k restores
  σ ∂_α V. The rate is at least that of the total, max(0, σ ∂_α V), since a rise of one term does not cancel
  against the fall of another; every term keeps its exact inversion in return.
- **`OpticalLattice`:** For paired (inversion-symmetric) beams V(r) = V_0 |Σ_b c_b e^{i k_b · r}|²
  has derivative ∂_α V = 2 V_0 Re(E* ∂_α E) bounded globally by
  |∂_α V| ≤ 2 |V_0| (Σ_b |c_b|) (Σ_b |c_b k_{b,α}|); for unpaired beams with real intensity
  V_0 Σ_b |c_b|² + 2 V_0 Σ_{a < b} Re(c_a* c_b e^{i(k_b - k_a)·r}), the same global bound
  applies (specifically 2 |V_0| (Σ_b |c_b|) (Σ_b |c_b k_{b,α}|) holds for all r since
  |Σ_b c_b e^{i k_b·r}| ≤ Σ_b |c_b| and |Σ_b i k_{b,α} c_b e^{i k_b·r}| ≤ Σ_b |c_b k_{b,α}|).
  Multiplying by τ yields a constant global rate bound M_ext per bead, and constant-rate
  Lewis-Shedler thinning against exact scalar `optical_lattice_deriv` produces exact,
  horizon-independent event distances.

### Remaining `Primitive` pair interactions

Continuing the numbered list of pair event-distance solvers under `Primitive()`:

4. **`LiebLinigerInteraction` (1D exact propagator):** In 1D, `link_geometry` represents the
   relative link on the torus by its midpoint m = (x + x′)/2 ∈ [-L/2, L/2] and difference
   D = Δ_p - Δ_q (with half-span d = |D|/2). Under translation of particle p along σ e_1,
   m(s) = wrap(m_0 + s, L) moves linearly with D fixed. By §18, with σ = 2 λ τ, κ = g/(4λ)
   and w = κ √σ, the pair action is u(x, x′) = ln(1 - E_0 √π w erfcx(z)) where
   z = w + (|x| + |x′|)/(2√σ), |x| + |x′| = 2 max(|m|, d), and
   E_0 = exp(-(m² - d²)/σ) on same-sign links (|m| > d) with E_0 = 1 on crossing links
   (|m| ≤ d). Hence E(m) = -u(m) is constant on m ∈ [-d, d], strictly increasing on
   m ∈ [-L/2, -d] (where both a = (m² - d²)/σ and z decrease toward contact), and strictly
   decreasing on m ∈ [d, L/2]. For s ≤ L/2, at most one non-wrapping segment of m(s) intersects
   [-L/2, -d]; on that single monotone piece, the exact root of E(s) - E(s_lo) = ΔE is found to
   machine precision by safeguarded Newton-bisection using the exact derivative of `erfcx`.
5. **`InverseSquarePropagator` (1D, 2D and 3D exact propagator):**
   - *1D:* By §19, the pair action u(x, x′) = ln(√(2π z) Ĩ_ν(z)) is finite only on the
     same-sign sector x x′ > 0 (hard wall at x = 0 or x′ = 0, i.e. |m| = d), with
     z = |x x′| / (4 λ τ) = (m² - d²) / (4 λ τ) and ν = √(1/4 + g/(2λ)). Because
     z ↦ √(2π z) Ĩ_ν(z) is strictly increasing for ν > 1/2, E(m) = -u(m) is strictly
     increasing on m ∈ [-L/2, -d), diverging to +∞ at the hard wall m = -d, and strictly
     decreasing on (d, L/2]. The single increasing segment on [-L/2, -d) is inverted by
     safeguarded Newton-bisection using `scaled_besseli_slope(ν, z)` (with exact fallback to
     the hard wall s_wall = -d - m_0 when the budget stays finite).
   - *2D and 3D:* `link_geometry` selects the end nearer the origin on the torus, switching when
     r² = r′² or when either coordinate wraps across ±L/2. For s ≤ L/2, this partitions [0, L/2]
     into at most six smooth sub-intervals independent of the horizon, with exact upward jump
     checks at any internal switching point where E(s⁺) > E(s⁻). On each smooth sub-interval
     [s_a, s_b], the relative displacement D = r′ - r is fixed so ρ_0 is independent of s and
     ∂_s u = ∂_s ln ρ_rel. By reflection positivity of the Trotter-decomposed heat kernel of
     the even repulsive potential V(r) = g/r² along axis α (convolution with the symmetric
     Gaussian preserves p(y) ≥ p(-y) for y ≥ 0, and V′(y) ≤ 0 for y > 0), every smooth piece
     splits by the zeros of x(s) and x′(s) into three regions:
     - Region I (x(s) ≤ 0 and x′(s) ≤ 0): E′(s) ≥ 0 strictly, inverted to machine precision on
       the unclipped bracket by safeguarded Newton-bisection;
     - Region III (x(s) ≥ 0 and x′(s) ≥ 0): E′(s) ≤ 0 strictly, generating zero events;
     - Region II (x(s) x′(s) < 0): exact ray derivatives ∂_s u are thinned with a rigorous
       exponent-free local upper bound M_local. Because u(x, t) = ρ_rel(x, y; t) solves
       ∂_t u = κ Δ_x u - (g/|x|²) u with κ = 2λ and 0 < u ≤ (2πσ)^{-d/2} exp(-d_min²/(4σ))
       on B̄(x_0, R) × [τ/2, τ] (where d_min = max(0, |x_0 - y| - R) and 0 < R < |x_0|),
       applying the local Souplet-Zhang (2006) parabolic gradient estimate to
       f = ln(M/u) ≥ 2 with cutoff ψ(x, t) = (1 - |x - x_0|²/R²)² (t - τ/2)/(τ/2) gives
       |∇_x ln ρ_rel| ≤ K(R, |x_0|) (C(R) + E(x_0, y; τ)) where
       K(R, r_lo) = 4/R + √(1/(2σ) + 6/R²) + (γ/2)^{1/3}/(r_lo - R) and
       C(R) = 2 + (d/2) ln 2 + (d² - d_min²)/(4σ). Applying the same estimate symmetrically to y
       gives |E′(t)| ≤ K_sum (C_eff + E(t)) on [s, s + Δs]; Gronwall's lemma then yields
       |E′(t)| ≤ exp(K_sum Δs) K_sum (C_eff + E(s)) with Δs ≤ ln(2)/K_sum. This bound depends
       only logarithmically on F = ρ/ρ_0 and never overflows at large spread = z(1 - c) or
       small τ. When spread < 3 and F > 10⁻³, it is combined with the Bessel-ratio
       Jacobi-Anger/Rayleigh bound (which decays as O(γ/r³) at large separation) by taking the
       smaller rate when both step sizes are comparable.
6. **`PrimitivePairInteraction{TabulatedPairPotential}`:** Each spline knot interval [r_k, r_{k+1}]
   of the cubic spline U(r) has a quadratic derivative U′(r) with at most two real roots inside
   [r_k, r_{k+1}], so U(r) is partitioned analytically into monotone radial sub-intervals on
   [r_min, R_eff] (R_eff = min(rmax, V.rmax)) plus the linear extrapolation on [0, r_min].
   Along a bead's chord x(s) = x_0 + s, every monotone sub-interval where E = τ U(r(s)) increases
   is visited in order of s and inverted directly by safeguarded Newton-bisection. For
   `CutoffMode.Hard`, upward jumps at entry/exit of R_eff are handled exactly as for
   `AzizPotential`.
7. **`EwaldCoulomb` and `EwaldDipolar`:** By §30, the pair potential separates linearly into a
   smooth periodic reciprocal-space sum and a finite-range real-space image sum:
   U_Ewald(r) = U_rec(r) + Σ_n U_real(r + n L), plus an exact hard-core sphere |r| ≤ r_core for
   `EwaldDipolar` (with r_core > 0; r_core = 0 is singular and refused under `Primitive`).
   Factorising each bead j into its reciprocal-space factor (key sub-index 0 under
   `splitmix_draw(seed, j)`) and its real-space lattice images n ∈ {-(n_max+1), ..., n_max+1}³
   (sub-indices ≥ 1) preserves exact global balance:
   - *Reciprocal space:* U_rec(r) = Σ_m w_m cos(k_m · r) has exact derivative
     ∂_α U_rec(r) = -Σ_m w_m k_{m,α} sin(k_m · r), globally bounded by
     K_max = Σ_m |w_m k_{m,α}| (precomputed once in `ec_context`). Constant-bound Lewis-Shedler
     thinning with rate bound τ K_max is exact and horizon-independent.
   - *Real space (`EwaldCoulomb`):* Each image contribution g erfc(α R) / R is strictly
     decreasing in R = |r + n L| on (0, r_cut] (for g > 0; strictly increasing for g < 0), with a
     discontinuity at R = r_cut. The entry/exit jump and the unique monotone chord interval are
     inverted exactly by safeguarded Newton-bisection.
   - *Real space (`EwaldDipolar`):* Inside each image sphere R ∈ (r_core, r_cut], the hard core
     gives an exact collision distance s_core (rounded defensively with `prevfloat` when positive
     to avoid 1-ulp inward rounding), boundary crossings at R = r_cut are tested for exact
     upward jumps, and the smooth interior is sampled by local-bound Lewis-Shedler thinning
     using the sharp gradient norm max_{n̂, R̂} |∇ v_n(R)| = D (P(R) - 3 Q(R)) (since P = R³ Dew
     and Q = R C satisfy P > 4 Q > 0, making |∇ v_n|² convex in (n̂·R̂)² ∈ [0, 1] with maximum at
     R̂ = ±n̂).

**Validated by** `test/moves/event_chain_external.jl`, `test/moves/event_chain_interactions.jl`
and `test/moves/event_chain_ewald.jl`
(bit-for-bit horizon independence, first-event survival against exact positive variation along
rays including pure Region II 2D/3D `InverseSquareInteraction` at small τ and real-space plus
hard-core `EwaldDipolarInteraction`, and exact finite-M stationarity with `EventChainDisplace`
dominating the chain for `HarmonicTrap` N = 1 and N = 2 including high-exchange multi-particle
cycles against exact analytic references, `StandingWaves` and `OpticalLattice` against exact
finite-M transfer matrices and `Displace`, `LiebLinigerInteraction` and 1D/2D
`InverseSquareInteraction` against exact `pair_reference`,
`PrimitivePairInteraction{TabulatedPairPotential}` under `Hard` and `ShiftedForce`,
`EwaldCoulombInteraction`, `EwaldDipolarInteraction`, and `InteractionSum` combinations
`contact + tabulated` and `Ewald Coulomb + harmonic`),
`test/moves/cell_path_pinned.jl` (the event chain is the same chain bit for bit on
the pinned cells, the scan and the cost decision, for both tables and a sum of two),
`test/moves/event_chain_horizon.jl` (the event of a pair is the same for every horizon beyond it, for
the tables, the primitive Aziz action, the harmonic links and a sum; the joint survival of the events
of one particle against two partners is the product of their survivals),
`test/gpu/event_chain_workgroup.jl` and `test/gpu/event_chain_workgroup_bulk.jl` (four lanes per chain
follow the chain of the host loop to rounding over a short horizon, including in `HarmonicTrap`,
and have its stationary averages over long runs), `test/moves/cell_path_stationarity.jl` (two bosons on a ring with the table of a compact bump on the
pinned cells, 16 chains with and 16 without spilled worldlines, against the exact finite-M energy and
exchange probability of a transfer matrix converged far below the errors), `test/moves/event_chain_table_boundary.jl` (first-event survival of
`pair_event_distance` against the exact survival, with the jumps at the entry and the exit,
for a repulsive and an attractive `PairPotentialPropagator`, `ContactPropagator`, and the
hard-cut `AzizPotential` on both sides of r_min and on a link that wraps with an event on both of its
pieces, and a sampled 2D well against the exact
finite-M mean square separation from the angular-momentum decomposition), `test/moves/event_chain.jl`
and `test/quality/inference.jl`: exact finite-M
stationarity with `EventChainDisplace` dominating the chain against `Displace` on 2D/3D
hard-core bosons (including superfluid exchange cycles `PermutationCycles` and
`WindingSuperfluidFraction`, and 3D `CellList` with `cache_pairs = false`), 2D
`ContactInteraction`, 3D bulk $^4\text{He}$ (`AzizPotential`, `CutoffMode.ShiftedForce`,
matching both `ThermodynamicEnergy` and `CentroidVirialEnergy`), `HarmonicInteraction`, and
`HardRodInteraction`, plus `check_invariants`, `state_io` round-trip, `Chains(HostLoop())`,
and JET inference checks.

---

## 28. Checkerboard spatial domain decomposition (`CheckerboardEx`)

**Goal.** Parallelise Metropolis updates *within* a single chain (or a small replica batch
$R = 1\text{--}16$) at ultra-large particle counts ($N = 10^3\text{--}65536$) on GPUs and
multicore CPUs while preserving exact finite-$M$ detailed balance (Anderson et al., CPC 184,
1524 (2013), arXiv:1211.1646; HOOMD-blue, arXiv:1509.04692).

**Spatial decomposition and $2^d$-coloring.** Consider a periodic cubic box $[-L/2, L/2)^d$
($d \in \{1, 2, 3\}$) with a short-range pair interaction of finite cutoff $r_{\mathrm{cut}}$
(exact zero beyond $r_{\mathrm{cut}}$ on a time slice: `NoInteraction`, `PrimitivePairInteraction`
with `rmax`, `ContactInteraction`, `PairPotentialInteraction`, or `ScaledInteraction` thereof)
under the `Primitive` action in the `Canonical` Z-sector. Partition each axis into an even number
$n_c \ge 4$ of equal-width cells of width $h = L / n_c > r_{\mathrm{cut}}$ and shift the cell
grid by a uniform random origin $\vec{\xi} \in [0, L)^d$ at the start of each sweep:

    c_α(x; ξ) = ⌊ mod(x_α + L/2 - ξ_α, L) / h ⌋ ∈ {0, 1, ..., n_c - 1}.

Partition the $n_c^d$ cells into $2^d$ disjoint colors by coordinate parity
$(c_1 \bmod 2, \dots, c_d \bmod 2)$. Because $n_c \ge 4$ is even, any two distinct cells of the
same color are separated along at least one periodic axis by at least one full cell width
$h > r_{\mathrm{cut}}$. Consequently, no two beads in distinct cells of the same color can
interact, and all $n_c^d / 2^d$ cells of a given color are updated concurrently with zero data
races. Moreover, because $n_c \ge 4$, the $3^d$ periodic neighboring cells of any cell are
strictly distinct.

**Non-adjacent imaginary-time slice grouping.** Under the `Primitive` action, updating bead
$(p, j)$ on slice $j$ couples only to adjacent slices $j - 1$ and $j + 1 \pmod M$ (via the two
kinetic springs and, for pair-product propagators, links $j - 1 \to j$ and $j \to j + 1$).
Partitioning $1, \dots, M$ into non-adjacent groups (two groups for even $M$: even slices then
odd slices; three groups for odd $M \ge 3$: even slices $2, 4, \dots, M - 1$, odd slices
$1, 3, \dots, M - 2$, and slice $M$) allows all slices in a group to be updated simultaneously
in a single kernel launch per color, multiplying GPU occupancy by $\lfloor M/2 \rfloor$ and
reducing launch count from $M \cdot 2^d$ to $2 \cdot 2^d$ per sweep for even $M$.

**Single-bead checkerboard update (exact detailed balance).** Within each active cell
$C = (c_1, \dots, c_d)$ on slice $j$, the owning work-item iterates deterministically over the
beads $(p, j)$ in $C$ using a counter-based Philox4x32-10 stream keyed by
`(key, cell, slice, sweep, chain)`. Let $a = r_{p_{\mathrm{prev}}, j-1}$ and
$b = r_{p_{\mathrm{next}}, j+1}$ be the adjacent beads along the worldline (fixed throughout the
slice group).

1. **Proposal:** Propose $x'$ from the exact 2-link torus Lévy bridge between $a$ and $b$,
   drawing each coordinate's winding image $k_\alpha$ with exact weight
   $\exp(-(\Delta_\alpha + k_\alpha L)^2 / (8\lambda\tau))$ and sampling
   $x'_\alpha = \mathrm{wrap}(a_\alpha + \tfrac{1}{2}(\Delta_\alpha + k_\alpha L) + \sqrt{\lambda\tau}\,z_\alpha, L)$,
   $z_\alpha \sim \mathcal{N}(0, 1)$. Its exact proposal density on the torus is

       T_bridge(x' | a, b) = ρ_0(a, x'; τ) ρ_0(x', b; τ) / ρ_0(a, b; 2τ).

2. **Symmetric cell-boundary rejection:** Evaluate $C' = \mathrm{cell}_\xi(x')$. If $C' \neq C$,
   reject immediately. Because $x \in C$ already, the indicator $\mathbb{1}[x' \in C]$ is
   strictly symmetric between $x \to x'$ and $x' \to x$.
3. **Metropolis-Hastings acceptance:** When $x' \in C$, evaluate the external potential change
   and the pair-action change against all $q \neq p$ in the $3^d$ neighboring cells of $C$ on
   slice $j$ (skipping any $q$ with both $|x - r_{q,j}| > r_{\mathrm{cut}}$ and
   $|x' - r_{q,j}| > r_{\mathrm{cut}}$, where the pair action is exact zero). Accept with

       A(x → x') = min(1, exp(-τ (V(x') - V(x)) + ΔU_pair(j - 1) + ΔU_pair(j))),

   evaluated in `Float64` without `@fastmath` (`-Inf` on hard-core overlap rejects outright).
   The free propagators $\rho_0(a, x'; \tau)\rho_0(x', b; \tau)$ cancel identically in the
   Hastings ratio:

       π(x) T_bridge(x' | a, b) 𝟙[x' ∈ C] A(x → x') = π(x') T_bridge(x | a, b) 𝟙[x ∈ C] A(x' → x).

**Whole-worldline checkerboard `Displace` (exact detailed balance).** To eliminate $O(M^2)$
center-of-mass slowing at large $M$, an optional whole-worldline checkerboard pass bins
worldlines by their center bead $r_{p, j_c}$ into an even grid $n_{c,\mathrm{wl}} \ge 4$ with
cell width $h_{\mathrm{wl}} > r_{\mathrm{cut}} + 2 R_{\max}$ (where
$R_{\max} = \max_q \mathrm{radius}[q]$). For each 1-cycle worldline (`next[p] == p`) in cell
$C$, a rigid shift $\delta \sim \mathrm{Uniform}([-\Delta, \Delta]^d)$ is proposed, rejected
immediately if $\mathrm{cell}_\xi(r_{p, j_c} + \delta) \neq C$, and otherwise accepted with
standard Metropolis probability over its $M$ beads against the $3^d$ neighboring cells. Because
rigid translations preserve every worldline's radius and permutation cycle, $R_{\max}$ and
$n_{c,\mathrm{wl}}$ are invariant across the entire pass, preserving exact detailed balance.
Reversing the color order on alternating sweeps and redrawing $\vec{\xi} \in [0, L)^d$ every
sweep ensures ergodicity across cell boundaries.

**Validated by** `test/moves/gpu_checkerboard.jl`: boundary validation (`ArgumentError`), exact
numerical agreement (`rtol = 1e-12`) between `CheckerboardEx(HostLoop())` and
`CheckerboardEx(KernelAbstractions.CPU())`, and exact finite-$M$ stationarity (energy and pair
correlation $g(r)$) against analytic `exact_energy_1` and serial `System` in 2D and 3D across
`ContactInteraction`, `HardCorePotential`, and bulk $^4\text{He}$ `AzizPotential`
(`CutoffMode.ShiftedForce`).

---

## 29. Checkerboard-parallel bosonic permutations and parallel observables (`CheckerboardEx`)

**Goal.** Extend `CheckerboardEx` (§28) from distinguishable Boltzmannons to full bosonic
superfluidity at ultra-large $N$ ($N = 10^3\text{--}32768$) by adding: (1) checkerboard-parallel
bosonic 2-particle permutation passes with exact finite-$M$ detailed balance, and (2) on-device
parallel $O(N M)$ evaluation of `WindingNumber`, `WindingSuperfluidFraction`,
`CentroidVirialEnergy`, and `PairCorrelation` $g(r)$.

### Checkerboard-parallel bosonic 2-particle permutations (`permute_sweeps`, `permute_slices`)

Fix a closing permutation window of $m \in \{1, \dots, \max(1, M - 1)\}$ links ending at slice
$1$ across the closing link $M \to 1$, starting at slice $j_0 = M - m + 1$. On a freshly shifted
$2^d$-color spatial grid with even $n_c \ge 4$, cell width $h = L / n_c > r_{\mathrm{cut}}$, and
uniform shift $\vec{\xi} \in [0, L)^d$, build the per-slice cell lists for slices $1 \dots M$.

For each cell $C$ of color $c \in \{0, \dots, 2^d - 1\}$, define the **eligible set**

    E(C) = { p ∈ {1, ..., N} : cell_ξ(r_{p, j}) = C for all j ∈ {j_0, j_0 + 1, ..., M} }.

When $m = 1$ ($j_0 = M$), $E(C)$ is simply the set of all particles whose slice-$M$ bead lies in
$C$. Let $k = |E(C)|$. If $k < 2$, cell $C$ performs no updates. Otherwise, the work-item owning
cell $C$ executes $k$ sequential pair-swap proposals driven by a register-only counter-based
Philox4x32-10 stream keyed by `(key, cell, pass, sweep, chain)`:

1. **Uniform pair selection:** Draw an ordered pair $(p, q)$ of distinct particles uniformly from
   $E(C)$ with probability $1 / (k(k - 1))$. Let $p' = \mathrm{next}[p]$ and
   $q' = \mathrm{next}[q]$ be their current slice-$1$ successors ($p \neq q \implies p' \neq q'$
   because $\mathrm{next}$ is a bijection on $\{1, \dots, N\}$). Set $a_p = r_{p, j_0}$,
   $a_q = r_{q, j_0}$, $b_p = r_{p', 1}$, and $b_q = r_{q', 1}$.
2. **Link swap and torus Lévy bridge proposal:** Propose swapping the closing links
   $\mathrm{next}'[p] = q'$, $\mathrm{next}'[q] = p'$ (and $\mathrm{prev}'[q'] = p$,
   $\mathrm{prev}'[p'] = q$). For $m \ge 2$, redraw the $m - 1$ interior beads
   $j \in \{j_0 + 1, \dots, M\}$ of $p$ from the exact $m$-link torus Lévy bridge
   $a_p \to b_q$ and of $q$ from $a_q \to b_p$:

       T_bridge(x'_p, x'_q | a_p, a_q, b_p, b_q) =
           [Π_{l=1}^m ρ_0(x'_{p,l-1}, x'_{p,l}; τ) / ρ_0(a_p, b_q; mτ)]
         × [Π_{l=1}^m ρ_0(x'_{q,l-1}, x'_{q,l}; τ) / ρ_0(a_q, b_p; mτ)].

   For $m = 1$, no beads move ($x'_p = x_p$, $x'_q = x_q$).
3. **Symmetric cell-boundary rejection:** For $m \ge 2$, if any proposed interior bead
   $x'_{p, j}$ or $x'_{q, j}$ ($j \in \{j_0 + 1, \dots, M\}$) satisfies
   $\mathrm{cell}_\xi(x') \neq C$, reject immediately. Because $p, q \in E(C)$ already have all
   their old beads on slices $j_0 \dots M$ in $C$, the indicator
   $\mathbb{1}[\text{all } x'_p, x'_q \in C]$ is strictly symmetric between $X \to X'$ and
   $X' \to X$, and the eligible set $E(C)$ (hence $k = |E(C)|$) is invariant under every
   accepted swap.
4. **Metropolis-Hastings acceptance:** When all proposed interior beads lie in $C$, accept with

       A(X → X') = min(1, exp(Δ ln ρ_0 - τ ΔV_int + ΔU_pair)),

   where all $2m$ single-link kinetic propagators cancel identically leaving

       Δ ln ρ_0 = ln ρ_0(a_p, b_q; mτ) + ln ρ_0(a_q, b_p; mτ)
                - ln ρ_0(a_p, b_p; mτ) - ln ρ_0(a_q, b_q; mτ),

   $\Delta V_{\mathrm{int}} = \sum_{j=j_0+1}^M [V(x'_{p,j}) - V(x_{p,j}) + V(x'_{q,j}) - V(x_{q,j})]$
   (zero for $m = 1$), and $\Delta U_{\mathrm{pair}}$ is the exact pair-action change against
   each other and against all $w \notin \{p, q\}$ in the $3^d$ neighboring cells of $C$ on each
   affected slice (zero identically for `NoInteraction` and for `PrimitivePairInteraction` at
   $m = 1$; for pair-product propagators, `beyond_table` guarantees zero contribution whenever
   the slice-$j$ separation exceeds $r_{\mathrm{cut}}$). Evaluated in `Float64` without
   `@fastmath`; `-Inf` on hard-core overlap rejects outright.

**Exact detailed balance and race freedom.** Because $T(X \to X') / T(X' \to X)$ has identical
pair-selection probability $1/(k(k - 1))$, identical cell-confinement indicator, and exact
cancellation of all $2m$ single-link kinetic propagators, detailed balance holds identically:

    π(X) T(X → X') A(X → X') = π(X') T(X' → X) A(X' → X).

Across distinct cells $C_1, C_2$ of the same color $c$: (i) every modified bead lies strictly in
its owning cell $C_i$, separated from $C_j$ ($i \neq j$) by at least $h > r_{\mathrm{cut}}$, so
no modified beads in distinct same-color cells interact and per-slice cell lists remain
invariant; (ii) the sets $E(C_i)$ are pairwise disjoint, and because $\mathrm{next}$ is a
bijection, the modified link entries `next[p]`, `next[q]`, `prev[next[p]]`, `prev[next[q]]` are
strictly disjoint across all cells, guaranteeing zero data races. Reversing the color order on
alternating sweeps and redrawing $\vec{\xi} \in [0, L)^d$ each pass ensures ergodicity across
cell boundaries and all permutation and winding sectors.

When `permute_slices = 0` (auto), `CheckerboardEx` selects the largest
$m \in \{1, \dots, \min(M - 1, 8)\}$ satisfying $\sqrt{2\lambda m \tau} \le 0.35 (L / n_c)$ (or
$1$ for $M = 1$), balancing multi-slice bridge acceptance against cell-confinement probability.

### On-device parallel observables in `CheckerboardEx`

All four large-$N$ observables run on-device in $O(N M)$ time without falling back to serial
1-work-item-per-chain loops:

- **`WindingNumber` and `WindingSuperfluidFraction` (`GlobalWinding`):** One work-item per
  `(chain, particle)` accumulates the $M$ minimum-image link displacements and maximum link
  reach along each axis in parallel (`R * N` threads), followed by a 64-lane workgroup reduction
  per chain. When `images_vanish` holds, the integer winding square is evaluated directly; for
  coarse links, lane 1 falls back to the exact image-moment convolution of §13–§14.
- **`CentroidVirialEnergy`:** Unwraps permutation cycles per chain to populate `o.delta` and the
  cycle kinetic term (§23), then evaluates external-potential and pair-virial contributions in
  parallel across all `(chain, slice, cell)` work-items using the per-slice checkerboard cell
  list (skipping pairs beyond $r_{\mathrm{cut}}$, where `pair_value_and_gradient` is exact zero),
  followed by a 64-lane workgroup reduction per chain.
- **`PairCorrelation` $g(r)$:** Launches `R * M * gr_tiles` workgroups of 64 lanes each; each
  workgroup scans a disjoint subset of cells on its `(chain, slice)` across neighbor cells within
  `k_span = floor(rmax * nc / L) + 1` (clamped to the full box when `2 * k_span + 1 >= nc` so
  every cell is visited at most once) with `q > p`, accumulating exact `Int32` bin counts in
  bank-conflict-free `@localmem Int32 (64, 64)` tiles with zero atomics, followed by a 64-lane
  workgroup reduction per chain into `o.profile`.

**Validated by** `test/moves/gpu_checkerboard.jl` and `benchmark/gpu_checkerboard_bosons_benchmark.jl`:
exact numerical agreement (`rtol = 1e-12`) across `HostLoop`, `KernelAbstractions.CPU()`, and
`CUDABackend()` for `m = 1` and `m = 3` permutations and all four parallel observables; exact
finite-$M$ bosonic superfluidity (`WindingSuperfluidFraction`, `WindingNumber`,
`PermutationCycles`, `ThermodynamicEnergy`, `CentroidVirialEnergy`, `PairCorrelation`) against
analytic `free_boson_winding` (2D ideal bosons) and `ThreadedEx` with `Permute` (2D interacting
`ContactInteraction` bosons and 3D bosonic $^4\text{He}$ `AzizPotential`).

---

## 30. Long-range 3D Ewald interactions (Coulomb and aligned dipoles)

In a three-dimensional cubic periodic box of side $L$, bare $1/r$ (Coulomb) and $1/r^3$ (dipolar)
interactions are conditionally convergent and cannot be truncated at $L/2$. Both are evaluated as
exact periodic pair potentials plus a constant per-particle self-energy (ADR 0115; implemented in
`src/ewald.jl`).

### 30.1 Three-dimensional Coulomb Ewald sum

For $N$ unit charges with coupling $g > 0$ in a uniform neutralizing background of density $-N/L^3$,
the total electrostatic energy on a time slice is

$$U_{\mathrm{Coulomb}} = \frac{g}{2}\sum_{\mathbf{n}\in\mathbb{Z}^3}' \sum_{p,q=1}^N \frac{\operatorname{erfc}(\alpha|\mathbf{r}_{pq}+\mathbf{n}L|)}{|\mathbf{r}_{pq}+\mathbf{n}L|} + \frac{g}{2}\frac{4\pi}{L^3}\sum_{\mathbf{k}\neq\mathbf{0}} \frac{e^{-k^2/(4\alpha^2)}}{k^2}\left|\sum_{p=1}^N e^{i\mathbf{k}\cdot\mathbf{r}_p}\right|^2 - g\frac{\alpha}{\sqrt{\pi}}N - \frac{g}{2}\frac{\pi}{\alpha^2 L^3}N^2,$$

where $\mathbf{k} = (2\pi/L)\mathbf{m}$ ($\mathbf{m}\in\mathbb{Z}^3\setminus\{\mathbf{0}\}$).
Expanding $\left|\sum_p e^{i\mathbf{k}\cdot\mathbf{r}_p}\right|^2 = N + 2\sum_{p<q}\cos(\mathbf{k}\cdot\mathbf{r}_{pq})$
and $N^2 = N + 2\sum_{p<q} 1$ separates the total energy identically into a periodic pair sum plus
a single-particle self-energy:

$$U_{\mathrm{Coulomb}} = \sum_{1 \le p < q \le N} V_{\mathrm{Ewald}}^{\mathrm{Coulomb}}(\mathbf{r}_p - \mathbf{r}_q) + N v_{\mathrm{self}}^{\mathrm{Coulomb}},$$

with

$$V_{\mathrm{Ewald}}^{\mathrm{Coulomb}}(\mathbf{r}) = g\left[\sum_{\mathbf{n}\in\mathbb{Z}^3}\frac{\operatorname{erfc}(\alpha|\mathbf{r}+\mathbf{n}L|)}{|\mathbf{r}+\mathbf{n}L|} + \frac{4\pi}{L^3}\sum_{\mathbf{k}\neq\mathbf{0}}\frac{e^{-k^2/(4\alpha^2)}}{k^2}\cos(\mathbf{k}\cdot\mathbf{r}) - \frac{\pi}{\alpha^2 L^3}\right],$$

$$v_{\mathrm{self}}^{\mathrm{Coulomb}} = \frac{g}{2}\left[\sum_{\mathbf{n}\neq\mathbf{0}}\frac{\operatorname{erfc}(\alpha|\mathbf{n}|L)}{|\mathbf{n}|L} + \frac{4\pi}{L^3}\sum_{\mathbf{k}\neq\mathbf{0}}\frac{e^{-k^2/(4\alpha^2)}}{k^2} - \frac{2\alpha}{\sqrt{\pi}} - \frac{\pi}{\alpha^2 L^3}\right] = \frac{g}{2}\frac{\xi_{\mathrm{SC}}}{L},$$

where $\xi_{\mathrm{SC}} \approx -2.83729747948062$ is the simple-cubic Wigner lattice Madelung
constant. By 3D Poisson summation, both $V_{\mathrm{Ewald}}^{\mathrm{Coulomb}}(\mathbf{r})$ and
$v_{\mathrm{self}}^{\mathrm{Coulomb}}$ are identically independent of the splitting parameter $\alpha$.
The gradient entering `CentroidVirialEnergy` is

$$\nabla V_{\mathrm{Ewald}}^{\mathrm{Coulomb}}(\mathbf{r}) = -g\sum_{\mathbf{n}\in\mathbb{Z}^3} B(\alpha, R_{\mathbf{n}})\,\mathbf{R}_{\mathbf{n}} - g\frac{4\pi}{L^3}\sum_{\mathbf{k}\neq\mathbf{0}}\frac{e^{-k^2/(4\alpha^2)}}{k^2}\sin(\mathbf{k}\cdot\mathbf{r})\,\mathbf{k},$$

where $\mathbf{R}_{\mathbf{n}} = \mathbf{r} + \mathbf{n}L$, $R_{\mathbf{n}} = |\mathbf{R}_{\mathbf{n}}|$,
and $B(\alpha, R) = \operatorname{erfc}(\alpha R)/R^3 + (2\alpha/\sqrt{\pi})e^{-\alpha^2 R^2}/R^2$.

### 30.2 Three-dimensional aligned dipolar Ewald sum

For aligned dipoles $\mathbf{d}_p = d\hat{\mathbf{n}}$ ($D = d^2 > 0$), the bare interaction is
$v_{\mathrm{dd}}(\mathbf{r}) = D[1 - 3(\hat{\mathbf{r}}\cdot\hat{\mathbf{n}})^2]/r^3 = -D(\hat{\mathbf{n}}\cdot\nabla)^2(1/r)$
for $r > 0$. Applying $-D(\hat{\mathbf{n}}\cdot\nabla)^2$ to the Coulomb Ewald decomposition and
including the spherical-shell (vacuum) boundary term $+4\pi D/(3L^3)$ yields

$$V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r}) = D\left[\sum_{\mathbf{n}\in\mathbb{Z}^3}\bigl(B(\alpha, R_{\mathbf{n}}) - (\hat{\mathbf{n}}\cdot\mathbf{R}_{\mathbf{n}})^2 C(\alpha, R_{\mathbf{n}})\bigr) + \frac{4\pi}{L^3}\sum_{\mathbf{k}\neq\mathbf{0}}\frac{(\mathbf{k}\cdot\hat{\mathbf{n}})^2}{k^2}e^{-k^2/(4\alpha^2)}\cos(\mathbf{k}\cdot\mathbf{r}) + \frac{4\pi}{3L^3}\right],$$

where $C(\alpha, R) = -B'(\alpha, R)/R = 3\operatorname{erfc}(\alpha R)/R^5 + (2\alpha/\sqrt{\pi})(2\alpha^2 + 3/R^2)e^{-\alpha^2 R^2}/R^2$.
With spherical-shell boundary conditions:
1. $V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r}; \hat{x}) + V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r}; \hat{y}) + V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r}; \hat{z}) = 0$ identically for all $\mathbf{r}$ (traceless dipole tensor);
2. $\int_{[-L/2,L/2]^3} V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r})\,d^3r = 0$;
3. the per-particle self-energy $v_{\mathrm{self}}^{\mathrm{Dipole}} = \frac{D}{2}\lim_{\mathbf{r}\to\mathbf{0}}[V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r})/D - v_{\mathrm{dd}}(\mathbf{r})/D] = 0$ identically in a cubic box (cancelling the $-\frac{2\alpha^3}{3\sqrt{\pi}}D$ Gaussian self-term against the lattice and spherical surface sums).

The spatial gradient is

$$\nabla V_{\mathrm{Ewald}}^{\mathrm{Dipole}}(\mathbf{r}) = D\sum_{\mathbf{n}\in\mathbb{Z}^3}\Bigl[\bigl((\hat{\mathbf{n}}\cdot\mathbf{R}_{\mathbf{n}})^2 D_{\mathrm{ew}}(\alpha, R_{\mathbf{n}}) - C(\alpha, R_{\mathbf{n}})\bigr)\mathbf{R}_{\mathbf{n}} - 2(\hat{\mathbf{n}}\cdot\mathbf{R}_{\mathbf{n}})C(\alpha, R_{\mathbf{n}})\hat{\mathbf{n}}\Bigr] - D\frac{4\pi}{L^3}\sum_{\mathbf{k}\neq\mathbf{0}}\frac{(\mathbf{k}\cdot\hat{\mathbf{n}})^2}{k^2}e^{-k^2/(4\alpha^2)}\sin(\mathbf{k}\cdot\mathbf{r})\,\mathbf{k},$$

with $D_{\mathrm{ew}}(\alpha, R) = -C'(\alpha, R)/R = 15\operatorname{erfc}(\alpha R)/R^7 + (2\alpha/\sqrt{\pi})(15/R^6 + 10\alpha^2/R^4 + 4\alpha^4/R^2)e^{-\alpha^2 R^2}$.

### 30.3 Self-energy in `GrandCanonical` and `CentroidVirialEnergy`

Adding `interaction_self_energy(U)` to `bead_potential(s, x)` assigns $v_{\mathrm{self}}$ to every
present bead on every slice. In `Canonical` runs, $v_{\mathrm{self}}$ cancels in fixed-$N$ move
acceptance ratios and adds $N v_{\mathrm{self}}$ to `ThermodynamicEnergy` and `CentroidVirialEnergy`.
In `GrandCanonical` runs, inserting or removing a worldline of $M$ beads shifts the log-weight by
$\mp\beta v_{\mathrm{self}}$, reproducing the exact grand-canonical weight $e^{\beta(\mu - v_{\mathrm{self}})N}$
for $N \in \{0, 1\}$.

**Validated by** `test/system/ewald.jl`: simple-cubic Wigner Madelung constant $\xi_{\mathrm{SC}}$
and NaCl Madelung constant $\alpha_{\mathrm{NaCl}}$ to $< 10^{-11}$; $\alpha$-invariance across
$\alpha L \in [1.5, 4.5]$ to $< 10^{-11}$; exact dipolar traceless tensor identity
$E(\hat{x}) + E(\hat{y}) + E(\hat{z}) = 0$ to $< 10^{-12}$ and direct spherical-shell lattice sum;
finite-$M$ PIMC agreement between `ThermodynamicEnergy` and `CentroidVirialEnergy` (Coulomb) and
between `canonical_moves` and `worm_moves` (hard-core dipolar); and exact analytic `GrandCanonical`
occupancy $\langle N \rangle$ and energy $\langle E \rangle$ for $N \in \{0, 1\}$.

---

### 30.4 Virial of the periodic sum (`VirialEnergy`)

`VirialEnergy` (§9) scales every bead about the origin at fixed cell, $\mathbf r_{p,j} \to (1 + \epsilon)\mathbf r_{p,j}$. In a confining trap whose cloud stays away from the box faces the
minimum-image separation of a pair is the plain difference, scaled by $1 + \epsilon$, and the pair term of the periodic sum $V_{\text{per}}(\mathbf r)$ changes at first order by
$\epsilon\,\mathbf r\cdot\nabla V_{\text{per}}(\mathbf r)$. The cell, the cutoff $r_{\text{cut}}$ of the real-space sum, the reciprocal vectors, the self-energy $v_{\text{self}}(L)$ and the
neutralising background depend on $L$ alone and do not change. With the vector gradient $\nabla V_{\text{per}}$ of §30.1 and §30.2 the pair term of the virial is
$$V_{\text{per}}(\mathbf r) + \tfrac12\,\mathbf r\cdot\nabla V_{\text{per}}(\mathbf r),$$
the same bead term as the centroid virial with $\delta\mathbf R_{p} - \delta\mathbf R_q$ replaced by $\mathbf r_{pq}$ (§9.1), weighted by $c_j$ under `Chin`. For `EwaldDipolarInteraction` with `rcore > 0` the weight jumps at the core and the surface term of §18.1 applies, so `has_virial` is false there.

### 30.5 Hessian tensor of the periodic sums (`pair_hessian_vec`)

The virial estimators under the fourth-order actions contract the Hessian tensor $\partial_a\partial_b V_{\text{per}}$ with two vectors (§17). It is the derivative of the gradients of §30.1 and §30.2, term by term over the same images (the real-space cutoff $r_{\text{cut}}$) and the same reciprocal vectors, so that it is the exact derivative of the truncated gradient. With $B_0 = \operatorname{erfc}(\alpha R)/R$ and $B_{l+1} = -B_l'(R)/R$, the functions $B = B_1$, $C = B_2$, $D_{\mathrm{ew}} = B_3$ of §30.1 and §30.2 and the next one obey
$$B_l(R) = \frac{(2l - 1)\,B_{l-1}(R) + (2\alpha^2)^l\,e^{-\alpha^2R^2}/(\alpha\sqrt\pi)}{R^2}, \qquad E = B_4 = \frac{7 D_{\mathrm{ew}}}{R^2} + \frac{16\alpha^7}{\sqrt\pi}\frac{e^{-\alpha^2R^2}}{R^2}.$$
Since $\partial_a B_l = -B_{l+1} R_a$, an image $\mathbf R = \mathbf r + \mathbf nL$ adds to the Coulomb tensor $g\,(C R_a R_b - B\,\delta_{ab})$, and with $\rho = \hat{\mathbf n}\cdot\mathbf R$ to the dipolar tensor
$$D\big[(\rho^2 D_{\mathrm{ew}} - C)\,\delta_{ab} + (D_{\mathrm{ew}} - \rho^2 E)\,R_aR_b + 2\rho D_{\mathrm{ew}}\,(\hat n_a R_b + R_a \hat n_b) - 2C\,\hat n_a\hat n_b\big],$$
the derivative of $\partial_b[B - \rho^2 C] = (\rho^2 D_{\mathrm{ew}} - C)R_b - 2\rho C\,\hat n_b$. A reciprocal vector of weight $w_{\mathbf k}$ adds $-w_{\mathbf k}\cos(\mathbf k\cdot\mathbf r)\,k_ak_b$. The tensor is even in $\mathbf r$. For `EwaldDipolarInteraction` with `rcore > 0` the force jumps at the core and the tensor carries a surface delta there, so `has_vector_hessian` is false. **Validated by** `test/system/ewald.jl` against fourth-order central differences of the gradient to $10^{-8}$ of the largest component, inside the cell and near its faces, and by the virial estimators against `log_weight` in the derivative matrix (§34).

## 31. Density imaginary-time correlation function (`DensityITCF`)

In a $d$-dimensional periodic box of side $L$ at inverse temperature $\beta = M \tau$, the Fourier density operator at reciprocal-lattice wavevector $\mathbf{q} = \frac{2\pi}{L}\mathbf{n}$ ($\mathbf{n} \in \mathbb{Z}^d$) is
$$\hat{\rho}_{\mathbf{q}} = \sum_{p=1}^{N} e^{-i \mathbf{q} \cdot \hat{\mathbf{r}}_p}.$$
The density imaginary-time correlation function (ITCF) is defined as
$$F(\mathbf{q}, t) = \frac{1}{\langle N \rangle} \left\langle \hat{\rho}_{\mathbf{q}}(t) \, \hat{\rho}_{-\mathbf{q}}(0) \right\rangle, \qquad \hat{\rho}_{\mathbf{q}}(t) = e^{t \hat{H}} \hat{\rho}_{\mathbf{q}} e^{-t \hat{H}}, \qquad t \in [0, \beta].$$
It is the two-sided Laplace transform of the dynamic structure factor $S(\mathbf{q}, \omega)$:
$$F(\mathbf{q}, t) = \int_{-\infty}^{\infty} e^{-t \omega} S(\mathbf{q}, \omega)\, d\omega.$$

### Discrete-time estimator, symmetry, and ratio normalisation

Because $\hat{\rho}_{\mathbf{q}}$ is diagonal in the coordinate basis, its expectation value at discrete imaginary-time lags $t = k\tau$ ($k = 0, 1, \dots, M - 1$) is measured directly in the closed ($Z$) sector from the per-slice Fourier density modes
$$\rho_j(\mathbf{q}) = \sum_{p=1}^{N} e^{-i \mathbf{q} \cdot \mathbf{r}_{p, j}}, \qquad j = 1, \dots, M.$$
Under `TakahashiImada`, bead coordinates are read at the shifted positions $\tilde{\mathbf{r}}_{p, j} = \mathbf{r}_{p, j} + \frac{\tau^2 \lambda}{6}\nabla V(\mathbf{r}_{p, j})$ via `observed_slice`.

Averaging over all $M$ starting slices $j$ exploits imaginary-time translation invariance:
$$A_k(\mathbf{q}) = \sum_{j=1}^{M} \operatorname{Re}\!\left[\rho_j(\mathbf{q}) \, \rho^*_{(j + k - 1) \bmod M + 1}(\mathbf{q})\right].$$
Since $\operatorname{Re}[\rho_j(\mathbf{q}) \rho^*_{j+k}(\mathbf{q})] = \operatorname{Re}[\rho_{j+k}(\mathbf{q}) \rho^*_j(\mathbf{q})]$, substituting $j' = (j + k - 1) \bmod M + 1$ shows that $A_{M - k}(\mathbf{q}) = A_k(\mathbf{q})$ holds identically sample by sample, reflecting $F(\mathbf{q}, \beta - t) = F(\mathbf{q}, t)$. Only the $\lfloor M/2 \rfloor + 1$ non-redundant lags $k = 0, 1, \dots, \lfloor M/2 \rfloor$ are stored.

For `MomentumShells`, $A_k(\mathbf{q})$ is averaged over all equivalent wavevectors in each shell of equal $|\mathbf{n}|$ (dividing by the shell multiplicity); for `MomentumGrid`, each wavevector in the cube $|n_a| \le n_{\max}$ is kept separately. Every point $(i, k)$ shares the single denominator $M N$ in `HistogramAccumulator`:
$$F(\mathbf{q}_i, k\tau) = \frac{\left\langle \frac{1}{\mathrm{mult}_i} \sum_{\mathbf{q} \in i} A_k(\mathbf{q}) \right\rangle}{\langle M N \rangle}.$$
In `Canonical` ($N$ fixed) this equals $\frac{1}{N M \cdot \mathrm{mult}_i} \sum_{\mathbf{q} \in i} \langle A_k(\mathbf{q}) \rangle$; in `GrandCanonical` ($N$ fluctuating, including $N = 0$ samples which add zero to both numerator and denominator) it gives the exact grand-canonical ratio $\frac{1}{\langle N \rangle} \langle \hat{\rho}_{\mathbf{q}}(k\tau) \hat{\rho}_{-\mathbf{q}}(0) \rangle$ with batch-means delta-method errors.

### Exact properties

1. **Static structure factor:** At $k = 0$ ($t = 0$), $F(\mathbf{q}, 0) = S(\mathbf{q}) = \frac{1}{\langle N \rangle} \langle |\hat{\rho}_{\mathbf{q}}|^2 \rangle$.
2. **Zero-momentum mode:** Since $\rho_j(\mathbf{0}) = N$, $F(\mathbf{0}, k\tau) = \langle N^2 \rangle / \langle N \rangle$ independently of $k$ (equal to $N$ in `Canonical`).
3. **$f$-sum rule:** Differentiating $F(\mathbf{q}, t)$ at $t = 0^+$ yields $-\partial_t F(\mathbf{q}, t)\big|_{t=0^+} = \frac{1}{2\langle N \rangle} \langle [\hat{\rho}_{\mathbf{q}}, [\hat{H}, \hat{\rho}_{-\mathbf{q}}]] \rangle = \lambda q^2$ for any velocity-independent potential. By convexity of $F(\mathbf{q}, t)$, the discrete-time finite-difference slope satisfies $-\frac{F(\mathbf{q}, \tau) - F(\mathbf{q}, 0)}{\tau} \le \lambda q^2$, approaching $\lambda q^2$ as $\tau \to 0$.

### Chin action: operator similarity shift at all lags

Under the `Chin(; α)` factorisation (§23), one full fourth-order step of duration $\varepsilon = 2\tau$ is
$$G(\varepsilon) = e^{-\varepsilon P} e^{-\varepsilon T/2} e^{-\varepsilon R} e^{-\varepsilon T/2} e^{-\varepsilon P} = e^{-2\tau \hat H} + O(\tau^5),$$
with $P = \frac{1}{6} V + \varepsilon^2 g_1 C_2$, $R = \frac{2}{3} V + \varepsilon^2 g_2 C_2$, $g_1 = \alpha / 144$, $g_2 = (1 - \alpha) / 72$, and $C_2 = [V, [T, V]] = 2\lambda \sum_p |\mathbf F_p|^2$. Gluing $M/2$ steps on a closed ring puts the odd slices $j = 1, 3, \dots, M - 1$ at the boundaries between full steps (where adjacent $e^{-\varepsilon P}$ factors merge into $e^{-2\varepsilon P} = e^{-\tau U_{\mathrm{odd}}}$) and the even slices $j = 2, 4, \dots, M$ at the step midpoints ($e^{-\varepsilon R} = e^{-\tau U_{\mathrm{even}}}$).

The single-time estimator `observed_slice` (§23) differentiates $\ln Z$ with respect to a source added to $V$, giving shifts $(2 d_j / c_j)\tau^2\lambda\mathbf F$ that depend on $\alpha$ and rely on the weights $c_j$ cancelling odd and even errors under the trace; at odd lags, where every pair joins one odd slice and one even slice, that cancellation fails and leaves an $O(\tau^2)$ error proportional to $\alpha$ (ADR 0133).

For two-time correlators, every slice is instead brought to $O(\tau^4)$ individually by the operator similarity transform of the half step:

1. **Odd slices ($j$ odd):** $P$ is a function of positions alone, so it commutes with any diagonal operator $A(\mathbf R)$. Hence $e^{-\varepsilon P} A(\mathbf R) e^{-\varepsilon P} = A(\mathbf R) e^{-2\varepsilon P}$, and inserting the **unshifted** operator $A(\mathbf R_j)$ sits directly between fourth-order propagators $G(\varepsilon) = e^{-2\tau\hat H} + O(\tau^5)$, with error $O(\tau^4)$ for every $\alpha \in [0, 1]$.
2. **Even slices ($j$ even):** Split the full step at its midpoint as $G(\varepsilon) = G_{\mathrm{left}} G_{\mathrm{right}}$ with $G_{\mathrm{right}} = e^{-\varepsilon R/2} e^{-\varepsilon T/2} e^{-\varepsilon P}$ and $G_{\mathrm{left}} = G_{\mathrm{right}}^\dagger$. Write $G_{\mathrm{right}} = e^{K} e^{-\tau \hat H}$ and $G_{\mathrm{left}} = e^{-\tau \hat H} e^{K^\dagger}$. Expanding by Baker-Campbell-Hausdorff with $-\varepsilon R/2 = -\frac{2}{3}\tau V + O(\tau^3)$ and $-\varepsilon P = -\frac{1}{3}\tau V + O(\tau^3)$ gives
   $$K = K_2 + K_3 + O(\tau^4), \qquad K_2 = \frac{\tau^2}{6}[V, T].$$
   Since $T$ and $V$ are real symmetric, $K_2$ is anti-Hermitian ($K_2^\dagger = -K_2$), whereas every order-$\tau^3$ nested commutator and force term in $K_3$ is Hermitian ($K_3^\dagger = +K_3$). Because $G_{\mathrm{left}} G_{\mathrm{right}} = e^{-\tau\hat H} e^{K^\dagger} e^K e^{-\tau\hat H} = e^{-2\tau\hat H + O(\tau^5)}$, we have $K^\dagger + K = 2 K_3 + O(\tau^4) = O(\tau^5)$, so $K_3 \equiv 0$ identically for every $\alpha \in [0, 1]$. Therefore $G_{\mathrm{left}} \tilde A \, G_{\mathrm{right}} = e^{-\tau\hat H} A \, e^{-\tau\hat H} + O(\tau^4)$ when
   $$\tilde A = e^K A e^{-K} = A + [K_2, A] + O(\tau^4) = A + \frac{\tau^2}{6}[[V, T], A] + O(\tau^4).$$
   With $T = -\lambda \sum_p \nabla_p^2$ and total force $\mathbf F_p = \nabla_p V_{\mathrm{tot}}$, applying $[[V_{\mathrm{tot}}, T], A]$ to a test function cancels the $\nabla_p^2 V_{\mathrm{tot}}$ and $\nabla_p^2 A$ terms identically, leaving the pure multiplication operator
   $$[[V_{\mathrm{tot}}, T], A] = 2\lambda \sum_{p=1}^N \mathbf F_p \cdot \nabla_p A.$$
   Thus, for any smooth position observable $A$ (in particular $\hat\rho_{\mathbf q} = \sum_p e^{-i\mathbf q \cdot \mathbf r_p}$),
   $$\tilde A(\mathbf R) = A(\mathbf R) + \frac{\tau^2\lambda}{3} \sum_{p=1}^N \mathbf F_p \cdot \nabla_p A(\mathbf R) + O(\tau^4) = A\!\left(\mathbf R + \frac{\tau^2\lambda}{3}\mathbf F\right) + O(\tau^4).$$
   With an exact pair propagator $U_{\mathrm{pair}}$, $[V, U_{\mathrm{pair}}] = 0$, so $[V, T + U_{\mathrm{pair}}] = [V, T]$ and $\mathbf F_p = \nabla V(\mathbf r_p)$.

Reading odd slices unshifted and even slices at $\tilde{\mathbf r}_{p, j} = \mathbf r_{p, j} + \frac{\tau^2\lambda}{3}\mathbf F_{p, j}$ (wrapped into the box), with uniform slice weights in $A_k(\mathbf q) = \sum_{j=1}^M \operatorname{Re}[\rho_j(\mathbf q)\rho^*_{j+k}(\mathbf q)]$, preserves sample-by-sample $A_{M-k}(\mathbf q) = A_k(\mathbf q)$ symmetry and gives $O(\tau^4)$ accuracy at every lag $k = 0, 1, \dots, \lfloor M/2 \rfloor$ (both even and odd) for every $\alpha \in [0, 1]$ (ADR 0155). At $\alpha = 0$ the shifts $(0, \frac{1}{3}\tau^2\lambda\mathbf F)$ coincide with `observed_slice`.

### Exact finite-$M$ analytical references on a $d$-torus

Because the free-particle torus propagator $\rho_0(\mathbf{r}, \mathbf{r}'; \tau)$ is exact for any finite Trotter step $\tau = \beta/M$, the discrete-time path integral reproduces the exact continuum ITCF for non-interacting particles at every $M$.

1. **Single free particle / $N$ distinguishable Boltzmannons:** In the plane-wave basis $|\mathbf{k}\rangle$ with $\mathbf{k} = \frac{2\pi}{L}\mathbf{n}$ and $E_{\mathbf{k}} = \lambda |\mathbf{k}|^2$, $\hat{\rho}_{-\mathbf{q}}|\mathbf{k}\rangle = |\mathbf{k} + \mathbf{q}\rangle$. For $s \in [0, \beta_{\mathrm{eff}}]$:
   $$F_1(\mathbf{q}, s; \beta_{\mathrm{eff}}) = \frac{\sum_{\mathbf{k}} e^{-(\beta_{\mathrm{eff}} - s) E_{\mathbf{k}} - s E_{\mathbf{k} + \mathbf{q}}}}{\sum_{\mathbf{k}} e^{-\beta_{\mathrm{eff}} E_{\mathbf{k}}}} = \prod_{a=1}^{d} \frac{\sum_{n \in \mathbb{Z}} e^{-(\beta_{\mathrm{eff}} - s) \lambda k_n^2 - s \lambda (k_n + q_a)^2}}{\sum_{n \in \mathbb{Z}} e^{-\beta_{\mathrm{eff}} \lambda k_n^2}}, \qquad k_n = \frac{2\pi n}{L}.$$
   For $N$ distinguishable non-interacting particles, cross terms $p \ne p'$ vanish for $\mathbf{q} \ne \mathbf{0}$ by translation invariance, so $F_{\mathrm{Boltz}}(\mathbf{q} \ne \mathbf{0}, t) = F_1(\mathbf{q}, t; \beta)$ and $F_{\mathrm{Boltz}}(\mathbf{q} \ne \mathbf{0}, 0) = 1$.

2. **Canonical $N$ ideal bosons:** In the permutation-cycle representation, beads on different cycles are independent and contribute zero for $\mathbf{q} \ne \mathbf{0}$. A cycle of length $\ell$ forms a single closed loop of inverse temperature $\ell\beta$ containing $\ell$ particles at imaginary times $r\beta$ ($r = 0, \dots, \ell - 1$). Summing over all $\ell^2$ particle pairs within a cycle of length $\ell$ and weighting by the canonical cycle-length distribution $\langle c_\ell \rangle = \frac{Z_1(\ell\beta) Z_{N-\ell}(\beta)}{\ell Z_N(\beta)}$ (with $Z_N(\beta)$ from Landsberg recursion) gives, for $\mathbf{q} \ne \mathbf{0}$:
   $$F_N(\mathbf{q}, t) = \frac{1}{N Z_N(\beta)} \sum_{\ell=1}^{N} Z_{N-\ell}(\beta) Z_1(\ell\beta) \sum_{r=0}^{\ell - 1} F_1(\mathbf{q}, r\beta + t; \ell\beta),$$
   with $F_N(\mathbf{q} \ne \mathbf{0}, 0) = S(\mathbf{q}) > 1$ (bosonic bunching).

3. **Grand-canonical ideal bosons (with capacity $C$):** Weighting canonical sectors by $W_N = e^{\beta \mu N} Z_N(\beta)$ gives
   $$F_{\mathrm{GC}, C}(\mathbf{q}, t) = \frac{\sum_{N=1}^{C} W_N \, N \, F_N(\mathbf{q}, t)}{\sum_{N=1}^{C} W_N \, N},$$
   which as $C \to \infty$ (for $\mu < 0$) sums identically to the Fock-space contraction formula $F_{\mathrm{GC}}(\mathbf{q} \ne \mathbf{0}, t) = \frac{1}{\langle N \rangle} \sum_{\mathbf{k}} e^{-t(E_{\mathbf{k} + \mathbf{q}} - E_{\mathbf{k}})} \bar{n}_{\mathbf{k}}(1 + \bar{n}_{\mathbf{k} + \mathbf{q}})$ with $\bar{n}_{\mathbf{k}} = (e^{\beta(E_{\mathbf{k}} - \mu)} - 1)^{-1}$.

**Validated by** `test/observables/density_itcf.jl`: exact finite-$M$ statistical agreement for 1D/2D/3D free Boltzmannons, 1D/2D/3D canonical ideal bosons (`MomentumShells` and `MomentumGrid`), grand-canonical worm ideal bosons, zero-allocation `observe!`, state I/O round-trip, and bit-level (`rtol = 1e-12`) agreement between `HostLoop()` and `KernelEx(CPU())` on interacting 2D `ContactInteraction` bosons.

## 32. Static structure factor (`StructureFactor`)

**Definition.** On one time slice of a configuration of N particles at positions rᵢ, the density
mode at the wavevector q = 2πn/L of the torus, n an integer vector, is ρ_q = Σᵢ e^{iq·rᵢ}.
The static structure factor and its connected part are

    S(q) = ⟨|ρ_q|²⟩/⟨N⟩ ,    S_c(q) = (⟨|ρ_q|²⟩ - |⟨ρ_q⟩|²)/⟨N⟩ ,

with the averages over the ensemble and over the M slices of the path. Every slice has the
distribution of the equal-time density operator, e^{-βH} read at one imaginary time, which a
cyclic shift of the beads maps onto any other, so the slice average has the expectation of one
slice and a smaller variance. In momentum space ρ_q = Σ_k a†_{k+q} a_k and S(q) is the Fourier transform of the
pair correlation: ⟨|ρ_q|²⟩ = ⟨N⟩ + ∫∫ ρ₂(r, r′) e^{iq·(r - r′)}. At q = 0, ρ_0 = N, so S(0) = ⟨N²⟩/⟨N⟩ and
S_c(0) = (⟨N²⟩ - ⟨N⟩²)/⟨N⟩, which is zero at fixed N and equals ⟨N⟩ κ_T/(βV) in the
grand-canonical ensemble (§12.8). In a state that keeps the translations
of the box, ⟨ρ_q⟩ = 0 for q ≠ 0 and S_c = S; in a lattice or a trap ⟨ρ_q⟩ is the Fourier
component of the density and S_c removes its Bragg peaks.

**Ratio of averages.** As in §12.9, the denominator depends on N, so the estimate is the ratio
of the two ensemble averages, not the average of the per-sample ratios. In the
grand-canonical ensemble a configuration then counts with its number of particles. At fixed N
the two agree. S_c is a function of four means, ⟨|ρ_q|²⟩, ⟨Re ρ_q⟩, ⟨Im ρ_q⟩ and ⟨N⟩, and the histogram of the observable (§16) holds them as ratios of block
sums, so the value and its error are the delete-one-block jackknife of that function. The
shell mean of S_c averages the function of the vectors of the shell, each with its own
⟨ρ_q⟩, as |⟨ρ_q⟩|² of the shell mean would not be the mean of the |⟨ρ_q⟩|².

**Cost.** For each slice the factors e^{2πi m x_a/L}, m = -nmax..nmax, of every coordinate
and particle are formed by powers of one exponential, as for the plane waves of the Green's
function (§12.7), and ρ_q is the sum over the particles of the product of the d factors of
the vector n: O(N d) per vector and slice, O(N M) per vector and sample, with no allocation. Since ρ_{-q} = conj(ρ_q) bit for bit, the vectors of a set that holds n and -n sum one of the two.
The plane waves have the period L of the box, so no image of a position needs choosing. Under
`TakahashiImada` the beads are read at the shifted positions of `Density`.

**Finite-M exactness.** The sampled weight of a slice is the weight of the path, and the
average of any function of one slice over it is exact at finite M whenever the weight is,
whatever M. This holds for the references of the tests:

- Ideal bosons: free links are sampled exactly, so the distribution of a slice is that of the
  density matrix of the ideal gas, and with the cycle expansion of §11 only the occupation
  numbers enter. For q ≠ 0, ⟨|ρ_q|²⟩ = N + Σ_k ⟨n_k n_{k+q}⟩ for a number state, since
  a†_{k+q} a_k a†_{k′-q} a_{k′} has diagonal part n_k n_{k+q} for k′ = k + q and n_{k+q} from the commutator.
  In the canonical ensemble of n particles the probability that the modes k and k′ hold at
  least m and m′ is x_k^m x_{k′}^{m′} Z_{n-m-m′}/Z_n with x_k = e^{-βλ(2πk/L)²} and Z_n the
  partition function of §11 (the generating function Π_k (1 - z x_k)^{-1} with z^m x_k^m the
  weight of m particles raised from the vacuum into k), so that
  n_k n_{k′} = Σ_{m,m′≥1} 1[n_k ≥ m] 1[n_{k′} ≥ m′] gives
  Σ_k ⟨n_k n_{k+q}⟩ = Σ_k Σ_{m,m′≥1} x_k^m x_{k+q}^{m′} Z_{n-m-m′}/Z_n, with Z_j = 0 for j < 0.
  In the grand-canonical ensemble restricted to N ≤ capacity the averages weigh the numbers n
  with P(n) ∝ e^{βμn} Z_n, as in §12.9, and S = Σₙ P(n) ⟨|ρ_q|²⟩ₙ/Σₙ P(n) n.
- One particle: |ρ_q|² = 1, so S = 1 exactly, and S_c = 1 - |⟨e^{iq·r}⟩|² with the bead density
  of the transfer matrix of the test helpers.
- Two hard points on a ring (the Tonks gas at N = 2): the exact pair propagator of §18 makes the
  slice distribution that of the continuum. With x = x₁ - x₂ ∈ (0, L) the eigenstates are
  e^{iKX} sin(πjx/L), K = 2πn/L, n + j + 1 even for bosons (`hard_rod_pair`), and
  |ρ_q|² = 2 + 2 cos(qx) depends on x alone. In the state j, ⟨cos(2πmx/L)⟩ = -δ_{jm}/2 for
  m ≥ 1, so S(2πm/L) = 1 - P(j = m)/2 with P(j) the thermal probability of the relative
  quantum number. Two hard points exchange without crossing, both advancing by about L/2,
  so the chain needs a permutation move: with only `Displace` and `Reshape` it stays in the
  sector of zero winding, whose statistics are the distinguishable ones (every n in the
  sum), which differ from the bosonic ones by 0.006 at the first two shells at β = 1, L = 3.

For more than two hard points, the continuum S(q) of free fermions at finite temperature is
not the finite-M value of the sampled weight, which contains the product of pair propagators:
no test uses it.

**Validated by** `test/observables/structure_factor.jl`: one particle in a periodic well, ideal
bosons canonical (N = 2, 3) and grand-canonical (μ = 0, -1, capacity 4), and two hard points,
each against the references above.

## 33. Exact finite-$M$ parameter derivatives

For a closed path-integral configuration $X$ with unnormalised weight
$W(X; \theta) = \exp(-S(X; \theta))$ and partition function $Z(\theta) = \sum_X W(X; \theta)$
(or grand-canonical $\Xi(\theta)$ with $-\beta \mu N$ in $S$), define the score function
$$D_\theta(X) = \frac{\partial S(X; \theta)}{\partial \theta} = -\frac{\partial \ln W(X; \theta)}{\partial \theta}.$$
Whenever the support of $W$ is independent of $\theta$ (or $W$ vanishes on any moving boundary),
differentiating $F(\theta) = -\beta^{-1} \ln Z(\theta)$ at fixed bead count $M$ gives
$$\frac{\partial F}{\partial \theta} = \frac{1}{\beta} \langle D_\theta \rangle.$$
For any ratio observable $R(\theta) = \langle A \rangle_\theta / \langle B \rangle_\theta = Z_A(\theta) / Z_B(\theta)$
(with $B \equiv 1$ for direct averages), the partition function cancels and
$$\frac{\partial R}{\partial \theta} = \frac{\langle \partial_\theta A - A D_\theta \rangle}{\langle B \rangle} - \frac{\langle A \rangle}{\langle B \rangle^2}\langle \partial_\theta B - B D_\theta \rangle,$$
which simplifies to $\langle \partial_\theta A \rangle - \mathrm{Cov}(A, D_\theta)$ when $B = 1$.

### Action and energy derivatives across factorisations

With slice weights $(c_j, d_j)$ equal to $(1, 0)$ for `Primitive`, $(1, 1/12)$ for
`TakahashiImada`, and `slice_weights(Chin, j)` for `Chin`, the potential and force action is
$$S_{\text{pot}} = \tau \sum_j c_j \sum_p V(x_{p,j}) + \tau^3 \lambda \sum_j d_j \sum_p |F_{p,j}|^2,$$
with $F_{p,j} = \nabla V(x_{p,j}) + \sum_{q \neq p} \nabla U(x_{p,j} - x_{q,j})$ when forces
are coupled and $F_{p,j} = \nabla V(x_{p,j})$ otherwise. Differentiating at fixed $M$ gives:
$$\partial_\theta S_{\text{pot}} = \tau \sum_j c_j \sum_p \partial_\theta V(x_{p,j}) + 2\tau^3 \lambda \sum_j d_j \sum_p F_{p,j} \cdot \partial_\theta F_{p,j},$$
$$\partial_\theta E_{\text{th}} = \frac{1}{M}\frac{\partial}{\partial \tau}(\partial_\theta S) = \frac{1}{M}\sum_j c_j \sum_p \partial_\theta V(x_{p,j}) + \frac{6\tau^2 \lambda}{M}\sum_j d_j \sum_p F_{p,j} \cdot \partial_\theta F_{p,j} - \frac{1}{M}\sum_{\text{links}} \frac{\partial^2 u_{\text{pair}}}{\partial \tau \partial \theta}.$$
For coupled pair forces, $\sum_p F_p \cdot \sum_{q \neq p} (\partial_\theta g_{pq})(x_p - x_q) = \sum_{p < q} (F_p - F_q) \cdot (x_p - x_q) \partial_\theta g_{pq}$.
For shifted-bead observables (`PairDistance` under `TakahashiImada` or `Chin`) with
$\tilde{x}_{p,j} = x_{p,j} + s_j F_{p,j}$ and $s_j = (2 d_j / c_j) \tau^2 \lambda$,
$$\partial_\theta |\tilde{x}_{p,j} - \tilde{x}_{q,j}|^2 = 2 s_j (\tilde{x}_{p,j} - \tilde{x}_{q,j}) \cdot (\partial_\theta F_{p,j} - \partial_\theta F_{q,j}).$$

### 1D Lieb-Liniger and 2D contact derivatives (Tan contact)

For `LiebLinigerInteraction(g)` (§18), $u = \ln F$ with $F = 1 - E Q = -\mathrm{expm1}(-a) + E(h + u_r q)$,
$w = \kappa\sqrt{\sigma}$, $\kappa = g/(4\lambda)$, $z = w + u_r$, $q = \sqrt{\pi}\mathrm{erfcx}(z)$,
$h = 1 - z q$, $q' = -2h$, and $h' = 2zh - q$. Since $\partial_\kappa Q = \sqrt{\sigma}(q - 2wh)$,
$$F_\kappa = -E\sqrt{\sigma}(q - 2wh), \qquad \frac{\partial u}{\partial g} = \frac{1}{4\lambda}\frac{F_\kappa}{F}.$$
Differentiating $F_\kappa$ with respect to $\sigma$ yields
$$F_{\kappa\sigma} = -E\sqrt{\sigma}\left[\frac{a + 1/2}{\sigma}(q - 2wh) + \frac{(u_r - 2w)h - w(w - u_r)h'}{\sigma}\right], \qquad \frac{\partial^2 u}{\partial \tau \partial g} = \frac{1}{2}\frac{F_{\kappa\sigma} F - F_\kappa F_\sigma}{F^2}.$$
For the virial pair-link term $v_{\text{vir}} = E w A / (2\tau F)$ with $A = q - 2w h$ and $\partial_w F = -E A$,
$$\frac{\partial v_{\text{vir}}}{\partial g} = \frac{\sqrt{\sigma}}{8\lambda\tau}\left[\frac{E(q - 6wh - 2w^2 h')}{F} + w\left(\frac{E A}{F}\right)^2\right].$$
The 1D Tan contact follows from $\partial F / \partial g = \lambda^2 \mathcal{C}_{1\text{D}}$.

### Virial, centroid-virial, and Ewald coupling derivatives

For `VirialEnergy` (§9, §17, §23) and `CentroidVirialEnergy` (§9.1, both full-cycle and windowed),
the link-image excess, cycle/window centroid displacements $\delta R_{p,j}$, and kinetic prefactor
depend only on the configuration $X$ and not on $\theta$. Thus $\partial_\theta E_{\text{vir}}$
and $\partial_\theta E_{\text{cvir}}$ differentiate only the potential, pair-virial, and
coupled-force terms at fixed $X$ and fixed $\delta R_{p,j}$, using $\partial_\theta V$,
$\partial_\theta \nabla V$, $\partial_\theta \nabla\nabla V$, and the corresponding pair
virial/gradient/Hessian derivatives. For `EwaldCoulomb(g)` and `EwaldDipolar(D)` (§30), the pair
energy, Madelung self-energy, and vector gradient scale linearly in $g$ or $D$ at fixed box size
and hard-core radius $r_{\text{core}}$ (the allowed domain $|r| \ge r_{\text{core}}$ does not move
with $D$, so no boundary term enters $\partial_D S$).

An exact pair propagator with a parameter of its own (the rod length of `HardRodInteraction`, the coupling of
`LiebLinigerInteraction` and `InverseSquareInteraction`) enters $E_{\text{cvir}}$ through the
link term $-\partial_\tau u - (A\,r\cdot\delta r + B\,r'\cdot\delta r' + C\,(r'\cdot\delta r + r\cdot\delta r'))/(2\tau)$ of §9.1, whose
geometry and $\delta R$ do not depend on $\theta$. Its derivative is the same expression in
$(\partial_\theta\partial_\tau u, \partial_\theta A, \partial_\theta B, \partial_\theta C)$
(`pair_action_derivative_and_gradients_parameter_derivative`), and the link virial of `VirialEnergy`,
$-\partial_\tau u - (A r^2 + B r'^2 + C(r^2 + r'^2 - |\Delta|^2))/(2\tau)$, likewise.
For hard rods, with $b = g g'/\sigma$ the product of the gaps $g = |x| - a$, $E = e^b - 1$, $w = 1/(\sigma E)$ and $h = g + g'$:
$A = -a w/|x|$, $B = -a w/|x'|$, $C = w$, $\partial_a w = (E + 1) h/(\sigma^2 E^2)$, so
$\partial_a A = -(w + a\,\partial_a w)/|x|$, $\partial_a B = -(w + a\,\partial_a w)/|x'|$, $\partial_a C = \partial_a w$. The weight vanishes at
contact, which moves with $a$, so the expectation has no surface term. For Lieb-Liniger only $w = g\sqrt\sigma/(4\lambda)$ depends on $g$
(§18): with $z = w + u$, $\partial_g q = -2h\,w/g$, $\partial_g h = h'\,w/g$ and $\partial_g F = E(h' - 2uh)\,w/g$, the coefficients
$A = Ewh/(F\sqrt\sigma|x|)$, $B = Ewh/(F\sqrt\sigma|x'|)$ and $C = Ewq/(F\sigma)$ differentiate in closed form. For the inverse-square
propagator the coupling enters the Bessel orders, and $\partial_g$ of the gradients is the five-point difference in $\gamma$ of the
partial-wave gradients of §19.1, with the step and error of $\partial_g u$ below. The same four partial-wave sums, at $\gamma \pm h$ and $\gamma \pm 2h$, give
$\partial_g\partial_\tau u$ as well: $F$ and $\partial_z F$ at $\gamma$ are their four-point interpolation $(-f_{-2} + 4f_{-1} + 4f_1 - f_2)/6$, whose error
$h^4 f''''/4$ is $10^{-12}$ of $f$ at this step. The contact table is not among them: its weight jumps on the core, which moves with $\ln a$, so the
virial derivatives carry the surface term of the paragraph on $\ln a$ below and stay refused. Each is checked against a difference of the sample on fixed configurations
(the derivative matrix, §34) to $10^{-6}$ of its largest term.

### Rotational superfluid fraction under `Chin`

The estimator of §15 and §23 under `Chin` reads the shifted beads $\tilde x_{p,j} = x_{p,j} + s_j F_{p,j}$, $s_j = (2 d_j/c_j)\tau^2\lambda$, in the radii of its numerator and denominator,
$$N = \frac{1}{4\lambda M}\sum |\Delta|^2 + \frac{1}{2\lambda M}\sum_{p,j}\big(c_j\tilde r^2_{p,j} - r^2_{p,j}\big) + \frac{A^2}{\lambda^2\beta}, \qquad D = \frac{1}{2\lambda M}\sum_{p,j} c_j\tilde r^2_{p,j},$$
with $\tilde r^2$ the planar radius of $\tilde x$. The links $\Delta$, the area $A$ and the bare radii $r$ do not depend on $\theta$, and $\partial_\theta \tilde x_{p,j} = s_j\partial_\theta F_{p,j}$, so
$$\partial_\theta N = \partial_\theta D = \frac{1}{\lambda M}\sum_{p,j} c_j s_j\,\tilde x_{p,j}\cdot\partial_\theta F_{p,j}$$
over the two planar components, with $\partial_\theta F = \nabla\partial_\theta V$ for `Parameter.Potential` (the pair forces do not depend on the potential) and the derivative of the pair forces for `Parameter.Interaction` (zero for an exact propagator,
whose force is $\nabla V$). The chemical potential does not enter.

### Strength, rod length and inverse-square coupling

An interaction with no coupling of its own has the strength $\alpha$ as its parameter: the weight of
`ScaledInteraction(U, α)`, whose pair action is $\alpha u$ for the pair action $u$ of $U$. For a primitive pair
potential this is $V \to \alpha V$ in the bead terms and in the force terms of `TakahashiImada` and `Chin`. For a
pair propagator tabulated from a potential (`PairPotentialPropagator`) it is the power-tempered weight
$\rho_0 (\rho/\rho_0)^\alpha$ of the table, which equals the propagator of $\alpha V$ at $\alpha = 1$ only. At $\alpha = 1$
every derivative is that of `ScaledInteraction(U, 1)`:
$$\partial_\alpha u = u, \qquad \partial_\tau \partial_\alpha u = \partial_\tau u, \qquad \partial_\alpha \nabla u = \nabla u,$$
and likewise for the pair virial and the pair Hessian. One implementation (`has_strength_parameter`) serves every such interaction,
and for a table it differentiates the table that is sampled, since $u$ is the interpolant itself. The free energy derivative
$\partial F/\partial\alpha = \beta^{-1}\langle -\sum_{\text{links}} u \rangle$ at $\alpha = 1$ is the integrand of thermodynamic
integration from the ideal gas.

`NoInteraction` has no parameter, and the refusal is physical.

For `HardRodInteraction(a)` (§18) the parameter is the rod length $a$. With the gaps $g = |x| - a$, $g' = |x'| - a$
and $b = g g'/\sigma$ of a link with both ends outside the core on one side of contact, $u = \ln(1 - e^{-b})$ and $\partial_a b = -(g + g')/\sigma$, so
$$\frac{\partial u}{\partial a} = \frac{\partial_a b}{e^{b} - 1} = -\frac{g + g'}{\sigma\,(e^{b} - 1)}.$$
The support of $W$ does move with $a$, but $W$ vanishes on its boundary ($b \to 0$ gives $u \to -\infty$), so the
derivative of $F$ has no boundary term. With $\partial_\tau u = \varphi(b)/\tau$ and $\varphi(b) = -b/(e^b - 1)$ (since $2\lambda/\sigma = 1/\tau$),
$$\frac{\partial^2 u}{\partial \tau \partial a} = \frac{\varphi'(b)}{\tau}\,\partial_a b, \qquad \varphi'(b) = \frac{b e^{b} - (e^{b} - 1)}{(e^{b} - 1)^2}.$$
The link term of `VirialEnergy` is $v = -a h/(2\tau\sigma E)$ with $h = g + g'$ and $E = e^b - 1$; with $\partial_a h = -2$ and $\partial_a E = -(E + 1) h/\sigma$,
$$\partial_a v = -\frac{1}{2\tau\sigma}\left[\frac{h - 2a}{E} + \frac{a (E + 1) h^2}{\sigma E^2}\right].$$

For `InverseSquareInteraction(g)` (§19) the parameter is the coupling $g$, which enters through $\gamma = g/(2\lambda)$ in the Bessel orders $\nu_\ell = \sqrt{(\ell + \mu)^2 + \gamma}$ of
$F = \rho/\rho_0 = A \sum_\ell w_\ell Q_\ell(c) \tilde I_{\nu_\ell}(z)$. The variables $z$ and $c$ do not depend on $g$. The order derivative of the modified Bessel function has no closed form
in terms of Base functions, and $F$ is analytic in $\gamma$, so $\partial_\gamma F$ and $\partial_\gamma \partial_z F$ are the five-point central difference
$$\partial_\gamma f \approx \frac{f(\gamma - 2h) - 8 f(\gamma - h) + 8 f(\gamma + h) - f(\gamma + 2h)}{12 h}, \qquad h = 10^{-3}\gamma,$$
of the partial wave sum (truncation $h^4 f^{(5)}/30$, rounding $5 \cdot 10^{-15}/h$, about $10^{-11}$ of $F$ for $\gamma$ of order one). Then
$$\frac{\partial u}{\partial g} = \frac{\partial_\gamma F}{2\lambda F}, \qquad \frac{\partial^2 u}{\partial\tau\partial g} = -\frac{z}{2\lambda\tau}\left[\frac{\partial_\gamma\partial_z F}{F} - \frac{\partial_z F\,\partial_\gamma F}{F^2}\right],$$
both $0$ where $F$ is held at 1 or the link has zero weight, as `pair_action`. The link virial is $0$ for every $g$ (§19), and so is its derivative.
Boundary term: the weight vanishes at contact for every $g > 0$.

For `ContactPropagator` (§10), $t(k) = [(2/\pi)(\gamma + \ln(k/2) + \ln a)]^{-1}$ satisfies
$\partial t / \partial(\ln a) = -(2/\pi) t^2$. Differentiating the scattering correction $T(r_1, r_2; \sigma)$
under the integral sign gives $\partial T / \partial(\ln a)$ and $\partial^2 T / (\partial \sigma \partial \ln a)$.
The sampled weight is the bilinear interpolant $\tilde R$ of the table, and its nodes move with the parameter:
$r_i = a + (i - 1)(r_{\max} - a)/(n - 1)$, so that $w_i = \mathrm{d}r_i/\mathrm{d}\ln a = a(n - i)/(n - 1)$ and $r_n = r_{\max}$ stays.
The estimator differentiates that interpolant at fixed $(r, r')$, the table rebuilt at $\ln a$. Write $\tilde R = \sum_{ij} \phi_{ij}(x, y) R_{ij}$ with
$x = 1 + (r - a)/\Delta r$ the fractional index of $r$ (and $y$ of $r'$). Then
$$\frac{\mathrm{d}\tilde R}{\mathrm{d}\ln a} = \sum_{ij} \phi_{ij} \dot R_{ij} - \partial_x \tilde R\,\frac{a(n - x)}{(n - 1)\Delta r} - \partial_y \tilde R\,\frac{a(n - y)}{(n - 1)\Delta r},$$
since $\mathrm{d}x/\mathrm{d}\ln a = -a(n - x)/((n - 1)\Delta r)$ at fixed $r$. Here $\dot R_{ij} = \partial_{\ln a} R + w_i \partial_{r_1} R + w_j \partial_{r_2} R$ is the rate of the node value along the motion of the node, which the table holds in place of $\partial_{\ln a} R$:
with $\dot T$ the same total derivative of $T$ (the integrand differentiated in $t$ and in the radii, $J_0' = -J_1$, $Y_0' = -Y_1$), $q = 4\pi\sigma e^{s/(4\sigma)}$, $s = (r_1 + r_2)^2$ and $\rho = (r_1 + r_2)(w_1 + w_2)/(2\sigma)$,
$\dot R = q(\dot T + T\rho)$ and $\dot R_\sigma = q(\partial_\sigma \dot T + \partial_\sigma T\,\rho + c_\sigma(\dot T + T\rho) - T\rho/\sigma)$, $c_\sigma = 1/\sigma - s/(4\sigma^2)$.
The same formula with $R_\sigma$ in place of $R$ gives $R_{a\sigma} = \mathrm{d}\tilde R_\sigma / \mathrm{d}\ln a$. The result is the derivative of the sampled table to the quadrature
tolerance of the table: the rates $\dot R_{ij}$ come from the quadrature that builds $R$, and the difference of tables rebuilt at $\ln a \pm h$ carries its error, so the two agree to
a multiple of `rtol`. At the default `rtol` $= 10^{-8}$, $n = 8$ and $r_{\max} = 2.4$ the measured disagreement is $1.6\cdot10^{-8}$ of the derivative inside the grid and $8.6\cdot10^{-8}$ in the last cell;
at `rtol` $= 10^{-12}$ it is $10^{-12}$, and $2\cdot10^{-11}$ at $n = 16$, $r_{\max} = 1.5$. The derivative matrix compares the cells of the table at 100 `rtol`. The derivative of the
exact propagator differs from that of the table by the error of the table (up to $2\cdot10^{-3}$ of the largest term of a configuration at $n = 8$), which is why the table holds the rates of its own nodes.

**The surface term of the moving core.** The derivative above is that of $\ln W(X)$ at a configuration $X$ with every link outside the core. The support of $W$ is not independent of $a$:
a pair is excluded at $r < a$, and there the weight jumps, since the upper-branch propagator keeps $F(a^+, r') > 0$ (the partial waves above $s$ do not vanish at $r = a$, and neither does the bilinear table).
With the relative coordinate $\mathbf r_k$ of a pair on slice $k$ and the outward normal $-\hat{\mathbf r}_k$ of its domain $|\mathbf r_k| > a$,
$$\frac{\partial \ln Z}{\partial \ln a} = -\langle D_{\ln a} \rangle - \frac{1}{Z} \sum_{\text{pairs},\,k} a \oint_{|\mathbf r_k| = a} W\,\mathrm{d}S_k ,$$
the second term the flux of the weight through the core surface that moves at speed $a$. No configuration with finite probability has a bead on that surface, so no sample of
the estimator carries the term; it is the density of pairs at contact times the jump of the weight. It could be written as a volume average only by a divergence identity with a
vector field whose normal component is $a$ on every core surface of the pair and zero on every other surface of the domain (the cores of the other pairs that the same displacement
moves, the edge of the table): such a field moves the other particles of every pair it displaces, and a third particle within reach of the core of either has positive probability,
so the identity leaves surface terms of the same kind. The term is therefore bounded, not estimated. For two particles at $M = 2$ (both links of a bead at contact join the same pair) a
quadrature of the flux against $\int W\,D_{\ln a}$ gives the relative size as a function of $x = a/\sqrt{2\lambda\tau}$ alone (to 30 % across $n = 8$ to 32, $r_{\max} = 1.2$ to 4 and $\tau = 0.03$ to 0.5):
$6\cdot10^{-9}$ at $x = 0.005$, $5.9\cdot10^{-8}$ at 0.01, $6.8\cdot10^{-7}$ at 0.02, $2.8\cdot10^{-6}$ at 0.03, $9.6\cdot10^{-6}$ at 0.043, $3.3\cdot10^{-4}$ at 0.12 and $9.6\cdot10^{-3}$ at 0.35,
close to $0.6\,x^{3.5}$. The power follows from the two factors of the flux: the perimeter times the speed, $2\pi a \cdot a$ against the area $\sigma$ over which $D_{\ln a}$ is spread ($x^2$), and the
weight at contact, $F(a^+, r')$, which vanishes with $x$ (as $x^2$ at $r' = a$, more slowly for the neighbour beads that the flux integrates over). The parameter derivatives of `Parameter.Interaction`
of the contact table (`FreeEnergyDerivative`, `ParameterDerivative`), and of `Parameter.InteractionTerm(k)` where term $k$ of a sum (§36) is the contact table, are refused where $x > 0.02$ (`MOVING_CORE_LIMIT`, on `SystemFacts` for each term), where the term exceeds $10^{-6}$ of the estimate; the
bound rests on the two-body evaluation, which is the configuration of the term (a pair at contact) and is assumed to hold for the links of a larger $M$ at the same $\tau$. The virial
estimators carry the same flux: their integration by parts with the field $\mathbf r$ (or $\delta\mathbf R$) meets the core surface where the weight jumps (§18.1), so their parameter
derivatives in $\ln a$ stay refused, and `VirialEnergy` and `CentroidVirialEnergy` of the table themselves leave out the term (issue 416).
On a link with $F = 1 + \tilde R E$,
$$\frac{\partial u}{\partial \ln a} = \frac{R_a E}{F}, \qquad \frac{\partial^2 u}{\partial \tau \partial \ln a} = 2\lambda \frac{F_{a\sigma} F - F_a F_\sigma}{F^2},$$
with $R_a = \mathrm{d}\tilde R/\mathrm{d}\ln a$, $F_a = R_a E$, $F_\sigma = (R_\sigma + R\,\mathrm{gap}/(4\sigma^2)) E$, and $F_{a\sigma} = (R_{a\sigma} + R_a\,\mathrm{gap}/(4\sigma^2)) E$.
The 2D Tan contact follows from $\partial F / \partial(\ln a) = (\lambda / (2\pi)) \mathcal{C}_{2\text{D}}$.

## 34. The weight as a function of its parameters (`log_weight`)

`log_weight(s; τ, scale, scale_cell, about, V, U, μ, sector_weight, largest_gap)` evaluates, from the
definitions of §1, §12, §17 and §23 and without any cache, the logarithm of the weight that the
chain samples. For a configuration with `n` stored worldlines, the present links $\ell$ (all of them in
the Z sector) and the present beads $b$,

$$\ln W = \sum_{\ell} \Big[-\tfrac d2 \ln(4\pi\lambda\tau) + \ln\rho_T^{\ell}\Big] - \tau \sum_{b} \big[c_j (V + v_{\text{self}}) + d_j \tau^2\lambda |\nabla V|^2\big]
 - \sum_{j} d_j \tau^3 \lambda \sum_p |F_{p}|^2 + \sum_{j,\,p<q} u_{pq,j} + \beta\mu n + \ln C ,$$

where $\ln\rho_T^{\ell}$ is the image-summed torus link without its normalisation (`torus_log_propagator`),
$(c_j, d_j)$ the slice weights of the action ((1, 0), (1, 1/12) or `slice_weights`), the
squared-gradient term of the bead exists only where the forces are not coupled and the force term
of the slice only where they are (`coupled_forces`), $u_{pq,j}$ the pair action of the pair of links on slice $j$
(with the slice weights $c_j$, $c_{j+1}$ on its two ends for Chin with a pair potential, §23),
$\beta = M\tau$, and $\ln C = \ln w - \tfrac d2\ln(4\pi\lambda\bar m\tau) - \ln(nM\bar m)$ in the G sector
(§12) and zero in the Z sector. The system holds $\bar m$ (the largest gap the worm was opened with, `largest_gap`) and not the sector weight
$w$, which belongs to the `OpenClose` that opened it: with a worm open the caller gives `sector_weight` and the oracle throws without it.
The weight is that of unlabelled worldlines, without the $1/n!$ (§12.8), and has the factors that depend on the parameters
(the link normalisation, $\beta\mu n$, $\ln C$) and no others. Every term is a function of $\tau$, of the lengths and of the parameters
of $V$, $U$ and $\mu$, so that each estimator of the package that is a derivative of the free energy is
a derivative of this one function. The function is the definition against which the incremental
formulas are tested; it shares with them only the primitives that define the physics.

**Derivatives and estimators.** Let $\partial_\tau$ act at fixed bead count $M$ (hence on
$\beta = M\tau$), and let $\partial_s$ and $\partial_{s,L}$ be the derivatives at $s = 1$ of
$\ln W$ with every length multiplied by $s$, the cell fixed and scaled along. The chemical-potential term
is left out of $\partial_\tau$, which is that of fixed fugacity. Per configuration of the Z sector:

- `ThermodynamicEnergy` (§8): $E_{\text{th}} = -\frac1M \partial_\tau \ln W$. This is the definition of §8.
- `VirialEnergy` (§9): $E_{\text{vir}} = -\frac1M\big[\partial_\tau \ln W + \frac{1}{2\tau}(\partial_s \ln W + dNM)\big]$, with the scaling about the origin
  of every bead, the cell fixed. At fixed cell a bead is moved to $s\mathbf r$ and a link or a pair is the minimum image, in the cell, of
the difference of two scaled positions: a link across a face is not scaled by $s$ (in a box of 6 the link from 2.9 to $-2.9$ is 0.2 long and is 0.142 at $s = 1.01$).
The kinetic part obeys $\tau\partial_\tau \ln W_{\text{kin}} = -\tfrac12 \partial_s \ln W_{\text{kin}} - \tfrac d2 NM$ for the Gaussian
  links, which depend on $\Delta^2/\tau$, and the normalisation on $\tau^{-d/2}$. The image sum does not obey it at fixed cell, since it depends on $s\Delta$ and $L$,
  and the identity with the estimator holds because `virial_energy` subtracts the excess of the image sum (the $X_a$ of §9), which the derivative of the
  oracle contains. Hence
  $E_{\text{th}} - E_{\text{vir}} = \frac{1}{2\tau M}(\partial_s\ln W + dNM)$ holds for every configuration, with the excess
  $X_a$ of §9 contained in it, for a configuration whose links stay away from the faces (a confining potential and the box size that the estimator requires).
  That this difference has zero mean is the integration by parts of §9 ($\int \partial_s [s^{dNM} W(sX)] = 0$),
  which needs the density to vanish at the faces of the box, and is a statement about averages only.
- `CentroidVirialEnergy`, `window = 0` (§9.1): the same with the centroid flow $R_k \to R_k + (s-1)\delta R_k$ in place of the
  scaling, whose divergence is $d(NM - K)$ with $K$ the number of permutation cycles:
  $E_{\text{cvir}} = -\frac1M\big[\partial_\tau \ln W + \frac{1}{2\tau}(\partial_{\text{centroid}} \ln W + d(NM - K))\big]$ per configuration, and the zero mean of the bracket
  is the integration by parts of §9.1, valid in a periodic box without further condition.
  The windowed variants are other flows and are not covered.
- `FreeEnergyDerivative` (§33): $\partial_\theta S = -\partial_\theta \ln W$ per configuration for the three members of `Parameter`
  ($\partial_\mu \ln W = \beta n$).
- `ParameterDerivative` (§33): the sample $\partial_\theta A$ is the derivative of the sample $A(X; \theta)$ at fixed $X$, checked against a difference of the
  estimator evaluated under $\theta \pm h$ on the same configuration (`copy_configuration!`). The covariance
  term $-A\,\partial_\theta S$ of the estimator is the previous item and an identity of expectation values only.
- An estimator that is a derivative with respect to the cell (the pressure, $\partial_{s,L}\ln W$ with the cell scaled along, `scale_cell`) or of second order
  (the specific heat) adds a row to the table `ESTIMATORS` of `test/helpers/derivative_check.jl`.

What is checked per configuration is therefore the algebraic identity between the sample and the derivative, and what is not is
every statement that two samples have the same mean: those are the exact finite-$M$ stationarity tests.

**Tolerance.** A central difference of step $h$ (5·10⁻³ of the parameter) has the rounding error $\varepsilon|\ln W|/h$ and, after one Richardson step,
the truncation error $h^4|f^{(5)}|/30$, both below $10^{-9}$ of the largest term of the comparison for $|\ln W| \lesssim 10^3$;
the tolerance is $10^{-6}$ of that term. The scale flows take the smaller step $h = 2\cdot10^{-5}$ instead: a cut-off interaction, even the shifted-force one, whose potential and force vanish continuously at $r_{\max}$,
has a second derivative that jumps there, so that $\ln W$ is $C^1$ and no smoother in the scale wherever a pair separation crosses $r_{\max}$ within the stencil ($|\Delta r| \approx h\,r$). The central difference then errs by about $h$ times the jump
and not by $h^4$ (3·10⁻⁵ to 6·10⁻⁵ of the largest term at $h = 5\cdot10^{-3}$ in the helium cells, at $h = 2\cdot10^{-5}$ it is below $10^{-7}$ of it, and the rounding error $\varepsilon|\ln W|/h$ stays below $10^{-8}$). A tabulated interaction is differentiated as it is tabulated, nodes included (the contact table of §33), so that the difference of the weights and the estimator agree at the same tolerance; a larger discrepancy is a defect of the estimator or the table, not of the tolerance.

**Configurations.** A configuration drawn by the moves is not enough: a dilute one has no pair inside the range of the interaction and the pair terms are
compared at zero. Each cell of the matrix therefore arranges its configuration: two to four worldlines, a cycle longer than one where the moves reach one, and the worldlines laid side by
side at a distance inside the range of the interaction (nearly in contact for a hard core, 0.65 for rods of $2a = 0.6$; rods on a ring have no exchange cycle that the moves reach). The test asserts these properties for every live cell. The worldlines are copies of one thermalised worldline, closed into a bridge (its beads unwrapped along the minimum-image links and the net displacement removed linearly), so that the link from the last slice of a particle to the first slice of the next one in a cycle is the distance of the two particles and not that plus the net displacement of the thermalised worldline, which would make links of up to $0.54\,L$ in the helium cells, whose periodic images weigh and whose pair terms would then differ by the convention of the relative displacement more than by the interaction.
A separate cell holds one worldline winding once round a box of 1.5, where the image sum of a link is a percent of the link and the winding is not zero, so that
the image terms of the thermodynamic estimator and of the oracle are compared at their size.

**The contract of the centroid virial at the images.** Where the image of a link weighs, the sample of `CentroidVirialEnergy` is not the centroid derivative of $\ln W$ along the minimum-image flow, whose flow is discontinuous at a link of $L/2$ (§9.1, item 3), but the conditional expectation over the images of the unconstrained-link estimator. The check therefore compares it with
$$K - \frac1M\Big[\partial_\tau \ln w_{\text{int}} + \frac{1}{2\tau}\,\partial_s \ln w_{\text{int}}\big(x + (s-1)\,\overline{\delta R}\big)\Big],\qquad K = \sum_C\Big[\frac{d}{2\beta} - \frac{|\sum_m \overline{\Delta}_m|^2 + \sum_m \operatorname{Var}\Delta_m}{4\lambda\beta^2 l_C}\Big],$$
where $\ln w_{\text{int}}$ is `log_weight` less the torus kinetic part (`torus_log_propagator` of every link), $\overline{\Delta}_m$ and $\operatorname{Var}\Delta_m$ the mean and variance of every coordinate of the unwrapped link over the images (summed over $n = -4, \dots, 4$ by the check, independently of the package), and $\overline{\delta R}$ the deviation of the cycle unwrapped along the mean links. The flow of the interaction part is linear in $\overline{\delta R}$, so TakahashiImada with coupled forces, exact pair propagators and exchange cycles are compared
as they are away from the images, and with no image that weighs the reference is the centroid derivative of $\ln W$ to $2^{-53}$. The default cells and four cells at the smallest boxes (`SMALLEST_BOX_CELLS`: free particles at four link widths $\sqrt{2\lambda\tau}$, a harmonic pair under TakahashiImada at six, and the primitive and propagator forms of helium at eight, each a thermalised configuration with an exchange cycle) are checked this way.
Per configuration the contract is an identity; that the mean over the images is the energy, which no single configuration shows, is tested in `test/observables/centroid_virial.jl` by enumeration of the images (an exchange of two particles with a pair interaction and a lattice, a cycle of three, windows one to three) and by i.i.d. sampling of the covering space of free particles (exact finite-$M$ energy), in boxes down to three link widths.
The finite-difference error at the kink of the second derivative (Tolerance) and the arrangement of the configurations are the only other places where the helium cells needed care: the two helium interactions agree with the derivative of $\ln W$ to $10^{-6}$ of the largest term, the pair terms of the centroid virial agree with an independent evaluation of the flowed pair terms to $10^{-9}$.

**Known and not tested.** (i) `ThermodynamicEnergy` of the inverse-square interaction differs from the $\tau$ derivative of $\ln W$ by $5\cdot10^{-6}$ of the energy on a configuration whose exchange link passes through another worldline
(a weight of $e^{-67}$, never sampled); the pair-action derivative agrees with a difference of the pair action to $10^{-10}$ on links of sampled length, and the cause on this link was not investigated. The arranged
configurations keep the links of a cycle off the other worldlines, so this is not tested.

**The open sector.** In the G sector `log_weight` carries $\ln C$, whose $\tau$ dependence $-\tfrac d2\ln\tau$ the incremental `log_weight_ratio`
leaves out: $\ln W(\tau') - \ln W(\tau) = $ `log_weight_ratio` $- \tfrac d2 \ln(\tau'/\tau)$ there, and equal in the Z sector. A tabulated pair propagator
holds one $\tau$, so the ratio at another $\tau$ does not apply to it: `log_weight_ratio` refuses it at its boundary through `prepare_interaction`, as `anneal!` and `Tempering` do for every $\tau$ of their schedule, and the check records the refusal.
The swap ratio of `Tempering` (§21), `log_weight_difference`, equals $\ln W_a(X_b) + \ln W_b(X_a) - \ln W_a(X_a) - \ln W_b(X_b)$ for replicas that differ in $\beta$, in the parameters and in $\mu$,
in the Z sector and, with two open worms of different $n$ and $w$, in the G sector, where it checks the present links and beads of the open configurations under both Hamiltonians.
The worm constant cancels in the swap and in a change of $\tau$ except for $-\tfrac d2\ln\tau$ (which the ratio check includes), since $C$ is a product of a factor of $n$ and factors of $w$, $\bar m$ and $\tau$:
a direct test of the oracle varies $w$ and $\bar m$ at one configuration, and the factor $1/(nM\bar m)$ and the absolute form of $C$ are not checked by anything but the acceptance of the insert and remove moves (the move protocol of ADR 0130, a named gap).
The estimators are compared in the Z sector only: the package measures observables of closed configurations there, and in the G sector the derivatives of $\ln W$ are not estimators.
The moves other than the swap do not expose the ratio that they evaluate, which is why they are not checked against $\ln W$ here (ADR 0130).

**Validated by** `test/system/derivative_matrix.jl`.

## 35. Pressure and specific heat at finite $M$ (`Pressure`, `SpecificHeat`)

Both are derivatives of $\ln Z_M$ of the discretised action that the chain samples, taken at
fixed bead count $M$, so they are exact for the sampled weight and not for the continuum limit.
Write the weight of a closed configuration, in any permutation sector, as $e^{-S}$ with
$$S = \sum_{\text{links}} \left[ \frac{|\Delta|^2}{4\lambda\tau} + \frac{d}{2}\ln(4\pi\lambda\tau) \right] + S_{\text{pot}}, \qquad
S_{\text{pot}} = \tau \sum_j c_j \sum_p V + \tau \sum_j c_j \sum_{p<q} U + \tau^3\lambda \sum_j d_j \sum_p |F_p|^2,$$
with the $N M$ links $\Delta$ from bead $(p, j)$ to its successor, the slice weights $(c_j, d_j)$ equal to $(1, 0)$ for `Primitive`, $(1, 1/12)$ for `TakahashiImada` and `slice_weights` for `Chin` (§17, §23, §33), and $F_p$ the total force on bead $p$ of slice $j$ (only the force of the external potential without a pair potential). Where a periodic image of a link carries weight, $|\Delta|^2/4\lambda\tau$ is replaced by $-\ln \sum_n e^{-|\Delta + nL|^2/4\lambda\tau}$, summed over the integer vectors $n$ (§1).

### Pressure

The volume of the box is $V = L^d$ and $P = \beta^{-1}\partial_V \ln Z_M = (\beta d L^{d-1})^{-1}\partial_L \ln Z_M$ at fixed $N$ and $M$. The substitution $x = L s$ with $s \in [0, 1)^d$ of every bead gives $Z_M = L^{dNM}\int ds\, e^{-S(Ls; L)}$, whence
$$L\,\partial_L \ln Z_M = dNM - \langle L\,\partial_L S \rangle .$$
The explicit factor $(4\pi\lambda\tau)^{d/2}$ per link does not depend on $L$. For the Gaussian of a link, $\partial_L$ of $-\ln\sum_n e^{-c|\Delta + nL|^2}$ at fixed $s$ and $c = 1/4\lambda\tau$ gives
$$L\,\partial_L S_{\text{link}} = \frac{\langle |X|^2 \rangle_{\text{images}}}{2\lambda\tau}, \qquad \langle |X|^2 \rangle_{\text{images}} = \frac{\sum_n |\Delta + nL|^2 e^{-c|\Delta + nL|^2}}{\sum_n e^{-c|\Delta + nL|^2}},$$
because $L\,\partial_L (\Delta + nL) = \Delta + nL$ at fixed $s$. This is the mean squared link of $\texttt{ThermodynamicEnergy}$ (§1), the squared minimum-image distance when no other image has weight, so the estimator does not assume a large box. The interaction action $S_{\text{int}}$ contributes $S_{\text{scale}} = L\,\partial_L S_{\text{int}}$ term by term (linearly across the terms of an `InteractionSum`):

- **Isotropic primitive pair potential.** Evaluated at the minimum-image separation $r$, $L\,\partial_L U(r) = r \cdot \nabla U = r^2 U'(r)/r$ (`rr * pair_gradient(U, rr)`), adding $\tau \sum_j c_j \sum_{p<q} r_{pq} \cdot \nabla U(r_{pq})$.
- **Homogeneous periodic Ewald interaction.** For `EwaldCoulomb` ($k = -1$) and coreless `EwaldDipolar` ($k = -3$), the exact periodic lattice sum is independent of the Ewald splitting parameter $\alpha$. Scaling $(r, L, \alpha) \to (s r, s L, \alpha/s)$ scales every real-space distance by $s$, every reciprocal vector by $s^{-1}$, and leaves $\alpha r$ and $|\mathbf{k}|/\alpha$ invariant, so the pair potential, background term, and Madelung self-energy are strictly homogeneous of degree $k$ in $(r, L)$:
$$L\,\partial_L U(\mathbf{r}; L) = k\,U(\mathbf{r}; L), \qquad L\,\partial_L v_{\text{self}}(L) = k\,v_{\text{self}}(L), \qquad L\,\partial_L \nabla U(\mathbf{r}; L) = (k - 1)\,\nabla U(\mathbf{r}; L).$$
  The pair and self terms add $\tau k \sum_j c_j \sum_{p<q} U(r_{pq}; L) + k \beta N v_{\text{self}}(L)$.
- **Exact pair propagator.** Under $(x, L) \to (s x, s L)$ at fixed $\tau$, both end separations and the joint link displacement scale by $s$, so $L\,\partial_L u_{\text{pair}} = r\cdot\nabla_r u + r'\cdot\nabla_{r'} u$ (`pair_action_scaling`), adding $-\sum_{\text{links}} (r\cdot\nabla_r u + r'\cdot\nabla_{r'} u)$ to $S_{\text{scale}}$. In terms of the gradient coefficients $(A, B, C)$ of `pair_action_gradients` (§9.1),
$$r\cdot\nabla_r u + r'\cdot\nabla_{r'} u = A r^2 + B r'^2 + C(r^2 + r'^2 - |r - r'|^2) = -2\tau(\partial_\tau u + v_{\text{vir}}),$$
  so any propagator providing `pair_action_gradients` or `pair_action_virial` supplies the exact scaling derivative. For `InverseSquarePropagator`, $v_{\text{vir}} = 0$ (§19) and the scaling derivative reduces to $-2\tau\partial_\tau u$. For `PairPotentialPropagator`, the table coordinate $\eta = \sin(\theta/2)$ is scale-invariant, so $r\cdot\nabla_r u + r'\cdot\nabla_{r'} u = r\,\partial_r u + r'\,\partial_{r'} u$ directly from the radial derivatives of the cubic interpolant (plus the analytical wall factor when $a > 0$).
- **Coupled fourth-order force term.** For `TakahashiImada` and `Chin` with coupled forces, $L\,\partial_L \sum_p |F_p|^2 = 2 Q_j$ with $Q_j = \sum_p F_p \cdot (L\,\partial_L F_p)$ of slice $j$, adding $2\tau^3\lambda \sum_j d_j Q_j$. Each isotropic pair potential contributes $\sum_{p<q} (r_{pq}\cdot\nabla\nabla U(r_{pq}))\cdot(F_p - F_q) = \sum_{p<q} U''(r_{pq})\,r_{pq}\cdot(F_p - F_q)$ (`pair_hessian`), and each homogeneous Ewald term of degree $k$ contributes $(k - 1)\sum_{p<q} (F_p - F_q)\cdot\nabla U(r_{pq}; L)$ (reducing to $(k - 1)\sum_p |F_p|^2$ when it is the sole interaction in `NoPotential`). In an `InteractionSum`, every potential term contracts against the total force $F_p$ of the slice, capturing all cross terms.

Altogether
$$\beta P V\, d = dNM - \frac{\sum_{\text{links}} \langle |X|^2 \rangle}{2\lambda\tau} - S_{\text{scale}},$$
averaged over the chain. When no other image of a link carries weight (`images_vanish`), a single particle with $M = 1$ and no interaction has a closed link with $X = 0$ and $\beta P V = 1$, the ideal gas, and a free closed ring of $M$ links has $\langle \sum |\Delta|^2 \rangle = 2 d\lambda\tau (M - 1)$, which again gives $\beta P V = N$ for every $M$. With weight on the other images, the winding sectors of the ring and the image sums enter and the two statements need not hold link by link; the exact free pressure is then that of $\ln Z_N(L)$ (below).

*Exactness, surface terms and refusals.* The substitution is exact when $S(Ls; L)$ is differentiable in $L$ and no moving boundary carries a jump of the weight $W$.

- An external potential is refused: $V(x)$ fixed in space is not periodic in a box whose side changes, and a lattice whose period is tied to the box has no unique scaling. Only `NoPotential` is supported.
- A pair potential with a jump at its cutoff has a boundary term $\propto U(r_c) r_c^{d-1}$ that the estimator does not contain. Only isotropic primitive potentials that implement `pair_gradient` (`has_gradient`, i.e., `CutoffMode.ShiftedForce` for `PrimitivePairInteraction`) are accepted, and `TabulatedPairPotential` enforces continuity at its table end (`check_shifted_force_support`). The minimum-image cusp of `HarmonicInteraction` at $L/2$ is continuous and carries no boundary term.
- **Hard cores and table cutoffs.** Scaling $(x, L) \to (s x, s L)$ moves the relative coordinate $r = s r_0$ across a fixed hard core $|r| = a$ (and across a table cutoff $|r| = r_{\max}$). For `HardRodInteraction(a)` and `PairPotentialPropagator(HardCorePotential(a))`, the pair weight vanishes continuously at $|r| = a$ ($1 - e^{-(r-a)(r'-a)/\sigma} \to 0$), so the core flux vanishes identically and no surface term enters. For `ContactPropagator`, the upper-branch weight jumps at $|r| = a$ ($F(a^+, r') > 0$), so box scaling carries the moving-core flux of §33 (issue 416) and is refused when $a/\sqrt{2\lambda\tau} > 0.02$ (`MOVING_CORE_LIMIT`); a tabulated propagator whose action jumps at $r_{\max}$ (`virial_boundary_jump > 1e-3`) is likewise refused as physical. For `EwaldDipolarInteraction` with `rcore > 0`, the Boltzmann weight jumps discontinuously from $0$ to $\exp(-\tau U)$ at $|r| = r_{\text{core}}$, producing a physical surface term, so `has_cell_scaling` is false and `Pressure` refuses it.
- Under `TakahashiImada` and `Chin` with a pair potential, every isotropic potential term needs `pair_hessian` for $Q_j$.
- The grand-canonical ensemble is refused: fixed-$N$ volume differentiation is not defined when $N$ fluctuates.

The variance of the sample grows with $M$ like that of $\texttt{ThermodynamicEnergy}$, since the link term is the same thermodynamic kinetic sum (§9.1 has the virial form for the energy; a centroid form of the pressure is not derived here).

### Specific heat

With $\varepsilon = \partial_\beta S = M^{-1}\partial_\tau S$ the sample of `ThermodynamicEnergy` (§1) at fixed configuration, $\tau = \beta/M$, one has $E = -\partial_\beta \ln Z_M = \langle\varepsilon\rangle$ and
$$\partial_\beta E = \langle \partial_\beta \varepsilon \rangle - \left(\langle \varepsilon^2 \rangle - \langle \varepsilon \rangle^2\right),$$
since $\partial_\beta e^{-S} = -\varepsilon e^{-S}$. The heat capacity $C = \partial E/\partial T = -\beta^2 \partial_\beta E$ is therefore
$$C = \beta^2\left(\langle \varepsilon^2 \rangle - \langle \varepsilon \rangle^2 - \langle \partial_\beta \varepsilon \rangle\right).$$
The second term needs $\partial_\beta \varepsilon = M^{-1}\partial_\tau \varepsilon$ at fixed configuration. With
$$\varepsilon = \frac{dN}{2\tau} - \frac{K}{4\lambda\tau^2 M} + \frac{1}{M}\sum_{\text{beads}} \partial_\tau(\tau W) - \frac{1}{M}\sum_{\text{links}} \partial_\tau u_{\text{pair}}$$
and $K = \sum_{\text{links}}\langle |X|^2 \rangle$, the derivatives of the four groups are as follows.

- The constant: $\partial_\tau (dN/2\tau) = -dN/2\tau^2$.
- The kinetic term with images. Per coordinate the weights are $w_n \propto e^{-X_n^2/4\lambda\tau}$ with $X_n = \Delta + nL$, so $\partial_\tau w_n/w_n = X_n^2/4\lambda\tau^2 - \langle X^2\rangle/4\lambda\tau^2$ and $\partial_\tau \langle X^2\rangle = \mathrm{Var}(X^2)/4\lambda\tau^2$. The $d$ coordinates are independent, so $\partial_\tau K = \sum_{\text{links}}\sum_a \mathrm{Var}_a(X_a^2)/4\lambda\tau^2$, and
$$\partial_\tau\!\left(-\frac{K}{4\lambda\tau^2 M}\right) = \frac{K}{2\lambda\tau^3 M} - \frac{\sum_{\text{links}}\sum_a \mathrm{Var}_a(X_a^2)}{16\lambda^2\tau^4 M}.$$
  The variance vanishes, and $K$ is the squared minimum-image length, when no other image has weight.
- The potential and coupled-force term: $\partial_\tau^2(\tau W)$ with $\tau W = \tau c V + \tau^3\lambda d |F|^2$ is $0$ for `Primitive`, $(\tau\lambda/2)|F|^2$ for `TakahashiImada` and $6 d_j\tau\lambda |F|^2$ for `Chin`, with $F$ the total force of the slice when the forces are coupled by a pair potential (isotropic or Ewald). Every primitive pair potential (including `EwaldCoulomb`, `EwaldDipolar` with `rcore == 0` or `rcore > 0`, and `PrimitivePairInteraction`) enters linearly in $\tau$ with a $\tau$-independent support, so its $\partial_\tau^2$ contribution vanishes identically.
- **Exact pair propagators (`pair_action_second_derivative`).** Each exact pair-propagator term contributes $-\frac{1}{M}\sum_{\text{links}} \partial_\tau^2 u_{\text{pair}}$ to $\partial_\tau \varepsilon$ (summed linearly over the exact terms of an `InteractionSum`, with primitive terms contributing $0$). With $\sigma = 2\lambda\tau$, $D_1 = \sigma\partial_\sigma$, and $D_2 = (\sigma\partial_\sigma)^2$, $\tau^2 \partial_\tau^2 u = \sigma^2 \partial_\sigma^2 u = D_2 u - D_1 u$, and for $u = \ln F$, $\partial_\tau^2 u = (2\lambda)^2 (F_{\sigma\sigma}/F - (F_\sigma/F)^2)$:
  - `HardRodInteraction`: $u = \ln(1 - e^{-b})$ with $b = (|x| - a)(|x'| - a)/\sigma$, $D_1 u = \varphi(b) = -b/(e^b - 1)$, and $D_2 u = -b\varphi'(b) = b e^{-b}(1 - e^{-b} - b)/(1 - e^{-b})^2$ (`wall_log_second_operator`, overflow-free for all $b > 0$, using the Taylor expansion $-\tfrac{1}{2}b + \tfrac{1}{6}b^2 - \tfrac{1}{180}b^4 + \tfrac{1}{5040}b^6$ for $b < 10^{-3}$), giving $\partial_\tau^2 u = (2\lambda/\sigma)^2 (D_2 u - D_1 u)$.
  - `LiebLinigerInteraction`: $F = -\mathrm{expm1}(-a) + E P$ with $P = h + u_r q$, $w = \kappa\sqrt\sigma$, $u_r = (|x| + |x'|)/(2\sqrt\sigma)$, $z = w + u_r$, $h' = 2zh - q$, and $h'' = 4h + 2zh'$ (evaluated by its asymptotic series for $z > 8$). Differentiating $F_\sigma = E(P_\sigma - (a/\sigma) Q)$ with $P_\sigma = \frac{w}{2\sigma}(h' - 4 u_r h)$ gives $F_{\sigma\sigma} = E(P_{\sigma\sigma} + \frac{2a}{\sigma} P_\sigma + \frac{a(2 - a)}{\sigma^2} Q)$ with $P_{\sigma\sigma} = \frac{w}{4\sigma^2}((w - u_r) h'' - (1 + 4 u_r (w - u_r)) h' + 8 u_r h)$.
  - `InverseSquarePropagator`: since $z = r r'/(2\sigma)$ at fixed angle $c$, $\tau\partial_\tau = -z\partial_z$ and $\partial_\tau^2 \ln F = \tau^{-2}[2 (z F_z/F) + z^2 F_{zz}/F - (z F_z/F)^2]$. For $\varphi(z) = \sqrt{z}\tilde{I}_\nu(z)$, the modified Bessel ODE $z^2 \varphi'' + 2z^2\varphi' - (\nu^2 - \tfrac{1}{4})\varphi = 0$ yields $z^2 \varphi''/\sqrt{z} = (\nu^2 - \tfrac{1}{4})\tilde{I}_\nu - 2z (z\varphi'/\sqrt{z})$ (or direct term-by-term Hankel summation for $z > 40$ to avoid cancellation), which enters each partial wave alongside $\tilde{I}_\nu$ and $z\varphi'/\sqrt{z}$.
  - `ContactPropagator`: the quadrature that builds $R$ and $\partial_\sigma R$ computes $\partial_\sigma^2 R$ alongside them (keeping the subdivision norm on $(T, \sigma\partial_\sigma T)$ so $R$ and $\partial_\sigma R$ remain bit-identical). Interpolating $\tilde{R}_{\sigma\sigma}$ bilinearly on the same grid gives $F_{\sigma\sigma} = (\tilde{R}_{\sigma\sigma} + 2\tilde{R}_\sigma\,\mathrm{gap}/(4\sigma^2) + \tilde{R}(\mathrm{gap}^2/(16\sigma^4) - \mathrm{gap}/(2\sigma^3))) E$, differentiating the sampled bilinear interpolant directly.
  - `PairPotentialPropagator`: the matrix-squaring pipeline propagates $D_2 = (\sigma\partial_\sigma)^2 R$ through the convolution $D_2(A B) = (D_2 A) B + 2 (D_1 A)(D_1 B) + A (D_2 B)$ (leaving $R$ and $D_1 R$ bit-identical), removes the free radial propagator $\rho_0$ and hard-core wall factor $W$, and tabulates $\partial_\tau^2 u = \tau^{-2}(D_2 u - D_1 u)$ on the same grid; for $a > 0$, evaluation adds the analytical wall-factor curvature $(2\lambda/\sigma)^2 (D_2 \ln W - D_1 \ln W)$.

Hence
$$\partial_\beta \varepsilon = \frac{1}{M}\left[ -\frac{dN}{2\tau^2} + \frac{K}{2\lambda\tau^3 M} - \frac{\sum\mathrm{Var}(X^2)}{16\lambda^2\tau^4 M} + \frac{1}{M}\sum_{\text{beads}} \partial_\tau^2(\tau W) - \frac{1}{M}\sum_{\text{links}} \partial_\tau^2 u_{\text{pair}} \right].$$
For $N = M = 1$ without potential, $\varepsilon = d/2\beta$, $\partial_\beta\varepsilon = -d/2\beta^2$ and $C = d/2$.

*Exactness and refusals.* The derivation holds for every sector (permutations only fix the successor of a bead) and for traps and periodic boxes, with the support of $W$ independent of $\beta$ (so fixed hard cores, including `EwaldDipolarInteraction` with `rcore > 0` and `ContactPropagator`, carry no moving-boundary term in $\partial_\beta E$). Every built-in interaction is supported; a user exact pair propagator is accepted when it implements `pair_action_second_derivative` (`has_pair_action_second_derivative`). The grand-canonical ensemble is refused, since the fixed-$\mu$ heat capacity has extra fluctuation terms in $N$.

*Error bar.* $C = \beta^2(\bar a - \bar b^2)$ with $a = \varepsilon^2 - \partial_\beta\varepsilon$ and $b = \varepsilon$ is a nonlinear function of two means. The delta method of §16 (the ratio accumulator, here with the gradient $(\beta^2, -2\beta^2\bar b)$) takes the blocked error of the linearised series $\beta^2(a - 2\bar b\, b)$ with the covariance of $a$ and $b$ from the block variances of $a$, $b$ and $a + b$, so the autocorrelation of both series and their cross correlation are included. The estimator $\beta^2(\bar a - \bar b^2)$ is biased low by $\beta^2\mathrm{Var}(\bar b) = \beta^2\sigma_\varepsilon^2/n_{\text{eff}}$, a fraction $(\beta^2\sigma_\varepsilon^2/C)/n_{\text{eff}}$ of $C$. The ratio $\beta^2\sigma_\varepsilon^2/C$ is large when the energy fluctuates much more than the heat capacity (large $M$), so the bias is below the error only once $n_{\text{eff}}$ exceeds its square. The variance of $\varepsilon$ grows with $M$ through the thermodynamic kinetic sum, so the error of $C$ at equal length is larger than that of $E$; a centroid-virial variant is not derived.

### Exact references

- Specific heat: $-\beta^2\partial_\beta E_M(\beta)$ at fixed $M$, from the exact energies of `trapped_bosons`, `ti_energy_2`, `chin_energy_2` (§11, §17, §23), `free_bosons` (free particles on the torus are sampled exactly for every $M$), `hard_rod_pair` (two hard rods on a ring), and `trapped_pair` (two Lieb-Liniger bosons in a harmonic trap), differentiated by a central difference in $\beta$ with $\tau = \beta/M$.
- Pressure: $(\beta d L^{d-1})^{-1}\partial_L \ln Z$ from the exact $Z_N(L)$ of free bosons on the torus, $Z_N = \frac{1}{N}\sum_k z_k Z_{N-k}$ (§11), from `hard_rod_pair` for two hard rods on a ring, and from the transfer matrix of two particles on a ring (`pair_ring_lnz`, one factor $K D_j$ per slice with the weights of the action and, for bosons, the swapped closure $\mathrm{Tr}(S\prod_j K D_j)$), differentiated by a central difference in $L$. Free links are sampled exactly, so the free test checks the image sum, and the pair tests check isotropic, exact-propagator, and coupled-force scaling.
- Per-configuration oracle (`test/system/derivative_matrix_*.jl`): `Pressure` is verified against $\partial_{s,L} \ln W$ (`scale_cell`) and `SpecificHeat` against $\tau^2 \partial_\tau^2 \ln W = -M \tau^2 \partial_\tau E_{\text{th}}$ (via Richardson first difference of `ThermodynamicEnergy`, reusing the prepared tables cached by `TimeStep`) across every accepted interaction, action, and `InteractionSum` cell to $10^{-6}$ of the largest term.

## 36. A sum of interactions (`InteractionSum`)

### The weight

Let the interaction be $U = U_1 + \dots + U_K$ with terms $k \in \mathcal{E}$ (exact pair propagators) or $k \in \mathcal{P}$ (pair potentials, with or without bead terms). The link weight of a pair is
$$\rho_0(r, r'; \tau)\, \exp\Big(\sum_k u_k(r, r'; \tau)\Big),$$
with $u_k = \ln(\rho_k/\rho_0)$ for $k \in \mathcal{E}$ and $u_k = -\tfrac{\tau}{2}\,(U_k(r) + U_k(r'))$ for $k \in \mathcal{P}$. The weight of a closed path of a system of $N$ particles is the product of the free links, the pair weights of every pair at every slice, and the slice terms of the action. Each factor of the product over terms is the weight that the term alone would give, so the sum needs no term of its own: `pair_action` of the sum is $\sum_k u_k$, and every quantity that is linear in the pair action (the slice action, its $\tau$ derivative, the bead term $-\tfrac{\tau}{2}(g + g')$, the virial of the link, the self-energy) is the sum over the terms. A sum of pair potentials is the pair potential $\sum_k U_k$.

### Fourth-order actions

The slice term of bead $j$ is $\tau\,[c_j (V + \sum_{p<q}\sum_{k\in\mathcal{P}} U_k(x_p - x_q)) + d_j \tau^2 \lambda \sum_p |F_p|^2]$ with the total force of the potentials,
$$F_p = \nabla V(x_p) + \sum_{q \neq p}\sum_{k \in \mathcal{P}} \nabla U_k(x_p - x_q).$$
The gradient of a sum is the sum of the gradients, and the square of a sum has cross terms: with $G_p^{k} = \sum_{q\neq p}\nabla U_k(x_p - x_q)$,
$$|F_p|^2 = |\nabla V|^2 + 2\nabla V\cdot\sum_k G_p^k + \sum_k |G_p^k|^2 + 2\sum_{k<l} G_p^k\cdot G_p^l.$$
The cross terms $G^k\cdot G^l$ between two potentials are present because the package builds $F_p$ from the summed gradient and then squares it. The virial estimators contract the Hessian of the same sum (§17), $\nabla\nabla\sum_{k\in\mathcal P}U_k = \sum_{k\in\mathcal P}\nabla\nabla U_k$: with an anisotropic term the tensor of the sum adds the tensors of the anisotropic terms (`pair_hessian_vec`) and $g_k\,\delta_{ab} + (h_k - g_k)\,r_ar_b/r^2$ of each isotropic one, so the sum has the tensor when every potential term has its Hessian. The exact propagators are not part of $F_p$, as for a single exact interaction: their weight is a factor of the link at every slice, whatever the action. Under `Chin` the slice weights $c_j, d_j$ apply to the potential terms alone, so the $\mathcal{P}$ part of the pair action at slice $j$ is $c_j$ times that of the primitive action and the $\mathcal{E}$ part is not weighted. The oracle `log_weight` evaluates this term by term from the interface, independently of the cached forces of the sampler, and the derivative matrix compares every estimator with its central difference.

### Image conventions in a periodic cell

In a periodic cell of side $L$ each factor of the link weight is the one its term has on its own, so each term reads the link with its own image convention. An exact propagator reads the relative link jointly (§18, `link_geometry`): with $r, r'$ the minimum images of the separation at the two slices and $D = \Delta a - \Delta b$ the difference of the minimum-image links of the two particles, the end nearer to contact keeps its minimum image and the other end is $r + D$ (or $r' - D$). A pair potential alone is periodic through the minimum image of each bead, $-\tfrac{\tau}{2}(U_k(|r|) + U_k(|r'|))$. The finite-$M$ link weight of the sum under the primitive action is therefore
$$\rho_0\,\prod_{k\in\mathcal{E}} \frac{\rho_k(r, r + D; \tau)}{\rho_0(r, r + D; \tau)}\;\exp\Big(-\frac{\tau}{2}\sum_{k\in\mathcal{P}} \big(U_k(|r|) + U_k(|r'|)\big)\Big),$$
and under the fourth-order actions the $\mathcal{P}$ factor is the slice term above, which reads the minimum images on each slice. The two readings differ only on a link through the antipode, $D \neq r' - r$, where $r + D$ and $r'$ are a lattice vector apart, so $|r + D| \geq L/2$ along that axis while $|r'| \leq L/2$. A potential read at $r + D$ would then take a value other than its own: for a harmonic pair potential $\tfrac{\kappa}{2}(|r+D|^2 - |r'|^2)$, not small, on every link through the antipode. The pair loops therefore pass a sum the reading $(r^2, r'^2_{\text{joint}}, D^2)$ of its exact propagators together with the minimum-image ends $(|r|^2, |r'|^2)$, and each term takes its own (`link_reading`, `term_link`); a pair potential reads only the two ends. For any other interaction the reading is the three numbers alone. A single interaction reads one convention throughout: an exact propagator the joint one by definition, a pair potential the minimum image, in the moves, the estimators and the event chain alike.

The test is two bosons on a ring of side $L = 10\sqrt{2\lambda\tau}$ with the Lieb-Liniger propagator (`LiebLinigerInteraction(2.0)`) and a harmonic pair potential ($\kappa = 0.3$) at $\beta = 1$, $M = 4$, $\lambda = 1/2$, whose exact finite-$M$ energy from the transfer matrix of the pair on the torus, each term with its own reading, is $1.4497$; with the potential read jointly it would be $1.4700$.

### Folds over the pairs of a cell search

The checkerboard fold and the workgroup kernel sum over the pairs that a cell search finds at slice $j$, the pairs with $|r_j| \leq r_c$ for the cutoff $r_c$ of the sum, the largest of its terms. A quantity linear in the pair action is then a sum over $j$ of a contribution of slice $j$, and each term contributes in its own form. An exact propagator contributes its link $j \to j+1$, read jointly; a finite-range exact propagator vanishes when either end is beyond its range, so every nonzero link has $|r_j|$ inside the search. A pair potential contributes at bead $j$ alone, read at the minimum image of that bead: the link form $-\tfrac{\tau}{2}(U_k(|r_j|) + U_k(|r_{j+1}|))$ summed over the links gives each bead the weight $\tau$ once, so the contribution of slice $j$ is $-\tau\,U_k(|r_j|)$ (times $c_j$ under the fourth-order actions), and it vanishes when $|r_j| > r_c$. Reading a pair potential on the link instead would lose the half $-\tfrac{\tau}{2}U_k(|r_{j+1}|)$ of every pair that is beyond $r_c$ at $j$ and inside it at $j+1$, since the search does not hold that pair at $j$. For the energy the contribution of slice $j$ is $\sum_{k\in\mathcal{E}} \partial_\tau u_k(r_j, r_{j+1}) + \sum_{k\in\mathcal{P}} U_k(|r_j|)$, with the sign of the estimator. For the centroid virial it is
$$\sum_{k\in\mathcal{E}} \Big(-\partial_\tau u_k - \frac{\nabla u_k\cdot\delta}{2\tau}\Big)_{j \to j+1} + c_j \sum_{k\in\mathcal{P}} \Big(U_k(|r_j|) + \tfrac12 \nabla U_k(r_j)\cdot\delta r_j\Big),$$
with $\delta$ the deviations from the centroids of §9.1: the host loop, the checkerboard fold and the workgroup kernel call one function for it (`centroid_pair_virial`), which takes every term in its own form, so that the three agree to rounding on every configuration.

### Reach

A pair is outside the reach of the sum when it is outside the reach of every term, so the range, the cutoff and the core radius of the sum are the largest of the terms: the cell list and the pruning of the pair loops are built for the largest range, and a term with a shorter range evaluates to zero outside its own.

### The event rate of the event chain

The weight of the sum is the product of the factors of its terms, so the event chain uses the factorised filter of Michel, Kapfer and Krauth (J. Chem. Phys. 140, 054116): each term $k$ of a pair has its own exponential budget, drawn independently with the rate of the term, and the first event of all budgets is the event of the sum. The events of a pair are those of the superposition of the Poisson processes of the factors, with rate $\sum_k \max(0, -\partial_s u_k)$ along the displacement $s$, which is at least the rate $\max(0, -\sum_k \partial_s u_k)$ of the filter on the sum. Global balance of the lifted chain holds factor by factor: an event of term $k$ lifts the motion to the partner $q$ of the pair, and the flow out of a configuration through the events of term $k$ less the flow into it through the reversed events of term $k$ is $\max(0, -\partial_s u_k) - \max(0, \partial_s u_k) = -\partial_s u_k$, so the net flow summed over the terms is $-\partial_s \sum_k u_k$, the change of the weight of the sum along the motion, which is the condition for the weight of the sum to be stationary. The code gives each term the distance found so far as its upper limit, which shortens the search and does not change the first event. The move is available when every term has an event rate.

### The parameter derivative

`Parameter.Interaction` differentiates the common strength $\alpha$ of the sum, $\alpha\sum_k u_k$ at $\alpha = 1$. The pair action is linear in $\alpha$, so $\partial_\alpha u = u$ and every derivative of §33 is the corresponding quantity of the sum itself: the derivative of the slice action is the slice action, that of the virial is the virial. For `ScaledInteraction(S, α)` of a sum the same holds at every $\alpha$, including $\alpha = 0$: the weight is $\alpha \sum_k u_k$ and its derivative $\sum_k u_k$, the quantity of the unscaled sum.

`Parameter.InteractionTerm(k)` differentiates the parameter $\theta_k$ of the term $k$ alone, the parameter that `Parameter.Interaction` has for $U_k$ on its own, the other terms fixed. The weight is a product over the terms, so on the links $\partial_{\theta_k} \ln W$ is the derivative of the factor of term $k$, read in the convention of that term on every link and with the slice weights $c_j$ where $U_k$ is a pair potential under `Chin`. The force term does not factorise: with the total force $F_p = \nabla V + \sum_l G_p^l$,
$$\partial_{\theta_k} |F_p|^2 = 2\, F_p \cdot \partial_{\theta_k} G_p^k,$$
which holds the cross terms of term $k$ with every other potential and vanishes for an exact propagator, which is not part of $F_p$. The virial and centroid-virial derivatives take the same form with term $k$ in place of the interaction in every derivative of the pair potential and $F_p$, $\nabla\nabla U$ of the sum elsewhere. For a sum whose terms each carry a strength, $\sum_k \partial_{\theta_k} = \partial_\alpha$ at $\alpha = 1$; a term of `ScaledInteraction(S, α)` is $\alpha U_k$, whose parameter is its own scale.

### An anisotropic term next to a term without bead terms

An anisotropic term $k \in \mathcal{A}$ (Ewald) is a pair potential of the displacement vector, $u_k = -\tfrac{\tau}{2}(U_k(\mathbf{r}) + U_k(\mathbf{r}'))$ with $\mathbf{r}, \mathbf{r}'$ the minimum-image separation vectors of the two ends of the link; it is not a function of $(r^2, r'^2, d^2)$. When every term has bead terms the pair loops read the beads alone and each term takes its bead term $g_k(\mathbf{r})$. A term without bead terms (an exact propagator, a harmonic pair potential) reads the link, so a sum of the two kinds carries both readings on every link: the link of the sum is the reading of its other terms, $(r^2, r'^2_{\text{joint}}, D^2, |r|^2, |r'|^2)$ as above, followed by the two separation vectors $\mathbf{r}, \mathbf{r}'$ (`vector_link`, `link_reading`). The pair action of the link is
$$-\frac{\tau}{2}\sum_{k \in \mathcal{A}} \big(c_j\, U_k(\mathbf{r}) + c_{j+1}\, U_k(\mathbf{r}')\big) + \sum_{k \notin \mathcal{A}} u_k(\text{its reading}),$$
with $U_k(\mathbf{r})$ the bead term $g_k$ of the bead pair at slice $j$ and $c_j, c_{j+1}$ the slice weights of the two ends under `Chin` (1 otherwise), since the anisotropic terms are pair potentials. Each factor is again the one its term has alone, read in its own convention, and the same link enters every move, estimator and kernel that reads a pair: the moves and the workgroup kernel through `pair_link`, the energy through the $\tau$ derivative of the same sum, the force term through the summed gradient $\sum_{k\in\mathcal{P}\cup\mathcal{A}}\nabla U_k(\mathbf{r})$. The vectors are filled only for such a sum; for any other interaction the reading is unchanged. The deterministic checks compare the estimators of a Coulomb term next to a harmonic pair potential with the finite differences of the weight (`test/system/derivative_matrix_d.jl`), the move ratios of a Coulomb term next to an exact propagator under `Chin` with the oracle, and the weight and the linear estimators of that sum with the terms evaluated separately, $X_{A+B} = X_A + X_B - X_{\text{free}}$, to $10^{-12}$; no exact finite-$M$ value exists for an Ewald term, whose two-body problem is a point of a six-dimensional torus, so the kernels of `KernelEx(KernelAbstractions.CPU())` are compared with the host loop on the same chain (`test/gpu/anisotropic_sum.jl`).

## 37. Grand-canonical and tabulated population annealing, and unified tempering executors

This section extends §25 (population annealing) to the grand-canonical ensemble, worm moves,
per-$\tau$ tabulated pair propagators, and `CheckerboardEx`, and records the exactness of
running `Tempering` (§21) on `KernelEx` and `CheckerboardEx` (ADR 0158).

### Grand-canonical and worm-move population annealing

In the extended worm configuration space $\mathcal{Z} \cup \mathcal{G}$ (§12) at inverse
temperature $\beta = M\tau$, chemical potential $\mu$, and frozen `OpenClose` sector weight
$w_0$ shared by all $R$ replicas, the unnormalised finite-$M$ configuration weight is

$$
\ln W_{\mathrm{ext}}(X; \tau, U) =
  -\frac{d}{2} L_{\mathrm{present}}(X) \ln(4\pi\lambda\tau)
  + \sum_{\text{present links}} \ln \tilde\rho_0(\cdot; \tau)
  - S_{\mathrm{pot}}(X; \tau)
  + S_{\mathrm{pair}}(X; \tau, U)
  + M\tau \mu N
  + \mathbf{1}_{X \in \mathcal{G}} \ln C(N; \tau, w_0, \bar m),
$$

where $L_{\mathrm{present}}(X) = NM - g$ is the number of present links ($g = 0$ in
$\mathcal{Z}$ and $g = \text{worm\_gap}(X) \in \{1,\dots,\bar m\}$ in $\mathcal{G}$), and
$C(N; \tau, w_0, \bar m) = w_0 (4\pi\lambda \bar m \tau)^{-d/2} / (N M \bar m)$.
The extended partition function is

$$
Z_{\mathrm{ext}}(\beta, w_0) = \Xi_M(\beta, \mu) + G_M(\beta, \mu, w_0),
$$

with physical grand-canonical partition function $\Xi_M(\beta, \mu)$ in $\mathcal{Z}$ (or
canonical $Z_M(\beta)$ when particle number is fixed) and equilibrium Z-sector probability
$p_Z(\beta, w_0) = \Xi_M(\beta, \mu) / Z_{\mathrm{ext}}(\beta, w_0)$.

Between stage $k - 1$ ($\tau_{k-1} = \beta_{k-1}/M$, interaction $U_{k-1}$) and stage $k$
($\tau_k = \beta_k/M$, interaction $U_k$) at fixed $w_0$ and $\mu$, the importance log-weight
of replica $c$ (`pa_log_weight`) is

$$
\ln w_c = \ln W_{\mathrm{ext}}(X_c; \tau_k, U_k) - \ln W_{\mathrm{ext}}(X_c; \tau_{k-1}, U_{k-1})
$$

$$
= (\beta_k - \beta_{k-1})\mu N_c
  + \frac{d}{2}\bigl(L_{\mathrm{present}}(X_c) + \mathbf{1}_{X_c \in \mathcal{G}}\bigr)\ln\!\frac{\tau_{k-1}}{\tau_k}
  + \sum_{\text{present links}} \bigl[\ln\tilde\rho_0(\cdot; \tau_k) - \ln\tilde\rho_0(\cdot; \tau_{k-1})\bigr]
$$

$$
  - \bigl[S_{\mathrm{pot}}(X_c; \tau_k) - S_{\mathrm{pot}}(X_c; \tau_{k-1})\bigr]
  + \bigl[S_{\mathrm{pair}}(X_c; \tau_k, U_k) - S_{\mathrm{pair}}(X_c; \tau_{k-1}, U_{k-1})\bigr]
  - \bigl[S_{\mathrm{force}}(X_c; \tau_k) - S_{\mathrm{force}}(X_c; \tau_{k-1})\bigr],
$$

where the extra $\mathbf{1}_{X_c \in \mathcal{G}}$ in the logarithmic normalisation comes
from $\ln C(N_c; \tau_k, w_0, \bar m) - \ln C(N_c; \tau_{k-1}, w_0, \bar m) = \frac{d}{2}\ln(\tau_{k-1}/\tau_k)$.
Taking the expectation under $\pi_{\mathrm{ext}}(\beta_{k-1}, w_0) = W_{\mathrm{ext}}(\cdot; \tau_{k-1}, U_{k-1}) / Z_{\mathrm{ext}}(\beta_{k-1}, w_0)$ gives

$$
\mathbb{E}_{k-1}[w] = \frac{Z_{\mathrm{ext}}(\beta_k, w_0)}{Z_{\mathrm{ext}}(\beta_{k-1}, w_0)}.
$$

Systematic resampling with weights proportional to $w_c$ maps the population from
$\pi_{\mathrm{ext}}(\beta_{k-1}, w_0)$ to $\pi_{\mathrm{ext}}(\beta_k, w_0)$, copying the
full configuration state $(r, \mathrm{next}, \mathrm{prev}, N, \mathrm{head}, \mathrm{slice}, \mathrm{gap}, \mathrm{limit})$
and refreshing caches for $(\beta_k, \tau_k, U_k)$. Frozen-step equilibration leaves
$\pi_{\mathrm{ext}}(\beta_k, w_0)$ invariant, so every equilibration step at stage $k$ has
marginal Z-sector probability $p_Z(\beta_k, w_0)$.

Converting the extended-space stage factor $Q_k^{\mathrm{ext}}$ to the physical Z-sector
partition-function ratio uses the exact identity

$$
\frac{\Xi_M(\beta_k, \mu)}{\Xi_M(\beta_{k-1}, \mu)}
= \frac{Z_{\mathrm{ext}}(\beta_k, w_0)}{Z_{\mathrm{ext}}(\beta_{k-1}, w_0)}
  \cdot \frac{p_Z(\beta_k, w_0)}{p_Z(\beta_{k-1}, w_0)}.
$$

With $\hat p_Z(k)$ estimated by averaging $\mathbf{1}_{X \in \mathcal{Z}}$ across the
resampled snapshot and the frozen-step equilibration sweeps of stage $k$ (and $\hat p_Z(0)$
across the frozen second half of `thermalise_initial` at the pooled weight $w_0$), each stage
records $\ln Q_k = \ln Q_k^{\mathrm{ext}} + \ln \hat p_Z(k) - \ln \hat p_Z(k - 1)$. All
intermediate $\ln \hat p_Z(1), \dots, \ln \hat p_Z(K-1)$ cancel identically in the sum, so

$$
\sum_{k=1}^K \ln Q_k = \sum_{k=1}^K \ln Q_k^{\mathrm{ext}} + \ln \hat p_Z(K) - \ln \hat p_Z(0)
$$

estimates $\ln(\Xi_M(\beta_K, \mu) / \Xi_M(\beta_0, \mu))$ (and $-\sum_k \ln Q_k$ estimates
$\Delta(\beta\Omega) = \beta_K \Omega_M(\beta_K, \mu) - \beta_0 \Omega_M(\beta_0, \mu)$).
When no `OpenClose` move is present, $p_Z \equiv 1$ and $\ln Q_k = \ln Q_k^{\mathrm{ext}}$
reduces identically to §25.

### Per-$\tau$ tabulated pair propagators in `anneal!`

For an interaction whose prepared propagator is tabulated at a single time step $\tau$
(`ContactInteraction`, `PairPotentialInteraction`, or a `ScaledInteraction` / `InteractionSum`
containing one), `prepare_interaction` builds a concrete table $U_k$ at every $\tau_k = \beta_k / M$
of the schedule. In `cached_log_weight_ratio`, the pair-action difference evaluates $u_{\mathrm{pair}}(U_k; \tau_k)$
on each present link pair against the cached (or $U_{k-1}$) value at $\tau_{k-1}$, matching
$\ln W(X; \tau_k, U_k) - \ln W(X; \tau_{k-1}, U_{k-1})$ exactly.

### `Tempering` on `KernelEx` and `CheckerboardEx`

Running `Tempering` (§21) on `KernelEx` or `CheckerboardEx` packs the $K$ rung setups into
`RungSlot`s in one `Chains` batch ($L = 1$ ladder) and applies the same DEO swap kernel
(`deo_swap_pair!`, keyed by `ladder_key(t.seed)` so every adjacent pair draws from the same
Philox stream as `SerialEx` / `ThreadedEx` / `MPIEx`) after every `swap_every` sweeps. On
`CheckerboardEx`, each checkerboard sweep leaves every rung's target distribution $\pi_k$
invariant (§28, §29, §38) and maintains `s.pot`, while leaving `s.pairs` empty (`keep_pair_cache = false`)
and synchronising bounds, cells, and coupled force caches (`cb_sync_system_caches!`) before each
DEO swap round so `deo_swap_pair!` computes exact pair and fourth-order force actions directly from
`s.r`. The combined kernel of checkerboard sweeps and DEO swaps therefore leaves $\prod_{k=1}^K \pi_k$
invariant.

**Validated by** `test/moves/population_annealing.jl` (the weight of a stage without steps against
`log_weight` to $10^{-12}$ in `Sector.Z`, `Sector.G`, `ContactInteraction`, and
`PairPotentialInteraction`; exact finite-$M$ `GrandCanonical` $\Delta(\beta\Omega)$, $\langle E\rangle$,
and $\langle N\rangle$; 2D `ContactInteraction` $\Delta(\beta F)$ and energy; `CheckerboardEx`
exact finite-$M$ $\Delta(\beta F)$ and energy), `test/system/tempering.jl` (exact finite-$M$
stationarity and adaptive schedules on `KernelEx(HostLoop())` and `CheckerboardEx(HostLoop())`),
`test/system/tempering_state_files.jl` (bit-identical checkpoint resume on `KernelEx` and
`CheckerboardEx`), `test/gpu/tempering.jl` (`KernelAbstractions.CPU()` vs `HostLoop()` parity),
and `test/system/matrix_runlevel.jl` (zero run-level driver debt rows remaining).

## 38. Checkerboard fourth-order actions, grand-canonical worms, and wide-worldline fallback (`CheckerboardEx`)

This section extends the checkerboard spatial domain decomposition of §28 and §29 to fourth-order actions (`TakahashiImada`, `Chin`), the `GrandCanonical` ensemble with worm moves (`OpenClose`, `AdvanceRecede`, `Swap`), and whole-worldline displacements on wide worldlines (issue #408).

### 38.1 Fourth-order locality and coupled-force checkerboard passes

Under `TakahashiImada` (§17) and `Chin` (§23), the potential and force action on time slice $j$ is
$$S_j = \tau\, c_j \Big(\sum_{p} V(x_{p,j}) + \sum_{p < q} U_{\mathcal{P}}(|x_{p,j} - x_{q,j}|)\Big) + w_j \sum_{p} |F_{p,j}|^2,$$
with slice weights $(c_j, d_j)$ equal to $(1, 1/12)$ for `TakahashiImada` and the parity weights of §23 for `Chin`, force weight $w_j = d_j \tau^3 \lambda$, and total force
$$F_{p,j} = \nabla V(x_{p,j}) + \sum_{q \neq p} \nabla U_{\mathcal{P}}(x_{p,j} - x_{q,j}).$$
Exact pair propagators $U_{\mathcal{E}}$ contribute link weights $u_{\mathcal{E}}(r_j, r_{j+1})$ and do not enter $F_{p,j}$.

**Uncoupled fourth-order actions** (`coupled_forces(s) == false`: `NoInteraction` or exact pair propagators alone). The force $F_{p,j} = \nabla V(x_{p,j})$ depends only on bead $(p, j)$ itself. Folded into the single-bead potential $W_j(x) = c_j V(x) + d_j \tau^2 \lambda |\nabla V(x)|^2$, the spatial interaction range remains $r_c$, so the stride-2 checkerboard grid with cell width $h = L / n_c > r_c$ ($2^d$ colours) is unchanged. To avoid concurrent writes to `s.work.gradient`, built-in potentials (`NoPotential`, `HarmonicTrap`, `OpticalLattice`, `StandingWaves`) evaluate $(V, \nabla V)$ in registers; custom `AbstractPotential` types use a per-`(cell, slice, chain)` scratch buffer `grad_buf` of shape `(D, ntotal, M, R)`.

**Coupled fourth-order actions** (`coupled_forces(s) == true`: a finite-range primitive pair potential with cutoff $r_c$, possibly inside `ScaledInteraction` or `InteractionSum`). Moving bead $(p, j)$ from $x$ to $x'$ changes both $F_{p,j}$ and the forces $F_{q,j}$ of every neighbour $q$ with $|x_{q,j} - x| \le r_c$ or $|x_{q,j} - x'| \le r_c$. Consequently, the squared-force change
$$\Delta(|F_j|^2) = |F'_{p,j}|^2 - |F_{p,j}|^2 + \sum_{q \in \mathcal{N}_j(p)} \big(|F'_{q,j}|^2 - |F_{q,j}|^2\big)$$
couples bead $p$ to any other moving bead $p'$ that shares a neighbour $q$, i.e. up to distance $|x_{p,j} - x_{p',j}| \le 2 r_c$. On a stride-2 checkerboard of $2^d$ colours, distinct cells of the same colour are separated by at least one full cell width $h = L / n_c$ along at least one axis. Requiring
$$h = \frac{L}{n_c} > 2 r_c \qquad (L > 8 r_c \text{ for } n_c \ge 4 \text{ even})$$
guarantees that for any two beads $p \in C_1$ and $p' \in C_2$ in distinct same-colour cells, no third bead $q$ can simultaneously lie within $r_c$ of both $p$ and $p'$ (by the triangle inequality, $|x_p - x_{p'}| \le |x_p - x_q| + |x_q - x_{p'}| \le 2 r_c < h$, contradiction). Therefore:
1. Every neighbour $q$ of $p$ lies in the $3^d$ Moore neighbourhood of $C_1$ and is disjoint from the $r_c$-neighbourhood of every other active cell $C_2$ of the same colour.
2. Concurrent evaluation of $\Delta(|F_j|^2)$ and in-place updates of `s.force_cache.forces[:, j, q]` across all cells of one colour are completely race-free and reproduce the exact sequential acceptance ratio.
3. For 2-particle permutation updates (`cb_update_permute_cell!`) on slices $j \in (j_0 + 1):M$, both $p$ and $q$ stay inside cell $C$, so the same $h > 2 r_c$ bound makes simultaneous permutation force updates across same-colour cells race-free.

A stride-3 colouring ($3^d$ colours with $h > r_c$) would relax the box bound to $L > 6 r_c$ in exchange for $3^d / 2^d = 3.375\times$ more colour launches in 3D; stride-2 with $h > 2 r_c$ preserves the existing $2^d$ colour schedule and kernel structure.

On slice $j$, the bead-update acceptance ratio is
$$A(x \to x') = \min\!\Big(1, \exp\!\big(-\tau (W_j(x') - W_j(x)) + \Delta U_{\text{pair}} - w_j \Delta(|F_j|^2)\big)\Big),$$
where $W_j(x) = c_j (V(x) + v_{\text{self}})$ when `coupled_forces(s)` holds, and $\Delta U_{\text{pair}}$ carries the slice weight $c_j$ on every primitive pair-potential term (with exact propagators unweighted). The `ThermodynamicEnergy` cell fold evaluates the exact finite-$M$ energy derivative of §17 and §23, adding $3 d_j \tau^2 \lambda |F_{p,j}|^2$ per bead and multiplying primitive pair terms by $c_j$.

### 38.2 Grand-canonical ensemble and worm moves on `CheckerboardEx`

In `GrandCanonical` (or `Canonical` with worm moves), each chain carries $N \in 0:\text{capacity}$ worldlines and an optional open worm in `Sector.G` with head $(p_h, j_h)$ and tail $(p_t, j_t)$ separated by `gap` absent links.

1. **Per-slice cell list and present beads.** `cb_build_slice_cells` inserts only present beads (`bead_present(s, p, j)`), indexing particles $p \in 1:N$ inside buffers sized to `capacity(s)`.
2. **Bead pass in `Sector.G`.** The single-bead Levy bridge update requires both adjacent links $(j-1 \to j)$ and $(j \to j+1)$ to be present, so `cb_update_bead_cell!` skips the worm head $(p_h, j_h)$ and tail $(p_t, j_t)$ and updates every present interior bead. Because neither head nor tail moves during the bead pass, their identities are invariant and detailed balance holds identically on every interior bead.
3. **Pair weights at the worm head and tail.** In `Sector.G`, pair actions sum over pairs of present links (§12, `src/log_weight.jl`). For a primitive pair potential with `has_bead_terms(U) == true`, each present link $(q, j) \to (q', j+1)$ contributes $-\tfrac{\tau}{2}(c_j U_j + c_{j+1} U_{j+1})$. Therefore, when interior bead $(p, j)$ interacts with another present bead $(q, j)$, the pair weight is
$$w_q = \frac{1}{2}\Big(\mathbf{1}[\text{link}(q, j) \text{ present}] + \mathbf{1}[\text{link}(q_{\text{prev}}, j-1) \text{ present}]\Big),$$
which equals $1$ for every interior bead $q$ and $\tfrac{1}{2}$ when $(q, j)$ is the worm head or tail (and $0$ only if a single-bead worm has both links absent). For interactions without bead terms (`!has_bead_terms(U)`), the forward link $j$ and backward link $j-1$ are each included if and only if `link_present(s, q, j)` and `link_present(s, q_prev, j_prev)` respectively. By contrast, the fourth-order force sum $\sum_{p \text{ present}} |F_{p,j}|^2$ sums over all present beads on slice $j$, including head and tail at weight $1$, matching the present-bead slice cell list.
4. **Permutation pass in `Sector.G`.** `cb_update_permute_cell!` acts only in `Sector.Z` with $N \ge 2$; in `Sector.G` it returns $(0, 0)$ (bosonic exchange in `Sector.G` is sampled by `Swap`).
5. **Worm pass per chain.** When the move tuple contains worm moves (`OpenClose`, `AdvanceRecede`, `Swap`), each checkerboard sweep concludes with $K_{\text{worm}} = \max(4, \min(\text{capacity}, 16))$ calls to the canonical `select_and_step!` per chain (parallel across chains $1:R$ on both `HostLoop` and device backends) after synchronising system caches (`cb_sync_system_caches!`). Because $K_{\text{worm}}$ depends only on the fixed `capacity` and not on the instantaneous particle number $N$, the worm pass is strictly state-independent and preserves detailed balance across particle-number changes.
6. **Sector-gated observation.** Every parallel observable kernel (`ThermodynamicEnergy`, `WindingNumber`, `WindingSuperfluidFraction`, `CentroidVirialEnergy`, `PairCorrelation`, `DensityITCF`) and `cb_observe_host_tuple!` gates sampling on `observes(o, sector(s))` and reads `nparticles(s)` per chain, while grand-canonical G-sector estimators (`GreensFunction`, `OneBodyDensityMatrix`, `CondensateFraction`, `RegionDensityMatrix`) and `Compressibility` run through `sample!` / `observe_kernel!` with synced caches and per-chain observer streams.

### 38.3 Wide-worldline whole-cycle `Displace` fallback (issue #408)

The cell-parallel whole-worldline checkerboard pass (§28) requires a grid of $n_{\text{wl}} \ge 4$ even cells per axis with cell width $h_{\text{wl}} > r_c + 2 r_{\max}$, where $r_{\max} = \max_{1 \le p \le N} r_p$ is the largest worldline radius, and updates 1-cycles (`next[p] == p`) in `Sector.Z` without coupled forces. Whenever any of these preconditions fails for chain $c$:
- wide worldlines: $L / (r_c + 2 r_{\max}) < 4$ (as in bulk $^4\text{He}$ with $r_c = 4.5$, $L = 20$, where $r_{\max} \gtrsim 0.5$ violates $r_c + 2 r_{\max} < 5$),
- coupled fourth-order forces (`coupled_forces(s) == true`),
- an open worm (`worm_open(s) == true`), or
- every particle belongs to a multi-particle exchange cycle (`!has_one_cycle`),

chain $c$ selects `wl_mode[c] = 0` (when $N > 0$, and `-1` when $N = 0$) and runs `worldline_sweeps * N` whole-cycle `Displace` proposals via the canonical `attempt!(d_move, s, Solo(s))` (parallel across chains $1:R$ on both `HostLoop` and device backends), counting directly into `Displace` and feeding the adaptive step tuner with bounds $[10^{-3} s_{\max}, s_{\max}]$ where $s_{\max} = L / (2 n_c)$ for `wl_mode == 1` and $s_{\max} = L / 2$ for `wl_mode == 0`.

**Detailed balance of mode selection.** A rigid worldline or cycle translation `Displace` preserves the particle number $N$, the permutation `next`, the worm state, `coupled_forces`, and every individual worldline radius $r_p$ (hence $r_{\max}$). Therefore `wl_mode[c]` is an exact invariant of the worldline pass: forward and reverse transitions always choose the identical branch (`wl_mode == 1` cell-parallel or `wl_mode == 0` whole-cycle), preserving exact detailed balance while guaranteeing `attempts(Displace) > 0` whenever `worldline_sweeps > 0` and $N > 0$.

## 39. Collective winding shear (`Wind`) and exact fast tempering swaps

### 39.1 Collective cyclic winding shear (`Wind`)

Consider a closed configuration $X = (r, \text{next})$ of $N \ge 1$ bosons with $M$ slices in a $d$-dimensional periodic box $[-L/2, L/2)^d$. On a one-dimensional ring with a hard core (`HardRodInteraction`) or strong contact repulsion (`LiebLinigerInteraction` at large $\gamma$), two worldlines cannot cross, so every permutation between the identity and the cyclic $N$-cycle has near-zero weight. Two-particle exchanges (`Permute`) then cannot reach the winding sectors $W \neq 0$ for $N \ge 3$ (#314, ADR 0125).

The collective winding shear `Wind` changes the total winding number along one axis by $\Delta W_\alpha = \pm 1$ in a single step while preserving the non-crossing structure of one-dimensional worldlines and without dependence on $M$.

**Proposal.** Draw an axis $\alpha \in \{1, \dots, d\}$ and a direction $\sigma \in \{+1, -1\}$ uniformly (probability $1/(2d)$ each). Order the $N$ particles $o_1, \dots, o_N$ by their coordinate $r[\alpha, 1, p]$ at slice $1$ ascending, breaking exact ties by particle label $p$ ascending. Define the cyclic neighbour permutation
$$\pi_\sigma(o_k) = o_{k + \sigma \pmod N}, \qquad k = 1, \dots, N,$$
so that $\pi_{-\sigma} = \pi_\sigma^{-1}$. For each particle $p \in \{1, \dots, N\}$, let $q = \text{next}[p]$ and $q' = \pi_\sigma(q)$. Define the shift vector $\Delta_p \in \mathbb{R}^d$ from $x_q(1)$ to $x_{q'}(1)$:
- Along axis $\alpha$, for $N = 1$ take $\Delta_p^{(\alpha)} = \sigma L$. For $N \ge 2$ take the exact ring gap in the direction $\sigma$:
  $$\Delta_p^{(\alpha)} = \begin{cases}
  r[\alpha, 1, q'] - r[\alpha, 1, q] + L\, \mathbb{1}[q = o_N], & \sigma = +1, \\
  r[\alpha, 1, q'] - r[\alpha, 1, q] - L\, \mathbb{1}[q = o_1], & \sigma = -1.
  \end{cases}$$
  Summing over all $p \in \{1, \dots, N\}$ (since $\text{next}$ is a bijection) gives $\sum_{p=1}^N \Delta_p^{(\alpha)} = \sigma L$ identically.
- Along every other axis $\beta \neq \alpha$, take the minimum-image displacement $\Delta_p^{(\beta)} = \operatorname{min\_image}(r[\beta, 1, q'] - r[\beta, 1, q], L)$. If any pair lies on the exact antipode $|r[\beta, 1, q'] - r[\beta, 1, q]| = L/2$ where $\operatorname{min\_image}(b - a, L) \neq -\operatorname{min\_image}(a - b, L)$, the proposal is refused symmetrically (the condition is invariant under exchanging $a$ and $b$).

Now define the deterministic map $T_{\alpha, \sigma}(r, \text{next}) = (r', \text{next}')$ by
$$r'[c, j, p] = \operatorname{wrap}\!\left(r[c, j, p] + \frac{j - 1}{M}\, \Delta_p^{(c)},\; L\right), \quad j = 1, \dots, M, \qquad \text{next}'[p] = \pi_\sigma(\text{next}[p]).$$

**Reversibility and Jacobian.**
1. At slice $j = 1$, $(j - 1)/M = 0$, so $r'[:, 1, p] = r[:, 1, p]$ for every particle $p$. Neither the coordinates nor the particle labels at slice $1$ change, so the sorted order $(o_1, \dots, o_N)$ and the cyclic permutation $\pi_\sigma$ are strictly invariant under $T_{\alpha, \sigma}$.
2. In the transformed configuration, particle $p$ has $\text{next}'[p] = q' = \pi_\sigma(q)$. Applying $T_{\alpha, -\sigma}$ maps $\text{next}''[p] = \pi_{-\sigma}(q') = q = \text{next}[p]$, and its shift vector is the gap from $x_{q'}(1)$ back to $x_q(1)$, which satisfies $\Delta_p'(-\sigma) = -\Delta_p(\sigma)$ identically for every $p$ and every axis (including exact coordinate ties, where $q = o_N$ wraps forward by $+L$ and $q' = o_1$ wraps backward by $-L$). Hence $T_{\alpha, -\sigma} \circ T_{\alpha, \sigma} = \mathrm{id}$.
3. Ordering the coordinates with slice $1$ first and slices $2, \dots, M$ after, $\partial r'[:, 1, :] / \partial r[:, 1, :] = I$, and for $j \ge 2$ the map adds a function of slice $1$ alone to $r[:, j, :]$. The Jacobian $\partial r' / \partial r$ is unit lower-triangular and therefore has determinant $|\det(\partial r' / \partial r)| = 1$.

Because $(\alpha, \sigma)$ and $(\alpha, -\sigma)$ are chosen with equal probability $1/(2d)$ and $T_{\alpha, \sigma}$ is a measure-preserving involution, the proposal ratio is identically $1$ ($\ln q(X' \to X) / q(X \to X') = 0$). Exact detailed balance holds with the Metropolis acceptance probability
$$A(X \to X') = \min\!\left(1,\; \frac{\pi(X')}{\pi(X)}\right).$$

**Continuum-limit link velocity and $N$-scaling.**
For every interior link $j \to j + 1$ ($1 \le j < M$), the displacement shifts by $\Delta_p / M$. For the closing link $M \to 1$ from $(p, M)$ to $(q', 1)$, since $r[\alpha, 1, q'] \equiv r[\alpha, 1, q] + \Delta_p^{(\alpha)} \pmod L$,
$$r'[\alpha, 1, q'] - r'[\alpha, M, p] \equiv \big(r[\alpha, 1, q] - r[\alpha, M, p]\big) + \Delta_p^{(\alpha)} - \frac{M - 1}{M}\Delta_p^{(\alpha)} = \big(r[\alpha, 1, q] - r[\alpha, M, p]\big) + \frac{\Delta_p^{(\alpha)}}{M}.$$
Every link of worldline $p$ shifts by the uniform velocity $\Delta_p / M$, with no seam at $M \to 1$. Summing the Gaussian kinetic change over all $M$ links yields $-\sum_{p=1}^N (2 \Delta_p \cdot W_p + |\Delta_p|^2)/(4\lambda\beta)$, which depends on $\beta = M\tau$ alone and is independent of $M$. On a 1D ring at density $\rho = N/L$, adjacent particles are separated by $\Delta_p \approx 1/\rho$, so the kinetic action change from $W = 0$ to $W = \pm 1$ is approximately $-N / (4\lambda \rho^2 \beta)$, giving high acceptance at moderate $N$ (for example $\approx 15\%$ to $25\%$ at $N = 6, \rho = 1, \beta = 2, \lambda = 1/2$) while preserving the non-crossing relative fluctuations between neighbouring worldlines by linearly interpolating between positive gaps $d_+(o_k)$ and $d_+(o_{k+1})$. At large $N$ the acceptance decays exponentially as $\exp(-N/(4\lambda \rho^2 \beta))$, where `worm_moves` remains the general algorithm.

### 39.2 Exact fast evaluation of parallel-tempering swap ratios

In `log_weight_ratio(s, m_s, o, m_o)` (§21), the cross weight ratio $\ln[\pi_o(X_s)/\pi_s(X_s)]$ separates into kinetic, external-potential, pair-action, and coupled-force terms. Every optimisation below is an exact algebraic identity to machine rounding:

1. **External potential and self-energy.** Under `Primitive` or coupled fourth-order actions (`TakahashiImada` or `Chin` with a pair potential), the cache holds $s.\mathrm{pot}[j, p] = c_j (V_s(x_{p,j}) + v_{\mathrm{self},s})$. Whenever $V_o(x) = \alpha V_s(x)$ identically (`NoPotential`, `HarmonicTrap`, `OpticalLattice` sharing beam wave vectors, `StandingWaves` sharing wave vectors with uniformly scaled amplitudes),
   $$-\tau_o \sum_{\text{present}} c_j (V_o + v_{\mathrm{self},o}) + \tau_s \sum_{\text{present}} c_j (V_s + v_{\mathrm{self},s}) = (\tau_s - \alpha \tau_o) \sum_{\text{present}} s.\mathrm{pot}[j, p] - \tau_o (v_{\mathrm{self},o} - \alpha v_{\mathrm{self},s}) \sum_{\text{present}} c_j.$$
   For closed configurations $\sum c_j = N M$ ($O(1)$); for an open worm of gap $g$, $g - 1$ absent beads are subtracted in $O(g)$.

2. **Linear-in-$\tau$ and scalable pair actions.** For every built-in pair potential whose link action is strictly linear in $\tau$ (`HarmonicInteraction`, `PrimitivePairInteraction`, `EwaldCoulomb`, `EwaldDipolar`, and compositions under `ScaledInteraction` and `InteractionSum`), whenever $u_o(\text{link}; \tau_o) = \gamma u_s(\text{link}; \tau_s)$ with no new hard-core exclusions (same model at another $\tau$ gives $\gamma = \tau_o/\tau_s$; positive `ScaledInteraction` scales give $\gamma = (\alpha_o/\alpha_s)(\tau_o/\tau_s)$; harmonic or same-grid Ewald couplings scale linearly with $\kappa$, $g$, or $D$),
   $$U_o(X_s) - U_s(X_s) = (\gamma - 1)\, U_s(X_s),$$
   read from the cached pair sum (`cached_pair_action_sum`) without evaluating pair potentials.

3. **Single-pass bead-term summation.** For uncached (`cache_pairs = false`) linear-in-$\tau$ interactions with bead terms ($u_j = -\frac{\tau}{2}(c_j g_j + c_{j+1} g_{j+1})$), regrouping by slice $j$ evaluates each bead pair $(p, q)$ once instead of twice per link:
   $$\sum_{j=1}^M \sum_{\substack{p<q \\ \text{links present}}} -\frac{\tau}{2}\big(c_j g_{pq,j} + c_{j+1} g_{pq,j+1}\big) = -\tau \sum_{j=1}^M c_j \sum_{p<q} w_{pq,j}\, g_{pq,j},$$
   where $w_{pq,j} = 1$ in `Sector.Z` and $w_{pq,j} = \frac{1}{2}(\mathbb{1}[\text{out}_{p,j} \land \text{out}_{q,j}] + \mathbb{1}[\text{in}_{p,j} \land \text{in}_{q,j}])$ in `Sector.G`, using the bijection `prev` across slice $M \to 1$.

4. **Cell-list-restricted cross sums.** For finite-range interactions (`pruned(s)` with finite `interaction_range(U_o)`), pairs whose worldline centre beads exceed `max(R_s, R_o)(1 + 10^{-9}) + radius[p] + radius[q]` have identically zero pair action on every slice. Iterating via `fold_pairs_within` (using the active cell list of `s` with ascending label sort when `cells_ready(s)` and falling back to bound-pruned scanning on spilled cells) reduces per-swap pair evaluations from $O(N^2 M)$ to $O(N M)$ at fixed density.

5. **`InteractionSum` term decomposition and delayed long-range evaluation.** For a sum $U = \sum_k U_k$, unchanged terms ($\gamma_k = 1$) are skipped, scalable terms reuse a single pass, and finite-range or hard-core terms are evaluated before infinite-range terms so any hard-core overlap returns $-\infty$ before long-range Ewald sums run.

6. **Coupled fourth-order force reuse.** For `TakahashiImada` and `Chin` with pair potentials, the total force $F_p = \nabla V(x_p) + \sum_{q\neq p}\nabla U(x_p - x_q)$ does not depend on $\tau$ or `Chin.α`. Thus when $V$ and $U$ are unchanged, the force-action difference is $-\sum_j (w_{o,j} - w_{s,j}) \sum_p |F_p|^2$ in $O(M)$ from `s.force_cache`; when $V = 0$ and $\nabla U_o = \alpha \nabla U_s$, it is $-\sum_j (\alpha^2 w_{o,j} - w_{s,j}) \sum_p |F_p|^2$ in $O(M)$; and when $U$ is unchanged while $V$ varies (potential-depth ladder), $F_{o,p} = F_{s,p} + \nabla V_o(x_p) - \nabla V_s(x_p)$ evaluates the new force sum in $O(N M)$ without recomputing pair gradients.

## 40. Event-chain moves for fourth-order actions (`TakahashiImada` and `Chin`)

Section 27 derives `EventChainDisplace` for the `Primitive` action, where the potential weight consists of unweighted slice external potentials $\tau V(r_{p,j})$ and pair terms. Under the fourth-order `TakahashiImada` and `Chin` actions (§17, §23), the closed-sector (`Sector.Z`) weight decomposes into three independent factor classes:

1. **Weighted leading external potential:**
   $$E_{\mathrm{ext}, p, j}(s) = \tau c_j V(r_{p,j}(s)),$$
   with $c_j = 1$ for `TakahashiImada` and $c_j = 2/3$ (odd $j$) or $4/3$ (even $j$) for `Chin`.
2. **Weighted leading pair action:** for every pair-potential term (`!is_exact_propagator(U)`), slice $j$ carries the weight $c_j$:
   $$E_{\mathrm{pair}, p, q, j}(s) = \tau c_j U(r_{p,j}(s) - r_{q,j}(s)),$$
   while exact pair propagators (`ContactPropagator`, `LiebLinigerInteraction`, `HardRodInteraction`, `InverseSquarePropagator`, `PairPotentialPropagator`) retain weight $1$, matching `log_weight` (§34). Pair factors continue to lift activity forward $(C_a, \sigma) \to (C_b, \sigma)$.
3. **Fourth-order squared-force term:** on every slice $j$ with $d_j > 0$ ($d_j = 1/12$ for `TakahashiImada`, alternating $d_j = 2\alpha / 9$ and $2(1 - \alpha) / 9$ for `Chin`), letting $w_j = d_j \tau^3 \lambda$,
   $$E_{\mathrm{force}, j}(s) = \begin{cases}
   w_j \sum_{p \in C} |\nabla V(r_{p,j}(s))|^2, & \text{uncoupled } (\texttt{coupled\_forces} = \mathrm{false}), \\[4pt]
   w_j \sum_{w=1}^{N} |F_{w,j}(s)|^2, & \text{coupled } (\texttt{coupled\_forces} = \mathrm{true}),
   \end{cases}$$
   where $F_{w,j} = \nabla V(r_{w,j}) + \sum_{u \neq w} \nabla U(r_{w,j} - r_{u,j})$ is the total force on bead $(w, j)$.

### 40.1 Global balance by factorised velocity reflection

On the lifted state space $(R, P, C_a, \sigma)$ with stationary measure $\tilde{\pi}(R, P, C_a, \sigma) = \pi(R, P) / (2 N_c(P))$ (§27), assign the squared-force factor $E_{\mathrm{force}, j}(R)$ a velocity-reflection event rate
$$\lambda_{\mathrm{force}, j}(R, C_a, \sigma) = \max\!\left(0,\; \partial_{C_a, \sigma e_\alpha} E_{\mathrm{force}, j}(R)\right), \qquad (C_a, \sigma) \to (C_a, -\sigma).$$
Because $E_{\mathrm{force}, j}$ is a scalar function of the configuration $R$ alone and reversing $\sigma \to -\sigma$ negates the directional derivative $\partial_{C_a, -\sigma e_\alpha} E_{\mathrm{force}, j} = -\partial_{C_a, \sigma e_\alpha} E_{\mathrm{force}, j}$, the net event flux out of $(R, P, C_a, \sigma)$ from factor $E_{\mathrm{force}, j}$ is
$$\lambda_{\mathrm{force}, j}(R, C_a, \sigma) - \lambda_{\mathrm{force}, j}(R, C_a, -\sigma) = \max(g, 0) - \max(-g, 0) = g = \partial_{C_a, \sigma e_\alpha} E_{\mathrm{force}, j}(R)$$
identically for every configuration $R$, active cycle $C_a$, and direction $\sigma \in \{-1, +1\}$, regardless of how many particles interact through $F_{w,j}$. Summing over all pair, external, and force factors yields $\sum_f (\lambda_f(\sigma) - \lambda_f^{\mathrm{in}}(\sigma)) = \partial_{C_a, \sigma e_\alpha} E_{\mathrm{tot}}(R)$, proving exact global balance for `TakahashiImada` and `Chin` (including all $\alpha \in [0, 1]$ and arbitrary multi-particle permutation cycles $C_a$).

Because the force factor is $O(\tau^3)$ whereas the leading pair action is $O(\tau)$, pair lifting $(C_a, \sigma) \to (C_b, \sigma)$ dominates the dynamics while force reflections occur only rarely, preserving irreversible forward momentum transport.

### 40.2 Exact directional derivative and rigorous local thinning bound

When the active cycle $C$ shifts rigidly by $s \sigma e_\alpha$ on a breakpoint-free sub-interval of $[0, L/2]$, all intra-cycle separations $r_{p,j} - r_{p',j}$ ($p, p' \in C$) and all non-cycle external coordinates $r_{q,j}$ ($q \notin C$) are constant. Therefore:
$$\frac{\mathrm{d} F_{p,j}}{\mathrm{d} s} = \sigma \left( h_{V,\alpha}(r_{p,j}) + \sum_{q \notin C} h_{U,\alpha}(\Delta_{pq,j}) \right) \quad (p \in C), \qquad
\frac{\mathrm{d} F_{q,j}}{\mathrm{d} s} = -\sigma \sum_{p \in C} h_{U,\alpha}(\Delta_{pq,j}) \quad (q \notin C),$$
where $h_{V,\alpha}(r) = \partial_\alpha \nabla V(r)$ and $h_{U,\alpha}(\Delta) = \partial_\alpha \nabla U(\Delta)$ are the $\alpha$-columns of the external and pair Hessians, and $\Delta_{pq,j} = \mathrm{min\_image}(r_{p,j} - r_{q,j})$. Regrouping by inter-cycle pairs $(p, q) \in C \times (V \setminus C)$ gives the exact ray derivative
$$\frac{\mathrm{d} E_{\mathrm{force}, j}}{\mathrm{d} s} = 2 w_j \sigma \left[ \sum_{p \in C} F_{p,j}(s) \cdot h_{V,\alpha}(r_{p,j}(s)) + \sum_{p \in C} \sum_{q \notin C} \big(F_{p,j}(s) - F_{q,j}(s)\big) \cdot h_{U,\alpha}(\Delta_{pq,j}(s)) \right].$$

Let $H_V \ge \sup_{u \in [t, t+\Delta s]} \|h_{V,\alpha}(r_{p,j}(u))\|_2$ and $H_{pq} \ge \sup_{u \in [t, t+\Delta s]} \|h_{U,\alpha}(\Delta_{pq,j}(u))\|_2$ be upper bounds on the Euclidean norms of the Hessian columns over a breakpoint-free step $[t, t + \Delta s]$. By the mean value theorem, for every $u \in [t, t + \Delta s]$,
$$\|F_{p,j}(u) - F_{p,j}(t)\|_2 \le \Delta F_p := \Big(H_V + \sum_{q \notin C} H_{pq}\Big) \Delta s, \qquad
\|F_{q,j}(u) - F_{q,j}(t)\|_2 \le \Delta F_q := \Big(\sum_{p \in C} H_{pq}\Big) \Delta s.$$
Applying the triangle and Cauchy-Schwarz inequalities to the derivative identity yields a rigorous unsigned local Lewis-Shedler thinning bound valid for all $u \in [t, t + \Delta s]$:
$$M_{\mathrm{abs}}(t, \Delta s) = 2 w_j \left[ \sum_{p \in C} \big(\|F_{p,j}(t)\|_2 + \Delta F_p\big) H_V + \sum_{p \in C} \sum_{q \notin C} \big(\|F_{p,j}(t) - F_{q,j}(t)\|_2 + \Delta F_p + \Delta F_q\big) H_{pq} \right] = 2 w_j (A + B\,\Delta s),$$
where $B = \sum_{p \in C} S_p H_V + \sum_{p \in C}\sum_{q \notin C}(S_p + S_q) H_{pq} = \sum_{p \in C} S_p^2 + \sum_{q \notin C} S_q^2$ bounds $\sum_{w=1}^N \|F'_{w,j}(u)\|_2^2$ identically.

**Signed-derivative bound on steeply decreasing rays.** Near a stiff repulsive core (such as `AzizPotential` at $r < 2\,\text{\AA}$) on a receding ray where $g(t) := \mathrm{d}E_{\mathrm{force},j}/\mathrm{d}s|_{t} \ll 0$, the true event rate $\max(0, g(u))$ vanishes while $M_{\mathrm{abs}}$ remains large. Differentiating $g(s)$ once more on a smooth sub-interval gives
$$g'(s) = 2 w_j \left[ \sum_{w=1}^N \|F'_{w,j}(s)\|_2^2 + \sum_{p \in C} F_{p,j}(s) \cdot \partial_\alpha^2 \nabla V(r_{p,j}(s)) + \sum_{p \in C} \sum_{q \notin C} \big(F_{p,j}(s) - F_{q,j}(s)\big) \cdot \partial_\alpha^2 \nabla U(\Delta_{pq,j}(s)) \right].$$
Let $T_V \ge \sup_{u \in [t, t+\Delta s]} \|\partial_\alpha^2 \nabla V\|_2$ and $T_{pq} \ge \sup_{u \in [t, t+\Delta s]} \|\partial_\alpha^2 \nabla U\|_2$ (returning $\infty$ if $U''$ crosses a finite-range cutoff inside the step). Then
$$|g'(u)| \le L_g(t, \Delta s) := 2 w_j \left[ B + \sum_{p \in C} \big(\|F_{p,j}(t)\|_2 + S_p \Delta s\big) T_V + \sum_{p \in C} \sum_{q \notin C} \big(\|F_{p,j}(t) - F_{q,j}(t)\|_2 + (S_p + S_q)\Delta s\big) T_{pq} \right],$$
and by the mean value theorem $\max(0, g(u)) \le \min(M_{\mathrm{abs}}, \max(0, g(t) + L_g(t, \Delta s)\,\Delta s))$ for every $u \in [t, t + \Delta s]$. When $g(t) < 0$ and $M_{\mathrm{abs}}\,\Delta s > 1$, capping the step at $\Delta s_{\mathrm{zero}} = 0.99\,(-g(t)) / L_g$ (when $\Delta s_{\mathrm{zero}} \ge \min(\Delta s, 10^{-9})$) satisfies $g(t) + L_g\,\Delta s_{\mathrm{zero}} < 0$ and therefore yields $M_{\mathrm{local}} = 0$ with zero thinning draws, escaping steep repulsive cores in $O(\log(1/r))$ steps without affecting horizon independence.

### 40.3 Hessian column bounds and breakpoints

The Hessian column norm $\|h_{V,\alpha}\|_2$ and $\|h_{U,\alpha}\|_2$ are bounded analytically for every built-in potential and force-coupled interaction on a breakpoint-free step $[t, t + \Delta s]$:

- **`HarmonicTrap`:** $H_V = |k_\alpha|$. Uncoupled forces invert $E_{\mathrm{force}, p, j}(s) = d_j \tau^3 \lambda \sum_a k_a^2 r_{p,j,a}(s)^2$ in exact closed form via the piecewise-quadratic solver of §27.
- **`OpticalLattice`:** $H_{V,\alpha} = \sqrt{H_{1\alpha}^2 + H_{2\alpha}^2}$ with $H_{ab} = 2 |V_0| (K_a K_b + K_{ab})$, where $K_a = (w / N_b) \sum_m |k_{m,a}|$ and $K_{ab} = (w / N_b) \sum_m |k_{m,a} k_{m,b}|$ ($w = 2$ if paired, $1$ otherwise).
- **`StandingWaves`:** $H_{V,\alpha} = 2 \sum_k |V_k| |G_{k,\alpha}| \|G_k\|_2$. Uncoupled `OpticalLattice` and `StandingWaves` use constant-bound Lewis-Shedler thinning with the global derivative bound $2 w_j \sum_\beta G_\beta H_{\alpha\beta}$.
- **`PotentialSum`:** the bounds $H_V$ and $T_V$ are the sums of those of the terms, since the derivatives of the potential add. Uncoupled forces do not split over the terms, because $|\nabla V|^2 = |\sum_k \nabla V_k|^2$ has cross terms, so $E(y) = w\,|\nabla V|^2$ of each bead is one factor, thinned along $y = \sigma r_\alpha$ from the rate $g(y) = 2 w \sigma \nabla V \cdot h_{V,\alpha}$. With $|g'| \le 2w\,[H_V^2 + (\|\nabla V(y)\|_2 + H_V \Delta) T_V]$ on a step of length $\Delta$ (§40.2),
  $$\max(0, g) \le \max\big(0,\, g(y) + b \Delta + c \Delta^2\big), \qquad b = 2w\,(H_V^2 + \|\nabla V(y)\|_2 T_V), \quad c = 2 w H_V T_V.$$
  The step $\Delta = 1/(\max(0, g(y)) + \sqrt{b} + \sqrt[3]{c})$ keeps the bound times $\Delta$ at most 3 and depends on the state at $y$ alone, so the event does not depend on the search horizon. A step ends at the face $y = L_\alpha/2$, where a trap makes $E$ jump: an increase reflects with an exponential budget of its own. On an open axis there is no face and the bound still holds, since it uses $\|\nabla V(y)\|_2$ at the start of the step. Under `Primitive` and for the leading term of the fourth-order actions, $e^{-\tau \sum_k V_k}$ is the product of the factors of the terms, and the first event of all of them is the event of the sum (§27).
- **`HarmonicInteraction(κ)`:** $H_{pq} = |\kappa|$.
- **Isotropic `PrimitivePairInteraction` (`AzizPotential`, `TabulatedPairPotential`):** for a radial potential $U(r)$ with shifted-force derivative $U'_{\mathrm{sf}}(r)$, the Hessian has eigenvalues $U''(r)$ (radial) and $U'_{\mathrm{sf}}(r)/r$ (transverse, for $d \ge 2$), so $\|h_{U,\alpha}\|_2 \le \max(|U''(r)|, |U'_{\mathrm{sf}}(r)| / r)$ for $d \ge 2$ and $|U''(r)|$ for $d = 1$. Over the exact radial range $[r_{\mathrm{lo}}, r_{\mathrm{hi}}]$ of the step, `AzizPotential` bounds the repulsive exponential and damped dispersion derivatives monotonically on $[r_{\mathrm{lo}}, \min(r_{\mathrm{hi}}, r_{\max})]$, while `TabulatedPairPotential` takes the exact analytical extrema of the linear second derivative and quadratic first derivative on every active cubic spline interval.
- **`EwaldCoulomb`:** the reciprocal sum contributes $K_{2,\alpha} = \sum_m |w_m| |k_{m,\alpha}| \|k_m\|_2$. Each active real-space image (§30.5) has Hessian $g (C R_a R_b - B \delta_{ab})$ with spectral norm $|g|(2 B(R) + 4 \alpha^3 \pi^{-1/2} e^{-\alpha^2 R^2})$, which is strictly decreasing in $R$ and therefore bounded by its value at $R_{\mathrm{lo}}$.
- **`EwaldDipolar`:** the reciprocal sum contributes $K_{2,\alpha} = \sum_m |w_m| |k_{m,\alpha}| \|k_m\|_2$. Each active real-space image (§30.5) has Hessian $D[(t^2 R^2 D_{\mathrm{ew}} - C) I + (R^2 D_{\mathrm{ew}} - t^2(7 R^2 D_{\mathrm{ew}} + 16 \alpha^7 \pi^{-1/2} R^2 e^{-\alpha^2 R^2})) \hat{R}\hat{R}^T + 2 t R^2 D_{\mathrm{ew}}(\hat{n}\hat{R}^T + \hat{R}\hat{n}^T) - 2 C \hat{n}\hat{n}^T]$ with $t = \hat{R}\cdot\hat{n} \in [-1, 1]$. By the triangle inequality, $\|H_{\mathrm{image}}\|_2 \le D (12 R^2 D_{\mathrm{ew}}(R_{\mathrm{lo}}) + 2 C(R_{\mathrm{lo}}) + 16 \alpha^7 \pi^{-1/2} R_*^2 e^{-\alpha^2 R_*^2})$, where $R^2 D_{\mathrm{ew}}$ and $C$ are strictly decreasing in $R$ and $R_* = \operatorname{clamp}(1/\alpha, R_{\mathrm{lo}}, R_{\mathrm{hi}})$ maximises $R^2 e^{-\alpha^2 R^2}$ on $[R_{\mathrm{lo}}, R_{\mathrm{hi}}]$.
- **`ScaledInteraction` and `InteractionSum`:** scale by $|s|$ and sum term-by-term.

**Breakpoints and horizon independence.** Any coordinate where $\nabla V$ or $\nabla U$ can jump along $[0, L/2]$ (periodic box wraps at $\pm L/2$ for external potentials, harmonic, Ewald, and finite-range pairs; $r = 0$ cusps when $r_\perp = 0$; Ewald real-space sphere crossings $R = r_{\mathrm{cut}}$) is located independently of the search horizon $s_{\mathrm{hor}}$. Smooth thinning stops at $s_{\mathrm{bp}} - \varepsilon$, evaluates the exact jump $\Delta E = E_{\mathrm{force}, j}(s_{\mathrm{bp}} + \varepsilon) - E_{\mathrm{force}, j}(s_{\mathrm{bp}} - \varepsilon)$, triggers a reflection if $\Delta E > 0$ and an $\mathrm{Exp}(1)$ budget falls below $\Delta E$, and resumes at $s_{\mathrm{bp}} + \varepsilon$. For singular potentials (`AzizPotential`, `TabulatedPairPotential`, `EwaldCoulomb`, `EwaldDipolar`), an adaptive step cap keeps $r_{\mathrm{lo}} > 0$ strictly inside every step and depends only on the current displacement $t$ and the next breakpoint, never on $s_{\mathrm{hor}}$.

### 40.4 Key space, caches, and workgroup parallelism

Force budgets use domain `(0, 0)` of the segment key (`force_seed(k) = splitmix_draw(splitmix_draw(k.key, 0), 0)`), strictly disjoint from pair keys `(p >= 1, q >= 1)` and leading external keys `(0, p >= 1)`. For coupled forces, slice $j$ owns stream `splitmix_draw(force_seed(k), j)`; for uncoupled forces, particle $p$ and slice $j$ own `splitmix_draw(splitmix_draw(force_seed(k), p), j)`.

Because `particle_force_in_cycle` and `particle_force_outside_cycle` compute $F_w(t)$ purely in registers from the cached initial forces `s.force_cache.forces` plus the $O(|C| + N)$ pair/external gradient deltas along the ray, the force solver allocates nothing, uses no mutable workspace buffers, and runs in parallel across slices $j$ (or cycle beads $c$) in `attempt_wg!`. On `lane == 1` before the barrier, stale slices of `s.force_cache` with $d_j > 0$ are refreshed once via `force_sum(s, j)`; after shifting coordinates in `shift_cycle_positions!`, `invalidate_forces!(s)` marks `s.force_cache` stale (a compile-time no-op when `!coupled_forces(s)`).

---

## 41. Checkerboard cell-parallel Multi-Try and Event-Chain worldline updates (`CheckerboardEx`, #353)

On the shifted $2^d$-colour worldline checkerboard of §28 and §38 (`wl_mode == 1`: closed sector `Sector.Z`, uncoupled forces, at least one 1-cycle, `Primitive()` action for `EventChainDisplace`, and cell width $h_{\mathrm{wl}} = L / n_{c,\mathrm{wl}} > r_{\mathrm{cut}} + 2 R_{\max}$ with even $n_{c,\mathrm{wl}} \ge 4$), worldlines in distinct cells of the same colour are separated by at least $h_{\mathrm{wl}} - 2 R_{\max} > r_{\mathrm{cut}}$ on every imaginary-time slice and therefore do not interact. Let $C = \prod_{\alpha=1}^d [u_{\mathrm{lo},\alpha}, u_{\mathrm{hi},\alpha})$ denote an active cell in shifted torus coordinates, let $P_1(C) = \{p : r_{p, j_c} \in C \text{ and } \mathrm{next}[p] = p\}$ be the mobile 1-cycles in $C$ ($k_1 = |P_1(C)|$), and let $X_F = \{r_q : q \notin P_1(C)\}$ be all remaining particles (all particles in neighbouring cells $C' \neq C$ and any multi-particle cycles with $\mathrm{next}[q] \neq q$). Because every rigid translation of $p \in P_1(C)$ that keeps $r_{p, j_c} \in C$ preserves $N$, $\mathrm{next}$, every worldline radius $R_p$, $R_{\max}$, $n_{c,\mathrm{wl}}$, and $P_1(C)$, all cells of a colour update $X_A = \{r_p : p \in P_1(C)\}$ concurrently with zero data races and leave the conditional domain invariant.

### 41.1 Cell-restricted `MultiTryDisplace` with zero boundary normalisation ratio

For a single 1-cycle worldline $p \in P_1(C)$ at configuration $x = (r_{p,1}, \dots, r_{p,M})$ with centre bead $x_c = r_{p, j_c} \in C$, define the cell-restricted target density
$$\pi_C(z) = \pi(z)\,\mathbf{1}_{z_c \in C},$$
where $\pi(z)$ is the conditional Boltzmann weight of $p$ given all other worldlines. Let $T(x, y) = (2\Delta)^{-d} \prod_{\alpha=1}^d \mathbf{1}_{|d_L(y_\alpha - x_\alpha)| \le \Delta}$ be the symmetric untruncated box proposal of half-width $\Delta$ on the $d$-torus ($T(x, y) = T(y, x)$), and choose the Multi-Try weight function $w_C(z) = \pi_C(z)$ (evaluated in log space relative to $x$ as $\ln \tilde w_C(z) = \Delta \ln \pi(z; x)$ when $z_c \in C$, and $-\infty$ when $z_c \notin C$ or on a hard-core overlap; note $\tilde w_C(x) = 1$).

One update of $p$ proceeds as follows:
1. Draw $K$ independent forward trial shifts $\delta_1, \dots, \delta_K \sim \mathrm{Unif}([-\Delta, \Delta]^d)$ and set $y_i = \mathrm{wrap}(x + \delta_i, L)$. Compute $W_y = \sum_{i=1}^K \tilde w_C(y_i)$ in log space via exact log-sum-exp (`logaddexp_exact`). If $W_y = 0$ ($\ln W_y = -\infty$), reject immediately.
2. Otherwise select $y = y_j$ with probability $\tilde w_C(y_j) / W_y$ via exact online weighted reservoir sampling.
3. Draw $K - 1$ independent reverse shifts $\delta_1^*, \dots, \delta_{K-1}^* \sim \mathrm{Unif}([-\Delta, \Delta]^d)$, set $x_m^* = \mathrm{wrap}(y + \delta_m^*, L)$ for $m = 1, \dots, K - 1$ and $x_K^* = x$, and compute $W_x = 1 + \sum_{m=1}^{K-1} \tilde w_C(x_m^*)$ in log space, masking every $x_m^*$ with $x_{m,c}^* \notin C$ to $\tilde w_C(x_m^*) = 0$.
4. Accept $y$ with probability $\alpha(x \to y) = \min(1, W_y / W_x)$.

**Proof of detailed balance.** Scaling $w_C$ by the positive constant $1/\pi(x)$ cancels identically in both the selection ratio and the acceptance ratio. For any $x \neq y$ with $x_c, y_c \in C$, the transition flux is
$$\pi_C(x)\,P(x \to y) = K\,\pi_C(x)\,T(x, y) \int \prod_{i=1}^{K-1} T(x, y_i)\,dy_i \int \prod_{m=1}^{K-1} T(y, x_m^*)\,dx_m^* \; \frac{\pi_C(y)}{\pi_C(y) + \sum_{i=1}^{K-1}\pi_C(y_i)} \min\!\left(1, \frac{\pi_C(y) + \sum_{i=1}^{K-1}\pi_C(y_i)}{\pi_C(x) + \sum_{m=1}^{K-1}\pi_C(x_m^*)}\right).$$
Simplifying the product of the selection denominator and the minimum yields
$$\pi_C(x)\,P(x \to y) = K\,\pi_C(x)\,\pi_C(y)\,T(x, y) \int \prod_{i=1}^{K-1} T(x, y_i)\,dy_i \int \prod_{m=1}^{K-1} T(y, x_m^*)\,dx_m^* \; \min\!\left(\frac{1}{\pi_C(y) + \sum_{i=1}^{K-1}\pi_C(y_i)},\, \frac{1}{\pi_C(x) + \sum_{m=1}^{K-1}\pi_C(x_m^*)}\right).$$
Because $\pi_C(x)\pi_C(y)$ and $T(x, y) = T(y, x)$ are symmetric under $x \leftrightarrow y$, and exchanging the dummy integration variables $\{y_i\} \leftrightarrow \{x_m^*\}$ leaves the integral unchanged, $\pi_C(x) P(x \to y) = \pi_C(y) P(y \to x)$ holds identically. If $y_c \notin C$, then $\pi_C(y) = 0$ and $P(x \to y) = 0$. No boundary-volume normalisation ratio is required because $T$ is untruncated and out-of-cell trials are identically zero-weighted in both forward and reverse sums.

### 41.2 Cell-confined lifted `EventChainDisplace` with frozen-neighbour reflection

Under the `Primitive()` action in `Sector.Z`, the conditional distribution of the mobile 1-cycles $X_A = \{r_p : p \in P_1(C)\}$ given $X_F$ and cell membership $r_{p, j_c} \in C$ is
$$\pi(X_A \mid X_F, C) \propto \left(\prod_{p \in P_1(C)} \mathbf{1}_{r_{p, j_c} \in C}\, e^{-E_{\mathrm{ext}}(p) - \sum_{q \in X_F} E_{pq}(r_p)}\right) \left(\prod_{\substack{p < q \\ p, q \in P_1(C)}} e^{-E_{pq}(r_p - r_q)}\right),$$
where $E_{\mathrm{ext}}(p) = \tau \sum_{j=1}^M V(r_{p,j})$ and $E_{pq} = -\sum_{j=1}^M u_{pq, j}$ is the primitive pair action. Because $h_{\mathrm{wl}} > r_{\mathrm{cut}} + 2 R_{\max}$, every frozen particle $q \in X_F$ outside the $3^d$ cell neighbourhood of $C$ has $E_{pq} \equiv 0$ for all $r_{p, j_c} \in C$ and drops out of the sum identically.

Introduce the lifted state $(X_A, p, \sigma)$ with active particle $p \in P_1(C)$ and direction $\sigma \in \{-1, +1\}$ along a uniformly chosen axis $\alpha \in \{1, \dots, d\}$, with lifted stationary density
$$\tilde\pi(X_A, p, \sigma) = \frac{1}{2 k_1}\,\pi(X_A \mid X_F, C).$$
An event chain of total displacement $\ell$ starts from $(p, \alpha, \sigma)$ drawn uniformly on $P_1(C) \times \{1, \dots, d\} \times \{-1, +1\}$ and evolves continuously with factorised Metropolis event rates:
1. **Same-cell mobile pairs $q \in P_1(C) \setminus \{p\}$:** rate $\lambda_{pq}^{\mathrm{lift}}(p, \sigma) = \sum_j [\sigma \partial_{x_p} E_{pq,j}]_+$ (`pair_event_distance`), triggering forward pair lifting $(p, \sigma) \to (q, \sigma)$. Since $\partial_{x_q} E_{pq,j} = -\partial_{x_p} E_{pq,j}$, the net flux into $(p, \sigma)$ from $(q, \sigma)$ is $\tilde\pi([-\sigma \partial_{x_p} E_{pq,j}]_+ - [\sigma \partial_{x_p} E_{pq,j}]_+) = -\sigma \tilde\pi \partial_{x_p} E_{pq,j}$.
2. **Frozen partners $q \in X_F$ (in the $3^d - 1$ neighbouring cells or in multi-particle cycles in $C$):** rate $\lambda_{pq}^{\mathrm{ref}}(p, \sigma) = \sum_j [\sigma \partial_{x_p} E_{pq,j}]_+$ (`pair_event_distance`), triggering velocity reflection $(p, \sigma) \to (p, -\sigma)$ so that $q$ is never modified. Because $\tilde\pi(X_A, p, -\sigma) = \tilde\pi(X_A, p, \sigma)$, the net flux into $(p, \sigma)$ from $(p, -\sigma)$ is $\tilde\pi([-\sigma \partial_{x_p} E_{pq,j}]_+ - [\sigma \partial_{x_p} E_{pq,j}]_+) = -\sigma \tilde\pi \partial_{x_p} E_{pq,j}$.
3. **External potential $V$:** rate $\lambda_{\mathrm{ext}}(p, \sigma) = \sum_f [\sigma \partial_{x_p} E_{\mathrm{ext},f}(p)]_+$ (`external_event_distance`), triggering velocity reflection $(p, \sigma) \to (p, -\sigma)$ with net flux $-\sigma \tilde\pi \partial_{x_p} E_{\mathrm{ext}}(p)$.
4. **Cell boundary wall $\partial C$ along axis $\alpha$:** let $x_{\mathrm{mid},\alpha} = \mathrm{wrap}((c_\alpha + \tfrac{1}{2}) h_{\mathrm{wl}} + \xi_\alpha - L/2, L)$ be the centre of cell $C$ along axis $\alpha$. Since $h_{\mathrm{wl}} \le L/4$, the signed offset $\delta_c = \mathrm{min\_image}(r_{p, j_c, \alpha} - x_{\mathrm{mid},\alpha}, L) \in [-h_{\mathrm{wl}}/2, h_{\mathrm{wl}}/2]$ has no periodic wrap discontinuity at $u = 0$ or $u = L$, and the exact distance to the cell wall ahead is
   $$s_{\mathrm{wall}} = \max\!\left(0,\; \tfrac{1}{2} h_{\mathrm{wl}} - \sigma \delta_c\right).$$
   Reaching $s_{\mathrm{wall}}$ triggers hard-wall velocity reflection $(p, \sigma) \to (p, -\sigma)$, equating the outgoing and incoming boundary probability currents since $\tilde\pi(X_A, p, +1) = \tilde\pi(X_A, p, -1)$.

Summing the streaming drift $-\sigma \partial_{x_p} \tilde\pi$ with the three interior factor fluxes gives zero divergence identically; at any hard-core or cutoff discontinuity of energy jump $\Delta E > 0$ against a frozen partner, the transmitted fraction $e^{-\Delta E}$ and reflected fraction $1 - e^{-\Delta E}$ balance the reverse flow identically (§27). Each active cell runs $k_1$ independent chains per worldline pass (one attempt per mobile 1-cycle, matching `Displace` and `MultiTryDisplace`).

### 41.3 Mode-switched fallback invariance

When `wl_mode == 0` (wide worldlines with $L / (r_{\mathrm{cut}} + 2 R_{\max}) < 4$, coupled fourth-order forces, fourth-order `TakahashiImada` or `Chin` actions under `EventChainDisplace` (§40), open worm for `MultiTryDisplace`, or no 1-cycles), each chain synchronises its caches (`cb_sync_system_caches!`) and runs `worldline_sweeps * N` canonical whole-cycle attempts `attempt!(wl_move, s, Solo(s))` (parallel across chains $1:R$). For `EventChainDisplace` in `Sector.G`, `wl_mode == -1` skips the worldline pass (identity kernel, matching `is_applicable`). Because every rigid worldline move preserves $N$, $\mathrm{next}$, $R_{\max}$, `sector`, `action`, and `coupled_forces`, `wl_mode` is strictly invariant across the pass and the mode-switched kernel preserves exact stationarity (§38.3).

---

## 42. Time-series streaming, single-state reweighting, and multi-state MBAR

This section derives the finite-$M$ reweighting and multi-state Bennett acceptance ratio (MBAR) estimators implemented in `src/reweighting.jl` (ADR 0166). Every weight ratio reuses the exact finite-$M$ sampled weight $W(X)$ defined in §34 (`log_weight`) and evaluated incrementally in §21 (`log_weight_ratio`).

### 42.1 Exact finite-$M$ log-weight ratio and target-state observables

For any closed-sector (`Sector.Z`) configuration $X = (N, \mathbf{r}, \pi)$ sampled from a source system $s$ with finite-$M$ weight $W_s(X)$ and any target system $a$ sharing $(d, M, \mathrm{cell}, \lambda, \text{capacity})$ and ensemble kind (`Canonical` or `GrandCanonical`), the exact log-weight ratio is
$$\Delta \ell_{a \leftarrow s}(X) = \ln \frac{W_a(X)}{W_s(X)} = (\beta_a \mu_a - \beta_s \mu_s) N - \frac{d}{2} N M \ln \frac{\tau_a}{\tau_s} - (\Delta S_{\mathrm{kin}} + \Delta S_{\mathrm{pot}} + \Delta S_{\mathrm{pair}} + \Delta S_{\mathrm{force}}),$$
where $\tau_k = \beta_k / M$, $\Delta S = S_a - S_s$ follows the package's $W \propto e^{-S}$ convention (§33, §34), and each action difference is evaluated exactly by `log_weight_ratio(s, (), a, ())` (zero for identical terms, $-\infty$ on zero-weight configurations such as hard-core overlaps at target $a$). In `GrandCanonical`, the combinatorial factor $1/N!$ cancels identically between $W_a(X)$ and $W_s(X)$, and the link normalisations $(4\pi\lambda\tau_k)^{-d N M / 2}$ are retained so that
$$Z_k = \int W_k(X)\, dX$$
equals the exact finite-$M$ canonical partition function $Z_M(\beta_k, \theta_k)$ or truncated grand partition function $\Xi_M(\beta_k, \mu_k, \theta_k)$.

When an observable estimator $O(X; \beta, \theta)$ depends explicitly on the target Hamiltonian parameters (such as `ThermodynamicEnergy`, `VirialEnergy` under fourth-order actions or exact pair propagators, `Pressure`, `FreeEnergyDerivative`, `WindingSuperfluidFraction` via $1/\beta$ and image sums, `WindingNumber` when periodic images are non-negligible, or `PairDistance` under `TakahashiImada`/`Chin`), the exact target expectation is
$$\langle O \rangle_a = \frac{\int O(X; \beta_a, \theta_a) W_a(X)\, dX}{\int W_a(X)\, dX} = \frac{\langle O(X; \beta_a, \theta_a) e^{\Delta \ell_{a \leftarrow s}(X)} \rangle_s}{\langle e^{\Delta \ell_{a \leftarrow s}(X)} \rangle_s}.$$
Evaluating `O` on $X$ under target $a$'s Hamiltonian (`obs => target` in `TimeSeries`, via `copy_configuration!`) gives the exact finite-$M$ sample $O(X; \beta_a, \theta_a)$ for any change of $\beta$, $\mu$, potential, interaction, or action.

### 42.2 Single-state Ferrenberg-Swendsen reweighting and blocking uncertainty

Given $n$ closed-sector samples $X_1, \dots, X_n$ drawn from state $s$ with observable values $O_k = O(X_k; \beta_a, \theta_a)$ and log-weight ratios $\Delta \ell_k = \Delta \ell_{a \leftarrow s}(X_k)$, let $\ell_{\max} = \max_{1 \le k \le n} \Delta \ell_k$ (finite whenever at least one sample has non-zero target weight) and define the shifted weights
$$w_k = \begin{cases} 0 & \text{if } \Delta \ell_k = -\infty, \\ \exp(\Delta \ell_k - \ell_{\max}) \in (0, 1] & \text{otherwise.} \end{cases}$$
The exact Ferrenberg-Swendsen expectation, ratio-observable expectation, Zwanzig log partition-function ratio, and Kish effective sample size are
$$\hat{O}_a = \frac{\sum_{k=1}^n O_k w_k}{\sum_{k=1}^n w_k}, \qquad \widehat{\left(\frac{\langle A \rangle_a}{\langle B \rangle_a}\right)} = \frac{\sum_{k=1}^n A_k w_k}{\sum_{k=1}^n B_k w_k}, \qquad \widehat{\ln \frac{Z_a}{Z_s}} = \ell_{\max} + \ln\!\left(\frac{1}{n}\sum_{k=1}^n w_k\right), \qquad N_{\mathrm{eff,w}} = \frac{\left(\sum_{k=1}^n w_k\right)^2}{\sum_{k=1}^n w_k^2}.$$
Samples with $w_k = 0$ contribute zero to the numerator without evaluating $0 \cdot O_k$, preventing `NaN` when $O_k$ is singular on a forbidden target configuration.

Because $\hat{O}_a = \bar{a}/\bar{b}$ with $a_k = O_k w_k$ and $b_k = w_k$ (or $a_k = A_k w_k, b_k = B_k w_k$ for a ratio observable), pushing $(a_k, b_k)$ into `RatioAccumulator` computes the autocorrelation-corrected standard error of the linearised series
$$z_k = \frac{a_k - \hat{O}_a b_k}{\bar{b}} = \frac{w_k (O_k - \hat{O}_a)}{\bar{w}}$$
over all dyadic blocking levels with at least 32 blocks. In the uncorrelated limit this reduces to $\mathrm{Var}(\hat{O}_a) \approx \frac{1}{n(n-1)} \sum_k \frac{w_k^2}{\bar{w}^2} (O_k - \hat{O}_a)^2 \approx \mathrm{Var}_a(O) / N_{\mathrm{eff,w}}$, and for correlated Markov chains it captures both weight inequality and autocorrelation simultaneously. The standard error of $\widehat{\ln(Z_a / Z_s)}$ follows by the delta method from the blocked error of $\bar{w}$: $\sigma(\widehat{\ln(Z_a/Z_s)}) = \sigma(\bar{w}) / \bar{w}$. For $C$ independent chains, using a single global $\ell_{\max} = \max_{c,k} \Delta\ell_{c,k}$ keeps every chain on the same weight scale before pooling their `RatioAccumulator`s.

### 42.3 Multi-state Bennett acceptance ratio (MBAR)

Suppose $K \ge 2$ states are sampled with $N_k \ge 2$ configurations drawn from state $k$ ($N_{\mathrm{tot}} = \sum_{k=1}^K N_k$), and let $u_k(x_n)$ denote the dimensionless reduced potential of state $k$ on pooled configuration $x_n$ so that $W_k(x_n) = \exp(-u_k(x_n))$ up to a configuration-dependent additive offset $c(x_n)$ common to all $k$. Setting $f_k = -\ln Z_k$ (dimensionless free energy $\beta_k F_k$ or grand potential $\beta_k \Omega_k$), the MBAR self-consistent equations (Shirts & Chodera, J. Chem. Phys. 129, 124105 (2008)) are
$$f_k = -\ln \sum_{n=1}^{N_{\mathrm{tot}}} \frac{\exp(-u_k(x_n))}{\sum_{j=1}^K N_j \exp(f_j - u_j(x_n))}, \qquad k = 1, \dots, K.$$

**Invariance under per-configuration offsets.** When configuration $x_n$ is drawn from state $i_n$ and recorded via `TimeSeries(..., targets = t)`, the stream stores the relative log-weight ratios $\Delta \ell_k(x_n) = \ln[W_k(x_n) / W_{i_n}(x_n)] = -(u_k(x_n) - u_{i_n}(x_n))$. Setting $\tilde{u}_k(x_n) = -\Delta \ell_k(x_n) = u_k(x_n) - u_{i_n}(x_n)$ shifts every state's reduced potential on sample $n$ by the same $c(x_n) = -u_{i_n}(x_n)$. Substituting $\tilde{u}_k(x_n) = u_k(x_n) + c(x_n)$ into the MBAR ratio cancels $e^{-c(x_n)}$ identically in numerator and denominator, leaving $f_k - f_j$, every MBAR weight $w_a(x_n)$, and every target free energy $f_a - f_1$ unchanged while avoiding large absolute-action cancellations.

**Convex dual formulation and Newton-Raphson solver.** Define the log-denominator $D_n(f) = \ln \sum_{j=1}^K N_j \exp(f_j - u_j(x_n))$ (evaluated by log-sum-exp, skipping $u_j(x_n) = +\infty$), the posterior state responsibilities
$$p_{k, n}(f) = \frac{N_k \exp(f_k - u_k(x_n))}{\sum_{j=1}^K N_j \exp(f_j - u_j(x_n))} = \exp(\ln N_k + f_k - u_k(x_n) - D_n(f)), \qquad \sum_{k=1}^K p_{k, n}(f) = 1,$$
and the convex dual potential
$$\Phi(f) = \sum_{n=1}^{N_{\mathrm{tot}}} D_n(f) - \sum_{k=1}^K N_k f_k.$$
Its gradient and Hessian are
$$g_k(f) = \frac{\partial \Phi}{\partial f_k} = \sum_{n=1}^{N_{\mathrm{tot}}} p_{k, n}(f) - N_k, \qquad H_{kl}(f) = \frac{\partial^2 \Phi}{\partial f_k \partial f_l} = \delta_{kl} \sum_{n=1}^{N_{\mathrm{tot}}} p_{k, n}(f) - \sum_{n=1}^{N_{\mathrm{tot}}} p_{k, n}(f) p_{l, n}(f).$$
Stationarity $g_k(f) = 0$ is algebraically identical to the MBAR self-consistent equations. For any $v \in \mathbb{R}^K$,
$$v^T H(f) v = \sum_{n=1}^{N_{\mathrm{tot}}} \left[\sum_{k=1}^K p_{k, n} v_k^2 - \left(\sum_{k=1}^K p_{k, n} v_k\right)^2\right] = \sum_{n=1}^{N_{\mathrm{tot}}} \mathrm{Var}_{p_{\cdot, n}}(v) \ge 0,$$
with equality iff $v$ is constant on each connected component of the state overlap graph (edges $(k, l)$ with $H_{kl} < 0$). Undirected structural overlap connectivity ensures strict convexity of $\Phi(f)$ ($H_{2:K, 2:K} > 0$), but is not sufficient for a finite minimum under one-sided support inclusion (e.g., hard-core overlaps where state 2's support lies strictly inside state 1's). By layer-cake (Abel) summation of $\lim_{t \to +\infty} \Phi(t v)/t = \sum_n \max_{k : u_k(x_n) < \infty} v_k - \sum_k N_k v_k$, $\Phi$ is coercive on $\{f_1 = 0\}$ iff $|S_A| > \sum_{k \in A} N_k$ for every proper non-empty subset $A \subset \{1, \dots, K\}$, where $S_A = \bigcup_{k \in A} \{n : u_k(x_n) < \infty\}$. Given finite own-state potentials $u_k(x_n) < \infty$ for every sample drawn from state $k$, this holds iff the directed overlap graph $G_{\mathrm{dir}}$ (directed edge $u \to v$ iff some active sample $x_n$ drawn from state $u$ has $u_v(x_n) < \infty$) is strongly connected. Under strong connectivity of $G_{\mathrm{dir}}$ and gauge $f_1 = 0$, $\Phi(f)$ is strictly convex and coercive and therefore has a unique finite global minimum. Initialising $f$ along a minimum-divergence spanning tree of $G_{\mathrm{dir}}$ via log-sum-exp two-sided Zwanzig midpoints $\widehat{\Delta f}_{vu} = \frac{1}{2}(\widehat{\Delta f}_{vu}^{(u)} + \widehat{\Delta f}_{vu}^{(v)})$ (with divergence weight $|\widehat{\Delta f}_{vu}^{(u)} - \widehat{\Delta f}_{vu}^{(v)}|$ and full active-sample denominator $N_u$ so $+\infty$ entries contribute zero to the average) places $f$ within $O(1)$ of the solution even when adjacent rungs differ by $\Delta f \gg 700$, preventing exponential underflow. Up to three monotone self-consistent (EM) steps
$$f_k^{(t+1)} = -\ln \sum_{n=1}^{N_{\mathrm{tot}}} \exp(-u_k(x_n) - D_n(f^{(t)})), \qquad f^{(t+1)} \leftarrow f^{(t+1)} - f_1^{(t+1)} \mathbf{1}$$
refine $f$ into the quadratic convergence basin, after which damped Newton-Raphson with pure-Julia Cholesky factorisation and Armijo backtracking converges quadratically to $\max_k |g_k| / N_k \le \mathrm{tol}$. At the final solution, connectivity of the posterior numerical overlap graph (edges $(k, l)$ with $H_{kl}(f) < 0$) is verified so that finite-potential states with zero `Float64` overlap are rejected rather than returning undetermined zero-error free energies.

**Unsampled target states.** For any target state $a$ (including intermediate inverse temperatures $\beta_*$ or shifted parameters $\theta_*$) with reduced potentials $u_a(x_n)$ carrying the same per-sample reference offset $c(x_n)$, its dimensionless free energy relative to $f_1 = 0$, normalised MBAR weights, Kish effective sample size, and expectation are
$$f_a = -\ln \sum_{n=1}^{N_{\mathrm{tot}}} \exp(-u_a(x_n) - D_n(f)), \qquad w_a(x_n) = \exp(f_a - u_a(x_n) - D_n(f)), \qquad N_{\mathrm{eff}}(a) = \frac{1}{\sum_{n=1}^{N_{\mathrm{tot}}} w_a(x_n)^2},$$
$$\hat{O}_a = \sum_{n=1}^{N_{\mathrm{tot}}} w_a(x_n) O(x_n), \qquad \widehat{\left(\frac{\langle A \rangle_a}{\langle B \rangle_a}\right)} = \frac{\sum_{n=1}^{N_{\mathrm{tot}}} w_a(x_n) A(x_n)}{\sum_{n=1}^{N_{\mathrm{tot}}} w_a(x_n) B(x_n)}.$$

**Simultaneous chronological block jackknife.** In `Tempering`, all $K$ rungs evolve synchronously and exchange configurations across swaps, inducing both within-rung temporal autocorrelation and equal-time cross-rung correlations. Partitioning each state $k$'s samples chronologically into $B = \min(n_{\mathrm{blocks}}, \min_k N_k)$ contiguous blocks and deleting block $b \in \{1, \dots, B\}$ across all $K$ states simultaneously yields delete-one-block free energies $f^{(b)}$ (with $f_1^{(b)} = 0$, warm-started from $f$) and delete-one-block target estimates $\theta_{(b)}$ and $f_a^{(b)}$. For target expectations (`mbar_expectation(...).mean`), the jackknife bias-corrected estimator and standard error are
$$\hat{\theta}_{\mathrm{jack}} = B \hat{\theta} - (B - 1) \bar{\theta}_{(\cdot)}, \qquad \sigma(\theta) = \sqrt{\frac{B - 1}{B} \sum_{b=1}^B (\theta_{(b)} - \bar{\theta}_{(\cdot)})^2}.$$
For pairwise free-energy differences $\Delta f_{kj} = f_k - f_j$ and target free energies $f_a$, the full-sample MLE values are returned together with the same jackknife standard error formula applied to $\Delta f_{kj}^{(b)} = f_k^{(b)} - f_j^{(b)}$ and $f_a^{(b)}$. Deleting synchronised time slices across all rungs simultaneously accounts for both autocorrelation and cross-rung swap correlations without assuming independent samples.

## 43. Adaptive grid tail density for grand-canonical insertion (`AdaptiveTail`)

In §12.8, `OpenClose` inserts a new worldline in the grand-canonical ensemble by drawing its tail position $x$ on the periodic simulation box $B = \prod_{\alpha=1}^d [-L_\alpha/2, L_\alpha/2)$ from a proposal density $q(x)$ and growing the $M - g$ present links as a free random walk from $x$. With `AnalyticTail()`, $q(x)$ is the wrapped one-particle thermal Gaussian for `HarmonicTrap` and uniform $q(x) = V^{-1}$ ($V = \prod_{\alpha=1}^d L_\alpha$) for every other external potential on an all-periodic cell. `AdaptiveTail` needs a finite grid and refuses a cell with an open axis. In a structured potential such as `OpticalLattice`, `StandingWaves`, or a user-defined multi-well potential, a uniform proposal lands predominantly in high-potential barriers where $e^{-\tau \sum V}$ is exponentially small, suppressing both `Insert` and `Remove` acceptances.

`AdaptiveTail` replaces $q(x)$ with a piecewise-constant histogram density learned from the closed-sector bead distribution during thermalisation and frozen throughout measurement.

### 43.1 Piecewise-constant grid density, smoothing, and strict positivity

Partition each periodic axis $\alpha \in \{1, \dots, d\}$ into $n \ge 1$ equal bins of width $h_\alpha = L_\alpha / n$, forming $K = n^d$ congruent cells of volume $V_{\mathrm{cell}} = \prod_{\alpha=1}^d h_\alpha = V / n^d$. Each position $x \in B$ maps to a unique multi-index $i(x) = (i_1, \dots, i_d) \in \{1, \dots, n\}^d$ via
$$i_\alpha(x) = \operatorname{clamp}\!\left(\left\lfloor \frac{x_\alpha + L_\alpha / 2}{h_\alpha} \right\rfloor + 1,\; 1,\; n\right),$$
encoded in column-major linear order $k(x) \in \{1, \dots, K\}$.

During thermalisation (`tune = true`), after each `OpenClose` attempt $t$ that leaves the system in `Sector.Z` with $N > 0$ particles, the beads of slice $j = \operatorname{mod1}(t, M)$ are binned into non-negative histogram weights $c_k \ge 0$ with slice weight $w_j$ ($w_j = 1$ for `Primitive` and `TakahashiImada`, and the fourth-order position weight of slice $j$ for `Chin`). At each tuning window boundary (every `TUNE_EVERY = 100` `OpenClose` attempts), let $C_{\mathrm{tot}} = \sum_{k=1}^K c_k$.

- If $C_{\mathrm{tot}} = 0$, the cell probabilities remain uniform: $p_k = 1/K$.
- If $C_{\mathrm{tot}} > 0$, apply single-pass periodic nearest-neighbour smoothing with weight $s \in [0, 1]$ (`smoothing`):
  $$\hat{p}_k = \frac{1}{C_{\mathrm{tot}}} \left[ (1 - s)\, c_k + \frac{s}{2d} \sum_{\alpha=1}^d \big(c_{k - e_\alpha} + c_{k + e_\alpha}\big) \right],$$
  where $k \pm e_\alpha$ wraps periodically modulo $n$ along axis $\alpha$. By periodicity every cell appears once as a left neighbour and once as a right neighbour along each axis, so $\sum_{k=1}^K \hat{p}_k = (1 - s) + s = 1$ identically, with $\hat{p}_k \ge 0$.
- Mix $\hat{p}_k$ with the uniform distribution at weight $\epsilon \in (0, 1]$ (`floor`):
  $$p_k = (1 - \epsilon)\,\hat{p}_k + \frac{\epsilon}{K}.$$
  Then $p_k \ge \epsilon / K > 0$ for every $k \in \{1, \dots, K\}$ and $\sum_{k=1}^K p_k = 1$. To eliminate rounding drift, the cumulative distribution $F_k = \sum_{j=1}^k p_j$ and stored log probabilities $\ln p_k$ are jointly normalised by $S = \sum_{j=1}^K p_j$ ($F_k \leftarrow F_k / S$, $\ln p_k \leftarrow \ln p_k - \ln S$, $F_K = 1$). At each `SectorLedger` epoch rollover (after $16, 32, 64, \dots$ windows), $c_k \leftarrow \tfrac{1}{2} c_k$ after rebuilding $(F, \ln p)$ so that early burn-in transients decay geometrically while preserving split-thermalisation determinism.

The resulting proposal probability density on $B$ is
$$q(x) = \frac{p_{k(x)}}{V_{\mathrm{cell}}} = \frac{n^d}{V}\, p_{k(x)}, \qquad \ln q(x) = \ln p_{k(x)} + d \ln n - \ln V.$$
It satisfies:
1. **Exact normalisation:** $\int_B q(x)\,\mathrm{d}x = \sum_{k=1}^K p_k = 1$.
2. **Strict positivity (ergodicity):** $q(x) \ge \epsilon / V > 0$ everywhere on $B$, guaranteeing that every region of the simulation cell has strictly positive insertion probability even if unvisited during thermalisation, and bounding the `Remove` log-density penalty from below by $\ln(\epsilon / V)$.

### 43.2 Exact sampling and detailed balance during measurement

To draw $x \sim q$:
1. Draw $u \sim \mathrm{Unif}[0, 1)$ and locate the unique $k \in \{1, \dots, K\}$ such that $F_{k-1} \le u < F_k$ (with $F_0 = 0$) by binary search in $O(\log K)$ comparisons; $P(k) = F_k - F_{k-1} = p_k$.
2. Decode $k$ into $(i_1, \dots, i_d)$ and draw $u_\alpha \sim \mathrm{Unif}[0, 1)$ independently per axis, setting $x_\alpha = \operatorname{wrap}(-L_\alpha/2 + (i_\alpha - 1 + u_\alpha) h_\alpha, L_\alpha)$.

The joint density of $x$ is $p_k \prod_{\alpha=1}^d h_\alpha^{-1} = p_{k(x)} / V_{\mathrm{cell}} = q(x)$ identically on every cell interior.

During measurement (`tune = false`), `tune!` is not called, so $(p_k, F_k, \ln p_k)$ are strictly immutable and independent of the system configuration $X$. Substituting $q(x) = p_{k(x)} / V_{\mathrm{cell}}$ into the grand-canonical `Insert` and `Remove` proposal densities of §12.8:
$$T_{\mathrm{insert}}(X \to Y) = \frac{1}{2 M \bar{m}}\, q(x)\, \prod_{\text{new links}} \rho_T(\tau), \qquad T_{\mathrm{remove}}(Y \to X) = \frac{1}{2}.$$
Because the free random walk cancels the kinetic propagator of the $M - g$ links, the Metropolis-Hastings acceptance ratios are
$$A_{\mathrm{insert}} = \min\!\left(1,\; \frac{e^{\beta\mu} C(N + 1) M \bar{m}}{q(x)}\, e^{-\tau \sum V_{\mathrm{new}} + \sum u_{\mathrm{new}}}\right),$$
$$A_{\mathrm{remove}} = \min\!\left(1,\; \frac{q(x)}{e^{\beta\mu} C(N + 1) M \bar{m}}\, e^{\tau \sum V_{\mathrm{removed}} - \sum u_{\mathrm{removed}}}\right),$$
with $\ln q(x) = \ln p_{k(x)} + d \ln n - \ln V$ evaluated at the inserted or removed tail $x$. Because $q(x) > 0$ everywhere on $B$ and is frozen during measurement, the lumped-chain detailed balance identity $\pi(X, N)\,T_{\mathrm{insert}}(X \to Y)\,A_{\mathrm{insert}} = \pi(Y, N + 1)\,T_{\mathrm{remove}}(Y \to X)\,A_{\mathrm{remove}}$ holds identically for every external potential, pair interaction, and action (`Primitive`, `TakahashiImada`, `Chin`). Every system owns its grid, so a tempering swap, which exchanges configurations and leaves the moves with their rung, does not change the kernel of either rung.

**Validated by** `test/moves/adaptive_tail_density.jl` (exact finite-$M$ transfer-matrix $\langle N \rangle$, $\kappa_T$, and $\langle E \rangle$ for ideal bosons in a deep 1D standing-wave optical lattice and in a rectangular 2D lattice without $x$-$y$ symmetry, with `OpenClose` dominating, acceptance-rate gain over uniform insertion in 1D and 2D lattices, exact `log_ratios`/`log_weight` checks across built-in and custom potentials, freezing invariance, state I/O round-trip, and multi-executor agreement).

## 44. Minimum-variance control-variate energy estimator (`ControlVariateEnergy`)

### 44.1 Exact finite-$M$ unbiasedness

Let $E_1(X), \dots, E_K(X)$ ($K \ge 2$) be scalar energy estimators that share the exact same finite-$M$ expectation value under the discrete path-integral distribution $\pi_M(X)$:
$$\langle E_1 \rangle_{\pi_M} = \langle E_2 \rangle_{\pi_M} = \dots = \langle E_K \rangle_{\pi_M} = E_M.$$
In `PathIntegralMonteCarlo`, this holds identically for `ThermodynamicEnergy`, `VirialEnergy` (where valid), and `CentroidVirialEnergy` for every valid window $W \in \{0, 1, \dots, M\}$, under `Primitive`, `TakahashiImada`, and `Chin` actions in both `Canonical` and `GrandCanonical` ensembles.

Define the $K - 1$ pairwise differences $C_i(X) = E_{i+1}(X) - E_1(X)$ for $i = 1, \dots, K - 1$. Each $C_i$ is an exact zero-mean control variate at finite $M$:
$$\langle C_i \rangle_{\pi_M} = \langle E_{i+1} \rangle_{\pi_M} - \langle E_1 \rangle_{\pi_M} = 0.$$
For any fixed control-variate coefficients $c = (c_1, \dots, c_{K-1}) \in \mathbb{R}^{K-1}$, the controlled estimator is
$$E_{\mathrm{cv}}(X; w) = E_1(X) + \sum_{i=1}^{K-1} c_i \big(E_{i+1}(X) - E_1(X)\big) = \sum_{k=1}^K w_k E_k(X),$$
where $w_1 = 1 - \sum_{i=1}^{K-1} c_i$ and $w_{i+1} = c_i$ satisfy the affine constraint $\mathbf{1}^T w = \sum_{k=1}^K w_k = 1$ (with no sign restriction on individual weights $w_k$). By linearity of expectation, for **every** fixed $w \in \mathbb{R}^K$ with $\mathbf{1}^T w = 1$,
$$\langle E_{\mathrm{cv}}(\cdot; w) \rangle_{\pi_M} = \sum_{k=1}^K w_k \langle E_k \rangle_{\pi_M} = \left(\sum_{k=1}^K w_k\right) E_M = E_M.$$
Crucially, exact finite-$M$ unbiasedness at every sample size holds when $w$ is fixed or calibrated on an independent run. When `calibrate!` and `measure!` run back-to-back on the same chain without decorrelating the boundary state $X_T$, $w(\mathcal{F}_T)$ is correlated with $X_T$ and produces a second-order boundary-coupling bias $\frac{1}{n}\sum_{m=1}^n \sum_i \mathrm{Cov}(c_i(\mathcal{F}_T), (P^{m \cdot \mathrm{every}} C_i)(X_T)) = O(1 / (n_{\mathrm{eff,cal}}\, n_{\mathrm{eff}}))$, which is negligible against both the $O(1/\sqrt{n_{\mathrm{eff}}})$ statistical error and the $O(1/n_{\mathrm{eff}})$ in-sample bias that arises if $w$ is fitted on the measurement series itself.

### 44.2 Minimum-variance weights and singular covariances

Let $\mathbf{E}(X) = (E_1(X), \dots, E_K(X))^T$ and let $\Sigma \in \mathbb{R}^{K \times K}$ be the symmetric positive semidefinite asymptotic (long-run) covariance matrix of $\sqrt{n}\,\bar{\mathbf{E}}_n$:
$$\Sigma = \mathrm{Cov}_{\pi_M}(\mathbf{E}_0, \mathbf{E}_0) + \sum_{t=1}^{\infty} \Big(\mathrm{Cov}_{\pi_M}(\mathbf{E}_0, \mathbf{E}_t) + \mathrm{Cov}_{\pi_M}(\mathbf{E}_t, \mathbf{E}_0)\Big).$$
The asymptotic variance of $\sqrt{n}\,\bar E_{\mathrm{cv},n}(w)$ is the quadratic form $w^T \Sigma w$. Minimising $w^T \Sigma w$ subject to $\mathbf{1}^T w = 1$ via a Lagrange multiplier $\Lambda$ gives the KKT condition
$$\Sigma w = \Lambda \mathbf{1}, \qquad \mathbf{1}^T w = 1.$$
When $\Sigma$ is strictly positive definite ($\Sigma \succ 0$), the unique global minimiser is the generalised least-squares (GLS) weight vector
$$w^* = \frac{\Sigma^{-1} \mathbf{1}}{\mathbf{1}^T \Sigma^{-1} \mathbf{1}}, \qquad \mathrm{Var}_{\infty}(E_{\mathrm{cv}}^*) = \frac{1}{\mathbf{1}^T \Sigma^{-1} \mathbf{1}} \le \min_{1 \le k \le K} \Sigma_{kk}.$$
For $K = 2$ with variances $\sigma_1^2, \sigma_2^2$ and correlation $\rho = \Sigma_{12}/(\sigma_1 \sigma_2)$, this simplifies to
$$w_1^* = \frac{\sigma_2^2 - \Sigma_{12}}{\sigma_1^2 + \sigma_2^2 - 2\Sigma_{12}}, \qquad w_2^* = 1 - w_1^*, \qquad \frac{\mathrm{Var}_{\infty}(E_{\mathrm{cv}}^*)}{\sigma_2^2} = 1 - \frac{(\sigma_2 - \rho \sigma_1)^2}{\sigma_1^2 + \sigma_2^2 - 2\rho\sigma_1\sigma_2} \le 1,$$
with strict variance reduction over both estimators whenever $\sigma_2 \ne \rho \sigma_1$ and $\sigma_1 \ne \rho \sigma_2$ (equivalently $\Sigma_{12} \notin \{\sigma_1^2, \sigma_2^2\}$). Note that when $\Sigma_{12} > \sigma_2^2$ (strong positive correlation with unequal variances), $w_1^* < 0$ and $w_2^* > 1$ is optimal.

When $\Sigma$ is positive semidefinite with symmetric eigendecomposition $\Sigma = \sum_{i=1}^K \lambda_i q_i q_i^T$ ($\lambda_i \ge 0$), let $\mathcal{N} = \{i : \lambda_i \le \varepsilon \lambda_{\max}\}$ denote the numerical nullspace ($\varepsilon = 10^{-12}$) and $P_0 = \sum_{i \in \mathcal{N}} q_i q_i^T$ its orthogonal projector:
1. If $\lambda_{\max} = 0$, every affine combination has zero variance and $w^* = \mathbf{1}/K$.
2. If $P_0 \mathbf{1} \ne 0$, then $w^* = P_0 \mathbf{1} / (\mathbf{1}^T P_0 \mathbf{1})$ satisfies $\mathbf{1}^T w^* = 1$ and $(w^*)^T \Sigma w^* = 0$ (the minimum-norm zero-variance solution, e.g. selecting an exact constant component with weight 1).
3. If $P_0 \mathbf{1} = 0$ (redundant or collinear estimators, such as `ThermodynamicEnergy` paired with `CentroidVirialEnergy(; window = 1)`), the minimum-norm minimiser uses the Moore-Penrose pseudoinverse $\Sigma^+ = \sum_{i \notin \mathcal{N}} \lambda_i^{-1} q_i q_i^T$:
   $$w^* = \frac{\Sigma^+ \mathbf{1}}{\mathbf{1}^T \Sigma^+ \mathbf{1}}.$$

### 44.3 Batch-means covariance estimation during thermalisation

During the calibration pass (`calibrate!`), the $K$ estimators are evaluated jointly on the thermalised chain and accumulated into a temporary $K$-channel `HistogramAccumulator`, which merges consecutive samples into $k \in [32, 63]$ equal-length blocks of length $b$ (or $k = n$ single-sample blocks when $n < 64$). Its batch-means covariance matrix $\hat\Sigma_{\mathrm{BM}}$ (`covariance`) estimates $\Sigma / n$, capturing both instantaneous cross-covariances and autocorrelation differences between estimators. Because any positive scalar factor cancels in $w^* = \hat\Sigma_{\mathrm{BM}}^+ \mathbf{1} / (\mathbf{1}^T \hat\Sigma_{\mathrm{BM}}^+ \mathbf{1})$, `calibrate!` directly targets the autocorrelation-corrected error bar $\mathrm{SE}(E_{\mathrm{cv}})$. All calibration samples are discarded, and $w^*$ is frozen before `measure!`.

### 44.4 Centroid-mode cancellation in harmonic traps

For a particle in a $d$-dimensional harmonic trap $V(r) = \frac{1}{2} r^2$ under the primitive action, the bead positions decompose into the centroid $\bar x = \frac{1}{M}\sum_{j=1}^M x_j$ and internal fluctuations $\delta x_j = x_j - \bar x$ ($\sum_j \delta x_j = 0$). Pointwise, $V(x_j) + \frac{1}{2} x_j \cdot \nabla V(x_j) = |x_j|^2$ and $V(x_j) + \frac{1}{2} \delta x_j \cdot \nabla V(x_j) = |x_j|^2 - \frac{1}{2} \bar x \cdot x_j$; averaging over beads $j = 1, \dots, M$ eliminates the cross term via $\sum_j \delta x_j = 0$, so the virial and centroid-virial estimators read
$$E_{\mathrm{vir}} = |\bar x|^2 + \frac{1}{M}\sum_{j=1}^M |\delta x_j|^2, \qquad E_{\mathrm{cvir}} = \frac{d}{2\beta} + \frac{1}{2}|\bar x|^2 + \frac{1}{M}\sum_{j=1}^M |\delta x_j|^2.$$
Their difference $E_{\mathrm{cvir}} - E_{\mathrm{vir}} = \frac{d}{2\beta} - \frac{1}{2}|\bar x|^2$ is an exact zero-mean control variate measuring the centroid virial excess. The affine combination with $w_{\mathrm{vir}} = -1$ and $w_{\mathrm{cvir}} = 2$ gives
$$2 E_{\mathrm{cvir}} - E_{\mathrm{vir}} = \frac{d}{\beta} + \frac{1}{M}\sum_{j=1}^M |\delta x_j|^2,$$
in which the slow, large-variance thermal centroid mode $|\bar x|^2$ cancels identically. In the classical/moderate-temperature regime where $\mathrm{Var}(|\bar x|^2) \gg \mathrm{Var}(\frac{1}{M}\sum_j |\delta x_j|^2)$, `calibrate!` automatically recovers weights near $(w_{\mathrm{th}}, w_{\mathrm{vir}}, w_{\mathrm{cvir}}) \approx (0, -1, 2)$ and reduces the variance by an order of magnitude or more relative to every individual estimator.

## 45. $N$-resolved canonical free energies and canonical projections (`CanonicalFreeEnergy`, `CanonicalProjection`)

In the grand-canonical ensemble at inverse temperature $\beta$ and chemical potential $\mu$, restricted to $0 \le N \le N_{\max}$ (`capacity`), the closed-sector ($Z$) partition function at finite Trotter number $M$ is

$$\Xi_M(\beta, \mu) = \sum_{N=0}^{N_{\max}} Z_{M,N}(\beta)\, e^{\beta \mu N},$$

where $Z_{M,N}(\beta)$ is the exact finite-$M$ canonical partition function of $N$ bosons ($Z_{M,0} = 1$). Every closed-sector configuration with $N$ particles carries the exact canonical weight multiplied by $e^{\beta \mu N}$, so the marginal probability of observing $N$ particles in `Sector.Z` is

$$P_\mu(N) = \frac{Z_{M,N}(\beta)\, e^{\beta \mu N}}{\Xi_M(\beta, \mu)}.$$

### 45.1 Canonical free energy differences and addition chemical potential

Writing the canonical free energy $F_M(N) = -\beta^{-1} \ln Z_{M,N}(\beta)$ (with $F_M(0) = -\beta^{-1} \ln 1 = 0$), taking the ratio of $P_\mu(N)$ to $P_\mu(N_0)$ eliminates the unknown grand partition function $\Xi_M(\beta, \mu)$ identically:

$$\frac{P_\mu(N)}{P_\mu(N_0)} = \frac{Z_{M,N}}{Z_{M,N_0}}\, e^{\beta \mu (N - N_0)} = \exp\!\Bigl(\beta \mu (N - N_0) - \beta [F_M(N) - F_M(N_0)]\Bigr).$$

Solving for the free energy difference gives the exact finite-$M$ identity

$$F_M(N) - F_M(N_0) = \mu (N - N_0) - \frac{1}{\beta} \ln \frac{P_\mu(N)}{P_\mu(N_0)}.$$

Two special cases are of direct physical interest:

1. **Reference $N_0 = 0$:** since $Z_{M,0} = 1$ and $F_M(0) = 0$, the expression yields the absolute canonical free energy $F_M(N) = \mu N - \beta^{-1} \ln(P_\mu(N) / P_\mu(0))$.
2. **Addition chemical potential ($N_0 = N - 1$, $N \ge 1$):**

$$\mu_M(N) \equiv F_M(N) - F_M(N - 1) = \mu - \frac{1}{\beta} \ln \frac{P_\mu(N)}{P_\mu(N - 1)}.$$

The estimator holds for any finite $M$ and any capacity $N_{\max} \ge \max(N, N_0)$ because the cutoff at $N_{\max}$ rescales $\Xi_M$ alone and cancels out of the ratio $P_\mu(N) / P_\mu(N_0)$.

### 45.2 Canonical projection of closed-sector observables

Let $O$ be any closed-sector scalar observable whose canonical expectation at fixed $N$ is the ratio of configuration averages $\langle O \rangle_N = \langle A \rangle_N / \langle B \rangle_N$ (with $B = 1$ for direct estimators such as `ThermodynamicEnergy`, `VirialEnergy`, `CentroidVirialEnergy`, `WindingNumber`, and `FreeEnergyDerivative`, and $N$-dependent or configuration-dependent $B$ for `PairDistance`, `PermutationCycles`, `WindingSuperfluidFraction`, and `RotationalSuperfluidFraction`). Conditioning the grand-canonical average on the event $N_{\mathrm{cur}} = N$ gives

$$\langle A \cdot \mathbf{1}_{N_{\mathrm{cur}} = N} \rangle_\mu = P_\mu(N)\, \langle A \rangle_N, \qquad \langle B \cdot \mathbf{1}_{N_{\mathrm{cur}} = N} \rangle_\mu = P_\mu(N)\, \langle B \rangle_N.$$

Whenever $P_\mu(N) > 0$ and $\langle B \rangle_N \neq 0$, the unknown weight $P_\mu(N)$ cancels in the quotient:

$$\langle O \rangle_N = \frac{\langle A \cdot \mathbf{1}_{N_{\mathrm{cur}} = N} \rangle_\mu}{\langle B \cdot \mathbf{1}_{N_{\mathrm{cur}} = N} \rangle_\mu}.$$

`CanonicalProjection` accumulates $(A \cdot \mathbf{1}_{N_{\mathrm{cur}} = N},\, B \cdot \mathbf{1}_{N_{\mathrm{cur}} = N})$ into a `HistogramAccumulator` of `capacity + 1` points with one denominator per point (`denominators = capacity + 1`). Each bin $i = N + 1$ therefore directly estimates $\langle O \rangle_N$.

### 45.3 Autocorrelation-aware jackknife error propagation and bias removal

Because grand-canonical particle-number fluctuations are autocorrelated and the histogram bins $P_\mu(N)$ are correlated across $N$ (in particular $\sum_N P_\mu(N) = 1$), both `CanonicalFreeEnergy` and `CanonicalProjection` store block sums in a `HistogramAccumulator` (§16), maintaining $k \in [32, 63]$ equal-length consecutive blocks (and per-chain totals across independent replicas).

Let $\hat{R}^{(l)}$ be the vector of bin ratios obtained after deleting complete block $l \in \{1, \dots, k\}$, and $\hat{R}$ the ratios from all $k$ complete blocks. For any smooth nonlinear functional $g(R)$, in particular

$$g_{\mathrm{FE}}(R) = \mu (N - N_0) - \frac{1}{\beta} \ln \frac{R_{N+1}}{R_{N_0+1}}$$

or the per-bin canonical ratio $g_{\mathrm{proj}}(R) = R_{N+1}$, the delete-one-block jackknife computes $\theta = g(\hat{R})$, $\theta_{(l)} = g(\hat{R}^{(l)})$, and $\bar{\theta} = k^{-1} \sum_{l=1}^k \theta_{(l)}$, returning

$$\hat{\theta}_{\mathrm{JK}} = k \theta - (k - 1) \bar{\theta}, \qquad \hat{\sigma}_{\mathrm{JK}} = \sqrt{\frac{k - 1}{k} \sum_{l=1}^k (\theta_{(l)} - \bar{\theta})^2}.$$

Expanding $g(\hat{R}) = g(R) + \nabla g \cdot \delta R + \tfrac{1}{2} \delta R^{\mathsf{T}} (\nabla^2 g) \delta R + O(n^{-3/2})$ shows that:

1. **Bias removal:** the leading $O(1/k)$ Jensen bias of $g_{\mathrm{FE}}(\hat{R})$ (which equals $+\tfrac{1}{2\beta}(\mathrm{Var}(\hat{P}_N)/P_N^2 - \mathrm{Var}(\hat{P}_{N_0})/P_{N_0}^2)$) and the $O(1/k)$ ratio bias of $\langle A \mathbf{1}_N \rangle / \langle B \mathbf{1}_N \rangle$ are cancelled by $k\theta - (k - 1)\bar{\theta}$.
2. **Exact covariance propagation:** to first order, $\hat{\sigma}_{\mathrm{JK}}^2$ equals $\nabla g^{\mathsf{T}} \hat{\Sigma}_{\mathrm{block}} \nabla g$, automatically incorporating the cross-covariance $\mathrm{Cov}(\hat{P}_N, \hat{P}_{N_0})$ across blocks that are longer than the particle-number autocorrelation time.
3. **Replica scatter and stationarity checks:** for $R \ge 4$ pooled chains, the jackknife pseudo-values $\tilde{\theta}_l = k\theta - (k - 1)\theta_{(l)}$ and leave-one-chain-out chain means $m_c = (\theta - \theta_{(c)})(n - n_c)/n_c$ feed directly into the block-level slow-mode test and the inter-replica scatter lower bound of §16.

To prevent singular logarithms or silent zero-denominator substitutions, jackknife evaluation requires every referenced bin $N$ to have positive count (for `CanonicalFreeEnergy`) or nonzero denominator (for `CanonicalProjection`, remaining nonzero under every leave-one-out deletion) in at least two complete blocks and, for $R \ge 4$ chains, in at least two active chains.

Validated against exact finite-$M$ ideal and interacting harmonic-trap canonical ladders in `test/observables/n_resolved.jl`.

## 46. Diagonal-operator imaginary-time correlators, frequency moments, and fidelity susceptibility (`OperatorITCF`, `FidelitySusceptibility`)

### 46.1 Symmetrised diagonal-operator imaginary-time correlator (`OperatorITCF`)

Let $A(R_j)$ and $B(R_j)$ be real diagonal operators evaluated on imaginary-time slice $j \in \{1, \dots, M\}$ of a closed configuration $X = (R_1, \dots, R_M; \pi)$ with $\beta = M \tau$. In continuum imaginary time, for real symmetric $\hat{H}$ and real diagonal $\hat{A}, \hat{B}$,
$$C_{AB}(t) = \frac{1}{Z} \operatorname{Tr}\!\left(e^{-(\beta - t)\hat{H}} \hat{A} e^{-t \hat{H}} \hat{B}\right) = C_{AB}(\beta - t), \qquad t \in [0, \beta].$$
In the discrete path integral, the time-reversal involution $R'_j = R_{(M + 2 - j - 1) \bmod M + 1}$ with inverted permutation $\pi^{-1}$ maps odd slices to odd slices and even slices to even slices (preserving the alternating weights $(c_j, d_j)$ of `Chin` as well as `Primitive` and `TakahashiImada`), maps slice $j$ to slice $M + 2 - j$ and link $(j, j + 1)$ to link $(M + 1 - j, M + 2 - j)$ (index $M + 1 - j$), and leaves the discrete Boltzmann weight $W(X)$ invariant. Whenever $A$ and $B$ share the same centering (both slice-local at $j\tau$ or both link-local at $(j + \tfrac{1}{2})\tau$), $A_{j+k} B_j$ and $A_j B_{j+k}$ are exact time-reversal partners, and averaging each lag $k \in \{0, 1, \dots, \lfloor M/2 \rfloor\}$ over all $M$ starting slices and over time reversal gives the Rao-Blackwellised estimator
$$c_k(X) = \frac{1}{2M} \sum_{j=1}^{M} \left(A(R_{j+k}) B(R_j) + A(R_j) B(R_{j+k})\right)$$
(with slice indices wrapped modulo $M$ to $1, \dots, M$), which satisfies $c_{M - k}(X) = c_k(X)$ identically sample by sample and reduces to $c_k(X) = \frac{1}{M}\sum_{j=1}^M A(R_{j+k}) A(R_j)$ when $A = B$. When one operator is link-local (an exact pair propagator `ParameterOperator`) and the other is slice-local (or for a mixed slice+link `InteractionSum`), $A_{j+k} B_j$ and $A_j B_{j+k}$ are not time-reversal partners because link $j$ sits at $(j + \tfrac{1}{2})\tau$ while slice $j$ sits at $j\tau$; the symmetrised average $c_k$ still yields an even lag function $c_{M-k} = c_k$ and exact static susceptibility $\chi_{AB} = \beta\,\mathrm{Cov}(\bar{A}, \bar{B})$, with lag $k$ averaging physical imaginary-time separations $|k + \tfrac{1}{2}|\tau$ and $|k - \tfrac{1}{2}|\tau$.

**Connected correlator and `Chin` parity subtraction.** For `Primitive` and `TakahashiImada`, every slice has identical marginal distribution, so $\langle A(R_j) \rangle = \langle \bar{A} \rangle$ with $\bar{A} = \frac{1}{M}\sum_{j=1}^M A(R_j)$, and
$$C_{AB}^{\mathrm{conn}}(k\tau) = \langle c_k \rangle - \langle \bar{A} \rangle \langle \bar{B} \rangle.$$
Under `Chin`, odd and even slices carry weights $(c_{\mathrm{odd}}, d_{\mathrm{odd}}) \neq (c_{\mathrm{even}}, d_{\mathrm{even}})$, so $\langle A_{\mathrm{odd}} \rangle \neq \langle A_{\mathrm{even}} \rangle$ in general (for `ParameterOperator`, $c_{\mathrm{odd}} = \tfrac{2}{3}$, $c_{\mathrm{even}} = \tfrac{4}{3}$, so $c_{\mathrm{even}} / c_{\mathrm{odd}} = 2$). Defining the odd-slice and even-slice averages $\bar{A}_{\mathrm{odd}} = \frac{2}{M}\sum_{j\text{ odd}} A(R_j)$ and $\bar{A}_{\mathrm{even}} = \frac{2}{M}\sum_{j\text{ even}} A(R_j)$ (and similarly for $B$), two slices separated by an even lag $k$ have the same parity while slices separated by an odd lag $k$ have opposite parity. The exact finite-$M$ connected correlator of the discrete slice values is therefore
$$C_{AB}^{\mathrm{conn}}(k\tau) = \langle c_k \rangle - \begin{cases} \tfrac{1}{2}\left(\langle \bar{A}_{\mathrm{odd}} \rangle \langle \bar{B}_{\mathrm{odd}} \rangle + \langle \bar{A}_{\mathrm{even}} \rangle \langle \bar{B}_{\mathrm{even}} \rangle\right), & k \text{ even}, \\ \tfrac{1}{2}\left(\langle \bar{A}_{\mathrm{odd}} \rangle \langle \bar{B}_{\mathrm{even}} \rangle + \langle \bar{A}_{\mathrm{even}} \rangle \langle \bar{B}_{\mathrm{odd}} \rangle\right), & k \text{ odd}, \end{cases}$$
which reduces identically to $\langle c_k \rangle - \langle \bar{A} \rangle \langle \bar{B} \rangle$ whenever odd and even expectations coincide. Note that when both operators embed `Chin`'s alternating slice weights $c_j$ (`ParameterOperator` on `Parameter.Potential` or a pair-potential `Parameter.Interaction`), $C_{AB}^{\mathrm{conn}}(k\tau)$ retains the finite-$M$ weight factors $\tfrac{1}{2}(c_{\mathrm{odd}}^2 + c_{\mathrm{even}}^2) = \tfrac{10}{9}$ on even lags and $c_{\mathrm{odd}} c_{\mathrm{even}} = \tfrac{8}{9}$ on odd lags in the continuum limit; these cancel identically in the static susceptibility $\chi_{AB} = \tau \sum_{k=0}^{M-1} C_{AB}^{\mathrm{conn}}(k\tau)$ because $\tfrac{1}{2}(\tfrac{10}{9} + \tfrac{8}{9}) = 1$, but prevent pointwise spectral-moment convergence (`frequency_moments` is therefore refused for Chin-weighted `ParameterOperator` correlators).

### 46.2 Static susceptibility, Matsubara components, and frequency moments (`frequency_moments`)

Let $w_k$ be the lag folding multiplicity for $k = 0, \dots, \lfloor M/2 \rfloor$: $w_0 = 1$, $w_k = 2$ for $1 \le k < M/2$, and $w_{M/2} = 1$ when $M$ is even (so $\sum_{k=0}^{\lfloor M/2 \rfloor} w_k = M$). Summing $C_{AB}^{\mathrm{conn}}(k\tau)$ over all $M$ lags cancels the parity-split cross terms identically and yields the exact finite-$M$ static susceptibility:
$$\chi_{AB} = \tau \sum_{k=0}^{M-1} C_{AB}^{\mathrm{conn}}(k\tau) = \tau \sum_{k=0}^{\lfloor M/2 \rfloor} w_k \, C_{AB}^{\mathrm{conn}}(k\tau) = \beta \, \mathrm{Cov}(\bar{A}, \bar{B}).$$
For a linear perturbation $S \to S + \tau \sum_{j=1}^M (h_A A_j + h_B B_j)$, $\chi_{AB} = -\partial_{h_A}\partial_{h_B} F_M$ is exact at every finite $M$.

At the bosonic Matsubara frequencies $\omega_m = 2\pi m / \beta$ ($m = 0, 1, \dots, \lfloor M/2 \rfloor$), time-reversal symmetry makes the discrete Fourier transform purely real:
$$\tilde{C}_{AB}(i\omega_m) = \tau \sum_{k=0}^{M-1} e^{i \omega_m k \tau} C_{AB}^{\mathrm{conn}}(k\tau) = \tau \sum_{k=0}^{\lfloor M/2 \rfloor} w_k \cos\!\left(\frac{2\pi m k}{M}\right) C_{AB}^{\mathrm{conn}}(k\tau),$$
with $\tilde{C}_{AB}(i\omega_0) = \chi_{AB}$. From the spectral representation $C_{AA}^{\mathrm{conn}}(t) = \int_{-\infty}^\infty e^{-t \omega} S_{AA}^{\mathrm{conn}}(\omega)\,d\omega$:
- **Zeroth frequency moment:** $m_0 = \langle \omega^0 \rangle = C_{AB}^{\mathrm{conn}}(0)$.
- **First frequency moment ($f$-sum chord):** For same-centre operators, $m_1 = \langle \omega^1 \rangle = -(C_{AB}^{\mathrm{conn}}(\tau) - C_{AB}^{\mathrm{conn}}(0)) / \tau$ for $M \ge 2$ (and $0$ for $M = 1$). Because $C_{AB}(t)$ has a cusp at $t = 0$ (right derivative $-m_1$, left derivative $+m_1$), the one-sided forward difference is required. For half-step-offset correlators (one link-local exact-propagator `ParameterOperator` and one slice-local operator, or a mixed slice+link `InteractionSum`), lag $k = 0$ evaluates $|t_A - t_B| = \tau/2$ while lag $k = 1$ averages $\tfrac{3}{2}\tau$ and $\tfrac{1}{2}\tau$ (giving $C(0) - m_1 \tau + O(\tau^2)$) and lag $k = 2$ averages $\tfrac{5}{2}\tau$ and $\tfrac{3}{2}\tau$ (giving $C(0) - 2 m_1 \tau + O(\tau^2)$), so $-(C^{\mathrm{conn}}(\tau) - C^{\mathrm{conn}}(0))/\tau \to \tfrac{1}{2} m_1$; `frequency_moments` therefore uses $m_1 = -(C_{AB}^{\mathrm{conn}}(2\tau) - C_{AB}^{\mathrm{conn}}(\tau)) / \tau$ for $M \ge 4$ (and $0$ for $M < 4$), which is unbiased ($m_1 + O(\tau)$) in the continuum limit for both pure link-slice and mixed-sum correlators.
- **Inverse-square moment (fidelity integral):** $\int_0^{\beta/2} t \, C_{AB}^{\mathrm{conn}}(t)\,dt$, discretised by the `Primitive`/`TakahashiImada` quadrature weights of §46.3 below: $\tau^2 (\sum_{k=1}^{H-1} k C^{\mathrm{conn}}(k\tau) + \frac{H}{2} C^{\mathrm{conn}}(H\tau))$ for even $M = 2H$ and $\tau^2 (\frac{1}{8} C^{\mathrm{conn}}(0) + \sum_{k=1}^H k C^{\mathrm{conn}}(k\tau))$ for odd $M = 2H + 1$. (Under `Chin`, `FidelitySusceptibility` splits boundary slices and keeps links unsplit, and `frequency_moments` is refused for Chin-weighted `ParameterOperator` correlators because the alternating $c_j$ weights leave $m_0 \to \tfrac{10}{9} C^{\mathrm{conn}}(0)$, $m_1 \to +\tfrac{2}{9\tau} C^{\mathrm{conn}}(0) \to +\infty$, and Nyquist $\tilde{C}(i\omega_{M/2}) \to +\tfrac{1}{9}\chi_{AB}$.)

All nonlinear functionals of the raw lag and mean channels are evaluated via delete-one-block jackknife (`HistogramAccumulator`, §16), removing $O(1/k)$ product bias and providing autocorrelation-corrected errors.

### 46.3 Exact finite-$M$ quantum fidelity susceptibility (`FidelitySusceptibility`)

Following Wang, Liu, Imriška, Ma, and Troyer (PRL 114, 177202 (2015)), define the mixed-state thermal fidelity between two parameter values $\theta$ and $\theta' = \theta + \delta$ from the half-ring partition function $Z_M(\theta, \theta')$:
$$F_M(\theta, \theta') = \sqrt{\frac{Z_M(\theta, \theta')}{\sqrt{Z_M(\theta) Z_M(\theta')}}}, \qquad \ln F_M(\theta, \theta + \delta) = -\frac{1}{2} \chi_F^{(M)}(\theta)\, \delta^2 + O(\delta^3).$$
In the continuum limit $M \to \infty$, $Z_M(\theta, \theta') \to \operatorname{Tr}(e^{-\frac{\beta}{2}\hat{H}(\theta)} e^{-\frac{\beta}{2}\hat{H}(\theta')})$, and as $\beta \to \infty$, $F(\theta, \theta') \to |\langle \psi_0(\theta) \mid \psi_0(\theta') \rangle|$, recovering the exact ground-state fidelity susceptibility $\chi_F^{(0)} = \sum_{n \neq 0} |\langle n | \partial_\theta \hat{H} | 0 \rangle|^2 / (E_n - E_0)^2$.

Write the discrete path-integral action (§33) as
$$S(X; \theta) = S_{\mathrm{kin}}(X) + \sum_{j=1}^M \left(s_{\mathrm{slice}, j}(X; \theta) + s_{\mathrm{link}, j}(X; \theta)\right),$$
where $s_{\mathrm{slice}, j}$ holds all slice-local terms on slice $j$ (external potential, primitive pair potentials, self-energy, coupled fourth-order force terms, and $-\tau \mu N$) and $s_{\mathrm{link}, j}$ holds exact pair-propagator link terms on link $j \to j + 1$. Denote their exact $\theta$-derivatives by $d_{\mathrm{slice}}[j] = \partial_\theta s_{\mathrm{slice}, j}$ and $d_{\mathrm{link}}[j] = \partial_\theta s_{\mathrm{link}, j}$, so that $\sum_{j=1}^M (d_{\mathrm{slice}}[j] + d_{\mathrm{link}}[j]) = \partial_\theta S(X; \theta) = D_{\mathrm{tot}}(X)$.

Partition the ring into two halves with slice weights $a_j \in [0, 1]$ ($b_j = 1 - a_j$) and link weights $\tilde{a}_j \in [0, 1]$ ($\tilde{b}_j = 1 - \tilde{a}_j$) such that the two halves are equivalent under imaginary-time translation, giving $\langle S_1 \rangle = \langle S_2 \rangle = \frac{1}{2}\langle D_{\mathrm{tot}} \rangle$ and $\langle \partial_\theta S_1 \rangle = \langle \partial_\theta S_2 \rangle = \frac{1}{2}\langle \partial_\theta^2 S \rangle$, where
$$S_1 = \sum_{j=1}^M (a_j d_{\mathrm{slice}}[j] + \tilde{a}_j d_{\mathrm{link}}[j]), \qquad S_2 = D_{\mathrm{tot}} - S_1.$$
Expanding $\ln F_M(\theta, \theta + \delta) = \frac{1}{2}\ln Z_M(\theta, \theta + \delta) - \frac{1}{4}\ln Z_M(\theta) - \frac{1}{4}\ln Z_M(\theta + \delta)$ to second order in $\delta$, the second-derivative terms $\partial_\theta^2 s$ cancel identically, leaving
$$\chi_F^{(M)}(\theta) = -\left.\frac{\partial^2 \ln F_M}{\partial \delta^2}\right|_{\delta=0} = \frac{1}{2}\left[\frac{1}{2}\mathrm{Var}(S_1 + S_2) - \mathrm{Var}(S_1)\right] = \frac{1}{2}\mathrm{Cov}(S_1, S_2) = \frac{1}{2}\left(\langle S_1 S_2 \rangle - \frac{1}{4}\langle D_{\mathrm{tot}} \rangle^2\right).$$

The exact discrete-$M$ half-ring partitions for the three actions are:

1. **`Primitive` and `TakahashiImada`, even $M = 2H$:** When only slice-local terms ($d_{\mathrm{link}} = 0$) or only link-local terms ($d_{\mathrm{slice}} = 0$) vary with $\theta$, the single-step transfer operator $T(\theta) = \rho_{\mathrm{step}}(\theta) e^{-\tau W(\theta)}$ is similar via a $\theta$-independent positive-definite factor to a Hermitian positive-definite operator, so $Z_M(\theta, \theta') = \operatorname{Tr}(T(\theta)^H T(\theta')^H)$ satisfies $F_M \le 1$ and $\chi_F^{(M)} \ge 0$ strictly. Step $j$ owns $D_j = d_{\mathrm{slice}}[j] + d_{\mathrm{link}}[j]$, and averaging $S_1(j_0) = \sum_{m=0}^{H-1} D_{j_0 + m}$ over all $H$ distinct cuts is identical to the trapezoidal quadrature
   $$\chi_F^{(M)} = \sum_{k=1}^{H-1} k \, C_D^{\mathrm{conn}}(k) + \frac{H}{2} C_D^{\mathrm{conn}}(H),$$
   which has Euler-Maclaurin error $-\frac{\tau^2}{12}[C_{OO}^{\mathrm{conn}}(0) - C_{OO}^{\mathrm{conn}}(\beta/2)] + O(\tau^4)$ relative to $\int_0^{\beta/2} \tau C_{OO}^{\mathrm{conn}}(\tau)\,d\tau$. When both slice-local and link-local terms vary with $\theta$ (`Parameter.Interaction` on a mixed `InteractionSum` combining an exact propagator and a pair potential), $T(\theta) = \rho_{\mathrm{step}}(\theta) e^{-\tau W(\theta)}$ is not Hermitian-similar; `FidelitySusceptibility` therefore uses the Hermitian positive-definite Strang transfer operator $T_{\mathrm{Strang}}(\theta) = e^{-\frac{\tau}{2} W(\theta)} \rho_{\mathrm{step}}(\theta) e^{-\frac{\tau}{2} W(\theta)}$ with boundary slice splitting $S_1(j_0) = \frac{1}{2} d_{\mathrm{slice}}[j_0] + \sum_{m=1}^{H-1} d_{\mathrm{slice}}[j_0 + m] + \frac{1}{2} d_{\mathrm{slice}}[j_0 + H] + \sum_{m=0}^{H-1} d_{\mathrm{link}}[j_0 + m]$ averaged over all $j_0 \in \{1, \dots, H\}$, guaranteeing $F_M \le 1$ and $\chi_F^{(M)} \ge 0$ strictly.
2. **`Primitive` and `TakahashiImada`, odd $M = 2H + 1$:** The midpoint slice/link $j_0 + H$ is split half-and-half between $S_1$ and $S_2$: $S_1(j_0) = \sum_{m=0}^{H-1} D_{j_0 + m} + \frac{1}{2} D_{j_0 + H}$, averaged over $j_0 = 1, \dots, M$, giving $\chi_F^{(M)} = \frac{1}{8} C_D^{\mathrm{conn}}(0) + \sum_{k=1}^H k C_D^{\mathrm{conn}}(k)$ (for a mixed slice+link `InteractionSum` at odd $M$, this midpoint split agrees with the Hermitian continuum limit up to $O(\tau^2)$).
3. **`Chin` (always even $M = 2H$):** One full fourth-order step of duration $2\tau$ is $G(\theta) = e^{-\varepsilon P(\theta)} e^{-\varepsilon T/2} e^{-\varepsilon R(\theta)} e^{-\varepsilon T/2} e^{-\varepsilon P(\theta)}$ (§23), which splits the odd boundary slice $2\varepsilon P$ into two equal halves $\varepsilon P$ at each end while keeping any link-local exact pair propagator unsplit across the $H$ links strictly between the two cut boundaries $j_0$ and $j_0 + H$:
   $$S_1(j_0) = \frac{1}{2} d_{\mathrm{slice}}[j_0] + \sum_{m=1}^{H-1} d_{\mathrm{slice}}[j_0 + m] + \frac{1}{2} d_{\mathrm{slice}}[j_0 + H] + \sum_{m=0}^{H-1} d_{\mathrm{link}}[j_0 + m].$$
   - For $M = 4L$ ($H = 2L$ even), averaging over all $L$ odd cuts $j_0 \in \{1, 3, \dots, H - 1\}$ yields the exact fidelity susceptibility of the Hermitian positive-definite fourth-order density matrix $\rho_M(\theta) \propto G(\theta)^{2L}$ with $Z_M(\theta, \theta') = \operatorname{Tr}(G(\theta)^L G(\theta')^L)$, which is simultaneously exact at finite $M$ and $O(\tau^4)$-accurate to the continuum fidelity susceptibility (the weights $(\frac{1}{3}, \frac{4}{3}, \frac{2}{3}, \dots, \frac{4}{3}, \frac{1}{3})\tau$ are Simpson's rule on $[0, \beta/2]$).
   - For $M = 4L + 2$ ($H = 2L + 1$ odd), $j_0$ and $j_0 + H$ have opposite parity for every cut $j_0 \in \{1, \dots, H\}$, splitting one odd slice and one even slice so both halves hold $L + \frac{1}{2}$ odd slices, $L + \frac{1}{2}$ even slices, and $2L + 1$ links, matching $Z_M(\theta, \theta') = \operatorname{Tr}(G_{\mathrm{half}}(\theta)^\dagger G_{\mathrm{half}}(\theta'))$ with $G_{\mathrm{half}}(\theta) = G_{\mathrm{right}}(\theta) G(\theta)^L$.
4. **Chemical potential (`Parameter.ChemicalPotential`):** Since $d_{\mathrm{slice}}[j] = -\tau N$ is uniform across slices in the closed sector, $S_1 = S_2 = -\frac{\beta}{2} N$ and $\chi_F(\mu) = \frac{\beta^2}{8}\mathrm{Var}(N)$.

In every case, the Rao-Blackwellised mean $\overline{S_1 S_2}$ across all valid cuts is computed in $O(M)$ time per sample by a sliding window over $d_{\mathrm{slice}}$ and $d_{\mathrm{link}}$, and accumulated with $D_{\mathrm{tot}}$ in a 2-channel `HistogramAccumulator` read via delete-one-block jackknife.

**Physical domain and boundary caveats.**
- **Infinite variance on `HardRodInteraction(a)` rod-length derivatives:** For `HardRodInteraction(a)` ($a \ge 0$), as the relative gap $g_j = |x_{p,j} - x_{q,j}| - a \to 0^+$ at fixed adjacent gaps $g_{j-1}, g_{j+1} > 0$, the equilibrium weight of the two incident links behaves as $W_{j-1} W_j \sim g_j^2$ while both link derivatives $d_{\mathrm{link}}[j-1]$ and $d_{\mathrm{link}}[j]$ diverge as $-1/g_j$. First-order `FreeEnergyDerivative` has finite variance ($\int_0^\varepsilon g_j^2 \cdot g_j^{-2}\,dg_j < \infty$), whereas `FidelitySusceptibility` multiplies $d_{\mathrm{link}}[j_0 - 1]\, d_{\mathrm{link}}[j_0] \sim g_{j_0}^{-2}$ across every cut boundary and `OperatorITCF(ParameterOperator)` averages $a_j^2$ (lag $k = 0$) and $a_j a_{j+1}$ (lag $k = 1$), also $\sim g_j^{-2}$. The first moment is finite, but the second moment diverges as $\int_0^\varepsilon g_j^2 \cdot (g_j^{-2})^2\,dg_j = \int_0^\varepsilon g_j^{-2}\,dg_j = +\infty$ (Pareto tail index $3/2 < 2$), so the CLT fails and jackknife error bars do not converge. Differentiating `HardRodInteraction`'s rod length is therefore refused in both `FidelitySusceptibility` and `OperatorITCF(ParameterOperator)` via `has_finite_correlator_variance`. Common-strength scaling of an `InteractionSum` containing a `HardRodInteraction` (and `ScaledInteraction` with $\mathrm{scale} > 0$) differentiates $-\ln W_j \sim -\ln g_j$, whose moments are all finite, and remains supported.
- **Moving-core $|\delta|$ cusp on `ContactInteraction` (`ContactPropagator`):** For `ContactPropagator` differentiated with respect to $\theta = \ln a$, the hard core $|r| = a$ moves with $\theta$ and the pair weight jumps from $0$ to $F(a^+, r') > 0$ (§33). On the two cut-boundary slices of $Z_M(\theta, \theta + \delta)$, one incident link carries core $a(\theta)$ and the other carries $a(\theta + \delta)$, restricting the boundary bead to $|r| > \max(a(\theta), a(\theta + \delta))$. Expanding $\ln F_M(\theta, \theta + \delta)$ yields a non-differentiable linear cusp
  $$\ln F_M(\theta, \theta + \delta) = -\frac{c_{\mathrm{surf}}}{4 Z_M}|\delta| - \frac{1}{2}\chi_F^{\mathrm{bulk}}\,\delta^2 + O(\delta^3), \qquad c_{\mathrm{surf}} > 0,$$
  so the literal finite-$M$ second derivative $-\partial_\delta^2 \ln F_M\big|_{\delta=0}$ contains a Dirac-delta spike $+\frac{c_{\mathrm{surf}}}{2 Z_M}\delta(\delta)$ at every $a > 0$. `FidelitySusceptibility` computes the interior bulk covariance $\chi_F^{\mathrm{bulk}} = \frac{1}{2}\mathrm{Cov}(S_1, S_2)$ (which converges to the physical continuum fidelity susceptibility as $a/\sqrt{2\lambda\tau} \to 0$) and enforces `a / sqrt(2λτ) <= 0.02` via `check_parameter_support`, matching `FreeEnergyDerivative`.

### 46.4 Exact finite-$M$ harmonic-oscillator references

For a single particle of unit mass ($\lambda = \frac{1}{2}$) in a $d$-dimensional harmonic trap $V(\mathbf{x}) = \frac{1}{2} k |\mathbf{x}|^2$ on $M$ beads ($\tau = \beta/M$):
- Under `Primitive`, the normal modes $\theta_q = 2\pi q / M$ ($q = 0, \dots, M - 1$) have $\lambda_q = 2 - 2\cos\theta_q + \tau^2 k$, giving for each coordinate:
  $$C_{xx}(m\tau) = \frac{1}{M}\sum_{q=0}^{M-1} \frac{\tau \cos(m\theta_q)}{\lambda_q}, \qquad \chi_{xx} = \frac{1}{k}, \qquad \tilde{C}_{xx}(i\omega_m) = \frac{\tau^2}{\lambda_m}, \qquad m_1 = \frac{1}{2}(1 - \tau k C_{xx}(0)).$$
  For a linear displacement perturbation $V \to V - \theta x$ with even $M$, $\chi_F^{(M)} = \frac{2\tau}{M k}\sum_{q\text{ odd}} \lambda_q^{-1} \to \frac{1}{2\omega^3}\tanh(\beta\omega / 4)$ as $M \to \infty$.
- Under any of `Primitive`, `TakahashiImada`, or `Chin(; α)`, the quadratic action for one coordinate has the $M \times M$ cyclic tridiagonal precision matrix $P_{jj}(k) = 2/\tau + \tau (c_j k + d_j \tau^2 k^2)$, $P_{j, j\pm 1} = -1/\tau$, with covariance $G = P(k)^{-1}$. By Wick's theorem, for $O_j = \frac{1}{2}(\partial_k k_j) |\mathbf{x}_j|^2$ ($\partial_k k_j = c_j + 2 d_j \tau^2 k$),
  $$\mathrm{Cov}(O_i, O_j) = \frac{d}{2} (\partial_k k_i)(\partial_k k_j) G_{ij}^2, \qquad \chi_F^{(M)}(k) = \frac{d \tau^2}{4}\sum_{i, j=1}^M a_i (1 - a_j) (\partial_k k_i)(\partial_k k_j) G_{ij}^2,$$
  which equals $-\partial_\delta^2 \ln F_M(k, k + \delta)\big|_{\delta=0}$ with $\ln F_M(k, k') = -\frac{d}{4}\ln\det P_{\mathrm{mix}}(k, k') + \frac{d}{8}\ln\det P(k) + \frac{d}{8}\ln\det P(k')$.

**Validated by** `test/observables/operator_itcf_and_fidelity.jl`: contract and validation checks, exact sum invariant $\sum_j O_j \tau = \partial_\theta S$ across all actions/interactions/ensembles, zero-allocation `observe!`, pooling and state I/O round-trip, executor equivalence (`SerialEx`, `ThreadedEx`, `KernelEx(HostLoop())`), and exact finite-$M$ statistical agreement for 1D harmonic oscillator `OperatorITCF(x)` and `frequency_moments`, `Primitive` (even and odd $M$), `TakahashiImada`, and `Chin` ($M = 4L$ and $M = 4L + 2$) `FidelitySusceptibility` and `OperatorITCF(Parameter.Potential)`, interacting 2-boson `HarmonicInteraction` fidelity susceptibility and cross-susceptibility, grand-canonical chemical-potential fidelity susceptibility, and 1D `LiebLinigerInteraction` exact-propagator fidelity susceptibility.

## 47. Continuum $\tau \to 0$ extrapolation and Trotter convergence orders (`extrapolate_tau`, `converge`)

At fixed inverse temperature $\beta = M \tau$, a time-symmetric Trotter factorisation of the imaginary-time propagator produces an even asymptotic expansion of expectation values around $\tau = 0$,
$$\langle O \rangle(\tau) = c_0 + \sum_{j=1}^{k} c_j\,\tau^{p + 2(j - 1)} + \mathcal{O}(\tau^{p + 2k}),$$
where $c_0 = \lim_{\tau \to 0} \langle O \rangle(\tau)$ is the continuum expectation value and $p$ is the leading convergence order (`trotter_order`):
- **`Primitive` ($p = 2$):** symmetric primitive splitting $e^{-\tau V/2} e^{-\tau T} e^{-\tau V/2} = e^{-\tau H + \mathcal{O}(\tau^3)}$ yields global trace error $\mathcal{O}(M \tau^3) = \mathcal{O}(\beta \tau^2)$, so all partition-function and position observables converge with $p = 2$.
- **`TakahashiImada` ($p = 4$):** adding the effective potential correction $(\tau^2 \lambda / 12)\sum_p |F_p|^2$ cancels the $\mathcal{O}(\tau^2)$ commutator in the trace, giving $\ln Z_M(\beta) = \ln Z(\beta) + \mathcal{O}(\tau^4)$. Consequently thermodynamic derivatives (`ThermodynamicEnergy`, `VirialEnergy`, `SpecificHeat`, `Pressure`, `PermutationCycles`) and shifted-bead position estimators (`Density`, `PairDistance`) converge at $p = 4$.
- **`Chin` ($p = 4$):** the alternating-slice GSF factorisation equals $e^{-2\tau H}$ to $\mathcal{O}(\tau^5)$ per pair of slices as an operator (§23), so trace observables, the many-body propagator $e^{-2\tau H}$, and shifted Z-sector imaginary-time correlations (`DensityITCF`, §31) converge at $p = 4$. The equal-time G-sector estimators (`OneBodyDensityMatrix`, `RegionDensityMatrix`, `CondensateFraction`, and `GreensFunction` at $t = 0$) read this operator off the diagonal (§52) and converge at $p = 4$ under `Chin`, but at $p = 2$ under `TakahashiImada`, whose operator is of fourth order in the trace only; `GreensFunction` at $t > 0$ converges at $p = 2$ under every action.
- **Caveats for pair-product and discontinuous interactions:** with exact two-body pair propagators (`ContactInteraction`, `PairPotentialInteraction`, etc.) for $N \ge 3$ particles, three-body commutator errors in the pair-product approximation can introduce lower-order corrections independent of the external-potential action; similarly, primitive hard-core or step-discontinuous interactions (`EwaldDipolarInteraction` with `rcore > 0` giving $\mathcal{O}(\sqrt{\tau})$, or `PrimitivePairInteraction` with `CutoffMode.Hard`) do not follow the smooth $\mathcal{O}(\tau^2)$ expansion. Callers can specify `order` explicitly whenever the effective leading power differs from `trotter_order(action)`.

### 47.1 Column-scaled weighted least squares (WLS) and exact covariance

Given $n$ independent finite-$\tau$ measurements $(\tau_i, y_i, \sigma_i)$ at distinct $\tau_i > 0$ with standard errors $\sigma_i > 0$, let $m = k + 1 \le n$ be the number of parameters, $q_1 = 0$, $q_{j+1} = p + 2(j - 1)$ for $j = 1, \dots, k$, $\tau_{\max} = \max_i \tau_i$, and $\sigma_{\mathrm{scale}} = \min_i \sigma_i$. Rescaling the time steps to $u_i = \tau_i / \tau_{\max} \in (0, 1]$ and the error weights to $w_i = \sigma_{\mathrm{scale}} / \sigma_i \in [0, 1]$ defines the scaled parameters $\tilde{c}_r = s_r c_r$ with $s_r = \tau_{\max}^{q_r}$ ($s_1 = 1$, so $\tilde{c}_1 = c_0$) and the weighted linear model
$$B_{i, r} = w_i u_i^{q_r}, \qquad b_i = w_i y_i, \qquad \sigma_{\mathrm{scale}}^2\,\chi^2(\tilde{c}) = \|B \tilde{c} - b\|_2^2 = \sigma_{\mathrm{scale}}^2 \sum_{i=1}^{n} \left(\frac{y_i - \hat{y}_i(\tilde{c})}{\sigma_i}\right)^2.$$
Because $w_i \in [0, 1]$ and $u_i \in (0, 1]$, every entry of $B$ lies in $[0, 1]$ and $b_i$ never overflows even when $\sigma_i$ spans extreme orders of magnitude. Computing the thin Householder QR factorisation $B = Q R$ ($Q \in \mathbb{R}^{n \times m}$ with $Q^\top Q = I_m$ and upper-triangular $R \in \mathbb{R}^{m \times m}$) gives the unique minimiser via back-substitution,
$$R \tilde{c} = Q^\top b, \qquad c_r = \frac{\tilde{c}_r}{s_r},$$
without squaring the condition number as in normal equations $B^\top B$. Because the measurements $y_i$ are statistically independent with $\operatorname{Cov}(b) = \sigma_{\mathrm{scale}}^2 I_n$, the exact propagated covariance matrix of the fitted parameters is
$$\operatorname{Cov}(\tilde{c}) = \sigma_{\mathrm{scale}}^2 (B^\top B)^{-1} = \sigma_{\mathrm{scale}}^2 (R^\top R)^{-1} = \sigma_{\mathrm{scale}}^2 R^{-1} (R^{-1})^\top, \qquad \operatorname{Cov}(c)_{a, b} = \frac{\operatorname{Cov}(\tilde{c})_{a, b}}{s_a s_b}.$$
In particular, the continuum estimate $c_0 = \tilde{c}_1$ has standard error
$$\sigma(c_0) = \sqrt{\operatorname{Cov}(c)_{1, 1}} = \sigma_{\mathrm{scale}} \left(\sum_{r=1}^{m} (R^{-1})_{1, r}^2\right)^{1/2}.$$

### 47.2 Exact two-point Richardson extrapolation ($n = 2$, $k = 1$)

When $n = 2$ and $k = 1$ ($m = 2$, $\nu = n - m = 0$), the fit is an exact linear interpolation in $x_i = (\tau_i / \tau_{\max})^p$ with $\Delta = x_2 - x_1 \neq 0$:
$$c_0 = \frac{x_2 y_1 - x_1 y_2}{x_2 - x_1}, \qquad c_1 = \frac{y_2 - y_1}{\tau_{\max}^p (x_2 - x_1)}.$$
For two independent measurements with variances $\sigma_1^2, \sigma_2^2$, exact error propagation yields
$$\operatorname{Var}(c_0) = \frac{x_2^2 \sigma_1^2 + x_1^2 \sigma_2^2}{(x_2 - x_1)^2}, \qquad \operatorname{Var}(c_1) = \frac{\sigma_1^2 + \sigma_2^2}{\tau_{\max}^{2p} (x_2 - x_1)^2}, \qquad \operatorname{Cov}(c_0, c_1) = -\frac{x_2 \sigma_1^2 + x_1 \sigma_2^2}{\tau_{\max}^p (x_2 - x_1)^2}.$$
In the standard step-halving pair $\tau_2 = \tau_1 / 2$ ($M_2 = 2 M_1$), $x_1 = 1$ and $x_2 = 2^{-p}$, giving
$$c_0 = \frac{2^p y_2 - y_1}{2^p - 1}, \qquad \sigma(c_0) = \frac{\sqrt{4^p \sigma_2^2 + \sigma_1^2}}{2^p - 1},$$
that is $(4 y_2 - y_1)/3$ with error $\sqrt{16 \sigma_2^2 + \sigma_1^2}/3$ for $p = 2$, and $(16 y_2 - y_1)/15$ with error $\sqrt{256 \sigma_2^2 + \sigma_1^2}/15$ for $p = 4$.

### 47.3 Goodness of fit

When $\nu = n - m > 0$ and the model is unbiased with Gaussian errors $\sigma_i$, the weighted residual sum of squares $\chi^2 = \sum_{i=1}^n ((y_i - \hat{y}_i)/\sigma_i)^2$ follows the central $\chi^2_\nu$ distribution with mean $\nu$. The reduced chi-squared is $\chi^2_{\mathrm{red}} = \chi^2 / \nu$, and the upper-tail goodness-of-fit $p$-value is the regularised upper incomplete gamma function
$$p_{\mathrm{val}} = Q\!\left(\frac{\nu}{2},\, \frac{\chi^2}{2}\right) = \frac{1}{\Gamma(\nu / 2)} \int_{\chi^2 / 2}^{\infty} t^{\nu / 2 - 1} e^{-t}\,dt.$$
A fit is flagged consistent (`good_fit == true`) when $\nu > 0$ and $p_{\mathrm{val}} \ge \alpha$ (default $\alpha = 0.05$). When $\nu = 0$ (exact interpolation, including two-point Richardson extrapolation), $\chi^2 = 0$, $\chi^2_{\mathrm{red}}$ and $p_{\mathrm{val}}$ are `NaN`, and `good_fit` is `false` because no degrees of freedom remain to test the scaling assumption.


---

## 48. Bond-orientational and Steinhardt structural order (`BondOrientationalOrder`, `SteinhardtOrder`)

For a closed configuration (`Sector.Z`) of $N$ worldlines with $M$ time slices, position-dependent structural order parameters are evaluated on each slice $j \in \{1, \dots, M\}$ at the effective bead coordinates $\tilde{\mathbf{r}}_{p, j}$ returned by `observed_slice(s, j)` with slice weight $w_j$ (`slice_position_weight(s, j)`, satisfying $\frac{1}{M}\sum_{j=1}^M w_j = 1$ for `Primitive`, `TakahashiImada`, and `Chin`), and averaged over slices as $\frac{1}{M}\sum_{j=1}^M w_j O_j$. On `OpenTime` systems only the middle slice samples $|\Psi_0|^2$ (§54), so the sum over slices is replaced by the middle slice with weight one. Pair displacements $\mathbf{r}_{pq} = \mathrm{min\_image}(\tilde{\mathbf{r}}_{q, j} - \tilde{\mathbf{r}}_{p, j})$ use per-axis minimum-image arithmetic in the simulation `Box`, requiring neighbor cutoffs $r_{\max}$ to satisfy $0 < r_{\max} \le \min_{\text{periodic } d} L_d / 2$ so every neighbor distance is unique.

### 48.1 Two-dimensional $m$-fold bond-orientational order (`BondOrientationalOrder`)

In two dimensions ($d = 2$), for a positive integer fold symmetry $m \ge 1$ (typically $m = 6$ for triangular/hexagonal crystals and $m = 4$ for square crystals) and neighbor set $\mathcal{N}(p) = \{q \ne p : 0 < r_{pq} \le r_{\max}\}$ of cardinality $n_p = |\mathcal{N}(p)|$, the local bond-orientational order of particle $p$ on slice $j$ is
$$\psi_m(p, j) = \begin{cases} \dfrac{1}{n_p} \displaystyle\sum_{q \in \mathcal{N}(p)} e^{i m \theta_{pq}}, & n_p > 0, \\ 0, & n_p = 0, \end{cases}$$
where $\theta_{pq} = \operatorname{atan2}(\Delta y_{pq}, \Delta x_{pq})$. Writing the unit bond vector as $(c, s) = (\Delta x_{pq} / r_{pq}, \Delta y_{pq} / r_{pq})$, we have $e^{i m \theta_{pq}} = (c + i s)^m$, which is evaluated exactly by binary exponentiation without trigonometric calls. Reversing the bond shifts $\theta_{qp} = \theta_{pq} + \pi$, so
$$e^{i m \theta_{qp}} = (-1)^m e^{i m \theta_{pq}},$$
allowing each unordered pair $p < q$ to be evaluated once.

The slice global order parameter, squared global order, and mean local order are averages over all $N$ particles, one without neighbors counting with $\psi_m = 0$:
$$\Psi_m(j) = \frac{1}{N} \sum_{p=1}^{N} \psi_m(p, j), \qquad |\Psi_m(j)|, \qquad |\Psi_m(j)|^2, \qquad \overline{|\psi_m|}(j) = \frac{1}{N} \sum_{p=1}^{N} |\psi_m(p, j)|,$$
all $0$ for $N < 2$ in the grand-canonical ensemble. The same convention holds in $g_m(r)$ below, whose denominator counts every pair. In a disordered fluid $|\Psi_m|$ does not vanish at finite $N$. For $N_b$ bonds of independent directions and equal $n_p = 2 N_b / N$, even $m$ gives $\Psi_m = N_b^{-1} \sum_b e^{i m \theta_b}$ and $\langle |\Psi_m|^2 \rangle = 1 / N_b$, a floor of order $1 / \sqrt{N}$. The radial bond-orientational correlation function binned over radial shells of width $\Delta = r_{\max,\mathrm{corr}} / N_{\mathrm{bins}}$ is the ratio of ensemble averages
$$g_m(r_i) = \frac{\left\langle \sum_{j=1}^M w_j \sum_{p < q} \mathbf{1}_{r_{pq} \in \mathrm{bin}\,i}\, \operatorname{Re}\!\left[\psi_m^*(p, j)\,\psi_m(q, j)\right] \right\rangle}{\left\langle \sum_{j=1}^M w_j \sum_{p < q} \mathbf{1}_{r_{pq} \in \mathrm{bin}\,i} \right\rangle},$$
accumulated in a `HistogramAccumulator` with per-bin denominators, so that occupied bins carry autocorrelation-corrected ratio errors. A bin without pairs has no value and reads `NaN`.

**Exact 2D benchmarks.**
- *Perfect triangular lattice* (nearest-neighbor cutoff $a < r_{\max} < \sqrt{3} a$): every bond angle satisfies $\theta_{pq} \equiv \phi_0 \pmod{\pi/3}$, so $e^{6 i \theta_{pq}} = e^{6 i \phi_0}$ for every bond, giving $|\Psi_6| = |\Psi_6|^2 = \overline{|\psi_6|} = 1$ and $g_6(r) = 1$ at every occupied radial shell, independent of rotation angle $\phi_0$.
- *Perfect square lattice* ($a < r_{\max} < \sqrt{2} a$): every bond angle satisfies $\theta_{pq} \equiv \phi_0 \pmod{\pi/2}$, giving $|\Psi_4| = |\Psi_4|^2 = \overline{|\psi_4|} = 1$ and $g_4(r) = 1$, while for $m = 6$ each particle's four bonds contribute $e^{6 i \phi_0}(1 - 1 + 1 - 1) = 0$, giving $|\Psi_6| = |\Psi_6|^2 = \overline{|\psi_6|} = 0$ identically.
- *Two distinguishable non-interacting particles in a periodic box of side $L$* ($r_{\max} \le L/2$): the pair lies within $r_{\max}$ with exact probability $p = \pi r_{\max}^2 / L^2$ at every finite $M$. When bonded, $\psi_m(2) = (-1)^m \psi_m(1)$ with $|\psi_m| = 1$, so for even $m$ we obtain $\langle |\Psi_m| \rangle = \langle |\Psi_m|^2 \rangle = \langle \overline{|\psi_m|} \rangle = \pi r_{\max}^2 / L^2$ and $g_m(r) = +1$ for $r \le r_{\max}$, whereas for odd $m$ we obtain $|\Psi_m| = 0$, $\langle \overline{|\psi_m|} \rangle = \pi r_{\max}^2 / L^2$, and $g_m(r) = -1$ for $r \le r_{\max}$.

### 48.2 Three-dimensional Steinhardt bond-orientational order (`SteinhardtOrder`)

In three dimensions ($d = 3$), for even angular momentum $l \in \{4, 6\}$, introduce the Racah-normalized spherical harmonics
$$\tilde{Y}_{lm}(\hat{\mathbf{r}}) = \sqrt{\frac{4\pi}{2l+1}}\,Y_{lm}(\hat{\mathbf{r}}) = (-1)^m \sqrt{\frac{(l-m)!}{(l+m)!}}\,\frac{d^m P_l(z)}{dz^m}\,(x + i y)^m, \qquad m = 0, 1, \dots, l,$$
for unit vector $\hat{\mathbf{r}} = (x, y, z) = \mathbf{r}_{pq} / r_{pq}$ with $x^2 + y^2 + z^2 = 1$. By the spherical-harmonic addition theorem and conjugate symmetry $\tilde{Y}_{l,-m} = (-1)^m \tilde{Y}_{lm}^*$,
$$|\tilde{Y}_{l0}(\hat{\mathbf{r}})|^2 + 2 \sum_{m=1}^l |\tilde{Y}_{lm}(\hat{\mathbf{r}})|^2 = P_l(1) = 1$$
identically on the unit sphere, and every factor of $\pi$ cancels. Because $l$ is even, $\tilde{Y}_{lm}(-\hat{\mathbf{r}}) = \tilde{Y}_{lm}(\hat{\mathbf{r}})$, so each unordered neighbor pair $p < q$ with $0 < r_{pq} \le r_{\max}$ contributes identically to $p$, to $q$, and to the global bond average
$$\bar{Q}_{lm} = \frac{1}{N_{\mathrm{pairs}}} \sum_{\substack{p < q \\ 0 < r_{pq} \le r_{\max}}} \tilde{Y}_{lm}(\hat{\mathbf{r}}_{pq}), \qquad q_{lm}(p) = \frac{1}{n_p} \sum_{q \in \mathcal{N}(p)} \tilde{Y}_{lm}(\hat{\mathbf{r}}_{pq}).$$
The rotationally invariant global and local Steinhardt order parameters on slice $j$ are
$$Q_l = \sqrt{|\bar{Q}_{l0}|^2 + 2 \sum_{m=1}^l |\bar{Q}_{lm}|^2}, \qquad q_l(p) = \sqrt{|q_{l0}(p)|^2 + 2 \sum_{m=1}^l |q_{lm}(p)|^2}, \qquad \bar{q}_l = \frac{1}{N} \sum_{p=1}^{N} q_l(p),$$
with $Q_l = 0$ when no bonds lie within $r_{\max}$ and $q_l(p) = 0$ when $n_p = 0$. The global $Q_l$ is an average over the $N_{\mathrm{pairs}}$ bonds, as defined by Steinhardt, Nelson and Ronchetti, whereas $\bar{q}_l$ is an average over all $N$ particles. For bonds of independent directions the unit norm of $\tilde{Y}_l$ gives $\langle Q_l^2 \rangle = 1 / N_{\mathrm{pairs}}$, so in a disordered fluid $Q_l$ has a floor of about $1 / \sqrt{N_{\mathrm{pairs}}}$.

**Exact closed Cartesian polynomials.** Writing $u = x + i y$ (whose powers $u^2, \dots, u^6$ are formed by complex multiplications), the explicit Racah harmonics for $l = 4$ are:
$$\begin{aligned}
\tilde{Y}_{4,0} &= \tfrac{1}{8}(35 z^4 - 30 z^2 + 3), &
\tilde{Y}_{4,1} &= -\tfrac{\sqrt{5}}{4}\, z(7 z^2 - 3)\, u, \\
\tilde{Y}_{4,2} &= \tfrac{\sqrt{10}}{8}\,(7 z^2 - 1)\, u^2, &
\tilde{Y}_{4,3} &= -\tfrac{\sqrt{35}}{4}\, z\, u^3, \\
\tilde{Y}_{4,4} &= \tfrac{\sqrt{70}}{16}\, u^4.
\end{aligned}$$
For $l = 6$:
$$\begin{aligned}
\tilde{Y}_{6,0} &= \tfrac{1}{16}(231 z^6 - 315 z^4 + 105 z^2 - 5), &
\tilde{Y}_{6,1} &= -\tfrac{\sqrt{42}}{16}\, z(33 z^4 - 30 z^2 + 5)\, u, \\
\tilde{Y}_{6,2} &= \tfrac{\sqrt{105}}{32}\,(33 z^4 - 18 z^2 + 1)\, u^2, &
\tilde{Y}_{6,3} &= -\tfrac{\sqrt{105}}{16}\, z(11 z^2 - 3)\, u^3, \\
\tilde{Y}_{6,4} &= \tfrac{3\sqrt{14}}{32}\,(11 z^2 - 1)\, u^4, &
\tilde{Y}_{6,5} &= -\tfrac{3\sqrt{77}}{16}\, z\, u^5, \\
\tilde{Y}_{6,6} &= \tfrac{\sqrt{231}}{32}\, u^6.
\end{aligned}$$

**Exact 3D benchmarks (first neighbor shell).**
- *Simple cubic (SC, $z = 6$ bonds along $\pm\hat{\mathbf{x}}, \pm\hat{\mathbf{y}}, \pm\hat{\mathbf{z}}$):* $\bar{Q}_{4,0} = \tfrac{7}{12}, \bar{Q}_{4,4} = \tfrac{\sqrt{70}}{24}$ giving $Q_4 = q_4 = \sqrt{7/12} \approx 0.76376262$; $\bar{Q}_{6,0} = \tfrac{1}{8}, \bar{Q}_{6,4} = -\tfrac{\sqrt{14}}{16}$ giving $Q_6 = q_6 = \sqrt{1/8} \approx 0.35355339$.
- *Body-centred cubic (BCC, $z = 8$ bonds along $\tfrac{1}{\sqrt{3}}(\pm 1, \pm 1, \pm 1)$):* $\bar{Q}_{4,0} = -\tfrac{7}{18}, \bar{Q}_{4,4} = -\tfrac{\sqrt{70}}{36}$ giving $Q_4 = q_4 = \tfrac{\sqrt{21}}{9} \approx 0.50917508$; $\bar{Q}_{6,0} = \tfrac{2}{9}, \bar{Q}_{6,4} = -\tfrac{\sqrt{14}}{9}$ giving $Q_6 = q_6 = \tfrac{4\sqrt{2}}{9} \approx 0.62853936$.
- *Face-centred cubic (FCC, $z = 12$ bonds along $\tfrac{1}{\sqrt{2}}(\pm 1, \pm 1, 0)$ and permutations):* $\bar{Q}_{4,0} = -\tfrac{7}{48}, \bar{Q}_{4,4} = -\tfrac{\sqrt{70}}{96}$ giving $Q_4 = q_4 = \tfrac{\sqrt{21}}{24} \approx 0.19094065$; $\bar{Q}_{6,0} = -\tfrac{13}{64}, \bar{Q}_{6,4} = \tfrac{13\sqrt{14}}{128}$ giving $Q_6 = q_6 = \tfrac{13\sqrt{2}}{32} \approx 0.57452426$.
- *Two distinguishable non-interacting particles in a periodic cubic box of side $L$* ($r_{\max} \le L/2$): because $|\tilde{Y}_{l0}|^2 + 2\sum_{m=1}^l |\tilde{Y}_{lm}|^2 = 1$ and $\tilde{Y}_{lm}(-\hat{\mathbf{r}}) = \tilde{Y}_{lm}(\hat{\mathbf{r}})$, $Q_l = q_l = 1$ whenever $r_{12} \le r_{\max}$ and $0$ otherwise, yielding $\langle Q_l \rangle = \langle q_l \rangle = \frac{4\pi r_{\max}^3}{3 L^3}$ identically at every finite $M$.

**Validated by** `test/observables/structure_order.jl`.

## 50. Orthorhombic 3D Ewald sums and rectangular/open checkerboard decomposition

ADR 0175 generalises the 3D Ewald sums of §30 to arbitrary orthorhombic
periodic cells $\mathbf{L} = (L_x, L_y, L_z)$ of volume $V = L_x L_y L_z$, and extends the
checkerboard decomposition of §28, §38, and §41 to rectangular periodic and clamped open/mixed
cells.

### 50.1 Orthorhombic Coulomb Ewald potential and Madelung self-energy

On an orthorhombic 3D torus $\Lambda = \mathbb{Z} L_x \times \mathbb{Z} L_y \times \mathbb{Z} L_z$
with reciprocal lattice $\Lambda^* = \{ \mathbf{k} = (2\pi m_x / L_x, 2\pi m_y / L_y, 2\pi m_z / L_z) : \mathbf{m} \in \mathbb{Z}^3 \}$,
the periodic Coulomb potential with uniform neutralising background is

$$v_{\mathrm{Coulomb}}(\mathbf{r}) = g \left[ \sum_{\mathbf{n} \in \mathbb{Z}^3} \frac{\operatorname{erfc}(\alpha |\mathbf{r} + \mathbf{n}_L|)}{|\mathbf{r} + \mathbf{n}_L|} + \frac{4\pi}{V} \sum_{\mathbf{k} \in \Lambda^* \setminus \{\mathbf{0}\}} \frac{e^{-k^2 / (4\alpha^2)}}{k^2} \cos(\mathbf{k} \cdot \mathbf{r}) - \frac{\pi}{\alpha^2 V} \right],$$

where $\mathbf{n}_L = (n_x L_x, n_y L_y, n_z L_z)$ and $\alpha > 0$ is the Ewald splitting
parameter. The single-particle Madelung self-energy is the regularised $\mathbf{r} \to \mathbf{0}$
limit of half the pair potential after subtracting the bare $g / r$ singularity:

$$v_{\mathrm{self}}^{\mathrm{Coulomb}}(\mathbf{L}) = \frac{1}{2} \lim_{\mathbf{r} \to \mathbf{0}} \left( v_{\mathrm{Coulomb}}(\mathbf{r}) - \frac{g}{r} \right) = \frac{g}{2} \left[ \sum_{\mathbf{n} \in \mathbb{Z}^3 \setminus \{\mathbf{0}\}} \frac{\operatorname{erfc}(\alpha |\mathbf{n}_L|)}{|\mathbf{n}_L|} + \frac{4\pi}{V} \sum_{\mathbf{k} \in \Lambda^* \setminus \{\mathbf{0}\}} \frac{e^{-k^2 / (4\alpha^2)}}{k^2} - \frac{2\alpha}{\sqrt{\pi}} - \frac{\pi}{\alpha^2 V} \right].$$

**Exact $\alpha$-invariance.** Differentiating $v_{\mathrm{self}}^{\mathrm{Coulomb}}$ with respect to
$\alpha$ gives

$$\frac{\partial v_{\mathrm{self}}^{\mathrm{Coulomb}}}{\partial \alpha} = \frac{g}{2} \left[ -\frac{2}{\sqrt{\pi}} \sum_{\mathbf{n} \ne \mathbf{0}} e^{-\alpha^2 |\mathbf{n}_L|^2} + \frac{4\pi}{V} \sum_{\mathbf{k} \ne \mathbf{0}} \frac{e^{-k^2 / (4\alpha^2)}}{2\alpha^3} - \frac{2}{\sqrt{\pi}} + \frac{2\pi}{\alpha^3 V} \right] = \frac{g}{\sqrt{\pi}} \left[ -\sum_{\mathbf{n} \in \mathbb{Z}^3} e^{-\alpha^2 |\mathbf{n}_L|^2} + \frac{\pi^{3/2}}{\alpha^3 V} \sum_{\mathbf{k} \in \Lambda^*} e^{-k^2 / (4\alpha^2)} \right] = 0$$

identically for every orthorhombic cell $\mathbf{L}$ by the 3D orthorhombic Poisson summation
formula, since the Fourier transform of $f(\mathbf{x}) = e^{-\alpha^2 |\mathbf{x}|^2}$ is
$\hat{f}(\mathbf{k}) = (\sqrt{\pi}/\alpha)^3 e^{-k^2 / (4\alpha^2)}$. The same Poisson identity
applied to $f(\mathbf{x}) = e^{-\alpha^2 |\mathbf{r} + \mathbf{x}|^2}$ yields
$\partial_\alpha v_{\mathrm{Coulomb}}(\mathbf{r}) = 0$ term-by-term for every $\mathbf{r} \notin \Lambda$.
For a cubic cell $L_x = L_y = L_z = L$, $v_{\mathrm{self}}^{\mathrm{Coulomb}} = \frac{g}{2} \xi_{\mathrm{SC}} / L$
with $\xi_{\mathrm{SC}} = -2.8372974794806194\ldots$; on an anisotropic cell it depends nontrivially
on the aspect ratios $L_x : L_y : L_z$ and must be evaluated from the orthorhombic sum above.

### 50.2 Orthorhombic aligned dipolar Ewald potential and self-energy

For aligned dipoles along unit vector $\hat{\mathbf{u}}$ with coupling $D$, the orthorhombic Ewald
pair potential with spherical-shell (tinfoil + surface) boundary conditions is

$$v_{\mathrm{Dip}}(\mathbf{r}; \hat{\mathbf{u}}) = D \left[ \sum_{\mathbf{n} \in \mathbb{Z}^3} \left( B(|\mathbf{R}|) - C(|\mathbf{R}|) (\mathbf{R} \cdot \hat{\mathbf{u}})^2 \right) + \frac{4\pi}{V} \sum_{\mathbf{k} \in \Lambda^* \setminus \{\mathbf{0}\}} \frac{(\mathbf{k} \cdot \hat{\mathbf{u}})^2}{k^2} e^{-k^2 / (4\alpha^2)} \cos(\mathbf{k} \cdot \mathbf{r}) + \frac{4\pi}{3 V} \right],$$

where $\mathbf{R} = \mathbf{r} + \mathbf{n}_L$,
$B(R) = \operatorname{erfc}(\alpha R)/R^3 + (2\alpha/\sqrt{\pi}) e^{-\alpha^2 R^2}/R^2$, and
$C(R) = 3\operatorname{erfc}(\alpha R)/R^5 + (2\alpha/\sqrt{\pi})(2\alpha^2 + 3/R^2) e^{-\alpha^2 R^2}/R^2$.
Subtracting the bare singularity $D(1 - 3(\hat{\mathbf{r}}\cdot\hat{\mathbf{u}})^2)/r^3$ and
taking $\mathbf{r} \to \mathbf{0}$ yields the exact orthorhombic dipolar self-energy:

$$v_{\mathrm{self}}^{\mathrm{Dip}}(\mathbf{L}; \hat{\mathbf{u}}) = \frac{D}{2} \left[ \sum_{\mathbf{n} \in \mathbb{Z}^3 \setminus \{\mathbf{0}\}} \left( B(|\mathbf{n}_L|) - C(|\mathbf{n}_L|) (\mathbf{n}_L \cdot \hat{\mathbf{u}})^2 \right) + \frac{4\pi}{V} \sum_{\mathbf{k} \in \Lambda^* \setminus \{\mathbf{0}\}} \frac{(\mathbf{k} \cdot \hat{\mathbf{u}})^2}{k^2} e^{-k^2 / (4\alpha^2)} - \frac{4\alpha^3}{3\sqrt{\pi}} + \frac{4\pi}{3 V} \right].$$

**Exact $\alpha$-invariance and tracelessness.** Differentiating $B(R) - C(R)(\mathbf{R}\cdot\hat{\mathbf{u}})^2$
with respect to $\alpha$ gives
$-\frac{4\alpha^2}{\sqrt{\pi}} (1 - 2\alpha^2 (\mathbf{R}\cdot\hat{\mathbf{u}})^2) e^{-\alpha^2 R^2}$,
which equals $-\frac{4\alpha^2}{\sqrt{\pi}} \partial^2_{\hat{\mathbf{u}}} (-e^{-\alpha^2 R^2} / (2\alpha^2)) = \frac{2}{\sqrt{\pi}} (-2\alpha^2 + 4\alpha^4 (\mathbf{R}\cdot\hat{\mathbf{u}})^2) e^{-\alpha^2 R^2}$.
Applying the $\hat{\mathbf{u}}$-directional second derivative $-\partial^2_{\hat{\mathbf{u}}}$ to
the 3D orthorhombic Poisson summation identity
$\sum_{\mathbf{n}} e^{-\alpha^2 |\mathbf{n}_L|^2} = \frac{\pi^{3/2}}{\alpha^3 V} \sum_{\mathbf{k}} e^{-k^2 / (4\alpha^2)}$
yields

$$\frac{4\alpha^2}{\sqrt{\pi}} \sum_{\mathbf{n} \in \mathbb{Z}^3} \left(1 - 2\alpha^2 (\mathbf{n}_L \cdot \hat{\mathbf{u}})^2\right) e^{-\alpha^2 |\mathbf{n}_L|^2} = \frac{2\pi}{\alpha^3 V} \sum_{\mathbf{k} \in \Lambda^*} (\mathbf{k} \cdot \hat{\mathbf{u}})^2 e^{-k^2 / (4\alpha^2)},$$

whose $\mathbf{n} = \mathbf{0}$ term is $\frac{4\alpha^2}{\sqrt{\pi}} = \frac{\partial}{\partial \alpha}\left(\frac{4\alpha^3}{3\sqrt{\pi}}\right)$
and whose $\mathbf{k} = \mathbf{0}$ term vanishes. Therefore
$\partial_\alpha v_{\mathrm{self}}^{\mathrm{Dip}}(\mathbf{L}; \hat{\mathbf{u}}) = 0$ identically
on every orthorhombic cell. Moreover, summing over the three Cartesian axes
$\hat{\mathbf{u}} \in \{\hat{\mathbf{x}}, \hat{\mathbf{y}}, \hat{\mathbf{z}}\}$ gives
$3 B(R) - R^2 C(R) = -(4\alpha^3/\sqrt{\pi}) e^{-\alpha^2 R^2}$ and
$\sum_a (\mathbf{k} \cdot \hat{\mathbf{e}}_a)^2 / k^2 = 1$, so by Poisson summation again,

$$v_{\mathrm{self}}^{\mathrm{Dip}}(\mathbf{L}; \hat{\mathbf{x}}) + v_{\mathrm{self}}^{\mathrm{Dip}}(\mathbf{L}; \hat{\mathbf{y}}) + v_{\mathrm{self}}^{\mathrm{Dip}}(\mathbf{L}; \hat{\mathbf{z}}) = 0, \qquad v_{\mathrm{Dip}}(\mathbf{r}; \hat{\mathbf{x}}) + v_{\mathrm{Dip}}(\mathbf{r}; \hat{\mathbf{y}}) + v_{\mathrm{Dip}}(\mathbf{r}; \hat{\mathbf{z}}) = 0$$

identically on every orthorhombic cell. On a cubic cell, permutational symmetry forces
$v_{\mathrm{self}}^{\mathrm{Dip}}(\hat{\mathbf{x}}) = v_{\mathrm{self}}^{\mathrm{Dip}}(\hat{\mathbf{y}}) = v_{\mathrm{self}}^{\mathrm{Dip}}(\hat{\mathbf{z}}) = 0$,
whereas on an anisotropic cell $v_{\mathrm{self}}^{\mathrm{Dip}}(\mathbf{L}; \hat{\mathbf{u}})$ is
generally non-zero and shifts the grand-canonical single-particle energy by $\beta v_{\mathrm{self}}^{\mathrm{Dip}}$.

### 50.3 Isotropic cell scaling and pressure

Under isotropic scaling $\mathbf{L}(s) = s \mathbf{L}$, $\mathbf{r}(s) = s \mathbf{r}$, the volume
scales as $V(s) = s^3 V$ and reciprocal vectors as $\mathbf{k}(s) = \mathbf{k} / s$. Replacing the
arbitrary splitting parameter by $\alpha(s) = \alpha / s$ leaves every Ewald value invariant
($\partial_\alpha v = 0$) and scales every term of $v_{\mathrm{Coulomb}}$ and
$v_{\mathrm{self}}^{\mathrm{Coulomb}}$ by $s^{-1}$ (Euler degree $-1$) and every term of
$v_{\mathrm{Dip}}$ and $v_{\mathrm{self}}^{\mathrm{Dip}}$ by $s^{-3}$ (Euler degree $-3$).
Consequently, the isotropic scaling derivative $\partial_s \ln W|_{s=1}$ (and hence `Pressure`,
§35) satisfies the exact Euler virial relation
$s \partial_s v_{\mathrm{Coulomb}} = -v_{\mathrm{Coulomb}}$ and
$s \partial_s v_{\mathrm{Dip}} = -3 v_{\mathrm{Dip}}$ (including self-energies and coupled
fourth-order force terms) on every orthorhombic cell.

### 50.4 Rectangular and clamped open-axis checkerboard decomposition

Generalising §28, §38, and §41 to per-axis cell counts $(n_{c,1}, \dots, n_{c,D})$ (all even and
$\ge 4$) and per-axis spans $2 h_d$ (with $h_d = L_d / 2$ on periodic axes and
$h_d = \max(6 \sigma_{\max}, 2.5 r_{\mathrm{eff}})$ on open axes):

1. **Colour independence on clamped open axes.** For an open axis with cell width
   $w_d = 2 h_d / n_{c,d} > r_{\mathrm{eff}}$ and centered shift $\xi_d = (u_d - \tfrac{1}{2}) w_d$
   ($u_d \in [0, 1)$), the clamped bins are
   $C_0 = (-\infty, -h_d + w_d + \xi_d)$,
   $C_c = [-h_d + c w_d + \xi_d, -h_d + (c+1) w_d + \xi_d)$ for $1 \le c \le n_{c,d} - 2$, and
   $C_{n_{c,d}-1} = [-h_d + (n_{c,d}-1) w_d + \xi_d, +\infty)$.
   Any two distinct cells $c_1 < c_2$ of the same parity colour satisfy $c_2 - c_1 \ge 2$, and
   because open axes do not wrap across $0$ and $n_{c,d} - 1$, every $x \in C_{c_1}$ and
   $y \in C_{c_2}$ satisfy
   $$y - x > (c_2 - c_1 - 1) w_d \ge w_d > r_{\mathrm{eff}},$$
   unconditionally even for outliers outside $[-h_d, h_d]$. Therefore active cells of one colour
   never interact directly (for `Primitive`) or share a common force partner (for coupled
   fourth-order actions where $r_{\mathrm{eff}} = 2 r_{\mathrm{cut}}$).
2. **Global balance for open-axis edge-cell `EventChainDisplace`.** In the worldline checkerboard
   of §41 on an open axis, an interior cell $1 \le c_\alpha \le n_{c,\alpha} - 2$ reflects at both
   cell walls $x_{\mathrm{lo}} = -h_\alpha + c_\alpha w_\alpha + \xi_\alpha$ and
   $x_{\mathrm{hi}} = x_{\mathrm{lo}} + w_\alpha$. The left edge cell $c_\alpha = 0$ reflects only
   at $x_{\mathrm{hi}}$ ($s_{\mathrm{wall}} = +\infty$ for $\sigma = -1$), and the right edge cell
   $c_\alpha = n_{c,\alpha} - 1$ reflects only at $x_{\mathrm{lo}}$ ($s_{\mathrm{wall}} = +\infty$
   for $\sigma = +1$). Because every open axis has a confining external potential
   (`is_confining(V, d) == true`), the stationary density vanishes exponentially as
   $|x_\alpha| \to \infty$, so boundary flux at $\pm \infty$ is zero and global balance holds
   identically in every cell.

**Validated by** `test/system/box_checkerboard_and_ewald.jl` (orthorhombic Coulomb and Dipolar
$\alpha$-invariance, tracelessness, gradient/Hessian finite differences, `log_weight` derivative
oracles across `Primitive`/`TakahashiImada`/`Chin`/`InteractionSum`, grand-canonical single-particle
self-energy, `EventChainDisplace`, and `CheckerboardEx` `HostLoop` vs `KernelAbstractions.CPU()`
parity and finite-$M$ stationarity on rectangular periodic, open, and mixed cells).

## 51. Winding superfluid tensor and local energy/pressure spatial profiles

### 51.1 Full $d \times d$ winding superfluid tensor (`SuperfluidTensor`)

Applying an infinitesimal boundary-twist vector $\boldsymbol{\phi} = (\phi_1, \dots, \phi_d)$ along
the periodic axes of a cell $\mathbf{L} = (L_1, \dots, L_d)$ multiplies every closed path with
integer winding vector $\mathbf{W} = (W_1, \dots, W_d)$ by
$\exp(i \sum_{\alpha \text{ periodic}} \phi_\alpha W_\alpha)$. The superfluid stiffness tensor
(in units of the bare mass density $\rho = N / V$) is the Hessian of the free energy with respect
to the imposed phase gradient $\nabla \theta_\alpha = \phi_\alpha / L_\alpha$:
$$\frac{\rho_s^{\alpha\beta}}{\rho} = -\frac{L_\alpha L_\beta}{2 \lambda \beta N} \left.\frac{\partial^2 \ln Z_M(\boldsymbol{\phi})}{\partial \phi_\alpha \, \partial \phi_\beta}\right|_{\boldsymbol{\phi}=\mathbf{0}} = \frac{L_\alpha L_\beta}{2 \lambda \beta N} \langle W_\alpha W_\beta \rangle$$
for periodic axes $\alpha, \beta \in \{1, \dots, d\}$ (using $\langle W_\alpha \rangle = 0$ by
time-reversal symmetry in the absence of an imposed current). Along any `Open` axis ($L_\alpha = \infty$),
no periodic boundary twist exists and $\rho_s^{\alpha\beta} = 0$ identically whenever $\alpha$ or
$\beta$ is `Open`.

**Conditional image average.** Given the stored wrapped bead configuration $X$, each link
$l = (p, j) \to (p', j')$ has displacement $X_{l,\alpha} = \Delta_{l,\alpha} + n_{l,\alpha} L_\alpha$
along every periodic axis $\alpha$, where the free torus propagator factorises strictly across both
links and Cartesian coordinates:
$$P(\{n_{l,\alpha}\} \mid X) = \prod_{\alpha \text{ periodic}} \prod_{l=1}^{N M} \frac{\exp\!\left(-(\Delta_{l,\alpha} + n_{l,\alpha} L_\alpha)^2 / (4 \lambda \tau)\right)}{\sum_{m \in \mathbb{Z}} \exp\!\left(-(\Delta_{l,\alpha} + m L_\alpha)^2 / (4 \lambda \tau)\right)}.$$
Because $\{n_{l,\alpha}\}$ and $\{n_{l,\beta}\}$ are conditionally independent for $\alpha \ne \beta$,
the conditional expectation of $W_\alpha W_\beta$ given $X$ is exact for every link width:
$$\mathbb{E}[W_\alpha W_\beta \mid X] = \begin{cases} \mu_\alpha^2 + \sigma_\alpha^2 & (\alpha = \beta,\text{ periodic}), \\ \mu_\alpha \mu_\beta & (\alpha \ne \beta,\text{ both periodic}), \\ 0 & (\alpha \text{ or } \beta \text{ open}), \end{cases}$$
where $\mu_\alpha = \mathbb{E}[W_\alpha \mid X] = W_\alpha^0 + \frac{1}{L_\alpha}\sum_l (\langle X_{l,\alpha}\rangle - \Delta_{l,\alpha})$
and $\sigma_\alpha^2 = \mathrm{Var}(W_\alpha \mid X) = \frac{1}{L_\alpha^2}\sum_l \mathrm{Var}(X_{l,\alpha})$.
On the diagonal, $L_\alpha^2 \mathbb{E}[W_\alpha^2 \mid X] / (2\lambda\beta N)$ reproduces the
per-axis `WindingSuperfluidFraction(s; axis = α)` sample identically, and on any all-periodic cell
$\frac{1}{d}\mathrm{tr}(\boldsymbol{\rho}_s / \rho)$ reproduces the isotropic
`WindingSuperfluidFraction(s)` sample identically.

In the grand-canonical ensemble, the superfluid tensor per mean particle is the ratio
$\rho_s^{\alpha\beta} / \rho = \langle L_\alpha L_\beta W_\alpha W_\beta \rangle / \langle 2 \lambda \beta N \rangle$,
evaluated by delete-one-block jackknife over the blocks of the shared-denominator histogram so that
numerator-denominator covariance is included and the $O(1/k)$ ratio bias is removed.

### 51.2 Spatial energy density profile (`LocalEnergyProfile`)

On a regular `Cells(nbins)` grid of $n_{\mathrm{bins}}^d$ cells of volume
$\Delta V = \prod_{d=1}^{\mathrm{dim}} (\mathrm{span}_d / n_{\mathrm{bins}})$ (with
$\mathrm{span}_d = L_d$ on periodic axes and $\mathrm{span}_d = 12\,\sigma_{\mathrm{cloud}}$ with
edge-bin clamping on open axes, ADR 0170), every bead $(p, j)$ is assigned to cell
$b(p, j) \in \{1, \dots, n_{\mathrm{bins}}^d\}$ at its observed slice position
$\tilde{\mathbf{x}}_{p,j}$ (`observed_slice`). Each term of the finite-$M$ thermodynamic energy
estimator $E_{\mathrm{th}}(X)$ (§1, §17, §23, §30) is decomposed into local cell weights $E_k(X)$
with local energy density $e_k(X) = E_k(X) / \Delta V$:

1. **Kinetic links.** Each link $(p, j) \to (p', j')$ carries
   $e_{\mathrm{kin}}(p, j) = \frac{1}{M}\!\left(\frac{d}{2\tau} - \frac{\langle |X_{p,j}|^2\rangle_{\mathrm{images}}}{4\lambda\tau^2}\right)$,
   split equally ($\tfrac{1}{2}$ each) between $b(p, j)$ and $b(p', j')$, preserving imaginary-time
   reversal symmetry.
2. **External potential, self-energy, and fourth-order force terms.** Each bead $(p, j)$ adds
   $\frac{1}{M} e_{\mathrm{pot}}(p, j) + \frac{3 d_j \tau^2 \lambda}{M} |F_{p,j}|^2$ to $b(p, j)$
   (where $e_{\mathrm{pot}}$ is `energy_potential` and the $|F_{p,j}|^2$ term enters when forces
   are coupled under `TakahashiImada` or `Chin`).
3. **Pair interactions.** For bead-separable primitive pair potentials (`has_bead_terms`), each
   slice-$j$ pair $(p, q)$ contributes $-\frac{c_j}{M} \partial_\tau u_{\mathrm{bead}}(g_{p,q,j}, g_{p,q,j}) = \frac{c_j}{M} U(r_{p,q,j})$,
   split equally ($\tfrac{1}{2}$ each) between $b(p, j)$ and $b(q, j)$. Because $(p, q) \mapsto (\pi(p), \pi(q))$
   is a bijection on unordered pairs in every closed permutation sector, summing over all pairs and
   slices reproduces $-\frac{1}{M}\sum_{p<q, j} \partial_\tau u_{\mathrm{link}}$ identically. For
   exact pair propagators and mixed `InteractionSum`s, each pair link $(p, q, j)$ contributes
   $-\frac{1}{M}\partial_\tau u_{\mathrm{pair}}(p, q, j)$, split in quarters ($\tfrac{1}{4}$ each)
   across the four endpoint cells $b(p, j)$, $b(q, j)$, $b(p', j')$, and $b(q', j')$.

4. **Homogeneous tail.** Under `CutoffMode.TailCorrected` every pair carries the constant tail energy
   $e_{\mathrm{tail}}$ (§55). Each particle takes $\frac{N-1}{2} e_{\mathrm{tail}}$, spread evenly over its $M$ beads.

Summing over all cells $k$ cancels every fractional split identically on any single configuration $X$:
$$\sum_{k=1}^{n_{\mathrm{bins}}^d} e_k(X)\,\Delta V = E_{\mathrm{th}}(X).$$

### 51.3 Spatial pressure profile (`LocalPressureProfile`) and trapped hydrostatic virial

Decomposing the internal (kinetic + pair virial + self-energy scaling + coupled pair-force scaling)
part of the finite-$M$ pressure estimator (§35) onto the same `Cells(nbins)` grid defines the local
internal pressure $P_k(X) = \Pi_k(X) / \Delta V$ in cell $k$:

1. **Ideal kinetic pressure.** Each link $(p, j) \to (p', j')$ carries
   $\pi_{\mathrm{kin}}(p, j) = \frac{1}{d \beta}\!\left(d - \frac{\langle |X_{p,j}|^2\rangle_{\mathrm{images}}}{2\lambda\tau}\right) = \frac{2}{d} e_{\mathrm{kin}}(p, j)$,
   split equally ($\tfrac{1}{2}$ each) between $b(p, j)$ and $b(p', j')$.
2. **Pair virial and exact-propagator scaling.** Each term $t$ of `s.interaction` contributes
   - $-\frac{\tau c_j}{d \beta} r_{pq} \cdot \nabla U_t(r_{pq})$ split ($\tfrac{1}{2}$, $\tfrac{1}{2}$)
     between $b(p, j)$ and $b(q, j)$ for an isotropic primitive pair potential;
   - $-\frac{\tau c_j k_t}{d \beta} U_t(\mathbf{r}_{pq}; \mathbf{L})$ split ($\tfrac{1}{2}$, $\tfrac{1}{2}$)
     between $b(p, j)$ and $b(q, j)$ plus $-\frac{c_j k_t v_{\mathrm{self}, t}}{d M}$ at each bead
     $b(p, j)$ for a homogeneous Ewald term of degree $k_t$;
   - $+\frac{1}{d \beta} (r\cdot\nabla_r u_t + r'\cdot\nabla_{r'} u_t)$ (`pair_action_scaling`)
     split ($\tfrac{1}{4}$ each) across $b(p, j)$, $b(q, j)$, $b(p', j')$, and $b(q', j')$ for an
     exact pair propagator.
3. **Coupled fourth-order pair-force scaling.** Under `TakahashiImada` and `Chin` with coupled
   forces, each interacting pair $(p, q)$ on slice $j$ adds
   $-\frac{2 d_j \tau^2 \lambda}{d M} q_{t}(p, q; j)$ split equally between $b(p, j)$ and $b(q, j)$,
   where $q_t = U_t''(r_{pq})\,r_{pq}\cdot(F_p - F_q)$ for isotropic terms and
   $q_t = (k_t - 1)\,\nabla U_t(r_{pq})\cdot(F_p - F_q)$ for homogeneous Ewald terms.

4. **Homogeneous tail.** Each bead adds $-\frac{N-1}{2 d M} w_{\mathrm{tail}}$ with the pair tail virial
   $w_{\mathrm{tail}}$ (§55).

**Exact spatial sum rules.**
- **All-periodic cell with `NoPotential`.** On every single configuration $X$,
  $$\frac{1}{V} \sum_{k=1}^{n_{\mathrm{bins}}^d} P_k(X)\,\Delta V = \frac{1}{n_{\mathrm{bins}}^d} \sum_{k=1}^{n_{\mathrm{bins}}^d} P_k(X) = P(X),$$
  matching global `Pressure` (§35) identically to machine precision.
- **Trap that confines along every axis, interaction independent of the cell** (no Ewald sum, no
  tail correction). Scaling all bead coordinates $\mathbf{x}_{p,j} \to s \mathbf{x}_{p,j}$
  at fixed $V(\mathbf{x})$ and $U(\mathbf{r})$ yields $\partial_s \ln Z_M|_{s=1} = 0$, which separates
  into the internal pressure integral and the external confining virial:
  $$\left\langle \sum_{k=1}^{n_{\mathrm{bins}}^d} P_k\,\Delta V \right\rangle = \frac{1}{d M} \left\langle \sum_{j=1}^M \sum_{p=1}^N \left( c_j \mathbf{x}_{p,j}\cdot\nabla V(\mathbf{x}_{p,j}) + 2 d_j \tau^2 \lambda\,\mathbf{x}_{p,j}\cdot H_V(\mathbf{x}_{p,j})\,\mathbf{F}_{p,j} \right) \right\rangle,$$
  the exact finite-$M$ hydrostatic equilibrium relation $\int P(\mathbf{r})\,d^d r = \frac{1}{d}\int n(\mathbf{r})\,\mathbf{r}\cdot\nabla V(\mathbf{r})\,d^d r$.
  For ideal bosons in an isotropic `HarmonicTrap` under `Primitive`, $E_{\mathrm{kin}} = \langle V \rangle = E_M / 2$
  identically at every finite $M$, so $\langle \sum_k P_k \Delta V \rangle = E_M / d$.

**Validated by** `test/observables/superfluid_tensor_and_profiles.jl`.

### 51.4 The window on open axes

A grid of $n_{\mathrm{bins}}$ cells per axis covers a box $W$ with the sides of the cell along its periodic axes and a
window of finite length, centred on the origin, along its open ones. For `Density`, `RegionDensityMatrix` and the local
superfluid fraction a bead outside $W$ is in no cell. Each value is then an average over its own cell alone, which the
window does not bias, and what the sum over the cells lacks is known:
$$\sum_k \rho_k\,\Delta V = \langle N\rangle\,(1 - f), \qquad
f = \frac{\langle \sum_{p,j} c_j\,[x_{p,j} \notin W]\rangle}{M \langle N\rangle},$$
with $f$ the `outside_fraction`. For the density matrix the trace over ever smaller cells tends to $1 - f$, with $f$
over the slices at which $\rho_1^{(M)}$ is exact (§52). The local energy and pressure count such a bead in the edge cell
instead, because their sums over the cells are the global estimators configuration by configuration.

## 52. Exact equal-time one-body density matrix and symmetric-Trotter Green's function

The open-worm ensemble of §12 differs from the discrete-time equal-time density matrix $\rho_1^{(M)}(x, y) = \mathrm{Tr}[\psi^\dagger(y)\psi(x) e^{-\beta H_M}] / Z_M$ in two ways, each of order $\tau$: (i) at the smallest gap the open chain has $kM - 1$ links instead of $kM$ (a hole time of $t = \tau$ instead of $t = 0$), and (ii) both worm ends carry full bead weights $e^{-\tau U_j}$ rather than the symmetric half-weights $e^{-\frac{\tau}{2} U_j}$ of the Hermitian transfer operator. Under `Chin`, the alternating slice weights $(c_1, d_1) = (2/3, 2\alpha/9)$ on odd slices and $(c_2, d_2) = (4/3, 2(1 - \alpha)/9)$ on even slices add a third requirement: only the odd-to-odd two-slice step is fourth order as an operator. The estimators of §12.7 correct both ends of the open worm so that they measure $\rho_1^{(M)}$ itself.

### 52.1 Exact discrete-time density operator $e^{-\beta H_M}$

Write the Z-sector configuration weight of §1, §17, and §23 in terms of the diagonal slice operator $D_j(R_j)$ and the link operator $K_j(R_j, R_{j+1})$:
$$D_j(R_j) = \exp\!\left(-\tau c_j \sum_{p=1}^N \big[V(x_{j,p}) + v_{\mathrm{self}}\big] - d_j \tau^3 \lambda \sum_{p=1}^N |F_{j,p}(R_j)|^2\right),$$
$$K_j(R_j, R_{j+1}) = \left[\prod_{p=1}^N \rho_T(x_{j,p}, x_{j+1,p}; \tau)\right] \left[\prod_{p<q} \exp\!\big(u_j(x_{j,p}, x_{j+1,p}; x_{j,q}, x_{j+1,q})\big)\right],$$
where $F_{j,p} = \nabla V(x_{j,p})$ when forces are uncoupled and $F_{j,p} = \nabla V(x_{j,p}) + \sum_{q \neq p} \nabla U(x_{j,p} - x_{j,q})$ when forces are coupled, and for primitive pair potentials $u_j = -\frac{\tau}{2}[c_j U(r_{j,pq}) + c_{j+1} U(r_{j+1,pq})]$ already splits the pair potential symmetrically between the two end slices of the link. Defining the symmetric single-slice transfer operator $T_j = D_j^{1/2} K_j D_{j+1}^{1/2}$:

- **`Primitive`** ($c_j = 1, d_j = 0$): $T_j = T = D^{1/2} K D^{1/2}$ and $e^{-\beta H_M} = T^M = e^{-\beta H} + O(\tau^2)$.
- **`TakahashiImada`** ($c_j = 1, d_j = 1/12$): $T_j = T_{\mathrm{TI}} = D_{\mathrm{TI}}^{1/2} K D_{\mathrm{TI}}^{1/2}$ and $e^{-\beta H_M} = T_{\mathrm{TI}}^M = e^{-\beta H} + O(\tau^2)$ (symmetric Hermitian kernel; its trace is $O(\tau^4)$).
- **`Chin`** (even $M$): one full Chin step of size $\varepsilon = 2\tau$ between odd slices is
  $$G_{\mathrm{Chin}} = T_{\mathrm{odd}} T_{\mathrm{even}} = D_1^{1/2} K_{\mathrm{odd}} D_2 K_{\mathrm{even}} D_1^{1/2} = e^{-2\tau H} + O(\tau^5),$$
  so the discrete-time density operator is $e^{-\beta H_M} = G_{\mathrm{Chin}}^{M/2} = e^{-\beta H} + O(\tau^4)$ for every $\alpha \in [0, 1]$, fourth order even off-diagonal. Cutting on an even slice instead gives $D_2^{1/2} K_{\mathrm{even}} D_1 K_{\mathrm{odd}} D_2^{1/2}$, whose $[K, [K, V]]$ commutator has coefficient $b/24 - a/6 = 1/72 - 4/72 = -1/24 \neq 0$ and is only $O(\tau^2)$.

The exact finite-$M$ equal-time one-body density matrix is
$$\rho_1^{(M)}(x, y) = \frac{1}{Z_N}\,\mathrm{Tr}\!\left[\psi^\dagger(y)\psi(x)\,e^{-\beta H_M}\right], \qquad Z_N = \mathrm{Tr}_{\mathrm{sym}}\!\left(e^{-\beta H_M}\right).$$
It is symmetric ($\rho_1^{(M)}(x, y) = \rho_1^{(M)}(y, x)$), positive semidefinite for positive semidefinite $T_j$, and satisfies the exact finite-$M$ trace identity
$$\int \rho_1^{(M)}(x, x)\,dx = N$$
for every $M$, every action, and every interaction. For ideal bosons,
$$\rho_1^{(M)}(x, y) = \frac{1}{Z_N}\sum_{k=1}^N \langle x | (e^{-\beta H_M})^k | y \rangle\,Z_{N-k},$$
and on a free torus ($V = 0, U = 0$) this reduces to the exact continuum equal-time density matrix $\rho_1^{(M)}(x, y) = \sum_{k=1}^N \rho_T(x - y; k\beta) Z_{N-k} / Z_N$ with $n(0) = 1$ and $G_M(k, 0) = n_k$ identically at every $M \ge 3$.

### 52.2 Exact single-link closure from `gap == 1`

Keep the extended G-sector target $\pi_G$ of §12 unchanged (every present bead carries $D_j$, every present link carries $K_j$, sector constant $C(n) = w (4\pi\lambda \bar m \tau)^{-d/2}/(n M \bar m)$). Consider a `gap == 1` configuration $Y$ with head $h = (p_h, j_h)$ at $x_h$, tail $t = (p_t, j_t)$ at $x_t$ with $j_t = \mathrm{mod1}(j_h + 1, M)$, and single absent link $(p_h, j_h)$. All $N M$ beads are present, and all other $N - 1$ links on slice $j_h$ are present. Write the diagonal log-weight of particle $p$ at position $x$ on slice $j$ as
$$\ell_{\mathrm{diag}}(x; p, j) = -\tau U_j(x) - d_j \tau^3 \lambda \sum_{q=1}^N |F_q(x, x_{j, \neq p})|^2,$$
where the force term is present only when forces are coupled (`coupled_forces(s)`).

**Forward closure (`iseven(j_h)`, split slice $j_s = j_t$).** Complete the missing link $(p_h, j_h)$ forwards from $x_h$ to a newly drawn endpoint $x \sim \rho_T(x_h, \cdot; \tau)$ on slice $j_t$, placing the split equal-time pair $(x, x_t)$ on slice $j_t$. Compare the exact equal-time configuration weight $W_0(x, x_t; x_h, R_{\mathrm{rest}})$ with $\pi_G(Y)\,\rho_T(x_h, x; \tau)$:
1. All links other than $(p_h, j_h)$ cancel identically; the free-link density $\rho_T(x_h, x; \tau)$ cancels the kinetic factor of link $x_h \to x$.
2. On slice $j_h$, bead $x_h$ is already present with full weight $D_{j_h}(x_h, x_{j_h, \neq})$ in both $W_G$ and $W_0$ (including coupled forces), so slice $j_h$'s diagonal weight cancels identically. The missing pair action on slice $j_h$ contributes $\prod_{q \neq p_h} \exp(u_{j_h}(x_h \to x, \text{link } q))$, which for primitive pair potentials completes the full $-\tau c_{j_h} U$ on slice $j_h$ and places $-\frac{\tau}{2} c_{j_t} U$ on $x$ at slice $j_t$ matching the $-\frac{\tau}{2} c_{j_t} U$ already carried by $x_t$ through link $(p_t, j_t)$. An interaction with a tail correction (§55) carries $-\tau u_{\mathrm{tail}}$ per pair of present links of a slice, so the completed link adds the constant $-\tau (N - 1) u_{\mathrm{tail}}$; the $g$ links absent at $t = g\tau$ keep their pairs out of the weight, as $H_{N-1}$ does.
3. On slice $j_t$, $W_G$ carries full $D_{j_t}(x_t, x_{j_t, \neq})$ while $W_0$ carries $D_{j_t}^{1/2}(x, x_{j_t, \neq}) D_{j_t}^{1/2}(x_t, x_{j_t, \neq})$. The ratio on slice $j_t$ is therefore
   $$\exp\!\left(\tfrac{1}{2}\ell_{\mathrm{diag}}(x; p_t, j_t) - \tfrac{1}{2}\ell_{\mathrm{diag}}(x_t; p_t, j_t)\right).$$

Because $M \ge 3$, the incoming link of $h$ (slice $j_h - 1$), the missing link (slice $j_h$), and the outgoing link of $t$ (slice $j_t$) lie on three distinct slices, so $h$ and $t$ are conditionally independent given $R_{\setminus \{h, t\}}$. Drawing $n - 1$ extra candidates ($n = \mathrm{regrowths} + 1$) for $h$ from $\rho_T(x_{h^-}, \cdot; \tau)$ and $n - 1$ for $t$ from $\rho_T(\cdot, x_{t^+}; \tau)$ (with column 1 the stored end), the exact conditional expectation of $e^{-\frac{1}{2}\ell_{\mathrm{diag}}(x_t; p_t, j_t)} f(x, x_t)$ over the unordered candidate set is
$$a_i = \frac{\exp(\ell_{\mathrm{full}, h}(x_{h,i}))}{\sum_{l=1}^n \exp(\ell_{\mathrm{full}, h}(x_{h,l}))}, \qquad \tilde b_j = \frac{\exp(\ell_{\mathrm{half}, t}(y_j))}{\sum_{l=1}^n \exp(\ell_{\mathrm{full}, t}(y_l))},$$
where $\ell_{\mathrm{full}, t}(y) = \ell_{\mathrm{diag}}(y; p_t, j_t) + u_{\mathrm{out}}(y)$ and $\ell_{\mathrm{half}, t}(y) = \frac{1}{2}\ell_{\mathrm{diag}}(y; p_t, j_t) + u_{\mathrm{out}}(y)$. Drawing one closing endpoint $\tilde x_i \sim \rho_T(x_{h,i}, \cdot; \tau)$ from each head candidate and setting
$$\tilde a_i = a_i \exp\!\left(\tfrac{1}{2}\ell_{\mathrm{diag}}(\tilde x_i; p_t, j_t) + \sum_{q \neq p_h} u_{j_h}(x_{h,i} \to \tilde x_i, \text{link } q) - \tau (N - 1) u_{\mathrm{tail}}\right),$$
every factor depends on one end only (even for coupled forces, because `move_bead!` at $p_t$ on slice $j_t$ interacts only with $q \neq p_t$), so $\sum_{i,j=1}^n \tilde a_i \tilde b_j f(\tilde x_i, y_j)$ is an exact unbiased estimator of $\int dx\,dy\,f(x, y) \langle x | (\text{split at } j_t) | y \rangle$ up to $C$.

**Backward closure (`isodd(j_h)`, split slice $j_s = j_h$).** By exact time-reversal symmetry, when `isodd(j_h)` the estimator takes normalized full weights $b_j$ on the tail candidates $y_j$ (slice $j_t$), Rao-Blackwellized half-over-full weights $\tilde a_i$ on the head candidates $x_{h,i}$ (slice $j_h$), draws backward closing endpoints $\tilde y_j \sim \rho_T(\cdot, y_j; \tau)$ on slice $j_h$, and sets
$$\tilde b_j = b_j \exp\!\left(\tfrac{1}{2}\ell_{\mathrm{diag}}(\tilde y_j; p_h, j_h) + \sum_{q \neq p_h} u_{j_h}(\tilde y_j \to y_j, \text{link } q) - \tau (N - 1) u_{\mathrm{tail}}\right).$$

**Parity alignment and normalisation.** Under `Chin` (even $M$), `isodd(j_h)` places the split slice at odd $j_h$ and `iseven(j_h)` places it at odd $j_t = \mathrm{mod1}(j_h + 1, M)$. Every one of the $M$ head slices therefore samples the identical odd-slice operator $G_{\mathrm{Chin}}^{kM/2}$ with zero discarded samples. Under `Primitive` and `TakahashiImada`, all $M$ slices are identical (for both even and odd $M \ge 3$), so every slice samples $T^{kM}$. Summing over all $M$ slices and dividing by $C(n) M$ yields
$$\frac{\langle a \rangle}{\langle b = 1 \rangle} = \iint f(x, y)\,\rho_1^{(M)}(x, y)\,dx\,dy$$
in the canonical ensemble, and in `GrandCanonical` the sector-by-sector identity of §12.8 gives $\sum_n P(n) \iint f\,\rho_{1,n}^{(M)}$ for `b = 1` (`GreensFunction` at $t = 0$) and $\sum_n P(n) \iint f\,\rho_{1,n}^{(M)} / \langle N \rangle$ for `b = N` (`OneBodyDensityMatrix`, `RegionDensityMatrix`, `CondensateFraction`).

### 52.3 Symmetric-Trotter Matsubara Green's function at lags $g = 1, \dots, \bar m$

For any gap $g \in 1..\bar m$, the symmetric-Trotter Green's function
$$G_M^{\mathrm{sym}}(x, y; g\tau) = \frac{1}{M}\sum_{j_h=1}^M \frac{1}{Z_N}\mathrm{Tr}\!\left[\left(\prod_{j \notin \mathrm{gap}} T_{N,j}\right)\psi^\dagger(y)\left(\prod_{j \in \mathrm{gap}} T_{N-1,j}\right)\psi(x)\right]$$
carries diagonal weight $D_N^{1/2}(x_e, x_{j_e, \neq}) D_{N-1}^{1/2}(x_{j_e, \neq})$ on each endpoint slice $j_e \in \{j_h, j_t\}$, removing the $O(\tau)$ full-endpoint-weight bias $e^{-\frac{\tau}{2}[U_{j_h}(x) + U_{j_t}(y)]}$ and joining smoothly onto $G_M^{\mathrm{sym}}(x, y; 0) = \rho_1^{(M)}(x, y)$. Converting the existing G-sector endpoint weight $D_N(x_e, x_{j_e, \neq})$ to $D_N^{1/2}(x_e, x_{j_e, \neq}) D_{N-1}^{1/2}(x_{j_e, \neq})$ uses the exact same Rao-Blackwellized ratio with
$$\ell_{\mathrm{half}}(x_e; p_e, j_e) = -\tfrac{\tau}{2} U_{j_e}(x_e) + \tfrac{1}{2}\big(F_N(x_e, j_e) + F_{N-1}(j_e)\big) + u_{\mathrm{link}}(x_e),$$
where $F_N(x_e, j_e) = -d_{j_e}\tau^3\lambda \sum_{q=1}^N |F_q^{(N)}(x_e, x_{j_e,\neq})|^2$ and $F_{N-1}(j_e) = -d_{j_e}\tau^3\lambda \sum_{q \neq p_e} |F_q^{(N-1)}(x_{j_e,\neq})|^2$ (both zero unless forces are coupled). When $g = M - 1$ and the head and tail links share a slice with interactions or a one-particle cycle, $n = 1$ keeps the stored ends and the same formula evaluates the exact single-sample ratio $\exp(\ell_{\mathrm{half}} - \ell_{\mathrm{full}})$.

**Variance at an attractive core.** Let the pair potential fall to $-\infty$ as $-C/r^3$, as for aligned dipoles without a core under `TakahashiImada` or `Chin` with $0 < \alpha < 1$. The end is sampled with $\exp(\ell_{\mathrm{full}}) = e^{u - w}$ up to factors finite at $r \to 0$, with $u \propto \tau C/r^3$ from its present link and $w \propto \tau^3\lambda C^2/r^8$ from the squared forces, and is reweighted by $e^{w/2}$. The mean $\int e^{u - w/2}$ is finite, since $w$ outgrows $u$. The second moment with the stored end alone is $\int e^{u - w}\,e^{w} = \int e^{u}$, which diverges. Candidates reduce it, because the sum of the full weights in the denominator is small only when all of them lie next to the core, but they do not remove the divergence. The weight $R = e^{w/2}$ exceeds $y$ with probability $y^{-2}$ up to factors slower than any power, the border of a finite variance. For four aligned dipoles at $M = 4$ and $\tau = 0.5$ and $1$, 64 replicas give the same relative spread of $G(0, g\tau)$ with these weights as with all weights set to one, within the 9% error of a spread, so slow sampling of the worm sector dominates the error and the divergence is not visible.

Averaged over the head slices, $G_M^{\mathrm{sym}}(\cdot; g\tau)$ at $g \ge 1$ converges at order $\tau^2$ under every action: `Chin` cuts it on even slices too. At $t = 0$ the order is $2$ under `Primitive` and `TakahashiImada`, whose operator is not of fourth order off the trace, and $4$ under `Chin`.

**Validated by** `test/observables/exact_equal_time_obdm.jl`: harmonic traps in one and two dimensions under `Primitive`, `TakahashiImada` and `Chin` against the transfer matrices $T^M$ and $G_{\mathrm{Chin}}^{M/2}$, free bosons on the ring and torus in both ensembles, two bosons with a harmonic and a contact interaction, $G(k, g\tau)$ of two bosons with coupled total forces at every lag, and a tail correction in a rectangular box, each at $M = 4$ (the trap in one dimension also at $M = 8$, the coupled forces also at $M = 5$). Full end weights fail every set but the tail correction by more than $10\sigma$. `greens_function.jl`, `one_body_density_matrix.jl`, `region_density_matrix.jl`, `worm_estimators_grand_canonical.jl`, `worm_estimators_total_force.jl` and `test/scenarios/chin_complete.jl` cover the lags $g \ge 1$ and the regions.

## 53. Covariance-aware analytic continuation (`MaxEnt`, `analytic_continue`)

### 53.1 Bosonic kernels and detailed balance

For a Hermitian operator $\hat A$ (such as the Fourier density $\hat\rho_{\mathbf q}$ of `DensityITCF`, §31), the imaginary-time correlation function $F(\tau) = \langle \hat A(\tau) \hat A^\dagger(0) \rangle$ is the two-sided Laplace transform of the non-negative spectral density $S(\omega) \ge 0$:
$$F(\tau) = \int_{-\infty}^{\infty} e^{-\tau \omega} S(\omega)\, d\omega, \qquad \tau \in [0, \beta].$$
By cyclicity of the trace in the Lehmann representation, $S(\omega)$ obeys bosonic detailed balance
$$S(-\omega) = e^{-\beta \omega} S(\omega),$$
which implies $F(\beta - \tau) = F(\tau)$ and folds the integral onto non-negative frequencies $\omega \ge 0$:
$$F(\tau) = \int_{0}^{\infty} K_{\mathrm{sym}}(\tau, \omega) S(\omega)\, d\omega, \qquad K_{\mathrm{sym}}(\tau, \omega) = e^{-\tau \omega} + e^{-(\beta - \tau)\omega}.$$
This is `SpectralKernel.Symmetric`. The physical moments of the full two-sided spectrum $S(\omega)$ over $(-\infty, \infty)$ expressed in terms of $S(\omega)$ on $[0, \infty)$ are
$$M_0 = \int_{-\infty}^{\infty} S(\omega)\, d\omega = \int_{0}^{\infty} (1 + e^{-\beta \omega}) S(\omega)\, d\omega = F(0),$$
$$M_1 = \int_{-\infty}^{\infty} \omega S(\omega)\, d\omega = \int_{0}^{\infty} \omega (1 - e^{-\beta \omega}) S(\omega)\, d\omega = -\left.\frac{\partial F}{\partial \tau}\right|_{\tau = 0^+},$$
$$M_2 = \int_{-\infty}^{\infty} \omega^2 S(\omega)\, d\omega = \int_{0}^{\infty} \omega^2 (1 + e^{-\beta \omega}) S(\omega)\, d\omega = \left.\frac{\partial^2 F}{\partial \tau^2}\right|_{\tau = 0^+}.$$
For `DensityITCF`, $M_0 = S(\mathbf q)$ is the static structure factor and $M_1 = \lambda q^2$ is the $f$-sum rule (§31). Under trapezoidal quadrature on a strictly increasing grid $\omega_1 < \dots < \omega_{N_\omega}$ with weights $\Delta\omega_1 = \frac{1}{2}(\omega_2 - \omega_1)$, $\Delta\omega_{N_\omega} = \frac{1}{2}(\omega_{N_\omega} - \omega_{N_\omega - 1})$, and $\Delta\omega_j = \frac{1}{2}(\omega_{j+1} - \omega_{j-1})$, the endpoint $\omega_1 = 0$ carries $K_{\mathrm{sym}}(\tau, 0)\,\Delta\omega_1 = 2 \cdot \frac{1}{2}\Delta\omega = \Delta\omega$, matching the full-line trapezoidal rule at $\omega = 0$ identically.

For general (possibly asymmetric) bosonic correlators where $F(\beta - \tau) \ne F(\tau)$, `SpectralKernel.Asymmetric` uses the two-sided grid $\omega \in [\omega_{\min}, \omega_{\max}]$ with $K(\tau, \omega) = e^{-\tau \omega}$. To prevent exponential overflow for $\omega < 0$ at large $\beta|\omega|$, we factor out the detailed-balance envelope $b(\omega) = e^{-\beta \max(0, -\omega)} \in (0, 1]$ and write $S(\omega) = b(\omega)\tilde S(\omega)$, $D(\omega) = b(\omega)\tilde D(\omega)$. The effective kernel acting on $\tilde S(\omega)$ is
$$K_{\mathrm{eff}}(\tau, \omega) = e^{-\tau \omega} b(\omega) = \begin{cases} e^{-\tau \omega}, & \omega \ge 0, \\ e^{(\beta - \tau)\omega}, & \omega < 0, \end{cases}$$
so every entry satisfies $0 < K_{\mathrm{eff}}(\tau, \omega) \le 1$ for all $\tau \in [0, \beta]$ and $\omega \in \mathbb{R}$. When the $\tau$-grid is symmetric under $\tau \leftrightarrow \beta - \tau$, the data and covariance satisfy $F(\beta - \tau) = F(\tau)$ and $C(\beta - \tau_i, \beta - \tau_j) = C(\tau_i, \tau_j)$, the $\omega$-grid is symmetric under $\omega \leftrightarrow -\omega$, and the reduced default model is even ($\tilde D(-\omega) = \tilde D(\omega)$), both $\chi^2[\tilde S]$ and $S_{\mathrm{ent}}[\tilde S, \tilde D]$ are invariant under $\omega \mapsto -\omega$, so the unique maximiser satisfies $\tilde S(-\omega) = \tilde S(\omega)$ and hence $S(-\omega) = e^{-\beta \omega} S(\omega)$ identically.

### 53.2 Full-covariance whitening

Let $F \in \mathbb{R}^{N_\tau}$ be the estimated correlator at imaginary times $\tau_1, \dots, \tau_{N_\tau}$ and $C \in \mathbb{R}^{N_\tau \times N_\tau}$ its symmetric positive-semidefinite covariance matrix (for example from `covariance(itcf; points)` or from $B \ge 2$ blocked samples). Eigendecomposing $C = Q \Lambda Q^T$ with eigenvalues $\lambda_1 \ge \dots \ge \lambda_{N_\tau}$ and cutoff $\lambda_{\mathrm{cut}} = \max(\epsilon_{\mathrm{cov}} \lambda_1, \epsilon_{\mathrm{mach}} \lambda_1)$:
- Under `CovarianceMode.Truncate`, keep the $r$ eigenmodes with $\lambda_k > \lambda_{\mathrm{cut}}$ and set $W = \Lambda_r^{-1/2} Q_r^T \in \mathbb{R}^{r \times N_\tau}$.
- Under `CovarianceMode.Floor`, keep all $r = N_\tau$ modes with clamped eigenvalues $\tilde\lambda_k = \max(\lambda_k, \lambda_{\mathrm{cut}})$ and set $W = \tilde\Lambda^{-1/2} Q^T$.

Defining discrete spectral weights $A_j = \tilde S_j \Delta\omega_j$, default weights $m_j = \tilde D_j \Delta\omega_j$, whitened kernel $\tilde K = W K_{\mathrm{eff}} \in \mathbb{R}^{r \times N_\omega}$, and whitened data $\tilde F = W F \in \mathbb{R}^r$, the exact full-covariance misfit is
$$\chi^2(A) = \|\tilde K A - \tilde F\|_2^2 = (K_{\mathrm{eff}} A - F)^T C^+_{\mathrm{cut}} (K_{\mathrm{eff}} A - F),$$
with $N_{\mathrm{eff}} = r$ effective independent data degrees of freedom.

### 53.3 Bryan's singular-space MaxEnt and Bayesian evidence

The Shannon-Jaynes entropy in quadrature-weighted amplitudes is invariant under non-uniform frequency grids:
$$S_{\mathrm{ent}}(A, m) = \sum_{j=1}^{N_\omega} \left(A_j - m_j - A_j \ln\frac{A_j}{m_j}\right).$$
For each regularisation weight $\alpha > 0$, we maximise the strictly concave objective
$$Q(A; \alpha) = \alpha S_{\mathrm{ent}}(A, m) - \frac{1}{2} \chi^2(A).$$
Let $\tilde K = U_s \Sigma_s V_s^T$ be the truncated SVD retaining the $s$ singular values $\sigma_k > \max(\epsilon_{\mathrm{svd}} \sigma_1, \epsilon_{\mathrm{mach}} \sigma_1)$, and let $\hat d = U_s^T \tilde F$ and $\chi^2_\perp = \|\tilde F - U_s \hat d\|_2^2$ (identically zero when $s = r$). Stationarity $\nabla_A Q = 0$ gives $-\alpha \ln(A/m) = V_s \Sigma_s (\Sigma_s V_s^T A - \hat d)$, so every solution lies in the $s$-dimensional singular space
$$A(u) = m \odot \exp(V_s u), \qquad u \in \mathbb{R}^s.$$
In this parameterisation, the entropy evaluates directly as $S_{\mathrm{ent}}(u) = \sum_j [A_j(1 - (V_s u)_j) - m_j]$ without calling $\ln(A_j/m_j)$, avoiding $0 \ln 0$ underflow hazards. Stationarity reduces to the $s$-dimensional nonlinear system
$$f(u) = \alpha u + g(u) = 0, \qquad g(u) = \Sigma_s(\Sigma_s V_s^T A(u) - \hat d),$$
with exact Jacobian $J(u) = \alpha I_s + \Sigma_s^2 T(u)$, where $T(u) = V_s^T \operatorname{Diag}(A(u)) V_s$ is symmetric positive definite and $\nabla_u Q = -T(u) f(u)$. Each Levenberg-Marquardt step solves the row-equilibrated $s \times s$ linear system
$$\left[(\alpha + \mu) I_s + \Sigma_s^2 T(u)\right] \delta u = -f(u)$$
without inverting small singular values $\sigma_k$, enforcing Bryan's trust-region bound $\delta u^T T \delta u \le 2 \max\!\left(\sum_j m_j,\, \sum_j A_j\right)$, $\max_j |(V_s \delta u)_j| \le 15$, and monotone ascent of $Q$. Scanning $\alpha$ descending from $\alpha_{\max}$ to $\alpha_{\min}$ warm-starts each $u^*(\alpha)$ along the smooth continuation path from $u = 0$. Convergence uses Bryan's dimensionless metric residual $2 f^T T f / (\alpha \sqrt{u^T T u} + \sqrt{g^T T g})^2 \le \mathrm{tol}^2$.

At the maximiser $A^*(\alpha)$, the curvature matrix entering Gull's Bayesian evidence is $\Lambda = \operatorname{Diag}(\sqrt{A^*}) \tilde K^T \tilde K \operatorname{Diag}(\sqrt{A^*}) = B^T B$, where $B \in \mathbb{R}^{s \times N_\omega}$ has entries $B_{kj} = \sigma_k (V_s)_{jk} \sqrt{A^*_j}$. The nonzero eigenvalues $\gamma_k = \mathrm{sv}_k(B)^2 \ge 0$ are obtained from the singular values of $B$ without squaring the condition number, yielding the exact log evidence and effective number of good measurements:
$$\ell(\alpha) = Q(A^*(\alpha); \alpha) + \frac{1}{2} \sum_{k=1}^{s} \ln\!\left(\frac{\alpha}{\alpha + \gamma_k}\right), \qquad N_g(\alpha) = \sum_{k=1}^{s} \frac{\gamma_k}{\alpha + \gamma_k}.$$
With Jeffreys' scale-invariant prior $P(\alpha) \propto 1/\alpha$, the posterior measure is $P(\alpha \mid F, m)\, d\alpha \propto \exp(\ell(\alpha))\, d(\ln \alpha)$, giving:
1. **Bryan (`AlphaSelection.Bryan`):** $A_{\mathrm{Bryan}} = \sum_n w_n A^*(\alpha_n)$ with trapezoidal weights $w_n \propto \exp(\ell(\alpha_n) - \ell_{\max}) \Delta(\ln \alpha_n)$.
2. **Classic (`AlphaSelection.Classic`):** $A^*(\alpha_{\mathrm{classic}})$ at $\alpha_{\mathrm{classic}} = \arg\max_\alpha \ell(\alpha)$.
3. **$\chi^2$-kink (`AlphaSelection.Chi2Kink`):** knot of the least-squares continuous two-piece hinge fit to $(\log_{10} \alpha, \log_{10} \chi^2)$ up to the steepest-slope inflection point, separating the noise-fitting plateau from the default-model rise.
4. **Historic (`AlphaSelection.Historic`):** grid point where $\chi^2(\alpha)$ is closest to $N_{\mathrm{eff}} = r$.

**Validated by** `test/observables/analytic_continuation.jl`: single-peak and double-peak synthetic bosonic spectra with correlated covariance matrices, full-covariance versus diagonal-only comparison under correlated common-mode noise, rank-deficient sample covariance truncation and flooring, symmetric detailed-balance and genuinely asymmetric two-sided spectra, end-to-end finite-$M$ PIMC 1D harmonic oscillator position correlator and free-boson `DensityITCF` reconstruction, and `write_itcf`/`read_itcf` round-trip tests.

## 54. Path Integral Ground State (PIGS): open paths in imaginary time

Path Integral Ground State (PIGS; Sarsa, Schmidt and Magro, J. Chem. Phys. 113, 1366 (2000)) computes exact zero-temperature ground-state properties of a bosonic Hamiltonian $H = T + V$ with $T = -\lambda \sum_{p=1}^N \nabla_p^2$ by projecting a real, positive, symmetric trial wavefunction $\psi_T(R)$ over finite imaginary time $\beta$:
$$Z_{\mathrm{PIGS}}(\beta) = \langle \psi_T | e^{-\beta H} | \psi_T \rangle.$$
Because the bosonic ground state $|\psi_0\rangle$ is nodeless and identical to the distinguishable-particle ground state, a symmetric trial state with $\langle \psi_0 | \psi_T \rangle \neq 0$ projects onto $|\psi_0\rangle$ without bosonic exchange permutations or worm sampling:
$$e^{-\frac{\beta}{2} H} |\psi_T\rangle = e^{-\frac{\beta}{2} E_0} \langle \psi_0 | \psi_T \rangle |\psi_0\rangle + \sum_{n \ge 1} e^{-\frac{\beta}{2} E_n} \langle \psi_n | \psi_T \rangle |\psi_n\rangle.$$

### 54.1 Open-path discretisation and endpoint weights

Discretise $\beta$ into $M - 1$ imaginary-time links of step $\tau = \beta / (M - 1)$, yielding $M \ge 3$ bead slices $R_1, \dots, R_M$ with $R_j = (r_{1,j}, \dots, r_{N,j}) \in [-L/2, L/2)^{dN}$ and no closing link from slice $M$ back to slice $1$ (`next[p] = p` fixed).

1. **Primitive action (`Primitive()`).** Writing each link as the symmetric Trotter factor $\hat G_\tau^{\mathrm{Prim}} = e^{-\frac{\tau}{2} V} e^{-\tau T} e^{-\frac{\tau}{2} V}$ and multiplying $M - 1$ factors gives
   $$(\hat G_\tau^{\mathrm{Prim}})^{M-1} = e^{-\frac{\tau}{2} V} e^{-\tau T} e^{-\tau V} \cdots e^{-\tau V} e^{-\tau T} e^{-\frac{\tau}{2} V}.$$
   The external potential weight at slice $j$ is $\tau c_j^{\mathrm{open}} V(R_j)$ with $c_1^{\mathrm{open}} = c_M^{\mathrm{open}} = \frac{1}{2}$ and $c_j^{\mathrm{open}} = 1$ for $2 \le j \le M - 1$, summing to $\sum_{j=1}^M c_j^{\mathrm{open}} = M - 1$. For any primitive pair potential with link action $u_{pq,j} = -\frac{\tau}{2}(U(r_{pq,j}) + U(r_{pq,j+1}))$, summing over links $j = 1, \dots, M - 1$ automatically yields $-\frac{\tau}{2} U(r_{pq,1}) - \sum_{j=2}^{M-1} \tau U(r_{pq,j}) - \frac{\tau}{2} U(r_{pq,M})$.

2. **Takahashi-Imada action (`TakahashiImada()`).** Replacing $V$ by $W = V + \frac{\tau^2 \lambda}{12} \sum_{p=1}^N |F_p|^2$ in each symmetric factor $\hat G_\tau^{\mathrm{TI}} = e^{-\frac{\tau}{2} W} e^{-\tau T} e^{-\frac{\tau}{2} W}$ yields open-path weights $(c_j^{\mathrm{open}}, d_j^{\mathrm{open}}) = \eta_j (1, \frac{1}{12})$ with $\eta_1 = \eta_M = \frac{1}{2}$ and $\eta_j = 1$ for $2 \le j \le M - 1$. Because $\hat G_\tau^{\mathrm{TI}}$ is related to $e^{-\tau H} + O(\tau^5)$ by the similarity transform $e^{-\frac{\tau^2}{12}[H, V]}$, its eigenvalues are $O(\tau^4)$ while its eigenvectors carry an $O(\tau^2)$ shift.

3. **Chin fourth-order action (`Chin(; α)`).** With odd $M = 2P + 1 \ge 3$, $P$ symmetric two-step Chin blocks
   $$\hat G_{2\tau}^{\mathrm{Chin}} = e^{-\frac{1}{3}\tau V_1} e^{-\tau T} e^{-\frac{4}{3}\tau V_2} e^{-\tau T} e^{-\frac{1}{3}\tau V_1} = e^{-2\tau H} + O(\tau^5)$$
   multiply to give $(c_j^{\mathrm{open}}, d_j^{\mathrm{open}}) = \eta_j (c_j^{\mathrm{Chin}}, d_j^{\mathrm{Chin}})$: end odd beads $j \in \{1, M\}$ carry $(1/3, \alpha/9)$, interior odd beads carry $(2/3, 2\alpha/9)$, and even beads carry $(4/3, 2(1 - \alpha)/9)$. Summing the periodic `Chin` pair-link formula $-\frac{\tau}{2}(c_j^{\mathrm{Chin}} U_j + c_{j+1}^{\mathrm{Chin}} U_{j+1})$ over $j = 1, \dots, M - 1$ again produces exact $\frac{1}{3}$ endpoint weights automatically.

In all three cases, the unnormalised open-path configuration weight is
$$\ln W(R_1, \dots, R_M) = \ln \psi_T(R_1) + \ln \psi_T(R_M) + \sum_{p=1}^N \sum_{j=1}^{M-1} \ln \rho_0(r_{p,j}, r_{p,j+1}; \tau) - \tau \sum_{p=1}^N \sum_{j=1}^M \tilde v_{p,j} - \sum_{j=1}^M w_j^{\mathrm{force}} \sum_{p=1}^N |F_{p,j}|^2 + \sum_{j=1}^{M-1} \sum_{p<q} u_{pq,j},$$
where $\rho_0(x, y; \tau) = (4\pi\lambda\tau)^{-d/2} \sum_{n \in \mathbb{Z}^d} \exp(-|x - y + nL|^2 / (4\lambda\tau))$ is the torus free-particle propagator and $\tilde v_{p,j}, w_j^{\mathrm{force}}$ carry the endpoint factor $\eta_j$.

### 54.2 Open-path moves and detailed balance

1. **Rigid displacement (`Displace`, `MultiTryDisplace`).** Particle $p$ is drawn uniformly from $1 \dots N$ and all $M$ beads are shifted by $\delta \sim \mathrm{Unif}([-\Delta, \Delta]^d)$ wrapped into the cell. All $M - 1$ kinetic links are invariant. The proposal is symmetric, so the acceptance log-ratio is
   $$\ln A = \Delta \ln \psi_T(R_1) + \Delta \ln \psi_T(R_M) - \tau \sum_{j=1}^M \Delta \tilde v_{p,j} + \Delta S_{\mathrm{force}} + \sum_{j=1}^{M-1} \sum_{q \neq p} \Delta u_{pq,j}.$$
   If $\psi_T(R_1') = 0$ or $\psi_T(R_M') = 0$ ($\Delta \ln \psi_T = -\infty$), the proposal is rejected.

2. **Interior bridge regrowth (`Reshape`).** Draw $m \in \{2, \dots, \min(\mathrm{slices}, M - 1)\}$, $p \in \{1, \dots, N\}$, and $j_0 \in \{1, \dots, M - m\}$ uniformly. Because $1 \le j_0 < j_0 + m \le M$, the regrown interior beads $j_0 + 1, \dots, j_0 + m - 1$ never touch the endpoints $j = 1$ or $j = M$ ($\Delta \ln \psi_T = 0$) and the links $j_0, \dots, j_0 + m - 1$ never wrap across $M \to 1$. The free-particle Brownian bridge proposal cancels the kinetic weight identically, leaving the potential, force, and pair-action change over the window.

3. **Open-end segment regrowth (`EndReshape`).** Draw length $m \in \{1, \dots, \min(\mathrm{slices}, M - 1)\}$, particle $p \in \{1, \dots, N\}$, and side $s \in \{\mathrm{left}, \mathrm{right}\}$ each uniformly.
   - On the right end ($s = \mathrm{right}$), anchor at bead $j_0 = M - m$ and generate $r'_{p, j_0 + 1}, \dots, r'_{p, M}$ by an $m$-step free-particle random walk on the torus (`free_walk!`) starting from $r_{p, j_0}$.
   - On the left end ($s = \mathrm{left}$), anchor at bead $m + 1$ and generate $r'_{p, m}, \dots, r'_{p, 1}$ by an $m$-step free-particle random walk starting from $r_{p, m + 1}$ (then reversed into slice order $1 \dots m$).

   Each step $x \mapsto \mathrm{wrap}(x + \xi, L)$ with $\xi \sim \mathcal{N}(0, 2\lambda\tau I_d)$ has exact torus transition density $\rho_0(x, y; \tau)$. Because $(m, p, s)$ is chosen with equal probability in forward and reverse moves and $\rho_0(x, y; \tau) = \rho_0(y, x; \tau)$, the proposal ratio is
   $$\ln \frac{q(X' \to X)}{q(X \to X')} = \sum_{j \in \mathcal{L}} \ln \rho_0(r_{p,j}, r_{p,j+1}; \tau) - \sum_{j \in \mathcal{L}} \ln \rho_0(r'_{p,j}, r'_{p,j+1}; \tau),$$
   which cancels the kinetic log-weight ratio $\Delta \ln W_{\mathrm{kin}}$ identically. Detailed balance therefore holds with acceptance probability
   $$A(X \to X') = \min\!\left(1,\; \exp\!\left[\Delta \ln \psi_T(R_{\mathrm{end}}) - \tau \sum_{j \in \mathcal{B}} \Delta \tilde v_{p,j} + \Delta S_{\mathrm{force}} + \sum_{j \in \mathcal{L}} \sum_{q \neq p} \Delta u_{pq,j}\right]\right),$$
   where $\mathrm{end} = 1$, $\mathcal{B} = \{1, \dots, m\}$, $\mathcal{L} = \{1, \dots, m\}$ on the left end and $\mathrm{end} = M$, $\mathcal{B} = \{M - m + 1, \dots, M\}$, $\mathcal{L} = \{M - m, \dots, M - 1\}$ on the right end.

### 54.3 Trial wavefunction derivatives and estimators

Writing $\psi_T(R) = \exp(U_T(R))$ with $U_T(R) = \ln \psi_T(R)$, the local kinetic energy is
$$-\lambda \frac{\nabla^2 \psi_T(R)}{\psi_T(R)} = -\lambda \sum_{p=1}^N \left(\nabla_p^2 U_T(R) + |\nabla_p U_T(R)|^2\right),$$
and the local energy is $E_L(R) = -\lambda \frac{\nabla^2 \psi_T(R)}{\psi_T(R)} + \sum_{p=1}^N V(r_p) + \sum_{p<q} U(r_p - r_q) + N v_{\mathrm{self}}$.

- **`ConstantTrial()`:** $U_T = 0$, $\nabla_p U_T = 0$, $\sum_p \nabla_p^2 U_T = 0$.
- **`GaussianTrial(α)`:** $U_T(R) = -\alpha \sum_{p=1}^N |r_p|^2$, $\nabla_p U_T = -2\alpha r_p$, $\sum_p \nabla_p^2 U_T = -2\alpha d N$. In `HarmonicTrap(k)` ($\omega = \sqrt{2\lambda k}$), setting $\alpha = \omega / (4\lambda)$ gives $E_L(R) = \frac{1}{2} N d \omega$ identically for all $R$ (zero variance).
- **`JastrowTrial(b; power = m, rcut = r_c)`:** $U_T(R) = \sum_{p<q} u(r_{pq})$ with minimum-image separation $\Delta_{pq} = \mathrm{min\_image}(r_p - r_q, L)$, $r_{pq} = |\Delta_{pq}|$, bare pair factor $u_0(r) = -(b / r)^m$, and $C^1$-smooth shifted-force truncation $u(r) = u_0(r) - u_0(r_c) - (r - r_c) u_0'(r_c)$ for $r < r_c$ and $0$ for $r \ge r_c$ (with $u_0(r_c) = u_0'(r_c) = 0$ when $r_c = \infty$):
  $$\nabla_p U_T = \sum_{q \neq p,\, r_{pq} < r_c} \frac{u_0'(r_{pq}) - u_0'(r_c)}{r_{pq}} \Delta_{pq}, \qquad \sum_{p=1}^N \nabla_p^2 U_T = 2 \sum_{p < q,\, r_{pq} < r_c} \left[ m (d - m - 2) \frac{(b / r_{pq})^m}{r_{pq}^2} - \frac{d - 1}{r_{pq}} u_0'(r_c) \right],$$
  where $u_0'(r) = m (b / r)^m / r$. Because $u(r_c) = u'(r_c) = 0$ and $u''(r)$ has at most a bounded jump at $r = r_c$, choosing $r_c \le \min_a L_a / 2$ ensures $\psi_T \in H^2(\mathbb{T}^{dN})$ with zero derivative jump on any periodic face $|\Delta_{pq,a}| = L_a / 2$.

**Periodic boundary regularity ($\psi_T \in H^2(\mathbb{T}^{dN})$).** Unbiased `MixedEnergy` relies on Green's identity $\langle \psi_T | (-\lambda \nabla^2) \phi \rangle = \langle (-\lambda \nabla^2 \psi_T) | \phi \rangle$ on the periodic torus $\mathbb{T}^{dN}$ with zero boundary flux. A derivative discontinuity across a periodic face $|x_{p,a}| = L_a / 2$ or $|\Delta_{pq,a}| = L_a / 2$ produces a negative Dirac-delta sheet in $\nabla^2 U_T$ whose omission drops a positive kinetic boundary term and biases `MixedEnergy` strictly below $E_0$. `MixedEnergy` therefore requires $r_c \le \min_a L_a / 2$ for `JastrowTrial` on periodic axes, and for `GaussianTrial(α)` requires either $\alpha (L_a / 2)^2 \ge 18$ ($\psi_T(\pm L_a / 2) \le e^{-18}$, matching `CLOUD_MARGIN = 6`) or a confining external potential with $L_a / 2 \ge 6\,\sigma_{\mathrm{cloud}}$.

**Mixed energy (`MixedEnergy`) and time-step order.** Averaging the local energy over both path ends gives
$$\left\langle \frac{E_L(R_1) + E_L(R_M)}{2} \right\rangle_W = \frac{\langle \psi_T | H \hat G_\tau^{M-1} | \psi_T \rangle}{\langle \psi_T | \hat G_\tau^{M-1} | \psi_T \rangle}.$$
In the $\tau \to 0$ limit this equals $\langle \psi_T | H e^{-\beta H} | \psi_T \rangle / \langle \psi_T | e^{-\beta H} | \psi_T \rangle$, approaching $E_0$ exponentially in $\beta$ (and equal to $E_0$ at any finite $M$ and $\beta$ with zero variance when $\psi_T = \psi_0$). Under `TakahashiImada()`, $\hat G_\tau^{\mathrm{TI}} = e^{-\frac{\tau^2}{12}[H, V]} e^{-\tau H} e^{\frac{\tau^2}{12}[H, V]} + O(\tau^5)$ has $O(\tau^4)$ eigenvalues (`ThermodynamicEnergy` is $O(\tau^4)$) but its eigenstates carry an $O(\tau^2)$ similarity shift, so unshifted `MixedEnergy` at the path ends is $O(\tau^2)$ unless $\psi_T$ is an exact eigenstate of $H$. Under `Chin(; α)`, $\hat G_{2\tau}^{\mathrm{Chin}} = e^{-2\tau H} + O(\tau^5)$ is a true fourth-order operator without a similarity transform, so `MixedEnergy` is $O(\tau^4)$.

**Thermodynamic energy (`ThermodynamicEnergy`).** Differentiating $\ln Z_{\mathrm{PIGS}}$ with respect to $\beta = (M - 1)\tau$ at fixed $M$ yields
$$-\frac{\partial \ln Z_{\mathrm{PIGS}}}{\partial \beta} = \frac{d N}{2\tau} - \frac{1}{4\lambda\tau^2 (M - 1)} \sum_{p=1}^N \sum_{j=1}^{M-1} \langle |\Delta r_{p,j}|^2 \rangle + \frac{1}{M - 1} \left\langle \sum_{p,j} \partial_\tau (\tau \tilde v_{p,j}) + E_{\mathrm{force}} - \sum_{j=1}^{M-1} \sum_{p<q} \partial_\tau u_{pq,j} \right\rangle,$$
independent of $\psi_T$ derivatives and valid for exact pair propagators as well as smooth pair potentials.

**Middle-slice diagonal estimators (`Density`, `PairDistance`, `PairCorrelation`, `PotentialEnergy`).** For any diagonal observable $\hat O(R)$, evaluating $O(R_{j_{\mathrm{mid}}})$ at $j_{\mathrm{mid}} = \lceil M / 2 \rceil$ (for odd $M = 2P + 1$, exactly $P$ steps $= \beta / 2$ from both ends) yields
$$\langle O(R_{j_{\mathrm{mid}}}) \rangle_W = \frac{\langle \psi_T | \hat G_\tau^P \hat O \hat G_\tau^P | \psi_T \rangle}{\langle \psi_T | \hat G_\tau^{2P} | \psi_T \rangle} \xrightarrow{\beta \to \infty} \langle \psi_0(\tau) | \hat O | \psi_0(\tau) \rangle.$$
Under `Chin(; α)`, the periodic-trace shift $(2 d_j / c_j)\tau^2\lambda\mathbf F$ relies on odd/even cancellation across a full trace and leaves an $O(\tau^2 \alpha)$ error on any single slice. Middle-slice diagonal observables therefore use the single-slice fourth-order operator similarity shift of §31 (ADR 0155): unshifted $\mathbf r_{p, j_{\mathrm{mid}}}$ when $j_{\mathrm{mid}}$ is odd ($M = 5, 9, \dots$, sitting between full fourth-order Chin steps) and $\mathbf r_{p, j_{\mathrm{mid}}} + \frac{\tau^2\lambda}{3}\mathbf F_{p, j_{\mathrm{mid}}}$ when $j_{\mathrm{mid}}$ is even ($M = 3, 7, \dots$, sitting at a step midpoint), giving $O(\tau^4)$ accuracy for every $\alpha \in [0, 1]$. Under `TakahashiImada`, beads are read at $\mathbf r_{p, j_{\mathrm{mid}}} + \frac{\tau^2\lambda}{6}\mathbf F_{p, j_{\mathrm{mid}}}$.

### 54.4 Exact finite-$M$ harmonic oscillator reference

For $N$ non-interacting bosons in `HarmonicTrap(k)` in $d$ dimensions with `GaussianTrial(α)` ($\alpha = 0$ for `ConstantTrial()`), each coordinate chain $x = (x_1, \dots, x_M)^T$ is a zero-mean Gaussian with tridiagonal precision matrix $A \in \mathbb{R}^{M \times M}$:
$$A_{j, j+1} = A_{j+1, j} = -\frac{1}{2\lambda\tau}, \qquad A_{jj} = \frac{n_j}{2\lambda\tau} + \tau \left(c_j^{\mathrm{open}} k + 2 d_j^{\mathrm{open}} \tau^2 \lambda k^2\right) + 2\alpha (\delta_{j,1} + \delta_{j,M}),$$
where $n_1 = n_M = 1$ and $n_j = 2$ for $2 \le j \le M - 1$. With $\Sigma = A^{-1}$, the exact finite-$M$ expectations are
$$\langle x_j^2 \rangle = \Sigma_{jj}, \qquad \langle E_{\mathrm{mixed}} \rangle_{M,\tau} = N d \left[2\lambda\alpha + \left(\frac{k}{2} - 4\lambda\alpha^2\right) \Sigma_{1,1}\right], \qquad \langle E_{\mathrm{therm}} \rangle_{M,\tau} = \frac{N d}{2} \left[\frac{1}{\tau} + \frac{\mathrm{Tr}(\Sigma \, \partial_\tau A)}{M - 1}\right].$$
For two bosons in `HarmonicTrap(k)` with `HarmonicInteraction(κ)`, orthogonal normal coordinates $u = (r_1 + r_2)/\sqrt{2}$ (stiffness $k$) and $v = (r_1 - r_2)/\sqrt{2}$ (stiffness $k + 2\kappa$) decouple into two independent copies of $A$.

## 55. Anisotropic pair propagator table, analytical tail correction, and multi-τ tables

Reference: ADR 0180.

### 55.1 Two-body anisotropic pair action expansion

Consider two identical bosons of mass $m$ ($\lambda = \hbar^2 / (2m)$) interacting through
an inversion-symmetric anisotropic pair potential $V(-\mathbf{r}) = V(\mathbf{r})$ in
$d \in \{2, 3\}$ dimensions. Separating centre-of-mass and relative coordinates
$\mathbf{r} = \mathbf{r}_1 - \mathbf{r}_2$ gives the reduced-mass relative Hamiltonian
$$H_{\mathrm{rel}} = -2\lambda \nabla_{\mathbf{r}}^2 + V(\mathbf{r}).$$
The exact two-body pair action $u(\mathbf{r}, \mathbf{r}'; \tau)$ is defined by the ratio
of the interacting and free relative density matrices,
$$u(\mathbf{r}, \mathbf{r}'; \tau) = \ln \frac{\rho_{\mathrm{rel}}(\mathbf{r}, \mathbf{r}'; \tau)}{\rho_0(\mathbf{r}, \mathbf{r}'; \tau)}, \qquad \rho_0(\mathbf{r}, \mathbf{r}'; \tau) = (8\pi\lambda\tau)^{-d/2} \exp\!\left(-\frac{|\mathbf{r}' - \mathbf{r}|^2}{8\lambda\tau}\right).$$
Write the midpoint $\bar{\mathbf{r}} = \frac{1}{2}(\mathbf{r} + \mathbf{r}')$ and the
relative displacement $\mathbf{s} = \mathbf{r}' - \mathbf{r}$. Decompose $|\mathbf{s}|^2$
into two orthogonal quadratic components $(s_a^2, s_b^2)$: in 2D, the Cartesian components
$(s_a^2, s_b^2) = (s_x^2, s_y^2)$; in 3D, the components parallel and perpendicular to the
fixed uniaxial symmetry axis $\hat{\mathbf{n}}$, $s_a^2 = s_{\parallel}^2 = (\mathbf{s}\cdot\hat{\mathbf{n}})^2$
and $s_b^2 = s_{\perp}^2 = |\mathbf{s}|^2 - s_{\parallel}^2$:
$$u(\mathbf{r}, \mathbf{r}'; \tau) = \frac{1}{2}\big[u_0(\mathbf{r}; \tau) + u_0(\mathbf{r}'; \tau)\big] + s_a^2\,u_{2a}(\bar{\mathbf{r}}; \tau) + s_b^2\,u_{2b}(\bar{\mathbf{r}}; \tau).$$
Here $u_0(\mathbf{r}; \tau) = u(\mathbf{r}, \mathbf{r}; \tau)$ is the exact diagonal pair
action, and $u_{2a}$, $u_{2b}$ are the second-order off-diagonal coefficients (with
units of inverse squared length). In 2D Cartesian coordinates, $u_{2x}$ and $u_{2y}$ are
extracted from finite displacements $\pm \delta \hat{\mathbf{e}}_x$ and $\pm \delta \hat{\mathbf{e}}_y$:
$$u_{2\alpha}(\bar{\mathbf{r}}; \tau) = \frac{1}{(2\delta)^2}\Big[u(\bar{\mathbf{r}} - \delta\hat{\mathbf{e}}_\alpha, \bar{\mathbf{r}} + \delta\hat{\mathbf{e}}_\alpha; \tau) - \frac{1}{2}\big(u_0(\bar{\mathbf{r}} - \delta\hat{\mathbf{e}}_\alpha; \tau) + u_0(\bar{\mathbf{r}} + \delta\hat{\mathbf{e}}_\alpha; \tau)\big)\Big].$$
In 3D cylindrical coordinates $(r, w = \cos^2\theta)$, $u_{2\perp} = u_{2\phi}$ is extracted
from the azimuthal displacement (or the polar displacement at the pole $w = 1$) and
$u_{2\parallel} = u_{2r} + u_{2\theta} - u_{2\perp}$ (with $u_{2\parallel} = u_{2r}$ at $w = 1$).
This construction is smooth across $w \in [0, 1]$, is exact for uniaxial harmonic potentials,
and satisfies the exact Laplacian trace identity
$u_{2\parallel} + 2 u_{2\perp} = u_{2r} + u_{2\theta} + u_{2\phi}$ everywhere. Because
off-diagonal shear cross terms ($s_x s_y u_{2xy}$ in 2D; $s_\rho s_\parallel$ and
$s_\rho^2 - s_\phi^2$ in 3D) are omitted, the pointwise link error for a general
non-separable potential is $O(\tau s^2) = O(\tau^2)$ while the isotropically averaged
off-diagonal error vanishes at $O(\tau^2)$.
The $\tau$-derivatives $\partial_\tau u$ and $\partial_\tau^2 u$ are evaluated analytically
from the spectral representation of $\rho_{\mathrm{rel}}$:
$$\rho_{\mathrm{rel}}(\mathbf{r}, \mathbf{r}'; \tau) = \sum_n e^{-\tau E_n}\,\psi_n(\mathbf{r})\,\psi_n(\mathbf{r}'),$$
$$\partial_\tau \ln \rho_{\mathrm{rel}} = -\frac{\sum_n E_n e^{-\tau E_n}\psi_n(\mathbf{r})\psi_n(\mathbf{r}')}{\rho_{\mathrm{rel}}}, \qquad \partial_\tau^2 \ln \rho_{\mathrm{rel}} = \frac{\sum_n E_n^2 e^{-\tau E_n}\psi_n(\mathbf{r})\psi_n(\mathbf{r}')}{\rho_{\mathrm{rel}}} - (\partial_\tau \ln \rho_{\mathrm{rel}})^2,$$
subtracting the exact free-propagator derivatives
$$\partial_\tau \ln \rho_0 = -\frac{d}{2\tau} + \frac{|\mathbf{s}|^2}{8\lambda\tau^2}, \qquad \partial_\tau^2 \ln \rho_0 = \frac{d}{2\tau^2} - \frac{|\mathbf{s}|^2}{4\lambda\tau^3}.$$

### 55.2 Spectral construction in 2D Cartesian and 3D cylindrical coordinates

- **2D general anisotropic potential $V(x, y)$.**
  We discretise $H_{\mathrm{rel}}$ on an $N_b \times N_b$ uniform Sine-DVR box
  $[-R_{\mathrm{box}}, R_{\mathrm{box}}]^2$ with $R_{\mathrm{box}} > r_{\max}$ and
  exact 1D Sine-DVR kinetic matrix elements. Because $V(-x, -y) = V(x, y)$, the Hamiltonian
  commutes with inversion $\mathcal{P}: (x, y) \mapsto (-x, -y)$ and splits into independent
  even and odd parity blocks of size $\approx N_b^2 / 2$, reducing diagonalisation cost by
  a factor of $4$.
- **3D uniaxial potential $V(r, w)$ with $w = (\hat{\mathbf{r}}\cdot\hat{\mathbf{n}})^2 = \cos^2\theta$.**
  Rotating to the symmetry axis $\hat{\mathbf{n}}$ conserves the azimuthal angular momentum
  $m \in \{0, 1, \dots, \ell_{\max}\}$ and spatial parity $(-1)^\ell \in \{+1, -1\}$. In each
  $(m, \text{parity})$ sector, the reduced radial-angular wavefunctions $R_\ell(r) Y_\ell^m(\theta, \phi)$
  are expanded on an $N_r$-point radial Sine-DVR grid on $[a, R_{\mathrm{box}}]$ coupled
  across $\ell \in \{m, m+2, \dots\}$ (or $\{m+1, m+3, \dots\}$) via Gauss-Legendre
  quadrature of the angular potential matrix elements
  $$V_{\ell \ell'}^{(m)}(r_p) = \int_{-1}^{1} \tilde{P}_\ell^m(\mu)\,\tilde{P}_{\ell'}^m(\mu)\,V(r_p, \mu^2)\,\mathrm{d}\mu,$$
  where $\tilde{P}_\ell^m$ are orthonormalised associated Legendre functions. The 3D
  propagator at $(\mathbf{r}, \mathbf{r}')$ sums over $m \ge 0$ with degeneracy weight
  $\epsilon_m = 2 - \delta_{m0}$ and $\cos(m \Delta\phi)$.

### 55.3 Bicubic B-spline interpolation, exact gradients, virial, and taper

Each tabulated field $f \in \{u_0, \partial_\tau u_0, \partial_\tau^2 u_0, u_{2a}, \partial_\tau u_{2a}, \partial_\tau^2 u_{2a}, u_{2b}, \partial_\tau u_{2b}, \partial_\tau^2 u_{2b}\}$
is represented as a globally $C^2$ tensor-product cubic B-spline on $(u_1, u_2)$:
$$S(u_1, u_2) = \sum_{a=0}^3 \sum_{b=0}^3 B_a(t_1)\,B_b(t_2)\,c_{i+a, j+b},$$
fitted by separable 1D tridiagonal natural ($S'' = 0$) solves. Analytical spatial gradients follow
immediately from the chain rule:
- **2D:** $(u_1, u_2) = ((x - x_{\min})/\Delta x, (y - y_{\min})/\Delta y)$, so
  $\nabla_{\mathbf{r}} S = (\Delta x^{-1} \partial_{u_1} S, \Delta y^{-1} \partial_{u_2} S, 0)$.
- **3D:** $(u_1, u_2) = ((r - a)/\Delta r, w / \Delta w)$ with $w = (\mathbf{r}\cdot\hat{\mathbf{n}})^2 / r^2$.
  Differentiating gives
  $$\nabla_{\mathbf{r}} r = \frac{\mathbf{r}}{r}, \qquad \nabla_{\mathbf{r}} w = \frac{2(\mathbf{r}\cdot\hat{\mathbf{n}})}{r^2}\hat{\mathbf{n}} - \frac{2 w}{r^2}\mathbf{r},$$
  note $\mathbf{r} \cdot \nabla_{\mathbf{r}} w = 0$ identically, so the Euler scaling
  derivative simplifies to $\mathbf{r}\cdot\nabla_{\mathbf{r}} S = r\,\partial_r S$.

For 3D hard cores $a > 0$, the exact image-wall factor
$\ln W_{\mathrm{wall}}(r, r'; \tau) = \ln\!\big(1 - \exp(-(r - a)(r' - a) / (2\lambda\tau))\big)$
is subtracted when constructing the smooth spline tables and added back during evaluation
before applying any cutoff taper. In 2D with a hard core $a > 0$, the Cartesian DVR grid has
no circular Dirichlet wall factor, so $e^u$ drops discontinuously to zero across $|\mathbf{r}| = a$
and virial, centroid-virial, and pressure estimators are refused (as their integration by parts
would omit the hard-disk surface term). Under `CutoffMode.ShiftedForce`, the complete pair action
(including $\ln W_{\mathrm{wall}}$ when $a > 0$ in 3D) is multiplied by the $C^2$ radial
quintic taper $T(r, r') = W(r) W(r')$ where $W(r) = 1$ for $r \le r_0 = a + 0.85(r_{\max} - a)$,
$W(r) = 1 - 10 t^3 + 15 t^4 - 6 t^5$ on $[r_0, r_{\max}]$ with $t = (r - r_0)/(r_{\max} - r_0)$,
and $W(r) = 0$ for $r \ge r_{\max}$. Both $\nabla_{\mathbf{r}} u$ and $\nabla_{\mathbf{r}'} u$
include the exact product-rule derivatives of $W(r) W(r')$, $\ln W_{\mathrm{wall}}$, and
the off-diagonal factors $s_a^2$ and $s_b^2$. The link virial is then exact:
$$\mathcal{W}_{\mathrm{link}}(\mathbf{r}, \mathbf{r}') = -\partial_\tau u - \frac{1}{2\tau}\big(\mathbf{r}\cdot\nabla_{\mathbf{r}} u + \mathbf{r}'\cdot\nabla_{\mathbf{r}'} u\big),$$
and the pressure scaling derivative is $\partial_{\ln s} u(s\mathbf{r}, s\mathbf{r}')|_{s=1} = \mathbf{r}\cdot\nabla_{\mathbf{r}} u + \mathbf{r}'\cdot\nabla_{\mathbf{r}'} u$.

For `EventChainDisplace`, each cubic B-spline derivative $B'_a(t)$ has exact analytical
extrema on $[0, 1]$, yielding rigorous convex-hull upper bounds on $|\partial_{x_\alpha} u|$
along any coordinate ray for Lewis-Shedler thinning without horizon dependence.

### 55.4 Analytical long-range tail correction

For a homogeneous fluid in a finite periodic box of volume $V = L^d$ with interaction
truncated at $r_{\max} < L / 2$, assuming $g(\mathbf{r}) \approx 1$ for $|\mathbf{r}| > r_{\max}$
gives the per-pair long-range tail energy and virial integrals:
$$I_U = \int_{|\mathbf{r}| > r_{\max}} V(\mathbf{r})\,\mathrm{d}^d\mathbf{r}, \qquad I_W = \int_{|\mathbf{r}| > r_{\max}} \big(\mathbf{r}\cdot\nabla V(\mathbf{r})\big)\,\mathrm{d}^d\mathbf{r}.$$
Applying the divergence theorem on $\mathbb{R}^d \setminus B(0, r_{\max})$ for any
potential decaying faster than $r^{-d}$ yields the exact identity
$$I_W = \int_{r > r_{\max}} \nabla\cdot(\mathbf{r} V) - d\,V\,\mathrm{d}^d\mathbf{r} = -d\,I_U - r_{\max}^d \oint_{S^{d-1}} V(r_{\max}\hat{\mathbf{r}})\,\mathrm{d}\Omega.$$
For an inverse-power tail $V(r) = -C_p / r^p$ with $p > d$, this gives
$I_U = -\frac{\Omega_d C_p}{(p - d) r_{\max}^{p - d}}$ and $I_W = \frac{p\,\Omega_d C_p}{(p - d) r_{\max}^{p - d}} = -p\,I_U$.

Define the per-link-pair tail energy $u_{\mathrm{tail}} = I_U / V$ and tail virial
$w_{\mathrm{tail}} = I_W / V$. In the finite-$M$ path integral, each pair of present links
on slice $j$ contributes $-\tau u_{\mathrm{tail}}$ to the log weight:
$$\ln W_{\mathrm{tail}} = -\tau\,N_{\mathrm{pairs}}^{\mathrm{links}}\,u_{\mathrm{tail}},$$
where in `Sector.Z`, $N_{\mathrm{pairs}}^{\mathrm{links}} = M \frac{N(N-1)}{2}$ so
$\ln W_{\mathrm{tail}} = -\beta \frac{N(N-1)}{2 V} I_U$; in `Sector.G` with an open worm
of gap $g$, the $g$ gap slices have $N - 1$ present links and the remaining $M - g$ slices
have $N$ present links, so
$$N_{\mathrm{pairs}}^{\mathrm{links}} = (M - g)\frac{N(N-1)}{2} + g\frac{(N-1)(N-2)}{2}.$$
Because every worm move (`OpenClose`, `AdvanceRecede`) changes the count of present links
on individual slices by $\pm 1$, the exact log-weight change on a slice whose link count
moves from $k$ to $k + 1$ is $-\tau k u_{\mathrm{tail}}$, preserving exact finite-$M$
detailed balance in both canonical and grand-canonical ensembles.

Differentiating $\ln W_{\mathrm{tail}}$ at fixed $M$ gives:
- **Energy estimators (`ThermodynamicEnergy`, `VirialEnergy`, `CentroidVirialEnergy`):**
  $$\Delta E_{\mathrm{tail}} = -\frac{\partial \ln W_{\mathrm{tail}}}{\partial \beta} = \frac{N(N - 1)}{2 V}\,I_U.$$
- **Specific heat (`SpecificHeat`):** $\partial_\tau^2 \ln W_{\mathrm{tail}} = 0$, while
  $\Delta E_{\mathrm{tail}}$ enters the energy fluctuation variance (nonzero in
  `GrandCanonical` where $N$ fluctuates).
- **Pressure (`Pressure`):** under simultaneous box and cutoff scaling
  $(\mathbf{r}, L, r_{\max}) \mapsto (s\mathbf{r}, s L, s r_{\max})$ ($V = s^d V_0$),
  changing variables $\mathbf{r} = s \mathbf{u}$ in $I_U(s r_{\max})$ yields
  $$\frac{I_U(s r_{\max})}{s^d V_0} = \frac{1}{V_0}\int_{|\mathbf{u}| > r_{\max}} V(s\mathbf{u})\,\mathrm{d}^d\mathbf{u} \implies \left.\frac{\partial}{\partial s}\left(\frac{I_U(s r_{\max})}{s^d V_0}\right)\right|_{s=1} = \frac{I_W}{V_0}.$$
  Since $\partial_V = \frac{1}{d V} \partial_s|_{s=1}$, the exact thermodynamic pressure
  correction is
  $$\Delta P_{\mathrm{tail}} = \frac{1}{\beta}\left.\frac{\partial \ln W_{\mathrm{tail}}}{\partial V}\right|_{r_{\max}/L} = -\frac{N(N - 1)}{2 d V^2}\,I_W.$$

### 55.5 Multi-τ propagator tables and dyadic squaring reuse

Given a sorted set of $K$ time-step levels $\tau_1 < \dots < \tau_K$, an isotropic
`PairPotentialPropagator` partitions $\{\tau_k\}$ into dyadic chains
$\{\tau_0, 2\tau_0, 4\tau_0, \dots, 2^m \tau_0\}$ where $\tau_0$ is not twice any other
requested level. Squaring the density matrix from $\tau_{\mathrm{hi}} = \tau_0 / 2^{n_{\mathrm{sq}}}$
to $2^m \tau_0$ requires $n_{\mathrm{sq}} + m$ squaring steps in total and extracts every
level in the chain during one pass, avoiding redundant squaring for multilevel sampling
($\tau, 2\tau, 4\tau$) and sharing one concrete struct across fractional `Chin` substeps
($t_1 \tau, t_2 \tau$). For `AnisotropicPairPropagator`, all $K$ levels reuse the single
eigendecomposition $\{E_n, \psi_n\}$ and evaluate the spectral sums at each $\tau_k$ into
the third axis of the B-spline coefficient arrays.

## 56. 2D+1D Slab Ewald summation and Natoli-Ceperley optimised breakup

Reference: ADR 0181.

`EwaldCoulombInteraction` and `EwaldDipolarInteraction` also cover
2D+1D slab cells (two periodic axes of lengths $L_u, L_v$ with area $A = L_u L_v$, and one open
axis $z \in (-\infty, \infty)$ in any permutation), and `OptimisedBreakup` is the Natoli-Ceperley $L_2$-optimised
breakup for 3D periodic cells, which `optimised_breakup` splits into two interactions.

### 56.1 Exact 2D+1D slab Ewald sums (Parry / Mazars)

Let $\mathbf{r} = (\mathbf{r}_\parallel, z)$ with in-plane minimum-image displacement
$\mathbf{r}_\parallel = (u, v)$ and open-axis displacement $z \in (-\infty, \infty)$, 2D lattice
vectors $\mathbf{R}_{\mathbf{n}} = (n_u L_u, n_v L_v, 0)$ ($\mathbf{n} \in \mathbb{Z}^2$), and 2D
reciprocal vectors $\mathbf{k} = (2\pi m_u / L_u, 2\pi m_v / L_v) \in \Lambda_{2\mathrm{D}}^*$
with $k = |\mathbf{k}|$.

**Slab Coulomb potential.** Applying the 2D Poisson summation formula to the Schwinger integral
$\operatorname{erf}(\alpha r)/r = (2/\sqrt{\pi}) \int_0^\alpha e^{-t^2(r_\parallel^2 + z^2)} dt$
and subtracting the divergent $z$-independent constant at $\mathbf{k} = \mathbf{0}$ yields

$$v_{\mathrm{Coulomb}}^{\mathrm{slab}}(\mathbf{r}) = g \left[ \sum_{\mathbf{n} \in \mathbb{Z}^2} \frac{\operatorname{erfc}(\alpha |\mathbf{r} + \mathbf{R}_{\mathbf{n}}|)}{|\mathbf{r} + \mathbf{R}_{\mathbf{n}}|} + \frac{\pi}{A} \sum_{\mathbf{k} \in \Lambda_{2\mathrm{D}}^* \setminus \{\mathbf{0}\}} \frac{\cos(\mathbf{k} \cdot \mathbf{r}_\parallel)}{k} F_0(k, z; \alpha) - \frac{2\pi}{A} \left( z \operatorname{erf}(\alpha z) + \frac{e^{-\alpha^2 z^2}}{\alpha \sqrt{\pi}} \right) \right],$$

This is the interaction of the particles alone: its $\mathbf{k} = \mathbf{0}$ term tends to $-2\pi g |z| / A$, the
potential of a charged sheet, and falls without bound. The potential $+2\pi g N |z - z_0| / A$ of a neutralising sheet at $z_0$ is
an external potential that the sum does not contain; it vanishes when all particles lie in the plane of the sheet.

**Stability in the particle number.** Without the sheet, $N$ charges that split into two layers at $z = \pm d$ have
$N^2 / 4$ pairs at distance $2d$, hence the energy $-\pi g N^2 d / A$ to leading order. In a trap $k z^2 / 2$ it is least at
$d = \pi g N / (k A)$, where the total is $-\pi^2 g^2 N^3 / (2 k A^2)$. No $-\mu N$ balances it, so
$\sum_N e^{\beta \mu N} Z_N$ diverges for every $\mu$ and slab charges are defined at fixed $N$ only.

Aligned dipoles with a hard core of diameter $r_{\mathrm{core}}$ have no such term, whatever the angle to the open axis:
the $\mathbf{k} = \mathbf{0}$ part of their sum decays as $e^{-\alpha^2 z^2}$, since a uniform layer of dipoles has no field
outside itself. Outside the core a point dipole acts as a uniformly polarised ball of diameter $r_{\mathrm{core}}$. The energy of the
balls and their images is the energy of their field, which is not negative, less the field energy
$4 D / r_{\mathrm{core}}^3$ of each ball alone. Hence $E \ge -4 D N / r_{\mathrm{core}}^3$, and the sum over $N$ converges in a trap,
where the cores force the cloud to grow along $z$.

The reciprocal $z$-kernel is

$$F_0(k, z; \alpha) = e^{k z} \operatorname{erfc}\!\left(\frac{k}{2\alpha} + \alpha z\right) + e^{-k z} \operatorname{erfc}\!\left(\frac{k}{2\alpha} - \alpha z\right).$$

**Overflow-free `erfcx` representation.** Writing $z_a = |z| \ge 0$, $u_\pm = k/(2\alpha) \pm \alpha z_a$,
and $E_{k,z} = k^2 / (4\alpha^2) + \alpha^2 z_a^2$, both exponentials combine identically as
$\pm k z_a - u_\pm^2 = -E_{k,z}$. Since $u_+ > 0$ always,

$$P_+ = e^{k z_a} \operatorname{erfc}(u_+) = e^{-E_{k,z}} \operatorname{erfcx}(u_+), \qquad P_- = e^{-k z_a} \operatorname{erfc}(u_-) = \begin{cases} e^{-E_{k,z}} \operatorname{erfcx}(u_-), & u_- \ge 0, \\ 2 e^{-k z_a} - e^{-E_{k,z}} \operatorname{erfcx}(-u_-), & u_- < 0. \end{cases}$$

Every exponential argument is non-positive and every $\operatorname{erfcx}$ argument is
non-negative, eliminating overflow for all $z \in (-\infty, \infty)$ while recovering the exact
asymptotic harmonic decay $F_0(k, z) \to 2 e^{-k|z|}$ as $|z| \to \infty$. The exact
$z$-derivatives follow with $G = e^{-E_{k,z}}$ and $s_z = \operatorname{sign}(z)$:

$$F_0' = s_z k (P_+ - P_-), \qquad F_0'' = k^2 F_0 - \frac{4\alpha k}{\sqrt{\pi}} G,$$
$$F_0''' = k^2 F_0' + \frac{8\alpha^3 k}{\sqrt{\pi}} z G, \qquad F_0'''' = k^2 F_0'' + \frac{8\alpha^3 k}{\sqrt{\pi}} (1 - 2\alpha^2 z^2) G.$$

**Slab Coulomb self-energy and $\alpha$-invariance.** Taking $\mathbf{r} \to \mathbf{0}$ after
subtracting $g / r$ gives

$$v_{\mathrm{self}}^{\mathrm{Coulomb,slab}} = \frac{g}{2} \left[ \sum_{\mathbf{n} \in \mathbb{Z}^2 \setminus \{\mathbf{0}\}} \frac{\operatorname{erfc}(\alpha R_{\mathbf{n}})}{R_{\mathbf{n}}} + \frac{2\pi}{A} \sum_{\mathbf{k} \in \Lambda_{2\mathrm{D}}^* \setminus \{\mathbf{0}\}} \frac{\operatorname{erfc}(k / (2\alpha))}{k} - \frac{2\alpha}{\sqrt{\pi}} - \frac{2\sqrt{\pi}}{\alpha A} \right].$$

Differentiating with respect to $\alpha$ produces
$\frac{g}{\sqrt{\pi}} [ -\sum_{\mathbf{n} \in \mathbb{Z}^2} e^{-\alpha^2 R_{\mathbf{n}}^2} + \frac{\pi}{\alpha^2 A} \sum_{\mathbf{k} \in \Lambda_{2\mathrm{D}}^*} e^{-k^2/(4\alpha^2)} ] = 0$
identically by 2D Poisson summation. For a unit square lattice $L_u = L_v = a$,
$v_{\mathrm{self}}^{\mathrm{Coulomb,slab}} = \frac{g}{2} M_{\mathrm{sq}} / a$ with the 2D square
Wigner crystal Madelung constant $M_{\mathrm{sq}} = -3.900264920001956\ldots$.

**Slab aligned dipolar potential and self-energy.** Because $|\mathbf{r} + \mathbf{R}_{\mathbf{n}}|^{-3}$
is absolutely summable over $\mathbb{Z}^2$, the 2D+1D slab dipolar sum has no shape-dependent
surface term and equals $-D (\hat{\mathbf{n}} \cdot \nabla)^2 [v_{\mathrm{Coulomb}}^{\mathrm{slab}}(\mathbf{r}) / g]$
for $\mathbf{r} \notin \Lambda_{2\mathrm{D}}$. Writing $\hat{\mathbf{n}} = (\hat{\mathbf{n}}_\parallel, n_z)$,
$k_n = \mathbf{k} \cdot \hat{\mathbf{n}}_\parallel$, and summing over half-lattice pairs $\pm \mathbf{k} \in \Lambda_{2\mathrm{D},+}^*$:

$$v_{\mathrm{Dip}}^{\mathrm{slab}}(\mathbf{r}) = D \sum_{\mathbf{n} \in \mathbb{Z}^2} \left[ B(\alpha, R) - (\hat{\mathbf{n}} \cdot \mathbf{R})^2 C(\alpha, R) \right] + \frac{2\pi D}{A} \sum_{\mathbf{k} \in \Lambda_{2\mathrm{D},+}^*} \frac{1}{k} \left[ \left( k_n^2 F_0 - n_z^2 F_0'' \right) \cos(\mathbf{k} \cdot \mathbf{r}_\parallel) + 2 k_n n_z F_0' \sin(\mathbf{k} \cdot \mathbf{r}_\parallel) \right] + \frac{4\alpha \sqrt{\pi} D n_z^2}{A} e^{-\alpha^2 z^2},$$

where $\mathbf{R} = \mathbf{r} + \mathbf{R}_{\mathbf{n}}$ and $R = |\mathbf{R}|$, with self-energy

$$v_{\mathrm{self}}^{\mathrm{Dip,slab}} = \frac{D}{2} \left[ \sum_{\mathbf{n} \ne \mathbf{0}} \left( B(\alpha, R_{\mathbf{n}}) - (\hat{\mathbf{n}}\cdot\mathbf{R}_{\mathbf{n}})^2 C(\alpha, R_{\mathbf{n}}) \right) + \frac{2\pi}{A} \sum_{\mathbf{k} \in \Lambda_{2\mathrm{D},+}^*} \frac{1}{k} \left( k_n^2 F_0(k, 0) - n_z^2 F_0''(k, 0) \right) - \frac{4\alpha^3}{3\sqrt{\pi}} + \frac{4\alpha\sqrt{\pi} n_z^2}{A} \right].$$

Summing over $\hat{\mathbf{n}} \in \{\hat{\mathbf{u}}, \hat{\mathbf{v}}, \hat{\mathbf{z}}\}$
collapses the real-space part to $-\frac{4\alpha^3 D}{\sqrt{\pi}} \sum_{\mathbf{n}} e^{-\alpha^2 (|\mathbf{r}_\parallel + \mathbf{R}_{\mathbf{n}}|^2 + z^2)}$
and the reciprocal part (including $\mathbf{k} = \mathbf{0}$) to
$+\frac{4\alpha\sqrt{\pi} D}{A} \sum_{\mathbf{k} \in \Lambda_{2\mathrm{D}}^*} e^{-\alpha^2 z^2 - k^2/(4\alpha^2)} \cos(\mathbf{k}\cdot\mathbf{r}_\parallel)$,
which cancel identically by 2D Poisson summation, proving exact tracelessness of both
$v_{\mathrm{Dip}}^{\mathrm{slab}}$ and $v_{\mathrm{self}}^{\mathrm{Dip,slab}}$.

### 56.2 Natoli-Ceperley $L_2$-optimised breakup inside the pair action

On a 3D periodic cell of volume $V$, decompose $1/r = \phi_s(r) + \phi_\ell(r)$ with exact cutoff
$r_c$ ($\phi_s(r) \equiv 0$ for $r \ge r_c$) by expanding $\phi_\ell(r)$ on $[0, r_c]$ in powers
of $u = 1 - (r / r_c)^2 \in [0, 1]$:

$$\phi_\ell(r) = \frac{1}{r_c} \left[ \sum_{j=0}^{p} \beta_j u^j + \sum_{n=1}^{K} t_n u^{p + n} \right] \quad (r \le r_c), \qquad \phi_\ell(r) = \frac{1}{r} \quad (r > r_c),$$

where $\beta_j = (2j - 1)!! / (2j)!!$ are the exact Taylor coefficients of $(1 - u)^{-1/2}$.
Because $u = 1 - x^2$ is even in $x = r/r_c$ and vanishes to first order at $x = 1$, $\phi_\ell$
is $C^\infty(\mathbb{R}^3)$ at the origin and $\phi_s^{(m)}(r_c) = 0$ identically for all
$m = 0, 1, \dots, p$ regardless of $t_1, \dots, t_K$.

**Closed-form 3D Fourier transform.** By Sonine's spherical-Bessel integral,

$$I_m(q) = \int_{|\mathbf{x}| \le 1} e^{-i \mathbf{q} \cdot \mathbf{x}} (1 - |\mathbf{x}|^2)^m \, d^3 x = 4\pi \cdot 2^m m! \, \frac{j_{m+1}(q)}{q^{m+1}}, \qquad q = k r_c.$$

Using the spherical Bessel identity $j_{m-1}(q) + j_{m+1}(q) = \frac{2m+1}{q} j_m(q)$ and
$\beta_m 2^m m! = (2m - 1)!!$ inductively from $m = 0$ to $p$ cancels all leading $q^{-2}, \dots, q^{-(p+2)}$
oscillations analytically, yielding the cancellation-free exact transform

$$\tilde{\phi}_\ell(k) = 4\pi r_c^2 \left[ (2p + 1)!! \, \frac{j_p(q)}{q^{p+2}} + \sum_{n=1}^{K} t_n \, 2^{p+n} (p + n)! \, \frac{j_{p+n+1}(q)}{q^{p+n+1}} \right],$$

and exact zero-momentum short-range integral $\tilde{\phi}_s(0) = r_c^2 \left[ \frac{2\pi}{2p + 3} - \sum_{n=1}^{K} t_n I_{p+n}(0) \right]$.

**Variational $L_2$ minimization.** Truncating the reciprocal sum at $|\mathbf{k}| \le k_c$
($q_c = k_c r_c$) leaves a Parseval mean-square potential error bounded by the continuum tail

$$\chi^2(t) \propto \int_{q_c}^{\infty} q^{2 + 2\gamma} \left| f_0(q) + \sum_{n=1}^{K} t_n \psi_n(q) \right|^2 dq,$$

with $\gamma = 0$ for Coulomb ($p = 2$) and $\gamma = 2$ for aligned Dipolar ($p = 4$, matching
the $(\mathbf{k}\cdot\hat{\mathbf{n}})^2$ dipolar Fourier weight). Minimizing $\chi^2(t)$ via
composite Gauss-Legendre quadrature and column-pivoted Householder QR yields optimal polynomial
coefficients $c_0, \dots, c_{p+K}$ depending solely on $(q_c, p, K, \gamma)$. At fixed $q_c$ the basis of order $K + 1$
contains that of order $K$, so the minimum does not grow with $K$; the default $q_c$ therefore depends on `tol` and $\gamma$ alone.

**Short-range derivatives and self-energies.** Writing $P(u) = \sum_{m=0}^{p+K} c_m u^m$ and its
derivatives $P_k = P^{(k)}(u)$, the radial coefficients for $r < r_c$ are

$$B_s(r) = \frac{1}{r^3} - \frac{2}{r_c^3} P_1(u), \quad C_s(r) = \frac{3}{r^5} - \frac{4}{r_c^5} P_2(u), \quad D_s(r) = \frac{15}{r^7} - \frac{8}{r_c^7} P_3(u), \quad E_s(r) = \frac{105}{r^9} - \frac{16}{r_c^9} P_4(u),$$

each vanishing identically at $r = r_c$ ($u = 0$) for $p \ge 2$ (Coulomb through Hessian) and
$p \ge 4$ (Dipolar through Hessian). The self-energies are
$v_{\mathrm{self}}^{\mathrm{Coulomb}} = \frac{g}{2} [ \sum_{\mathbf{n}\neq\mathbf{0}} \phi_s(R_{\mathbf{n}}) + \frac{1}{V} \sum_{0<k\le k_c} \tilde{\phi}_\ell(k) - \phi_\ell(0) - \frac{1}{V}\tilde{\phi}_s(0) ]$
and
$v_{\mathrm{self}}^{\mathrm{Dip}} = \frac{D}{2} [ \sum_{\mathbf{n}\neq\mathbf{0}} (B_s - (\hat{\mathbf{n}}\cdot\mathbf{R}_{\mathbf{n}})^2 C_s) + \frac{1}{V} \sum_{0<k\le k_c} (\mathbf{k}\cdot\hat{\mathbf{n}})^2 \tilde{\phi}_\ell(k) + \phi_\ell''(0) + \frac{4\pi}{3V} ]$
with $\phi_\ell(0) = P(1)/r_c$ and $\phi_\ell''(0) = -2 P'(1) / r_c^3$.

When `optimised_breakup` splits $v_{\mathrm{Coulomb}}$ into the finite-range `BreakupShortRangePotential`
$v_s(r) = g \phi_s(r)$ ($r_c < L_{\min}/2$) and the smooth reciprocal-only `EwaldCoulomb`
$v_\ell(\mathbf{r})$, passing `PairPotentialInteraction(short; rmax = r_c)` and `long` to
`InteractionSum` solves the singular short-range $1/r$ pair problem by exact matrix squaring
with $O(1)$ short-range cutoff skips (while standalone `PairPotentialInteraction(short; rmax = r_c)`
also activates `CellList` pruning) and retains the compact $k$-space tail.

**Validated by** `test/system/slab_ewald_and_breakup.jl` (2D square Wigner crystal Madelung
constant $M_{\mathrm{sq}}$, 2D dipolar Epstein zeta sum, tracelessness, $\alpha$-invariance,
axis permutations, direct 2D lattice sums, large-$|\Delta z|$ overflow checks, `log_weight`
derivative oracles across `Primitive`/`TakahashiImada`/`Chin`, exact grand-canonical
$N \in \{0, 1\}$ self-energy stationarity of slab dipoles, `OptimisedBreakup` vs `GaussianBreakup` RMS error
comparison at identical $(r_c, k_c)$, the estimated against the measured RMS error, finite-$M$ PIMC energy agreement
across `GaussianBreakup`, `OptimisedBreakup` and the primitive `InteractionSum` split, and the energy of two charges
with the matrix-squaring split at small $M$ against that of the Gaussian sum at large $M$).

## 57. Two-stage delayed acceptance and multilevel screening (`DelayedAcceptance`)

Two-stage delayed acceptance (Christen and Fox, *J. Comput. Graph. Stat.* 14, 795 (2005)) separates a Metropolis--Hastings update of an expensive target weight $\pi(x) \propto e^{\ln \pi(x)}$ into a cheap screening stage against a surrogate density $\tilde\pi(x) \propto e^{\ln \tilde\pi(x)}$ and an exact correction stage evaluated only when stage 1 accepts.

### 57.1 Exact detailed balance for general (possibly asymmetric) proposals

Let a base move (`Displace`, `Reshape`, `Permute`, or `Swap`) propose $x' \sim q(x \to x')$ with exact single-stage log acceptance ratio
$$\Delta_{\mathrm{full}}(x \to x') = \ln\frac{\pi(x')\, q(x' \to x)}{\pi(x)\, q(x \to x')} = -\Delta_{\mathrm{full}}(x' \to x).$$
Let $\tilde\pi(x)$ be a surrogate density defined solely by the configuration $x$ (never by the move direction or random draws) satisfying the **support condition**
$$\pi(x) > 0 \implies \tilde\pi(x) > 0.$$
Define the stage-1 log acceptance ratio using the **same** proposal kernel $q(x \to x')$:
$$\Delta_1(x \to x') = \ln\frac{\tilde\pi(x')\, q(x' \to x)}{\tilde\pi(x)\, q(x \to x')}.$$
For `Displace`, $q(x' \to x) / q(x \to x') = 1$; for `Reshape`, the free-bridge ratio cancels the kinetic weight of both $\pi$ and $\tilde\pi$; for `Permute` and `Swap`, the partner-selection ratio $\Sigma / \Sigma'$ is included in $\Delta_1$ as well as in $\Delta_{\mathrm{full}}$. Because $\tilde\pi$ depends only on the state, $\Delta_1$ is strictly antisymmetric:
$$\Delta_1(x' \to x) = -\Delta_1(x \to x').$$

**Stage 1 (screening).** Propose $x' \sim q(x \to x')$ and accept stage 1 with probability
$$\alpha_1(x \to x') = \min\!\big(1,\, e^{\Delta_1(x \to x')}\big).$$
If stage 1 rejects (including whenever $\Delta_1 = -\infty$), reject $x'$ immediately without evaluating the expensive terms of $\pi(x')$. The effective proposal density entering stage 2 for $x' \neq x$ is
$$q^*(x \to x') = q(x \to x')\, \alpha_1(x \to x').$$

**Stage 2 (exact correction).** When stage 1 accepts ($\Delta_1 > -\infty$), evaluate the exact full log ratio $\Delta_{\mathrm{full}}(x \to x')$ and accept $x'$ with the Metropolis--Hastings probability for proposal $q^*$:
$$\alpha_2(x \to x') = \min\!\left(1,\, \frac{\pi(x')\, q^*(x' \to x)}{\pi(x)\, q^*(x \to x')}\right) = \min\!\left(1,\, e^{\Delta_{\mathrm{full}}(x \to x')}\, \frac{\alpha_1(x' \to x)}{\alpha_1(x \to x')}\right).$$
For any finite $a = \Delta_1(x \to x') \in (-\infty, +\infty)$, the exact piecewise identity
$$\frac{\min(1, e^{-a})}{\min(1, e^{a})} = \begin{cases} e^{-a} / 1 = e^{-a}, & a \ge 0, \\ 1 / e^{a} = e^{-a}, & a < 0 \end{cases} \equiv e^{-a}$$
reduces the stage-2 acceptance probability to
$$\alpha_2(x \to x') = \min\!\big(1,\, e^{\Delta_2(x \to x')}\big), \qquad \Delta_2(x \to x') = \Delta_{\mathrm{full}}(x \to x') - \Delta_1(x \to x') = \ln\frac{\pi(x')}{\tilde\pi(x')} - \ln\frac{\pi(x)}{\tilde\pi(x)}.$$
Notice that the base proposal ratio $\ln[q(x' \to x) / q(x \to x')]$ cancels identically from $\Delta_2$ precisely because it was included in $\Delta_1$.

**Detailed balance proof.** For any $x \neq x'$ with $\pi(x) > 0$ and $\pi(x') > 0$, the support condition guarantees $\tilde\pi(x) > 0$ and $\tilde\pi(x') > 0$, so $\Delta_1$ and $\Delta_2$ are both finite and antisymmetric. The total transition kernel $T(x \to x') = q(x \to x') \alpha_1(x \to x') \alpha_2(x \to x')$ satisfies
$$\frac{\pi(x)\, T(x \to x')}{\pi(x')\, T(x' \to x)} = e^{-\Delta_{\mathrm{full}}} \cdot \frac{\min(1, e^{\Delta_1})}{\min(1, e^{-\Delta_1})} \cdot \frac{\min(1, e^{\Delta_2})}{\min(1, e^{-\Delta_2})} = e^{-\Delta_{\mathrm{full}}} \cdot e^{\Delta_1} \cdot e^{\Delta_2} = 1.$$
If $\pi(x') = 0$ ($\Delta_{\mathrm{full}} = -\infty$), either stage 1 rejects with $\Delta_1 = -\infty$ (giving $T(x \to x') = 0$) or stage 1 accepts and stage 2 rejects with $\Delta_2 = -\infty$ (giving $T(x \to x') = 0$), matching $\pi(x') T(x' \to x) = 0$.

In the move protocol (`log_ratios`), a stage-1-accepted proposal has effective stage-2 log proposal ratio $\ln[q^*(x' \to x) / q^*(x \to x')] = \ln[q(x' \to x) / q(x \to x')] - \Delta_1(x \to x')$, whose sum with the exact target log-weight difference $\ln[\pi(x') / \pi(x)]$ equals $\Delta_2(x \to x')$.

### 57.2 Screening policies and support guarantees

Every screening policy in `DelayedAcceptance` includes the cheap external potential $-\tau \sum c_j V_{\mathrm{eff}}(r_{p,j})$ (and the partner ratio $\ln \Sigma - \ln \Sigma'$ for `Permute` and `Swap`) in stage 1 while deferring coupled fourth-order forces (`TakahashiImada`, `Chin`) to stage 2 (the squared force sum $\sum |F|^2$ is always finite on $\pi > 0$, so omitting it preserves the support condition). The three pair-interaction screening policies are:

1. **`ShortRangeScreen(rcut)`:** evaluates only the minimum-image ($n = 0$) real-space screened potential for `EwaldCoulomb` ($g\,\mathrm{erfc}(\alpha r)/r$) and `EwaldDipolar` ($D [B(\alpha, r) - (\hat{n} \cdot r)^2 C(\alpha, r)]$, retaining the exact $r < r_{\mathrm{core}}$ exclusion), cutting off each link endpoint independently at $r \le \min(r_{\mathrm{cut}}^{\mathrm{Ewald}}, r_{\mathrm{cut}})$ and skipping all reciprocal-space $k$-vectors and periodic lattice images in stage 1. For `InteractionSum`, finite-range terms contribute their exact link actions while non-Ewald infinite-range terms are deferred to stage 2 unless a finite `rcut` is supplied; for non-Ewald terms with finite `rcut`, a pair link is evaluated whenever $\min(r, r') \le r_{\mathrm{cut}}$. For a single non-Ewald interaction (not inside `InteractionSum`) with default `rcut = Inf`, stage 1 skips pair terms and screens on external potential and proposal ratio alone. Every $-\infty$ in stage 1 coincides with a hard-core overlap of $\pi$, so $\pi(x) > 0 \implies \tilde\pi(x) > 0$ holds identically.
2. **`CoarseSliceScreen(stride)`:** defines the fixed coarse slice subset $S_{\mathrm{coarse}} = \{j \in \{1, \dots, M\} : (j - 1) \bmod \mathrm{stride} = 0\}$ with block weights $w_j = \min(M, j + \mathrm{stride} - 1) - j + 1$ ($\sum_{j \in S_{\mathrm{coarse}}} w_j = M$), and sets $\tilde U(x) = \sum_{j \in S_{\mathrm{coarse}}} w_j \sum_{p < q} u_{pq, j}(x)$ using the exact fine-slice link actions $u_{pq, j}$. Because every coarse link is an actual fine link of $x$, $\pi(x) > 0 \implies \tilde\pi(x) > 0$ holds unconditionally, and stage 2 evaluates only the remaining fine slices $j \notin S_{\mathrm{coarse}}$ while reusing the coarse-slice values already computed in stage 1.
3. **`CoarseInteractionScreen(U_coarse; stride)`:** evaluates a cheaper prepared surrogate interaction $U_{\mathrm{coarse}}$ on fine links ($\mathrm{stride} = 1$) or on the fixed global coarse-link grid $j_c \in 1 : \mathrm{stride} : M$ at time step $\tau_{\mathrm{coarse}} = \mathrm{stride} \cdot \tau$ ($\mathrm{stride} \ge 2$, $M \bmod \mathrm{stride} = 0$). As noted in ADR 0033, a coarse chord of length $\mathrm{stride} \cdot \tau$ can cross a hard core that the fine path avoids, which would make an unclamped coarse link equal $-\infty$ on a state with $\pi(x) > 0$. Clamping each coarse pair-link action at $-U_{\max}$ ($U_{\max} = 30$) enforces $\tilde\pi(x) > 0$ everywhere on configuration space, guaranteeing exact detailed balance while still rejecting coarse hard-core overlaps in stage 1 with probability at least $1 - e^{-30} > 1 - 10^{-13}$.

### 57.3 Peskun ordering and efficiency condition

Because $\alpha_1(a)\alpha_2(b - a) = \min(1, e^a)\min(1, e^{b - a}) \le \min(1, e^b)$ for all real $a, b$ (with equality if and only if $a$ and $b - a$ have the same sign or either vanishes), delayed acceptance never increases the acceptance probability of a single attempt. Let $c_1$ and $c_2$ be the costs of stage 1 and stage 2 relative to the single-stage cost $c_0$, let $\bar\alpha_1$ be the stage-1 pass rate, and let $\tau_{\mathrm{int}}^{\mathrm{DA}} / \tau_{\mathrm{int}}^0 \ge 1$ be the autocorrelation penalty from reduced acceptance. Delayed acceptance increases sampling efficiency $1 / (t_{\mathrm{step}} \tau_{\mathrm{int}})$ if and only if
$$\frac{c_1 + \bar\alpha_1 c_2}{c_0} \cdot \frac{\tau_{\mathrm{int}}^{\mathrm{DA}}}{\tau_{\mathrm{int}}^0} < 1.$$
This favours workloads with high per-link evaluation cost and strong stage-1/stage-2 correlation (such as 3D Ewald sums and fourth-order coupled forces), and disfavours cheap interactions or coarse approximations with large mismatch (as in ADR 0033).

---

## 58. Second Renyi entanglement entropy by replica swap

For a quantum state with density matrix $\hat\rho$ bipartitioned into subsystem $A$ and complement $B$, the reduced density matrix is $\hat\rho_A = \mathrm{Tr}_B \hat\rho$ and the second Renyi entanglement entropy is
$$S_2(A) = -\ln \mathrm{Tr}(\hat\rho_A^2) = -\ln \langle \widehat{\mathrm{SWAP}}_A \rangle_{\hat\rho \otimes \hat\rho} = -\ln \frac{Z_A}{Z_0},$$
where $Z_0 = Z^2$ is the partition function of two independent replicas and $Z_A = \mathrm{Tr}[(\hat\rho \otimes \hat\rho)\,\widehat{\mathrm{SWAP}}_A]\, Z^2$ reconnects the subsystem-$A$ degrees of freedom between replicas $1$ and $2$ (Herdman, Inglis, Roy, Melko and Del Maestro, PRL 113, 187201 / PRE 90, 013308 (2014)).

### 58.1 Open imaginary-time paths (`OpenTime`, zero temperature)

On `OpenTime` with odd bead count $M = 2P + 1$, the middle slice $j_{\mathrm{mid}} = P + 1$ lies at equal projection time $\beta / 2 = P \tau$ from both ends, defining the symmetric unnormalised projected wavefunction $\Psi(R) = \langle R | \hat G_\tau^P | \psi_T \rangle$ with $Z_{\mathrm{PIGS}} = \int dR\, |\Psi(R)|^2$. Swapping subsystem $A$ gives
$$Z_A = \int dR_A^{(1)} dR_B^{(1)} dR_A^{(2)} dR_B^{(2)} \; \Psi(R_A^{(1)}, R_B^{(1)})\, \Psi(R_A^{(2)}, R_B^{(1)})\, \Psi(R_A^{(2)}, R_B^{(2)})\, \Psi(R_A^{(1)}, R_B^{(2)}).$$
Writing the right halves ($j = j_{\mathrm{mid}} \dots M$) in path-integral form and exchanging the unconstrained dummy integration variables $r_{p,j}^{(1)} \leftrightarrow r_{q,j}^{(2)}$ for $j = j_{\mathrm{mid}} + 1, \dots, M$ on every swapped pair $(p, q)$ keeps every worldline continuous across $j_{\mathrm{mid}} \to j_{\mathrm{mid}} + 1$. Consequently:

1. Every kinetic link and every single-particle external potential (and uncoupled force term) cancels identically: $\Delta \ln W_{\mathrm{kin}} = \Delta \ln W_{\mathrm{ext}} = 0$.
2. Every $A$-$A$ pair interaction swaps whole between the two right halves and cancels identically (even for exact pair propagators), as do all $B$-$B$ pairs. Only $A$-$B$ cross-pairs on links $j = j_{\mathrm{mid}}, \dots, M - 1$ contribute:
   $$\Delta \ln W_{\mathrm{pair}} = \sum_{j = j_{\mathrm{mid}}}^{M-1} \left[\sum_{p \in A_1, b_1 \in B_1} \left(u_{q(p), b_1; j}^{\mathrm{sw},1} - u_{p, b_1; j}^{(1)}\right) + \sum_{q \in A_2, b_2 \in B_2} \left(u_{p(q), b_2; j}^{\mathrm{sw},2} - u_{q, b_2; j}^{(2)}\right)\right].$$
3. For coupled fourth-order actions (`TakahashiImada`, `Chin`), slices $j = j_{\mathrm{mid}}, \dots, M$ contribute
   $$\Delta \ln W_{\mathrm{force}} = -\tau^3 \lambda \sum_{j = j_{\mathrm{mid}}}^{M} \eta_j^{\mathrm{half}} d_j \left(F^2(R_j^{\mathrm{sw},1}) + F^2(R_j^{\mathrm{sw},2}) - F^2(R_j^{(1)}) - F^2(R_j^{(2)})\right),$$
   with $\eta_{j_{\mathrm{mid}}}^{\mathrm{half}} = \eta_M^{\mathrm{half}} = \frac{1}{2}$ and $\eta_j^{\mathrm{half}} = 1$ for $j_{\mathrm{mid}} < j < M$.
4. The right-end trial wavefunction contributes $\Delta \ln \psi_T = \ln \psi_T(R_M^{\mathrm{sw},1}) + \ln \psi_T(R_M^{\mathrm{sw},2}) - \ln \psi_T(R_M^{(1)}) - \ln \psi_T(R_M^{(2)})$, which vanishes identically for factorisable trials (`ConstantTrial`, `GaussianTrial`).

The two halves are products of whole symmetric steps for `Primitive` and `TakahashiImada` at every odd $M$, and for `Chin` only when $j_{\mathrm{mid}}$ is odd, $M = 4k + 1$; other `Chin` bead counts are refused, since the half steps left at an even middle slice make $S_2$ second order in $\tau$. The swap reads the density matrix and not its trace, so `TakahashiImada`, whose correction uses the cyclicity of the trace, is second order here as `Primitive` is, and `Chin` is fourth order. The exception is the whole system on `PeriodicTime` (§58.2), whose ratio holds traces only and is fourth order under `TakahashiImada` too.

Every term depends only on the subsets $A_1, A_2$ and is independent of the bijection $p \leftrightarrow q$. For non-interacting bosons with a factorisable trial wavefunction, $\Delta \ln W_{\mathrm{swap}} \equiv 0$ identically on every configuration.

### 58.2 Periodic imaginary-time paths (`PeriodicTime`, finite temperature)

At finite temperature $\beta = M \tau$, the bosonic density matrix is $\rho(X', X) = \frac{1}{Z_M(\beta)} \frac{1}{N!} \sum_{\pi \in S_N} \langle X' | \hat G_\tau^M \hat P_\pi | X \rangle$. Placing the cut at slice $j_s = 1$ (link $1 \to 2$) keeps the closing permutation link $M \to 1$ ($\pi_1, \pi_2$) untouched and replaces the start of link $1 \to 2$ by $X_1^{\mathrm{sw}} = (R_{A,1}^{(2)}, R_{B,1}^{(1)})$ in replica 1 and $X_2^{\mathrm{sw}} = (R_{A,1}^{(1)}, R_{B,1}^{(2)})$ in replica 2:
$$\Delta \ln W_{\mathrm{swap}} = \Delta \ln W_{\mathrm{kin}}^{(1 \to 2)} + \Delta \ln W_{\mathrm{pair}}^{(1 \to 2)} - \frac{1}{2} d_1 \tau^3 \lambda \left(F^2(X_1^{\mathrm{sw}}) + F^2(X_2^{\mathrm{sw}}) - F^2(R_1^{(1)}) - F^2(R_1^{(2)})\right),$$
where $\Delta \ln W_{\mathrm{kin}}^{(1 \to 2)} = \sum_{(p, q)} [\ln \rho_0(r_{q,1}^{(2)}, r_{p,2}^{(1)}; \tau) + \ln \rho_0(r_{p,1}^{(1)}, r_{q,2}^{(2)}; \tau) - \ln \rho_0(r_{p,1}^{(1)}, r_{p,2}^{(1)}; \tau) - \ln \rho_0(r_{q,1}^{(2)}, r_{q,2}^{(2)}; \tau)]$ and $\Delta \ln W_{\mathrm{pair}}^{(1 \to 2)}$ runs over all pairs on link $1 \to 2$ with at least one particle in $A$. When $A = \{1, \dots, N\}$ is the whole system, integrating over both replicas yields $\mathrm{Tr}(\hat G_\tau^M \mathcal{S} \hat G_\tau^M \mathcal{S}) / Z_M(\beta)^2 = Z_{2M}(2\beta) / Z_M(\beta)^2$.

### 58.3 Sampling by partial swaps

**Weight of a partial swap.** Let $\phi$ be a bijection from a set $D_1$ of $m$ particles of replica $1$ to a set $D_2$ of $m$ particles of replica $2$, and $\Delta(\phi) = \Delta \ln W_{\mathrm{swap}}$ of §58.2 with the pairs $(p, \phi(p))$ swapped, $\Delta(\emptyset) = 0$. On `OpenTime` the same formula applies with $j_{\mathrm{mid}}$ and $j_{\mathrm{mid}} + 1$ for the slices $1$ and $2$: undoing the change of variables of §58.1 leaves the starts of the links $j_{\mathrm{mid}} \to j_{\mathrm{mid}} + 1$ exchanged and everything else in place. The form of §58.1 is the better one for the average over two independent replicas (`SwapEstimator`), but not here. In the swapped ensemble the right halves of its stored worldlines may overlap without cost, and the action of an overlap, $10^{24}$ for a steep core, would have to cancel between $\ln W(R^{(a)})$ and $\Delta(\phi)$. With the exchange of one link every stored slice is a physical configuration of its replica, and no large terms cancel. `RenyiSwap` samples the configurations of both replicas, permutations included, together with $\phi$, $0 \le m \le m_{\max}$, from
$$\Pi(R^{(1)}, R^{(2)}, \phi) = W(R^{(1)})\, W(R^{(2)})\, e^{\Delta(\phi)}\, w(m, K).$$
Which particles may be swapped depends on the partition:

- `ParticlePartition(n)`: every particle, with $m_{\max} = n$ and the constant $K = 2N$.
- `SpatialPartition`: the particles in $A$ at the swap slice, $D_a \subseteq I_A^{(a)}$, with $m_{\max} = N$ and $K = |I_A^{(1)}| + |I_A^{(2)}|$.

The function $w > 0$ is tuned during `thermalise!` and frozen afterwards. It is arbitrary in what follows. Only configurations with $W(R^{(1)}) W(R^{(2)}) > 0$ are sampled, so the swapped weight must vanish wherever this product does. Interactions with `has_impenetrable_core(U)` violate this and are refused.

**Particle partition.** Relabelling the particles of replica $1$ by $\pi$ leaves $W(R^{(1)})$ unchanged, since the sum over permutations runs over all of $S_N$, and maps $\phi$ to $\phi \circ \pi^{-1}$. The same holds for replica $2$. Hence every $\phi$ of size $j$ has the integral of the bijection $p \mapsto p$ on $\{1, \dots, j\}$, which is $Z_0 \mathrm{Tr}(\rho_j^2)$ with $\rho_j$ the $j$-particle density matrix of unit trace. There are $\binom{N}{j}$ sets $D_1$, $\binom{N}{j}$ sets $D_2$ and $j!$ bijections between them. With $\langle \cdot \rangle$ the average over $\Pi$,
$$\mathrm{Tr}(\rho_j^2) = \frac{1}{\binom{N}{j}^2 j!}\, \frac{\langle \mathbf{1}[m = j] / w(j, 2N) \rangle}{\langle \mathbf{1}[m = 0] / w(0, 2N) \rangle}, \qquad 1 \le j \le n,$$
so that one run gives every partition up to $n$.

**Spatial partition.** The reduced density matrix $\hat\rho_A = \bigoplus_{n_A = 0}^N \hat\rho_A^{(n_A)}$ is block-diagonal in the particle count $n_A$ in $A$, with $\langle r_A | \hat\rho_A^{(n_A)} | r'_A \rangle = \binom{N}{n_A} \int_{B^{N - n_A}} dr_B\, \rho((r_A, r_B), (r'_A, r_B))$ and trace $\int_{A^{n_A}} dr_A$. In $\mathrm{Tr}[(\hat\rho_A^{(n_A)})^2]$ the factor $\binom{N}{n_A}^2$ counts the pairs of sets $(I_A^{(1)}, I_A^{(2)})$ of size $n_A$, for each of which one bijection is swapped. By the relabelling inside $I_A^{(1)}$, all $n_A!$ bijections have the same integral. A sample therefore counts for the region when every particle in $A$ is swapped, $D_1 = I_A^{(1)}$ and $D_2 = I_A^{(2)}$, that is $K = 2m$, and it counts with $1 / m!$:
$$\mathrm{Tr}(\hat\rho_A^2) = \frac{\langle \mathbf{1}[K = 2m] / (m!\, w(m, K)) \rangle}{\langle \mathbf{1}[m = 0] / w(0, K) \rangle}.$$
No binomial is left, in contrast to the particle partition, because the positions select the sets. A sample with $m = K = 0$ counts in the numerator and in the denominator. A sample with $0 < 2m < K$ counts in neither and only connects the two.

In both cases $S_2 = -\ln$ of the ratio, whatever $w$ is.

**Inserting and removing a pair.** Write $r_{p,j}^{(a)}$ for the beads, with $j = 1$ the swap slice, and draw $l$ uniformly from $2, \dots, l_{\max}$, with $l_{\max}$ the number of links from the swap slice to slice $M$ ($l = 1$ if there is only one). With probability $1/2$ each, insert or remove one pair and redraw the beads $2, \dots, l$ of both its particles. Let $U_a$ be the particles of replica $a$ that may be swapped and are not, and let
$$\omega_{pq} = \frac{\rho_0(r_{q,1}^{(2)}, r_{p,l+1}^{(1)}; l\tau)\, \rho_0(r_{p,1}^{(1)}, r_{q,l+1}^{(2)}; l\tau)}{\rho_0(r_{p,1}^{(1)}, r_{p,l+1}^{(1)}; l\tau)\, \rho_0(r_{q,1}^{(2)}, r_{q,l+1}^{(2)}; l\tau)}$$
be the ratio of the free propagators of the swapped and the unswapped windows. It decays with the distance of the two particles, and depends on no bead that is redrawn.

- *Insertion*, $\phi \to \phi^+ = \phi \cup \{(p, q)\}$: draw $p$ uniformly from $U_1$, then $q$ from $U_2$ with probability $\omega_{pq} / \Omega_p$, $\Omega_p = \sum_{q' \in U_2} \omega_{pq'}$. Draw the beads of $p$ from the free bridge from $r_{q,1}^{(2)}$ to $r_{p,l+1}^{(1)}$ and those of $q$ from the one from $r_{p,1}^{(1)}$ to $r_{q,l+1}^{(2)}$.
- *Removal*, $\phi^+ \to \phi$: draw one of the $m + 1$ pairs of $\phi^+$ uniformly, and the beads from the free bridges between the ends in the own replica of each particle.

The density of a bridge is the product of its $l$ links over the free propagator of its ends. In the ratio of the weights the links of the new windows cancel against the proposal, those of the old ones against the reverse proposal, and the four propagators of the ends leave $\omega_{pq}$, which cancels the choice of $q$. With $\Delta S$ the change of the remaining action (potential, pair and force terms, of both replicas and of the swap), detailed balance holds with
$$A(\phi \to \phi^+) = \min\!\left(1, X\right), \qquad A(\phi^+ \to \phi) = \min\!\left(1, X^{-1}\right), \qquad X = \frac{w(m + 1, K)}{w(m, K)}\, \frac{|U_1|\, \Omega_p}{m + 1}\, e^{-\Delta S},$$
where $\Delta S$ is that of the insertion, and $U_1$, $U_2$ and $\Omega_p$ are those of the smaller bijection $\phi$ in both directions: for a removal they include the pair $(p, q)$ itself, whose beads on the swap slice do not move. $K$ does not change either. An insertion with $m = m_{\max}$ or with $U_1$ or $U_2$ empty, and a removal with $m = 0$, leave the state as it is, so that the probability $1/2$ of each direction cancels. The acceptance without bridges, $l = 1$, falls as $(\tau / \beta)^{d/2}$, and that of a window of fixed $l\tau$ does not depend on $\tau$.

**Moves of the worldlines.** A move of replica $a$ keeps $\phi$. Its proposal is accepted with the ratio of its own system times
$$e^{\Delta_{\mathrm{new}}(\phi) - \Delta_{\mathrm{old}}(\phi)}\, \frac{w(m, K_{\mathrm{new}})}{w(m, K_{\mathrm{old}})},$$
decided by one Metropolis test on the whole product, and rejected when it takes a swapped particle out of $A$ at the swap slice. A move that decides in several steps on the action of its own replica does not satisfy this rule, hence `EventChainDisplace`, `MultiTryDisplace` and `DelayedAcceptance` are refused. A particle that is not swapped may cross the boundary at every $m$, which changes $K$. The number $n_A$ thus changes without a return to $m = 0$: one unswapped particle enters in each replica and the two are then swapped.

`Reshape` windows across the swapped link of a swapped particle bridge between the neighbours in its own replica and are mostly rejected when the replicas separate. The beads next to that link are redrawn by removing the pair and inserting it again.

**Choice of $w$.** The tuning aims at a share $f_m$ of the time for every $m$, equal for every $K \ge 2m$ at fixed $m$. Shares that favour the samples that count, $K = 2m$, make the passages between different $m$ rarer. The shares $f_m$ follow from the flow through $m$. With $c_m$ the part of the numerator from samples with $m$ pairs, a part $C_m = \sum_{m' \ge m} c_{m'}$ of it is reached only through $m$. For a chain that diffuses slowly through the states $s$ at the time shares $f_s$, the variance of the ratio after a given time is $\propto \sum_e J_e^2 / (\kappa_e f_s)$, summed over the edges $e$ between neighbouring states, with $J_e$ the flow through the edge and $\kappa_e$ its rate per visit of $s$. At fixed $\sum_s f_s$ it is smallest for
$$f_s \propto \Big[\sum_{e \ni s} J_e^2 / \kappa_e\Big]^{1/2},$$
which is proportional to $C_m$ at equal rates. Half-way through the tuning the $c_m$ are read from the weights tuned to equal $f_m$, and then $f_m \propto \max(C_m, 0.05)$. The floor keeps every $w(m, K)$ positive, so that no $m$ is cut off and the estimate stays exact. For `ParticlePartition(n)` only $m = n$ counts, every $C_m = 1$ and the shares stay equal. Every step raises all $\ln w$ by their share and lowers that of the visited $(m, K)$, by amounts that decrease as the inverse of the number of steps. The dependence on $K$ is needed for every $m$. At a weight of $m$ alone, a sample with $m$ swapped pairs rarely has all other particles outside the region. With the distribution of $K$ of two independent replicas, the samples miss the smaller $n_A$ that carry the numerator, by a factor of up to $10^4$ in the variance for half a periodic box of $16$ ideal bosons. The same holds at $m = 0$: the sample $m = K = 0$ has the share $p_0^2 / \mathrm{Tr}(\hat\rho_A^2)$ of the numerator, $p_0$ being the probability of an empty region, but two independent replicas show it with probability $p_0^2$ only.

**Error and convergence.** Numerator and denominator are sums over the same samples, bounded by the smallest $w$, so $S_2$ has finite variance at any $\tau$, and its error is that of the jackknife over blocks of the pair of sums. The jackknife cannot see what was never sampled. Let $c_m$ be the part of the numerator from samples with $m$ pairs, $\sum_m c_m = 1$, and $v_m$ the number of times such a sample was reached anew from $m = 0$, or for $m = 0$ from $K > 0$. The beads, $K$ and the permutations persist over a return to $m = 0$, so $(\sum_m c_m^2 / v_m)^{-1}$ is an upper estimate of the number of independent passages and is not used for the error. The estimate is marked as converged only if this number is large enough and the relative error of the purity is at least $0.7$ of its inverse square root, which as the number is an upper estimate is a lower bound of the error, while the jackknife error over $32$ to $63$ blocks scatters by $13$ to $9$ %, a third of the distance to $0.7$, if every $m$ from $0$ to the largest one seen has contributed, and if the largest has a share below the error of $S_2$ or is $m_{\max}$. At the lower end there is nothing beyond $m = 0$. The denominator is a sum over $K$ at the free weights $w(0, K)$ and can miss a part in the same way: a chain held at small $K$ gives an $S_2$ that is too low. Its terms must be seen for every $K$ between the smallest and the largest one seen, and each of these ends has a share below the error or is $K = 0$ or $K = 2N$.

**Cost.** The number of $(m, K)$ grows as the square of the particle number, and the time to diffuse through them faster still, so the method serves subsystems of few tens of particles.

### 58.4 Exact finite-$M$ analytical references

1. **Interacting 2-body 1D harmonic oscillator on `OpenTime` (`ParticlePartition(1)`):**
   With `HarmonicTrap(k)`, `HarmonicInteraction(κ)`, and `GaussianTrial(α)` at odd $M = 2P + 1$, normal coordinates $u = (x_1 + x_2)/\sqrt{2}$ (stiffness $k$) and $v = (x_1 - x_2)/\sqrt{2}$ (stiffness $k + 2\kappa$) decouple into two independent Gaussian chains with middle-slice variances $\sigma_u^2 = \Sigma_{j_{\mathrm{mid}}, j_{\mathrm{mid}}}(k)$ and $\sigma_v^2 = \Sigma_{j_{\mathrm{mid}}, j_{\mathrm{mid}}}(k + 2\kappa)$ from §54.4. The projected wavefunction $\Psi(x_1, x_2) \propto \exp(-u^2 / (4\sigma_u^2) - v^2 / (4\sigma_v^2))$ yields exact finite-$M$ purity and entropy
   $$\mathrm{Tr}(\rho_1^2) = \frac{2 \sigma_u \sigma_v}{\sigma_u^2 + \sigma_v^2}, \qquad S_2(1) = \ln\!\left(\frac{\sigma_u^2 + \sigma_v^2}{2 \sigma_u \sigma_v}\right).$$
2. **Finite-temperature 1D harmonic oscillator on `PeriodicTime` (`Primitive()`):**
   At fixed step $\tau = \beta / M$ and $\tilde\omega \tau = 2\,\mathrm{asinh}(\omega\tau / 2)$ ($\omega = \sqrt{2\lambda k}$), the exact $r M$-step single-particle trace is $Z_1^{(r)}(\tau) = [2\sinh(r M \tilde\omega\tau / 2)]^{-1}$. For $N = 1$, $S_2(\mathrm{all}, \beta; M) = -\ln\tanh(M \tilde\omega \tau / 2)$. For $N = 2$ indistinguishable bosons, $Z_2(\beta) = \frac{1}{2}((Z_1^{(1)})^2 + Z_1^{(2)})$, $Z_2(2\beta) = \frac{1}{2}((Z_1^{(2)})^2 + Z_1^{(4)})$, and
   $$\mathrm{Tr}(\rho_1^2) = \frac{(Z_1^{(1)})^2 Z_1^{(2)} + 2 Z_1^{(1)} Z_1^{(3)} + Z_1^{(4)}}{4 Z_2(\beta)^2}.$$
3. **Ideal bosons in a symmetric 1D spatial partition (`OpenTime`, $A = \{x \ge 0\}$):**
   By reflection symmetry $\Psi_P(-x) = \Psi_P(x)$ at every finite odd $M$, single-particle occupancy is $p_A = 1/2$ exactly. Each number sector $n_A$ is rank-1, giving $\mathrm{Tr}(\rho_A^2) = \sum_{n_A=0}^N \binom{N}{n_A}^2 2^{-2N}$: for $N = 1$, $\mathrm{Tr}(\rho_A^2) = 1/2$ ($S_2 = \ln 2$); for $N = 2$, $\mathrm{Tr}(\rho_A^2) = 3/8$ ($S_2 = \ln(8/3)$).
4. **Grand canonical ideal bosons in a spatial partition (`PeriodicTime`):**
   The state is Gaussian in the field operators, with one-body density matrix $C = zK(1 - zK)^{-1}$, $z = e^{\beta\mu}$ and $K = G_\tau^M$ the one-particle propagator of $M$ steps. Its restriction $C_A$ to the region gives $\mathrm{Tr}(\rho_A^2) = 1 / \det(1 + 2 C_A)$. The replicas may hold different particle numbers $N_1 \ne N_2$: the swap needs only equal counts in $A$ and leaves $N_1$ and $N_2$, and so the factors $e^{\beta\mu N}$, unchanged.
5. **Two interacting bosons on `PeriodicTime` (`HarmonicTrap(k)`, `HarmonicInteraction(κ)`):**
   Slice $j$ has the weight $\exp(-\frac{1}{2} x^T S_j x)$ with $S_j = \tau c_j K + 2 d_j \tau^3 \lambda K^2$ and $K = \begin{pmatrix} k + \kappa & -\kappa \\ -\kappa & k + \kappa \end{pmatrix}$ under every action. The two-replica weight at permutations $(\pi_1, \pi_2)$ is a Gaussian of precision matrix $A_{\pi_1 \pi_2}$ over all $4M$ coordinates, whose start of link $1 \to 2$ carries half of $S_1$ and, in the swapped sector, the coordinates of the partner, so that
   $$\mathrm{Tr}(\rho_1^2) = \frac{\sum_{\pi_1 \pi_2} (\det A^{\mathrm{sw}}_{\pi_1 \pi_2})^{-1/2}}{\sum_{\pi_1 \pi_2} (\det A_{\pi_1 \pi_2})^{-1/2}}.$$
   For $A = \{x \ge 0\}$ the two-particle density matrix is the product of the $M$ transfer matrices on a grid, extrapolated in the squared spacing.
6. **$N$ ideal bosons on `PeriodicTime`:**
   With $z_r = Z_1^{(r)}$ and $Z_m = \frac{1}{m} \sum_{l=1}^{m} z_l Z_{m-l}$, the state of $n$ of the particles is proportional to $\sum_{k_1 \dots k_n \ge 1} Z_{N - \sum_i k_i}\, \hat G^{k_1 M} \otimes \dots \otimes \hat G^{k_n M}$, symmetrised. A cycle of its square that joins the powers $k_i$ and $k'_i$ contributes $z_{\sum_i (k_i + k'_i)}$. For $A = \{x \ge 0\}$, with fugacities $\zeta_1, \zeta_2$ of the two replicas, $K = \zeta_1 \hat G^M \oplus \zeta_2 \hat G^M$ and $W$ the exchange of the replicas on $A$, $Z_N^2\, \mathrm{Tr}(\rho_A^2)$ is the coefficient of $\zeta_1^N \zeta_2^N$ of $1 / \det(1 - K W)$.
