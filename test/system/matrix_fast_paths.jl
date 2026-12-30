# Level (ii) of the composition matrix (docs/architecture/decisions/0142-composition-matrix.md): where a fast path is requested, a public
# counter shows that it ran. The cell list of the interactions of finite range is pinned (`CellPath.Cells`): the near
# lists and the partners of the moves are answered by the cells and never by the scan, and the pair histogram too under the
# primitive action. An interaction with no finite range builds no cell list, so the scan answers every query; a row
# below states why, and a row whose system now builds its cells fails.
include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))
using PathIntegralMonteCarlo: CellPath, query_paths, reset_query_paths!, cells_ready

# Interactions whose cell list is expected, with the box that holds at least four cells of their range.
const CELL_BOX = Dict(
    "ContactInteraction" => 10.0, "PairPotentialInteraction (Aziz)" => 14.0, "PairPotentialInteraction (Aziz, tail)" => 14.0,
    "PairPotentialInteraction (HardCore)" => 12.0, "AnisotropicPairInteraction (2D)" => 12.0, "AnisotropicPairInteraction (3D)" => 12.0,
)

# The interactions that answer by the scan, with the reason.
const SCAN_ONLY = Dict(
    "NoInteraction" => debt(325, "item 3: a search cutoff separate from the range opens the cells of an ideal gas"),
    "PrimitivePairInteraction (Aziz)" => debt(325, "item 3: the bead terms give the primitive pair interaction an infinite range"),
    "PrimitivePairInteraction (Tabulated)" => debt(325, "item 3: the bead terms give the primitive pair interaction an infinite range"),
    "InteractionSum (contact + tabulated)" => debt(325, "item 3: a sum takes the largest range of its terms, here the infinite one of its primitive pair term"),
    "HarmonicInteraction" => physical("the interaction has no range"),
    "ScaledInteraction" => physical("the scaled harmonic interaction has no range"),
    "LiebLinigerInteraction" => physical("the interaction has no range"),
    "HardRodInteraction" => physical("the exact rod propagator has no range"),
    "InverseSquareInteraction" => physical("the interaction has no range"),
    "EwaldCoulombInteraction" => physical("a long-range sum has no range"),
    "EwaldDipolarInteraction" => physical("a long-range sum has no range"),
    "EwaldDipolarInteraction (rcore 0)" => physical("a long-range sum has no range"),
    "InteractionSum (Ewald Coulomb + harmonic)" => physical("a long-range sum has no range"),
)

function paths_of(I, A; L, N)
    s = system(merge(I, (; L)), A, ENSEMBLES[1], "NoPotential"; N, cell_path = CellPath.Cells, seed = 3)
    moves = (Displace(0.5), Permute(3))
    thermalise!(s, moves; steps = 40)
    reset_query_paths!(s)
    thermalise!(s, moves; steps = 40)
    q = query_paths(s)
    g = PairDistance(s; nbins = 8, rmax = 1.0)
    measure!(s, moves, (g,); steps = 20, every = 2)
    return s, q, query_paths(s)
end

@testset "matrix fast paths" begin
    @test Set(keys(CELL_BOX)) ∪ Set(keys(SCAN_ONLY)) == Set(I.name for I in INTERACTIONS)
    for I in INTERACTIONS
        if haskey(CELL_BOX, I.name)
            # the contact table, whose action-dependent paths differ, under two actions; the others under the primitive action
            for A in (I.name == "ContactInteraction" ? ACTIONS[1:2] : ACTIONS[1:1])
                s, q, qm = paths_of(I, A; L = CELL_BOX[I.name], N = 24)
                @test cells_ready(s)
                @test q.near.cells > 0 && q.near.scan == 0
                @test q.partner.cells > 0 && q.partner.scan == 0
                # the cell path of the pair histogram runs only under the primitive action (#325, item 3)
                A.name == "Primitive" ? @test(qm.pairs.cells > 0 && qm.pairs.scan == 0) : @test(qm.pairs.cells == 0 && qm.pairs.scan > 0)
            end
        else
            # no cell list is built, so the scan answers every query; a sweep would show only that. The system is that of the
            # first action the package builds it under (the coreless dipoles refuse `Primitive`, a row of `DECLARED_MOVES`)
            row = SCAN_ONLY[I.name]
            A = first(A for A in ACTIONS if declared_row(DECLARED_MOVES, (I.name, "NoPotential", A.name, ENSEMBLES[1].name, "*")) === nothing)
            s = system(I, A, ENSEMBLES[1], "NoPotential"; N = 6, cell = Box(Periodic(I.L); dim = I.dim), cell_path = CellPath.Cells, seed = 3)
            @test !cells_ready(s)
            @test row.kind == :physical || row.issue > 0
        end
    end
end
