include(joinpath(@__DIR__, "..", "helpers", "matrix.jl"))
@testset "probe" begin
    t = @elapsed global res = test_move_cells(("NoInteraction", "HarmonicInteraction"))
    @info "time" t res.stepped length(move_design())
end
