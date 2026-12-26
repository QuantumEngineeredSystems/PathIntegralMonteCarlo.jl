using PathIntegralMonteCarlo, ExplicitImports, Test

@testset "ExplicitImports" begin
    # @enumx generates the Sector, CutoffMode, Parameter, CellPath, QueryKind, OpenCloseUpdate, WormStep and Centre submodules, which have no source to analyse.
    generated = (; allow_unanalyzable = (PathIntegralMonteCarlo.Sector, PathIntegralMonteCarlo.CutoffMode, PathIntegralMonteCarlo.Parameter, PathIntegralMonteCarlo.CellPath, PathIntegralMonteCarlo.QueryKind, PathIntegralMonteCarlo.OpenCloseUpdate, PathIntegralMonteCarlo.WormStep, PathIntegralMonteCarlo.Centre))
    test_explicit_imports(PathIntegralMonteCarlo; no_implicit_imports = generated, no_stale_explicit_imports = generated)
end
