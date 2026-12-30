using PathIntegralMonteCarlo, ExplicitImports, Test

@testset "ExplicitImports" begin
    # @enumx generates the Sector, CutoffMode, Parameter.Kind, CellPath, QueryKind, OpenCloseUpdate, WormStep, Centre, StatelessSampleKind, SpectralKernel, CovarianceMode, AlphaSelection and TrialBoundary submodules, which have no source to analyse.
    generated = (; allow_unanalyzable = (PathIntegralMonteCarlo.Sector, PathIntegralMonteCarlo.CutoffMode, PathIntegralMonteCarlo.Parameter.Kind, PathIntegralMonteCarlo.CellPath, PathIntegralMonteCarlo.QueryKind, PathIntegralMonteCarlo.OpenCloseUpdate, PathIntegralMonteCarlo.WormStep, PathIntegralMonteCarlo.Centre, PathIntegralMonteCarlo.StatelessSampleKind, PathIntegralMonteCarlo.SpectralKernel, PathIntegralMonteCarlo.CovarianceMode, PathIntegralMonteCarlo.AlphaSelection, PathIntegralMonteCarlo.TrialBoundary))
    test_explicit_imports(PathIntegralMonteCarlo; no_implicit_imports = generated, no_stale_explicit_imports = generated)
end
