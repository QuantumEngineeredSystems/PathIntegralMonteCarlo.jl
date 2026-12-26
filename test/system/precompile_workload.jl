# The precompile workload runs as a script of public calls. The workspace precompiles the package
# without it (`precompile_workload = false` in the preferences of Project.toml), so this file is what
# keeps it running.
using PathIntegralMonteCarlo, Test

@testset "The precompile workload runs" begin
    @test include(joinpath(pkgdir(PathIntegralMonteCarlo), "src", "precompile_workload.jl")) === nothing
end
