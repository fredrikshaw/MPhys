# Instantiate the pinned versions used by the Figure 5 solver.
using Pkg
Pkg.activate(joinpath(@__DIR__, "julia_env"))
Pkg.instantiate()
