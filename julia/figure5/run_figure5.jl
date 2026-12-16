# Figure 5-style evolution using the CURRENT Axion_SR solver.
# Start with one coupling: julia run_figure5.jl 1e16
# Run the four panels:     julia run_figure5.jl 1e18 1e16 1e14 1e12
#
# This is a baseline for comparison, not a verified pixel-for-pixel reproduction
# of the 2025 paper. The repository has since changed, including its GW model.
using Pkg
Pkg.activate(joinpath(@__DIR__, "julia_env"))
using DelimitedFiles, TOML

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const REPO = joinpath(ROOT, "external", "Axion_SR")
const TABLES = joinpath(ROOT, "rates_data", "julia", "figure5")
ENV["MPHYS_FIGURE5_RATES"] = TABLES
const REQUIRED_MODES = ("211", "322", "411", "422", "433")
for mode in REQUIRED_MODES
    for name in ("Imag_zeroC_$(mode).dat", "Imag_ergC_pos_$(mode).npz", "Imag_ergC_neg_$(mode).npz")
        isfile(joinpath(TABLES, name)) ||
            error("Missing $(name). First run: python3 rates/julia/prepare_figure5.py")
    end
end
include(joinpath(REPO, "src", "super_rad.jl"))

# Physical inputs from the caption of Figure 5.
const MU_EV = 2e-12
const MASS_SOLAR = 22.2
const SPIN = 0.99
const START_YEARS = 1e-3
const END_YEARS = 1e7
const OUTPUT_ROOT = joinpath(get(ENV, "MPHYS_RUNS_DIR", joinpath(ROOT, "runs")), "julia", "figure5", "output_1e-3_to_1e7")
const ALPHA = GNew * MASS_SOLAR * MU_EV

function run_panel(fa, nmax)
    # Match the two/five displayed levels explicitly. Nmax alone in the current
    # repository also adds other levels and truncation modes above Nmax.
    selected = nmax == 3 ? Set([(2, 1, 1), (3, 2, 2)]) :
        Set([(2, 1, 1), (3, 2, 2), (4, 1, 1), (4, 2, 2), (4, 3, 3)])
    keep(n, l, m) = (n, l, m) in selected
    println("\nStarting fa=$(fa) GeV, Nmax=$(nmax), alpha=$(ALPHA)")
    flush(stdout)
    times, populations, modes, spin, mass = solve_system(
        MU_EV, fa, SPIN, MASS_SOLAR, END_YEARS;
        Nmax=nmax, non_rel=true, return_all_info=true,
        keep_levels=keep, track_alpha=false, self_grav=false, f_edd=0.0,
        gw_model=:nonrel, n_times=5000, save_t_min=START_YEARS, debug=true,
        solver=:trbdf2, analytic_jac=true,
        impose_low_cut=1e-100, eq_threshold=1e-100,
        save_factor=2.0, timescale_saves=false,
    )
    isempty(times) && error("Solver returned no data")
    # Do not silently pass a prematurely terminated integration to the plotter.
    isapprox(times[end], END_YEARS; rtol=1e-10) ||
        error("Incomplete run: stopped at $(times[end]) rather than $(END_YEARS) years")
    all(isfinite, spin) && all(isfinite, mass) || error("Non-finite spin/mass")
    for (i, population) in enumerate(populations)
        bad = findall(x -> !isfinite(x) || x <= 0, population)
        isempty(bad) || error("Invalid saved occupation in mode $(modes[i]): $(length(bad)) points, " *
            "range=$(extrema(population)), first at t=$(times[first(bad)]), " *
            "value=$(population[first(bad)])")
    end
    labels = ["epsilon_$(md[1])$(md[2])$(md[3])" for md in modes]
    length(labels) == length(selected) || error("Unexpected basis returned")
    data = hcat(times, spin, mass, populations...)
    directory = joinpath(OUTPUT_ROOT, "fa_$(fa)", "Nmax_$(nmax)")
    mkpath(directory)
    open(joinpath(directory, "trajectory.csv"), "w") do io
        println(io, join(vcat(["time_years", "spin", "mass_solar"], labels), ","))
        writedlm(io, data, ',')
    end
    commit = try
        readchomp(`git -C $REPO rev-parse HEAD`)
    catch
        "unknown"
    end
    open(joinpath(directory, "parameters.toml"), "w") do io
        TOML.print(io, Dict(
            "mu_eV" => MU_EV, "M0_solar" => MASS_SOLAR, "spin0" => SPIN,
            "fa_GeV" => fa, "alpha0" => ALPHA, "end_years" => END_YEARS,
            "save_start_years" => START_YEARS,
            "Nmax" => nmax, "non_rel" => true, "track_alpha" => false,
            "solver" => "trbdf2", "analytic_jac" => true,
            "repository_modified" => !success(`git -C $REPO diff --quiet`),
            "self_grav" => false, "f_edd" => 0.0, "gw_model" => "nonrel",
            "basis" => labels, "normalization" => "epsilon=N/(G*M0^2), hbar=c=1",
            "repository_commit" => commit, "julia_version" => string(VERSION),
            "status" => "completed; not yet validated against paper curves",
        ))
    end
    println("Saved: $(directory)")
    flush(stdout)
end

fas = isempty(ARGS) ? [1e16] : parse.(Float64, ARGS)
all(fa -> isfinite(fa) && fa > 0, fas) || error("f_a must be positive and finite")
for fa in fas, nmax in (3, 4)
    run_panel(fa, nmax)
end
