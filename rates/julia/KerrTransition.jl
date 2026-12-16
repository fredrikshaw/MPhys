# Single-line Kerr calculation for the local Axion_SR checkout.
# From MPhys, run julia +1.10 rates/julia/KerrTransition.jl 5,4,4 3,2,2 0.36 0.69
# The arguments are upper state, lower state, instantaneous alpha and spin.
# Outputs use G = c = M = 1 and unit occupations. Only flux to infinity is included.

import Pkg
using Printf

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const NUMERICS = joinpath(ROOT, "external", "Axion_SR", "src", "Numerics")
Pkg.activate(joinpath(ROOT, "julia", "figure5", "julia_env"); io=devnull)
include(joinpath(NUMERICS, "teukolsky.jl"))
include(joinpath(NUMERICS, "kerr_modes.jl"))
include(joinpath(NUMERICS, "gw_kerr.jl"))
include(joinpath(NUMERICS, "gw_rates.jl"))

function parse_level(text)
    values = parse.(Int, split(text, ','))
    length(values) == 3 || error("Use n,l,m for each level")
    n, l, m = values
    n > l >= abs(m) || error("Require n > l >= |m|")
    return (n, l, m)
end

function bound_mode(level, alpha, spin)
    if alpha < 0.5
        return kerr_mode(level..., alpha, spin)
    end
    # Follow the overtone from weak binding. The leading binding shift
    # in M omega is proportional to alpha^3. Only normalise the final mode.
    previous = 0.35
    mode, residual = kerr_mode(level..., previous, spin; normalize=false)
    abs(residual) < 1e-6 || error("Initial mode failed for $level")
    steps = ceil(Int, (alpha - previous) / 0.025)
    for current in range(previous, alpha; length=steps + 1)[2:end]
        seed = current + (mode.ω - previous) * (current / previous)^3
        mode, residual = kerr_mode(level..., current, spin; ω0=seed, normalize=current == alpha)
        abs(residual) < 1e-6 || error("Mode failed for $level at alpha = $current")
        previous = current
    end
    return mode, residual
end

function transition(upper, lower, alpha, spin; kwargs...)
    alpha > 0 && isfinite(alpha) || error("Expected positive, finite alpha")
    abs(spin) < 1 || error("Expected |spin| < 1")
    upper != lower || error("A transition requires two different levels")
    excited, residual_e = bound_mode(upper, alpha, spin)
    ground, residual_g = bound_mode(lower, alpha, spin)
    residual = max(abs(residual_e), abs(residual_g))
    isfinite(residual) && residual < 1e-6 || error("Check the Leaver roots, residual = $residual")
    real(excited.ω) > real(ground.ω) || error("Supply the higher-frequency mode first")
    rate, power, modes, omega, m = gw_kerr_rate(excited, ground, :tr; kwargs...)
    isfinite(rate) && rate > 0 || error("Check the frequency, quadrature and angular cutoff")
    delta = omega / alpha
    nr_channels = gw_transition_channels(upper, lower)
    nr_matched = gw_transition_rate(nr_channels, alpha, delta)
    # Hydrogenic mass quadrupole with the leading energy splitting, for comparison.
    quad = filter(c -> c[1] == 2 && c[2] == :mass, nr_channels)
    delta_hyd = alpha^2 / 2 * (1 / lower[1]^2 - 1 / upper[1]^2)
    nr_quad = delta_hyd > 0 ? gw_transition_rate(quad, alpha, delta_hyd) : 0.0
    return (; upper, lower, alpha, spin, rate, power, omega, m, delta, modes,
            nr_matched, nr_quad, delta_hyd, residual)
end

function main(args)
    if isempty(args)
        args = ["5,4,4", "3,2,2", "0.36", "0.69"]
    end
    length(args) == 4 || error("Usage: KerrTransition.jl n1,l1,m1 n2,l2,m2 alpha spin")
    t = transition(parse_level(args[1]), parse_level(args[2]),
                   parse(Float64, args[3]), parse(Float64, args[4]))
    println(t.upper, " -> ", t.lower, "   alpha = ", t.alpha, "   spin = ", t.spin)
    @printf("Max absolute mode residual = %.4e\n", t.residual)
    @printf("M omega_GW = %.12g, m_GW = %d, omega_GW / mu = %.12g\n", t.omega, t.m, t.delta)
    @printf("P_infinity = %.12g, dimensionless Kerr rate = %.12g\n", t.power, t.rate)
    if t.nr_quad > 0
        @printf("Leading quadrupole rate = %.12g, Kerr / quadrupole = %.8g\n",
                t.nr_quad, t.rate / t.nr_quad)
    end
    if t.nr_matched > 0
        @printf("Kerr / NR multipoles at the same Kerr frequency = %.8g\n", t.rate / t.nr_matched)
    end
    for L in sort(collect(keys(t.modes)))
        @printf("L = %d   fraction of power = %.8g\n", L, t.modes[L] / t.power)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
