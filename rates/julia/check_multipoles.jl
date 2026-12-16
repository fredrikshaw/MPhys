# Independent numerical check against the pinned Axion_SR package.
# Prepare the checkout and environment as described in julia/figure5/README.md.
# From the MPhys root run julia rates/julia/check_multipoles.jl
import Pkg
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
Pkg.activate(joinpath(ROOT, "julia", "figure5", "julia_env"); io=devnull)
include(joinpath(ROOT, "external", "Axion_SR", "src", "Numerics", "gw_rates.jl"))

function check_multipoles()
    path = joinpath(ROOT, "rates_data", "gw", "transitions_n8.csv")
    worst = 0.0
    count = 0
    for line in Iterators.drop(eachline(path), 1)
        fields = split(line, ',')
        a = Tuple(parse.(Int, split(fields[1], "")))
        b = Tuple(parse.(Int, split(fields[2], "")))
        k = (1/b[1]^2 - 1/a[1]^2)/2
        channels = gw_transition_channels(a,b)
        for (i, (L, kind)) in enumerate(((2, :mass), (2, :current), (3, :mass)))
            c = parse(Float64, fields[4+i])
            terms = [K for (l, t, K) in channels if l == L && t == kind]
            reference = sum(terms; init=0.0) * k^(2*L+2)
            isapprox(c, reference; rtol=1e-10, atol=1e-32) ||
                error("Mismatch for $a to $b, $kind $L, Python $c, Julia $reference")
            if c > 0
                count += 1
                worst = max(worst, abs(reference/c-1))
            end
        end
    end
    println("$count nonzero coefficients checked. Maximum relative difference $worst")
end

check_multipoles()
