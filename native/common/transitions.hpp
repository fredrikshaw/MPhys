#pragma once

#include <array>
#include <cmath>
#include <istream>
#include <stdexcept>
#include <vector>

// The table lists one downward edge per emitting pair. A single coefficient
// already includes all retained radiative multipoles for that pair.
template <std::size_t Count>
void read_gw_table(std::istream& in, const int (&n)[Count], int nt, int degree,
                   std::vector<std::array<int, 2>>& pairs,
                   std::vector<std::vector<double>>& polys) {
    const int size = static_cast<int>(Count);
    if (nt < 1 || nt > size*(size-1)/2 || degree < 1 || degree > 64)
        throw std::runtime_error("invalid GW table dimensions");
    bool seen[Count][Count]{};
    pairs.resize(nt);
    for (auto& pair : pairs) {
        auto& [i, j] = pair;
        if (!(in >> i >> j) || i < 0 || i >= size || j < 0 || j >= size ||
            n[i] <= n[j] || seen[i][j])
            throw std::runtime_error("invalid or duplicate downward GW transition");
        seen[i][j] = true;
    }
    polys.assign(size+nt, std::vector<double>(degree+1));
    for (auto& series : polys)
        for (double& v : series)
            if (!(in >> v) || !std::isfinite(v))
                throw std::runtime_error("invalid GW coefficients");
}

// For a transition i -> j the occupation flux is C_ij eps_i eps_j.
// The ODE variables are log eps, hence the two derivatives -C eps_j,
// +C eps_i. The GW carries energy E_i-E_j and angular momentum m_i-m_j
// from the cloud. No direct BH mass or spin source belongs in this term.
template <class Rate, class Increment>
inline void add_transitions(const std::vector<std::array<int, 2>>& pairs,
                            Rate rate, const double* pop, double* f, Increment add) {
    for (std::size_t p=0; p<pairs.size(); ++p) {
        auto [i, j] = pairs[p];
        double c = rate(p), vi = c*pop[i], vj = c*pop[j];
        f[i] -= vj;
        f[j] += vi;
        add(i, j, -vj);
        add(j, i, vi);
    }
}
