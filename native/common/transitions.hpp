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

// One particle has weight one = 1/(G M0^2) throughout an integration.
// A GW event moves one cloud particle from i to j at rate
// c eps_i (eps_j + one). These are derivatives of log occupations,
// so the spontaneous source for j also contributes a diagonal Jacobian.
// Energy and angular momentum are radiated without a direct horizon term.
template <class Rate, class Increment>
inline void add_transitions(const std::vector<std::array<int, 2>>& pairs,
                            Rate rate, const double* pop, double one, double* f, Increment add) {
    for (std::size_t p=0; p<pairs.size(); ++p) {
        auto [i, j] = pairs[p];
        double c = rate(p);
        if(c<0.){std::swap(i,j);c=-c;}
        const double vi = c*pop[i], vj = c*pop[j];
        const double source = vi*(one/pop[j]);
        f[i] -= c*(pop[j]+one);
        f[j] += vi + source;
        add(i, j, -vj);
        add(j, i, vi + source);
        add(j, j, -source);
    }
}

// For i+j -> k+X the bound daughter k has a spontaneous source when
// X escapes or enters the hole with zero axial angular momentum. The
// signed nonzero-m horizon coefficient is a net classical response and
// does not specify separate forward and inverse quantum source rates.
struct ScatteringFlux {
    double events;
    double dlog_k;  // derivative of events with respect to ln eps_k
};

template<class Increment>
inline ScatteringFlux add_scattering(int i, int j, int k, double c, bool horizon,
                                      int m_out, const double* pop, double one,
                                      double* f, Increment add) {
    const double quantum = (!horizon || m_out==0) ? one : 0.;
    const double final_state = pop[k]+quantum;
    const double vi = -c*pop[j]*final_state, vj = -c*pop[i]*final_state;
    const double base = c*pop[i]*pop[j], source = base*(quantum/pop[k]);
    const double vk = base + source;
    f[i]+=vi; f[j]+=vj; f[k]+=vk;
    // Accumulate per leg, including both losses for i==j. The logarithmic
    // derivatives contain only the stimulated part for the daughter column.
    add(i,j,vi); add(i,k,-c*pop[j]*pop[k]);
    add(j,i,vj); add(j,k,-c*pop[i]*pop[k]);
    add(k,i,vk); add(k,j,vk); add(k,k,-source);
    return {base*final_state, base*pop[k]};
}
