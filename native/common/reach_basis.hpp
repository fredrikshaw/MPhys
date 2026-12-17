#pragma once
#include "transitions.hpp"
#include "spectrum.hpp"
#include <cstdlib>
#include <string>

// The input bundle always keeps its original order. Project the physical
// basis before allocating the ODE and computing transition phase factors.
constexpr int table_levels = 32;
#ifdef PBH_SR_REDUCED
constexpr int reach_levels(bool interacting) { return interacting ? 29 : 20; }
#else
constexpr int reach_levels(bool) { return table_levels; }
#endif

inline bool omit_level(int n, int l, int m, bool interacting) {
    if (l == 1 && m == 1 && n >= 6 && n <= 8) return true;
    if (interacting) return false;
    if (n > 8) return true;
    return m == l && ((l == 1 && n == 5) || (l == 2 && n == 8) ||
                      (l == 3 && (n == 6 || n == 7)) || (l == 4 && n == 8));
}

using LevelMap = std::array<int,table_levels>;

template<bool Interacting, class Rates>
LevelMap read_basis(std::istream& in, Rates& r) {
    constexpr int count = reach_levels(Interacting);
    if (const char *expected=std::getenv("PBH_EXPECT_LEVELS")) {
        if (std::to_string(count) != expected)
            throw std::runtime_error("Unexpected solver basis. Check the PBH_SR_REDUCED build option.");
    }
    LevelMap map{};
    ScalarSpectrum<table_levels> raw;
    int next=0;
    for (int i=0;i<table_levels;++i) {
        double sr;
        if (!(in >> raw.n[i] >> raw.l[i] >> raw.m[i] >> sr))
            throw std::runtime_error("Incomplete list of levels");
        if (count != table_levels && omit_level(raw.n[i],raw.l[i],raw.m[i],Interacting)) {
            map[i]=-1;
            continue;
        }
        if (next>=count) throw std::runtime_error("Unexpected retained levels");
        map[i]=next;
        r.n[next]=raw.n[i]; r.l[next]=raw.l[i]; r.m[next]=raw.m[i];
        r.sr_c[next]=sr;
        ++next;
    }
    if (next!=count) throw std::runtime_error("Unexpected number of levels");
    std::vector<std::array<int,2>> pairs;
    std::vector<std::vector<double>> coeff;
    read_gw_table(in,raw.n,r.nt,r.degree,pairs,coeff);
    raw.read_spectrum(in,pairs);
    for(int i=0;i<table_levels;++i) if(map[i]>=0) {
        r.c2[map[i]]=raw.c2[i]; r.c4[map[i]]=raw.c4[i];
        r.polys.push_back(std::move(coeff[i]));
    }
    for(int p=0;p<r.nt;++p) {
        const auto [i,j]=pairs[p];
        if (map[i]<0 || map[j]<0) continue;
        r.pairs.push_back({map[i],map[j]});
        r.polys.push_back(std::move(coeff[table_levels+p]));
        r.phase.push_back({raw.phase[p].slope,raw.phase[p].octupole});
    }
    r.nt=static_cast<int>(r.pairs.size());
    return map;
}
