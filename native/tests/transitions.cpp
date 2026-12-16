// Small, standalone C++17 checks. No SUNDIALS installation is needed.
#include <algorithm>
#include <cassert>
#include <sstream>
#include "../common/transitions.hpp"

constexpr int N=3;
using State=std::array<double, N+2>;
#include "../common/burst_monitor.hpp"

int main() {
    // Index order deliberately differs from energy order: 322, 211, 544.
    const int n[N]={3,2,5}, m[N]={2,1,4};
    std::vector<std::array<int,2>> pairs;
    std::vector<std::vector<double>> polys;
    std::istringstream source("2 0  0 1  0 0 0 0 0 0  2 0 3 0");
    read_gw_table(source, n, 2, 1, pairs, polys);
    const double pop[N]={3,5,7};
    double f[N+2]{}, jac[N][N]{};
    add_transitions(pairs, [&](int p){return polys[N+p][0];}, pop, f,
                    [&](int i,int j,double v){jac[i][j]+=v;});
    // 544 -> 322 has flux 42 and 322 -> 211 has flux 45.
    assert(f[0]*pop[0]==-3 && f[1]*pop[1]==45 && f[2]*pop[2]==-42);
    assert(f[N]==0 && f[N+1]==0);
    assert(jac[2][0]==-6 && jac[0][2]==14 && jac[0][1]==-15 && jac[1][0]==9);
    double number=0, angular=0;
    for (int i=0; i<N; ++i) {
        number+=f[i]*pop[i];
        angular+=m[i]*f[i]*pop[i];
    }
    assert(number==0 && angular==-(2*42+45));

    for (const char* input : {"2 0 2 0", "0 1 0 2", "2 -1 0 1", "3 0 0 1", "2 0 0 1"}) {
        // Duplicate, upward, out-of-range, missing coefficients, respectively.
        bool rejected=false;
        std::istringstream bad(input);
        try { read_gw_table(bad, n, 2, 1, pairs, polys); }
        catch (const std::runtime_error&) { rejected=true; }
        assert(rejected);
    }

    BurstMonitor monitor;
    for (int j=0; j<6; ++j) {
        for (int i=0; i<N; ++i) {
            Rebound event{i, 100.+j, 100.1+j, 100.2+j, 20., 0., 19., .69};
            monitor.record(event,j,1000.);
            assert(monitor.repeated(i,1000.)==(j==5));
            assert(!monitor.repeated(i,106.));
        }
    }
    monitor.record({0, 110., 110.1, 110.2, 20., 0., 19., .69}, 6., 1000.);
    assert(!monitor.repeated(0,1000.));
}
