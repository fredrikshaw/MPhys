// Small, standalone C++17 checks. No SUNDIALS installation is needed.
#include <algorithm>
#include <cassert>
#include <sstream>
#include "../common/transitions.hpp"
#include "../common/spectrum.hpp"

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
    add_transitions(pairs, [&](int p){return polys[N+p][0];}, pop, 0., f,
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

    // The daughter is below one particle. The spontaneous source keeps
    // the population flux finite and the two occupation changes equal.
    {
        const double pop[N] = {2., .25, 3.};
        double drift[N]{}, derivative[N][N]{};
        add_transitions({{0,1}}, [](int){return 2.;}, pop, 1., drift,
                        [&](int i,int j,double d){derivative[i][j]+=d;});
        assert(drift[0]*pop[0]==-5 && drift[1]*pop[1]==5);
        assert(derivative[0][1]==-.5 && derivative[1][0]==20 && derivative[1][1]==-16);
    }
    for (bool horizon : {false,true}) for (int m_out : {0,1}) {
        const double pop[N]={2.,3.,.25};
        double drift[N]{}, derivative[N][N]{};
        const double c = (horizon && m_out) ? -2. : 2.;
        const double expected = (horizon && m_out) ? -3. : 15.;
        auto flux=add_scattering(0,1,2,c,horizon,m_out,pop,1.,drift,
                       [&](int i,int j,double d){derivative[i][j]+=d;});
        assert(flux.events==expected && flux.dlog_k==c*2*3*.25);
        assert(drift[0]*pop[0]==-expected && drift[1]*pop[1]==-expected);
        assert(drift[2]*pop[2]==expected && derivative[0][2]==-c*3*.25);
        assert(derivative[2][0]==drift[2] && derivative[2][1]==drift[2]);
        assert(derivative[2][2]==((horizon && m_out) ? 0. : -48.));
    }
    {
        const double pop[N]={2.,3.,.25};
        double drift[N]{}, derivative[N][N]{};
        auto flux=add_scattering(0,0,2,1.,true,0,pop,1.,drift,
                       [&](int i,int j,double d){derivative[i][j]+=d;});
        assert(flux.events==5 && drift[0]*pop[0]==-10 && drift[2]*pop[2]==5);
        assert(derivative[2][0]==40 && derivative[0][0]==-5);
    }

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

    // Periodic damped transients must continue through all stopping paths.
    BurstMonitor damped;
    for(int j=0;j<30;j++){
        for(int i=0;i<N;i++){
            double t=1.e6+j, amp=16.*std::pow(.96,j);
            Rebound event{i,t,t+.1,t+.2,20.,20.-amp,19.,.69};
            assert(!damped.record(event,j,1.e9));
            assert(!damped.repeated(i,1.e9));
            assert(!damped.repeated(i,1.e9,17));
            assert(!damped.multilevel(t+.2,1.e9));
        }
    }

    // At a formal level crossing the energy ordering and Bose daughter swap.
    ScalarSpectrum<N> spectrum;
    spectrum.n[0]=8; spectrum.l[0]=spectrum.m[0]=1;
    spectrum.n[1]=7; spectrum.l[1]=spectrum.m[1]=3;
    spectrum.n[2]=2; spectrum.l[2]=spectrum.m[2]=1;
    std::istringstream weights("0");
    const std::vector<std::array<int,2>> edge{{0,1}};
    spectrum.read_spectrum(weights,edge);
    assert(spectrum.gap(0,1,.81)>0 && spectrum.gap(0,1,1.44)<0);
    assert(spectrum.correction(N,1.44)<0);
    assert(std::abs(spectrum.energy(2,.16)-(1.-.16/8.-17.*.16*.16/128.)) < 1.e-14);
    double reverse[N]{};
    add_transitions(edge, [](int){return -2.;}, pop, 1., reverse,
                    [](int,int,double){});
    assert(reverse[1]*pop[1]==-40 && std::abs(reverse[0]*pop[0]-40)<1.e-12);
    spectrum.reference=2;
    assert(spectrum.margin(2,1.e-28,.16)==1.e-28);
    assert(spectrum.nearest(spectrum.threshold(0,.16),.16)==0);
    double u=spectrum.threshold(0,.16)-spectrum.threshold(2,.16);
    assert(spectrum.recenter(u,.16) && spectrum.reference==0);
    assert(std::abs(u)<1.e-15);
}
