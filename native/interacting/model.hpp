#pragma once
#include <memory>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../common/reach_basis.hpp"
#include <cvode/cvode.h>
#include <cvode/cvode_ls.h>
#include <nvector/nvector_serial.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunlinsol/sunlinsol_dense.h>

#include "../common/kerr_sr.hpp"

namespace fs = std::filesystem;
constexpr int N=reach_levels(true), K=N+2;
constexpr double floor_log=-345.38776394910684, spin0=.69;
constexpr double mass_unit=1.989e30/2.176e-8;
using State=std::array<double,K>;
using Matrix=std::array<double,K*K>;
using Row=std::array<double,K+1>;
#include "escape_grid.hpp"
static EscapeGrid escape_grid;
// Both the peak and trajectory executable use the same physical rates.
inline bool load_escape_rates() {
    const char* flag=std::getenv("PBH_ESCAPE_FALLBACK");
    bool stationary=flag && std::string(flag)=="stationary";
    escape_grid.load(std::getenv("PBH_ESCAPE_GRID"),stationary);
    return stationary;
}

struct Channel {
    int escape=-1;
    int i,j,k,horizon,mout;
    std::vector<double> x, value, slope;
    double base, power;
};
struct Rates : GrowthSpectrum<N> {
    bool curvature_211=false;
    bool number_rate=false;
    const char* sr_model() const {
        return kerr?"kerr":(number_rate?"analytic-number":"analytic");
    }
    int nt, degree;
    double sr_c[N], bounds[N], limit[N], fa=1e18, alpha0, seed, unit, qlo, qhi;
    double baseq=NAN, blo=0, bhi=0;
    bool parked[N]{};
    std::vector<Channel> channels;
    std::vector<const Channel*> active;
    std::vector<std::array<int,2>> pairs;
    std::vector<std::vector<double>> polys;
    Rates(const char* file, double alpha, double mass, double decay): fa(decay), alpha0(alpha) {
        std::ifstream in(file);double ignore;
        double order;
        in>>ignore>>ignore>>order;
        if(!in || (order!=4. && order!=5.))throw std::runtime_error("Regenerate input with rates/native/generate_inputs.py");
        // V5 carries the Schwarzschild 211 loss in the fit. Both formats
        // use the same fourth-order divisor correction in spectrum.hpp.
        curvature_211 = order==5.;
        for(int i=0;i<2+table_levels;i++)in>>ignore;
        int count,nc;
        in>>count>>nt>>nc>>degree>>qlo>>qhi;
        if(!in||count!=table_levels||nc!=2934||qlo>=1||qhi<1)throw std::runtime_error("invalid rate table");
        seed=-2*std::log(mass*mass_unit);
        unit=mass*mass_unit*5.391e-44/(alpha*3.156e7);
        const LevelMap remap=read_basis<true>(in,*this);
        setup_growth(alpha);
        number_rate=std::getenv("PBH_SR_NUMBER_RATE")!=nullptr;
        if(kerr && number_rate) throw std::runtime_error("Conflicting SR models");
        for(int i=0;i<N;i++) {
            bounds[i]=std::log(1024*M_PI*std::pow(fa/1.22e19,2)*std::pow(n[i]/2.,4)/(9*std::pow(alpha0,3)));
            limit[i]=std::log(spin0/m[i]);
        }
        channels.reserve(nc);
        auto code=[&](int i){return n[i]*100+l[i]*10+m[i];};
        std::array<int,4> found{};
        for(int record=0;record<nc;record++){
            Channel c{};
            int w;in>>c.i>>c.j>>c.k>>c.horizon>>w;
            if(!in || w<2)throw std::runtime_error("invalid channel record");
            c.x.resize(w);c.value.resize(w);c.slope.resize(w);
            for(int j=0;j<w;j++)in>>c.x[j]>>c.value[j]>>c.slope[j];
            c.i=remap.at(c.i); c.j=remap.at(c.j); c.k=remap.at(c.k);
            if(c.i<0 || c.j<0 || c.k<0) continue;
            c.mout=m[c.i]+m[c.j]-m[c.k];
            if(escape_grid.enabled && !c.horizon) {
                c.escape=EscapeGrid::process(code(c.i),code(c.j),code(c.k));
                if(c.escape>=0) ++found[c.escape];
            }
            channels.push_back(std::move(c));
        }
        if(!in)throw std::runtime_error("incomplete rate table");
        if(escape_grid.enabled && found!=std::array<int,4>{1,1,1,1})
            throw std::runtime_error("Missing or duplicate escape channel");
        if(std::isinf(fa)) channels.clear();
    }
    void setup(double q) {
        if(q>blo && q<=bhi && std::abs(q-baseq)<1e-4)return;
        baseq=q;blo=0;bhi=2;
        double x=std::log(alpha0*q),shift=4*std::log(1.22e19/fa)-4*std::log(q);
        active.clear();
        for(auto& c:channels){
            if(c.escape>=0){c.base=1.; c.power=0.; active.push_back(&c); continue;}
            if(x>c.x.back()){c.base=0;c.power=0;blo=std::max(blo,std::exp(c.x.back())/alpha0);continue;}
            auto k=std::clamp(int(std::upper_bound(c.x.begin(),c.x.end(),x)-c.x.begin())-1,0,int(c.x.size())-2);
            if(k>0)blo=std::max(blo,std::exp(c.x[k])/alpha0);
            bhi=std::min(bhi,std::exp(c.x[k+1])/alpha0);
            c.base=std::exp(c.value[k]+c.slope[k]*(x-c.x[k])+shift);c.power=c.slope[k]-4; if(c.base!=0)active.push_back(&c);
        }
    }
    double gw(int i,double q)const{
        double x=2*(q-qlo)/(qhi-qlo)-1,y=0,z=0;
        for(int j=degree;j>=1;j--){double w=std::fma(2*x,y,polys[i][j]-z);z=y;y=w;}
        return std::max(0.,x*y-z+polys[i][0])*correction(i,alpha0*alpha0*q*q);
    }
    // Store Omega_H M / alpha minus the corotation value of a nearby energy level.
    // This nonsingular coordinate retains sub-float64 corotation margins.
    double spin(const double*y) const {
        double al=alpha0*y[N];
        double h=std::clamp(al*(y[N+1]+threshold(reference,al*al)),0.,.49999);
        return 4*h/(1+4*h*h);
    }
    void eval(const double*y,double*f,Matrix*jac=nullptr,double* raw=nullptr) {
        double q=std::clamp(y[N],1e-9,1.),al=alpha0*q;
        double v=y[N+1]+threshold(reference,al*al),h=std::clamp(al*v,0.,.49999);
        double z4=4*h*h, a=4*h/(1+z4), rp=2/(1+z4);
        double sfactor=(1+z4)*(1+z4)/(4*(1-z4)*al), qfactor=-v/q-threshold_slope(q,al*al);
        setup(q);std::fill(f,f+K,0.);
        double pop[N],E[N],dq=0,dspin=0;
        if(jac)jac->fill(0.);
        auto add=[&](int i,int j,double s){if(jac)(*jac)[i*K+j]+=s;};
        double kerr_rate[N],kerr_energy[N];
        if(kerr)growth(al,a,y[N+1],kerr_rate,kerr_energy);
        for(int i=0;i<N;i++){
            pop[i]=std::exp(std::clamp(y[i],floor_log,limit[i]));E[i]=energy(i,al*al);
            double sr;
            if(kerr) sr=kerr_rate[i];
            else {
                double margin=al*this->margin(i,y[N+1],al*al);
                double z=2*rp*margin,fact=1.;
                for(int j=1;j<=l[i];j++)fact*=j*j*(1-a*a)+z*z;
                sr=(number_rate?4.:2.)*rp*sr_c[i]*std::pow(al,4*l[i]+4)*fact*margin;
            }
            double ann=gw(i,q)*pop[i], srD=sr*pop[i];
            f[i]=sr-ann;add(i,i,-ann);
            const double horizon_energy=kerr?kerr_energy[i]:E[i];
            double M=-alpha0*horizon_energy*srD,S=srD*(2*al*a*horizon_energy-m[i])/(q*q);dq+=M;dspin+=S;
            add(N,i,M);add(N+1,i,sfactor*S+qfactor*M);
        }
        const double one = std::exp(seed);
        add_transitions(pairs, [&](int p){ return gw(N+p,q); }, pop, one, f, add);
        double logq=std::log1p((q-baseq)/baseq),hrad=rp/(1+std::sqrt(1-.95*.95));
        for(const auto* ptr:active){
            const auto& c=*ptr;
            int i=c.i,j=c.j,k=c.k;
            double x=c.power*logq,C=c.base*(std::abs(x)<1e-4?1+x*(1+x*(.5+x/6)):std::exp(x));
            if(c.escape>=0) C=escape_grid.sample(a,al,c.escape).value*std::pow(1.22e19/fa/q,4);
            if(c.horizon){
                C*=hrad;
                if(c.mout)C*=al*((E[i]+E[j]-E[k])-c.mout*v);
            }
            const auto flux = add_scattering(i,j,k,C,c.horizon,c.mout,pop,one,f,add);
            if(c.horizon){
                const double energy=alpha0*(E[i]+E[j]-E[k]);
                const double M=energy*flux.events,S=c.mout*flux.events/(q*q)-2*a*M/q;
                dq+=M;dspin+=S;
                if(jac){
                    for(int s:{i,j}){add(N,s,M);add(N+1,s,sfactor*S+qfactor*M);}
                    const double dM=energy*flux.dlog_k,dS=c.mout*flux.dlog_k/(q*q)-2*a*dM/q;
                    add(N,k,dM);add(N+1,k,sfactor*dS+qfactor*dM);
                }
            }
        }
        f[N]=dq;f[N+1]=sfactor*dspin+qfactor*dq;
        for(int i=0;i<N;i++){
            if(raw)raw[i]=f[i];
            if(parked[i]){
                f[i]=0;if(jac)std::fill(jac->begin()+i*K,jac->begin()+(i+1)*K,0.);
            }
            if(jac && (parked[i]||y[i]<floor_log || y[i]>limit[i]))for(int j=0;j<K;j++)(*jac)[j*K+i]=0;
        }
    }
};
int rhs(realtype,N_Vector y,N_Vector f,void*obj){
    static_cast<Rates*>(obj)->eval(NV_DATA_S(y),NV_DATA_S(f));return 0;
}
int jac(realtype,N_Vector y,N_Vector,SUNMatrix A,void*obj,N_Vector,N_Vector,N_Vector){
    auto& r=*static_cast<Rates*>(obj);const double* data=NV_DATA_S(y);
    Matrix m;State f,yp,ym,fp,fm;r.eval(data,f.data(),&m);std::copy(data,data+K,yp.begin());ym=yp;
    for(int j=N;j<K;j++){
        double step=1e-7;yp[j]+=step;ym[j]-=step;
        r.eval(yp.data(),fp.data());r.eval(ym.data(),fm.data());
        for(int i=0;i<K;i++)m[i*K+j]=(fp[i]-fm[i])/(2*step);
        yp[j]=ym[j]=data[j];
    }
    for(int i=0;i<K;i++)for(int k=0;k<K;k++)SM_ELEMENT_D(A,i,k)=m[i*K+k];return 0;
}
int rootfn(realtype,N_Vector y,realtype*root,void*obj){
    auto& r=*static_cast<Rates*>(obj);const double* z=NV_DATA_S(y);State f,raw;
    if(std::any_of(r.parked,r.parked+N,[](bool p){return p;}))r.eval(z,f.data(),nullptr,raw.data());
    double threshold=1e10;
    for(int i=0;i<N;i++){
        root[i]=r.parked[i]?raw[i]:z[i]-floor_log;
        threshold=std::min(threshold,r.bounds[i]-z[i]);
    }
    root[N]=threshold;return 0;
}
