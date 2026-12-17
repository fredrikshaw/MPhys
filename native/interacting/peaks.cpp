// Peak-only grid driver. See native/README.md for the stdin job format.
// For full population archives build solver.cpp in this directory instead.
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

namespace fs = std::filesystem;
constexpr int N=reach_levels(true), K=N+2;
constexpr double floor_log=-345.38776394910684, spin0=.69;
constexpr double mass_unit=1.989e30/2.176e-8;
using State=std::array<double,K>;
using Matrix=std::array<double,K*K>;
using Row=std::array<double,K+1>;
#include "escape_grid.hpp"
static EscapeGrid escape_grid;
static std::ofstream grid_log;
struct Channel {
    int escape=-1;
    int i,j,k,horizon,mout;
    std::vector<double> x, value, slope;
    double base, power;
};
struct Rates : ScalarSpectrum<N> {
    bool curvature_211=false;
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
        for(int i=0;i<N;i++){
            pop[i]=std::exp(std::clamp(y[i],floor_log,limit[i]));E[i]=energy(i,al*al);
            double margin=al*this->margin(i,y[N+1],al*al);
            double z=2*rp*margin,fact=1.;
            for(int j=1;j<=l[i];j++)fact*=j*j*(1-a*a)+z*z;
            double sr=2*rp*sr_c[i]*std::pow(al,4*l[i]+4)*fact*margin;
            double ann=gw(i,q)*pop[i], srD=sr*pop[i];
            f[i]=sr-ann;add(i,i,-ann);
            double M=-alpha0*E[i]*srD,S=srD*(2*al*a*E[i]-m[i])/(q*q);dq+=M;dspin+=S;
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
#include "burst_policy.hpp"

static volatile std::sig_atomic_t interrupted=0;
void stop_handler(int){interrupted=1;}
#include <sstream>
#include "../common/peaks.hpp"

int solve(int argc,char**argv, Rates &r,int iAlpha, int exponent,int power,bool full){
    if(argc<6){std::cerr<<"usage: solver INPUT OUTDIR ALPHA MASS_SOLAR TARGET_YEARS [wall_seconds] [rtol] [atol] [fa_GeV] [off|stop|continue] [checkpoint_path|-] [bdf_max_order]\n";return 1;}
    std::signal(SIGTERM,stop_handler);std::signal(SIGINT,stop_handler);
    const double alpha=std::stod(argv[3]),mass=std::stod(argv[4]),years=std::stod(argv[5]);
    const double maxsec=argc>6?std::stod(argv[6]):0,rt=argc>7?std::stod(argv[7]):3e-9,at=argc>8?std::stod(argv[8]):3e-8;
    // Omission keeps the original fixed-coupling sweep command line.
    const double fa = argc > 9 ? std::stod(argv[9]) : 1e18;
    if (!(fa > 0) || !(alpha > 0) || !(mass > 0) || !(years > 0)) {
        std::cerr << "fa, alpha, mass and target must be positive\n";
        return 1;
    }
    const std::string policy=argc>10?argv[10]:"off";
    if(argc>13 || (policy!="off"&&policy!="stop"&&policy!="continue"))
        throw std::runtime_error("invalid burst policy or command line");
    const bool guard=policy!="off", resume=argc>=12 && std::string(argv[11])!="-";
    int order=argc>=13 ? std::stoi(argv[12]) : 5;
    if(order<1||order>5)throw std::runtime_error("BDF order must be 1 through 5");
    double target=years/r.unit;
    trajectory.clear();
    r.baseq=NAN; r.blo=r.bhi=0; r.reference=0;
    std::fill(r.parked,r.parked+N,false);
    r.fa=fa;r.seed=-2*std::log(mass*mass_unit);r.unit=mass*mass_unit*5.391e-44/(alpha*3.156e7);
    target=years/r.unit;
    for(int j=0;j<N;j++)r.bounds[j]=std::log(1024*M_PI*std::pow(fa/1.22e19,2)*std::pow(r.n[j]/2.,4)/(9*std::pow(alpha,3)));
    State state,abstol;
    state.fill(r.seed);state[N]=1.;
    double initv=spin0/(2*(1+std::sqrt(1-spin0*spin0))*alpha);r.reference=r.nearest(initv,alpha*alpha);
    state[N+1]=initv-r.threshold(r.reference,alpha*alpha);
    double start_tau=0, start_step=0, last_ratio=0;
    BurstMonitor monitor;
#ifdef PBH_SR_OSCILLATIONS
    BurstMonitor small;
#endif
    abstol.fill(at);abstol[N]=1e-12;abstol[N+1]=1e-36;
    auto nv=N_VMake_Serial(K,state.data()),tol=N_VMake_Serial(K,abstol.data());
    auto cv=CVodeCreate(CV_BDF);auto matrix=SUNDenseMatrix(K,K);auto linear=SUNLinSol_Dense(nv,matrix);
    CVodeInit(cv,rhs,0,nv);CVodeSVtolerances(cv,rt,tol);CVodeSetUserData(cv,&r);CVodeSetLinearSolver(cv,linear,matrix);CVodeSetJacFn(cv,jac);CVodeSetMaxErrTestFails(cv,30);CVodeSetMaxOrd(cv,order);CVodeSetStabLimDet(cv,SUNTRUE);CVodeSetMaxHnilWarns(cv,0);
    CVodeRootInit(cv,N+1,rootfn);
    auto setroots=[&](){std::array<int,N+1> dirs;dirs.fill(-1);for(int i=0;i<N;i++)if(r.parked[i])dirs[i]=1;CVodeSetRootDirection(cv,dirs.data());CVodeSetNoInactiveRootWarn(cv);};
    setroots();CVodeSetStopTime(cv,target-start_tau);
    if(resume && start_step>0) CVodeSetInitStep(cv,std::min({start_step*.1,1.,(target-start_tau)*.1}));
    std::string reason="running";unsigned long steps=0,samples=0,restarts=0;
    double t=0,epoch=start_tau,last_time=-1,report=0,h=0;
    State last;last.fill(0);auto started=std::chrono::steady_clock::now();
    const double relevant=r.seed-6*std::log(10.);
    auto write=[&](double time,const double* y){
        if(time<=last_time)return;
        Row data;data[0]=time;
        for(int i=0;i<N;i++)data[i+1]=std::max(floor_log,y[i]);
        data[N+1]=y[N];data[N+2]=r.spin(y);
        trajectory.push_back(data);
        std::copy(data.begin()+1,data.end(),last.begin());last_time=time;samples++;
    };
    double step_window_start=0;
    auto status=[](){};
    write(start_tau,state.data());status();
    State work;auto interp=N_VMake_Serial(K,work.data());
#ifdef PBH_SR_TIGHT
    constexpr double spacing=.2;
#else
    constexpr double spacing=1.;
#endif
    double grid=std::pow(10.,spacing*(guard?.005:.01)), lognext=resume?start_tau*grid:0;
    auto emit_step=[&](double start,double end){
        // Direct BDF dense output on a logarithmic grid. Also subdivide steep
        // population changes on accepted steps and retain their accepted endpoint.
        double span=end-start;
        if(span<=0)return;
        if(lognext==0)lognext=std::min(1.,end);
        std::vector<double> knots;
        while(lognext<=end){if(lognext>start)knots.push_back(lognext);lognext*=grid;}
        // Tighter population spacing during formation and for the first few rebounds.
        // All 32 modes are retained. CVODE still resolves the equations at its requested tolerance.
        double change=spacing*(guard?(monitor.count<8?.025:.05):.1)*std::log(10.);
        double ratio=0;
        for(int i=0;i<N;i++)ratio=std::max(ratio,std::abs(std::max(state[i],relevant)-std::max(last[i],relevant))/change);
        ratio=std::max({ratio,std::abs(r.spin(state.data())-last[N+1])/.001,std::abs(state[N]-last[N])/.001});
        if(ratio>=1){
            int k=std::max(1,int(std::ceil(ratio)));
            for(int j=1;j<=k;j++)knots.push_back(start+span*(double(j)/k));
        }
        std::sort(knots.begin(),knots.end());
        for(double x:knots){
            if(x<=last_time)continue;
            if(x>=end)write(end,state.data());
            else {
                // Reject times rounded outside the current step after an epoch restart.
                double current=0., accepted=0.;
                CVodeGetCurrentTime(cv, &current);
                CVodeGetLastStep(cv, &accepted);
                double local=x-epoch;
                if(local >= current-accepted && local <= current &&
                   CVodeGetDky(cv,local,0,interp)==CV_SUCCESS)write(x,work.data());
            }
        }
    };
    unsigned same=0;double failed=-1;
    unsigned flags=escape_grid.check(spin0,alpha);
    while(epoch+t<target && !interrupted){
        if(!escape_grid.allowed(flags)){reason="rate_unavailable";break;}
        double prev=epoch+t;
        // Before the first accepted step in a segment CVODE may use
        // yout as scratch on a failed Newton iteration. Never pass those
        // trial populations to a restart, the monitor or the strain code.
        const bool first_step = t == 0.;
        State initial_state;
        if(first_step) initial_state=state;
        int code=CVode(cv,target-epoch,nv,&t,CV_ONE_STEP);
        if(code<0 && first_step && t==0.) state=initial_state;
        double now=epoch+t;
        if(code<0){
            if(now>prev)emit_step(prev,now);
            write(now,state.data());status();
            same=(now<=failed)?same+1:0;failed=now;
            if(same>=2){reason="unresolved_step";break;}
        } else {
            steps++;
            if(!std::all_of(state.begin(),state.end(),[](double x){return std::isfinite(x);}) || state[N]<r.qlo || state[N]>1+1e-7 || r.spin(state.data())>spin0+1e-6){reason="outside_physical_bounds";break;}
            flags|=escape_grid.check(r.spin(state.data()),alpha*state[N]);
            if(!escape_grid.allowed(flags)){reason="rate_unavailable";break;}
            emit_step(prev,now);
            for(int i=0;i<N;i++)last_ratio=std::max(last_ratio,std::exp(state[i]-r.bounds[i]));
            if(now>=target||code==CV_TSTOP_RETURN){write(now,state.data());reason="complete";break;}
        }
        bool first_here=false,train=false;
        const char* stop_reason="persistent_burst_train";
        if(guard && code>=0 && !(code==CV_ROOT_RETURN && last_ratio>=1-1e-9)) {
            const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
            for(int i=0;i<N;i++) {
                Rebound e{};
                if(!monitor.next(i,now,state,r.seed,r.spin(state.data()),e))continue;
                if(!monitor.seen)first_here=true;
                train=monitor.record(e,wall,target)||train;
#ifdef PBH_SR_OSCILLATIONS
                if (!train && monitor.multilevel(now,target)) {
                    stop_reason="multilevel_rebounds"; train=true;
                }
#endif
#ifdef PBH_SR_REPEATED_BURSTS
                if (!train && monitor.repeated(i,target)) {
                    stop_reason="repeated_bursts"; train=true;
                }
#endif
                if(train && policy=="continue")break;
            }
#ifdef PBH_SR_OSCILLATIONS
            for(int i=0;!train && i<N;i++){
                Rebound e{};
                if (!small.next(i,now,state,r.seed,r.spin(state.data()),e,0.1))continue;
                small.record(e,wall,target);
                if(small.repeated(i,target,17)){
                    stop_reason="resolved_oscillations";train=true;
                }
            }
#endif
        }
        bool reset=(code<0);
        if(code==CV_ROOT_RETURN){
            std::array<int,N+1> hits;CVodeGetRootInfo(cv,hits.data());
            if(hits[N]){write(now,state.data());reason="bosenova_threshold";break;}
            for(int i=0;i<N;i++)if(hits[i]){r.parked[i]=hits[i]<0;state[i]=floor_log;}
            reset=true;
        }
        if(r.recenter(state[N+1],alpha*alpha*state[N]*state[N]))reset=true;
        if(reset){
            CVodeGetLastStep(cv,&h);
            epoch=now;t=0;restarts++;
            CVodeReInit(cv,0,nv);setroots();CVodeSetStopTime(cv,target-epoch);
            double start=std::min({h>0?h*.1:1.,1.,(target-epoch)*.1});
            // An SI table may switch on next to the final representable
            // mass step. A newly seeded, almost empty daughter can then
            // have a huge logarithmic slope. Limit only the initial local
            // step on a failed retry. The physical state is not changed.
            if(code<0 && same>=1){
                State slope;
                r.eval(state.data(),slope.data());
                for(int i=0;i<N;i++)if(std::isfinite(slope[i]) && slope[i]!=0.)
                    start=std::min(start,1.e-4/std::abs(slope[i]));
            }
            CVodeSetInitStep(cv,start);
        }
        if(first_here) {
            write(now,state.data());
            CVodeGetLastStep(cv,&h);
            if(policy=="stop"){reason="burst_onset";break;}
        }
        if(policy=="continue" && train){write(now,state.data());reason=stop_reason;break;}
        if(guard && steps>0 && code>=0 && steps%8000==0){
            if(step_window_start>0 && now<1.002*step_window_start && (policy=="stop" || !monitor.seen || steps>=160000)){
                write(now,state.data());reason="stiff_progress_limit";break;
            }
            step_window_start=now;
        }
        if(guard && steps>=(policy=="continue"?300000UL:100000UL)){write(now,state.data());reason="step_budget";break;}
        if(guard && samples>=(policy=="continue"?450000UL:300000UL)){write(now,state.data());reason="sample_budget";break;}
        double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        if(sec>=report || (maxsec>0 && sec>=maxsec)){
            write(now,state.data());status();report=sec+5;

            if(maxsec>0 && sec>=maxsec){reason="wall_time_limit";break;}
        }
    }
    if(interrupted)reason="interrupted";
    if(reason!="outside_physical_bounds" && reason!="rate_unavailable")write(epoch+t,state.data());
    status();
    CVodeFree(&cv);SUNLinSolFree(linear);SUNMatDestroy(matrix);N_VDestroy(nv);N_VDestroy(tol);N_VDestroy(interp);
    if(escape_grid.enabled) grid_log<<exponent<<" "<<iAlpha<<" "<<power<<" "<<flags<<std::endl;
    emit(r,mass,iAlpha,std::to_string(exponent),power,reason,last_ratio,full);
    std::cout<<exponent<<" "<<iAlpha<<" "<<power<<" "<<reason<<" "<<last_time*r.unit<<" "<<samples<<" "<<last_ratio<<std::endl;
    return 0;
}
int main(int argc,char**argv){
    try {
        if(argc<2 || argc>4)throw std::runtime_error("usage: peaks OUTPUT.csv [rtol atol] < jobs");
        report_file.exceptions(std::ios::failbit | std::ios::badbit);
        const auto *policy=std::getenv("PBH_ESCAPE_FALLBACK");
        escape_grid.load(std::getenv("PBH_ESCAPE_GRID"),policy && std::string(policy)=="stationary");
        if(escape_grid.enabled) {
            grid_log.exceptions(std::ios::failbit | std::ios::badbit);
            grid_log.open(std::string(argv[1])+".flags");
        }
        report_file.open(argv[1]);
        report_file<<std::setprecision(17);
        report_file<<"fa,ia,k,channel,h,f,width,peak,lc,rc,last,count,status,end\n";
        int ia,fa,k,full,last_ia=-1;
        double seconds;
        std::unique_ptr<Rates> r;
        while(std::cin>>ia>>fa>>k>>full>>seconds){
            double a=ia/100.,m=std::pow(10.,k/8.),f=std::pow(10.,fa);
            const std::string path="input"+std::to_string(ia-1);
            if(last_ia!=ia)r=std::make_unique<Rates>(path.c_str(),a,m,f);
            last_ia=ia;
            std::ostringstream aa,mm,ff;
            aa<<std::setprecision(17)<<a;mm<<std::setprecision(17)<<m;ff<<std::setprecision(17)<<f;
            std::string params[]={"band",path,".",aa.str(),mm.str(),"1e9",std::to_string(seconds),argc>2?argv[2]:"3e-9",argc>3?argv[3]:"3e-8",ff.str(),"continue"};
            char* args[11];for(int j=0;j<11;j++)args[j]=params[j].data();
            solve(11,args,*r,ia,fa,k,full);
        }
    }catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
}
