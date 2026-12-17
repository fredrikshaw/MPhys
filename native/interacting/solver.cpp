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
#include "../common/transitions.hpp"
#include "../common/spectrum.hpp"
#include <cvode/cvode.h>
#include <cvode/cvode_ls.h>
#include <nvector/nvector_serial.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunlinsol/sunlinsol_dense.h>

namespace fs = std::filesystem;
constexpr int N=32, K=N+2;
constexpr double floor_log=-345.38776394910684, spin0=.69;
constexpr double mass_unit=1.989e30/2.176e-8;
using State=std::array<double,K>;
using Matrix=std::array<double,K*K>;
using Row=std::array<double,K+1>;
struct Channel {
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
        for(int i=0;i<2+N;i++)in>>ignore;
        int count,nc;
        in>>count>>nt>>nc>>degree>>qlo>>qhi;
        if(!in||count!=N||nc!=2934||qlo>=1||qhi<1)throw std::runtime_error("invalid rate table");
        seed=-2*std::log(mass*mass_unit);
        unit=mass*mass_unit*5.391e-44/(alpha*3.156e7);
        for(int i=0;i<N;i++) {
            in>>n[i]>>l[i]>>m[i]>>sr_c[i];
            bounds[i]=std::log(1024*M_PI*std::pow(fa/1.22e19,2)*std::pow(n[i]/2.,4)/(9*std::pow(alpha0,3)));
            limit[i]=std::log(spin0/m[i]);
        }
        read_gw_table(in, n, nt, degree, pairs, polys);
        read_spectrum(in,pairs);
        channels.resize(nc);
        for(auto& c:channels){
            int w;in>>c.i>>c.j>>c.k>>c.horizon>>w;
            if(!in || w<2)throw std::runtime_error("invalid channel record");
            c.mout=m[c.i]+m[c.j]-m[c.k]; c.x.resize(w);c.value.resize(w);c.slope.resize(w);
            for(int j=0;j<w;j++)in>>c.x[j]>>c.value[j]>>c.slope[j];
        }
        if(!in)throw std::runtime_error("incomplete rate table");
        if(std::isinf(fa)) channels.clear();
    }
    void setup(double q) {
        if(q>blo && q<=bhi && std::abs(q-baseq)<1e-4)return;
        baseq=q;blo=0;bhi=2;
        double x=std::log(alpha0*q),shift=4*std::log(1.22e19/fa)-4*std::log(q);
        for(auto& c:channels){
            if(x>c.x.back()){c.base=0;c.power=0;blo=std::max(blo,std::exp(c.x.back())/alpha0);continue;}
            auto k=std::clamp(int(std::upper_bound(c.x.begin(),c.x.end(),x)-c.x.begin())-1,0,int(c.x.size())-2);
            if(k>0)blo=std::max(blo,std::exp(c.x[k])/alpha0);
            bhi=std::min(bhi,std::exp(c.x[k+1])/alpha0);
            c.base=std::exp(c.value[k]+c.slope[k]*(x-c.x[k])+shift);c.power=c.slope[k]-4;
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
        for(const auto& c:channels){
            if(c.base==0)continue;
            int i=c.i,j=c.j,k=c.k;
            double x=c.power*logq,C=c.base*(std::abs(x)<1e-4?1+x*(1+x*(.5+x/6)):std::exp(x));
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
int solve(int argc,char**argv){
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
    auto fingerprint=(guard||resume)?input_fingerprint(argv[1]):0;
    Rates r(argv[1],alpha,mass,fa); double target=years/r.unit;
    fs::path out=argv[2];fs::create_directories(out);
    if(fs::exists(out/"trajectory.bin"))throw std::runtime_error("output exists");
    std::ofstream traj;
    State state,abstol;
    state.fill(r.seed);state[N]=1.;
    double initv=spin0/(2*(1+std::sqrt(1-spin0*spin0))*alpha);r.reference=r.nearest(initv,alpha*alpha);
    state[N+1]=initv-r.threshold(r.reference,alpha*alpha);
    double start_tau=0, start_step=0, last_ratio=0;
    BurstMonitor monitor;
    if(resume)load_checkpoint(argv[11],fingerprint,alpha,mass,fa,target,start_tau,start_step,r,state,monitor,last_ratio);
    traj.open(out/"trajectory.bin",std::ios::binary);
    if(!traj)throw std::runtime_error("unable to open trajectory");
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
        traj.write(reinterpret_cast<const char*>(data.data()),sizeof(data));if(!traj)throw std::runtime_error("trajectory write failed");
        std::copy(data.begin()+1,data.end(),last.begin());last_time=time;samples++;
    };
    double step_window_start=0;
    std::ofstream events;
    if(guard) {
        events.open(out/"burst_events.csv");
        events<<"level,crest_yr,trough_yr,rebound_yr,crest_log_N,trough_log_N,rebound_log_N,spin,elapsed_s\n";
    }
    auto status=[&](){
        traj.flush();std::ofstream f(out/"status.json.tmp");
        f<<std::setprecision(17)<<"{\"fa_GeV\":";
        if (std::isinf(r.fa)) f<<"null"; else f<<r.fa;
        f<<",\"curvature_211\":"<<(r.curvature_211?"true":"false")<<",\"bose_enhancement\":true,\"spectrum_order\":4,\"status\":\""<<reason<<"\",\"end_years\":"<<last_time*r.unit<<",\"end_tau\":"<<last_time<<",\"accepted_steps\":"<<steps<<",\"samples\":"<<samples<<",\"time_unit_years\":"<<r.unit<<",\"mass_ratio\":"<<last[N]<<",\"spin\":"<<last[N+1]<<",\"max_bosenova_ratio\":"<<last_ratio<<",\"restarts\":"<<restarts;
        f<<",\"burst_policy\":\""<<policy<<"\",\"segment_start_years\":"<<start_tau*r.unit
         <<",\"bdf_max_order\":"<<order<<",\"segment_elapsed_s\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()
         <<",\"segment_rebound_events\":"<<monitor.count;
        if(monitor.seen) {
            const auto& e=monitor.first;
            f<<",\"burst_level\":["<<r.n[e.level]<<","<<r.l[e.level]<<","<<r.m[e.level]<<"]"
             <<",\"crest_yr\":"<<e.top_time*r.unit<<",\"trough_yr\":"<<e.low_time*r.unit
             <<",\"first_rebound_yr\":"<<e.time*r.unit<<",\"crest_log_N\":"<<e.crest<<",\"trough_log_N\":"<<e.trough
             <<",\"rebound_log_N\":"<<e.recovered;
        }
        if(monitor.last_period>0)f<<",\"recent_period_years\":"<<monitor.last_period*r.unit;
        if(reason!="complete" && std::isfinite(monitor.estimated_seconds)&&monitor.estimated_seconds>0)
            f<<",\"projected_remaining_wall_seconds\":"<<monitor.estimated_seconds;
        if(reason=="persistent_burst_train") {
            const int i=monitor.last.level;
            f<<",\"persistent_level\":["<<r.n[i]<<","<<r.l[i]<<","<<r.m[i]<<"]"
             <<",\"late_to_early_excursion_ratio\":"<<monitor.excursion_ratio;
        }
        f<<"}\n";
        f.close();fs::rename(out/"status.json.tmp",out/"status.json");
    };
    write(start_tau,state.data());status();
    State work;auto interp=N_VMake_Serial(K,work.data());
    double grid=std::pow(10.,guard?.005:.01), lognext=resume?start_tau*grid:0;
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
        double change=(guard?(monitor.count<8?.025:.05):.1)*std::log(10.);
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
            else if(CVodeGetDky(cv,x-epoch,0,interp)==CV_SUCCESS)write(x,work.data());
        }
    };
    unsigned same=0;double failed=-1;
    while(epoch+t<target && !interrupted){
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
            emit_step(prev,now);
            for(int i=0;i<N;i++)last_ratio=std::max(last_ratio,std::exp(state[i]-r.bounds[i]));
            if(now>=target||code==CV_TSTOP_RETURN){write(now,state.data());reason="complete";break;}
        }
        bool first_here=false,train=false;
        if(guard && code>=0 && !(code==CV_ROOT_RETURN && last_ratio>=1-1e-9)) {
            const double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
            for(int i=0;i<N;i++) {
                Rebound e{};
                if(!monitor.next(i,now,state,r.seed,r.spin(state.data()),e))continue;
                if(!monitor.seen)first_here=true;
                train=monitor.record(e,wall,target)||train;
                events<<std::setprecision(17)<<r.n[i]<<"-"<<r.l[i]<<"-"<<r.m[i]<<","<<e.top_time*r.unit<<","
                      <<e.low_time*r.unit<<","<<now*r.unit<<","<<e.crest<<","<<e.trough<<","<<e.recovered
                      <<","<<e.spin<<","<<wall<<"\n";
                // Keep the triggering level and period together in the terminal record.
                if(train && policy=="continue")break;
                if(train && policy=="continue")break;
            }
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
            write_checkpoint(out/"checkpoint.bin",fingerprint,alpha,mass,fa,now,std::max(0.,h),r,state,monitor,last_ratio,"first_rebound");
            events.flush();
            if(policy=="stop"){reason="burst_onset";break;}
        }
        if(policy=="continue" && train){write(now,state.data());reason="persistent_burst_train";break;}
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
            if(fs::space(out).available<10ULL*1024*1024*1024){reason="disk_reserve";break;}
            if(maxsec>0 && sec>=maxsec){reason="wall_time_limit";break;}
        }
    }
    if(interrupted)reason="interrupted";
    if(reason!="outside_physical_bounds")write(epoch+t,state.data());
    status();
    if(guard && reason!="outside_physical_bounds" && reason!="complete" && reason!="bosenova_threshold"){
        double last_h=0;CVodeGetLastStep(cv,&last_h);
        write_checkpoint(out/"latest_checkpoint.bin",fingerprint,alpha,mass,fa,epoch+t,
                         std::max(0.,last_h),r,state,monitor,last_ratio,reason);
    }
    CVodeFree(&cv);SUNLinSolFree(linear);SUNMatDestroy(matrix);N_VDestroy(nv);N_VDestroy(tol);N_VDestroy(interp);
    std::cout<<reason<<" "<<last_time*r.unit<<" "<<samples<<"\n";
    return reason=="complete"||reason=="bosenova_threshold"?0:2;
}

int main(int argc,char**argv) {
    try { return solve(argc,argv); }
    catch(const std::exception& ex) { std::cerr << ex.what() << "\n"; return 1; }
}
