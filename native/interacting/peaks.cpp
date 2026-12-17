// Peak-only grid driver. See native/README.md for the stdin job format.
// For full population archives build solver.cpp in this directory instead.
#include "model.hpp"
static std::ofstream grid_log, threshold_log;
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
    if(reason=="bosenova_threshold" && threshold_log.is_open()) {
        // Identify the state whose weighted occupation first reaches its bound.
        int level=0;
        for(int i=1;i<N;i++)
            if(state[i]-r.bounds[i]>state[level]-r.bounds[level]) level=i;
        threshold_log<<exponent<<","<<iAlpha<<","<<power<<","<<std::setprecision(17)
                     <<last_time*r.unit<<","<<r.n[level]<<","<<r.l[level]<<","<<r.m[level]
                     <<","<<std::exp(state[level]-r.bounds[level])<<","<<flags<<std::endl;
    }
    emit(r,mass,iAlpha,std::to_string(exponent),power,reason,last_ratio,full);
    std::cout<<exponent<<" "<<iAlpha<<" "<<power<<" "<<reason<<" "<<last_time*r.unit<<" "<<samples<<" "<<last_ratio<<std::endl;
    return 0;
}
int main(int argc,char**argv){
    try {
        if(argc<2 || argc>4)throw std::runtime_error("usage: peaks OUTPUT.csv [rtol atol] < jobs");
        report_file.exceptions(std::ios::failbit | std::ios::badbit);
        load_escape_rates();
        if(escape_grid.enabled) {
            grid_log.exceptions(std::ios::failbit | std::ios::badbit);
            grid_log.open(std::string(argv[1])+".flags");
        }
        if(std::getenv("PBH_RECORD_THRESHOLD")) {
            threshold_log.exceptions(std::ios::failbit | std::ios::badbit);
            threshold_log.open(std::string(argv[1])+".thresholds");
            threshold_log<<"fa,ia,k,end_yr,n,l,m,ratio,escape_flags\n";
        }
        report_file.open(argv[1]);
        if(std::getenv("PBH_SR_NUMBER_RATE")){
            std::ofstream marker(std::string(argv[1])+".number");
            marker<<"number "<<N<<"\n";
            if(!marker)throw std::runtime_error("Cannot record SR convention");
        }
        if(KerrSRTable::current().enabled()) {
            std::ofstream marker(std::string(argv[1])+".kerr");
            marker<<"KERRSR01 "<<N<<"\n";
            if(!marker)throw std::runtime_error("Cannot record SR model");
        }
        report_file<<std::setprecision(17);
        report_file<<"fa,ia,k,channel,h,f,width,peak,lc,rc,last,count,status,end\n";
        int ia,fa,k,full,last_ia=-1;
        double seconds;
        std::unique_ptr<Rates> r;
        while(!interrupted && (std::cin>>ia>>fa>>k>>full>>seconds)){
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
