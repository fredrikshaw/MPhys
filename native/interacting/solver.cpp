#include "model.hpp"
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
    const bool stationary=load_escape_rates();
    auto fingerprint=(guard||resume)?input_fingerprint(argv[1]):0;
    // A restart must retain the SR model, table contents, and escape prescription.
    // Preserve the historical hash if all new options are off.
    if(guard || resume) {
        if(const char* path=std::getenv("PBH_KERR_GRID"))
            fingerprint=(fingerprint*1099511628211ULL)^input_fingerprint(path)^0x4b455252ULL;
        if(std::getenv("PBH_SR_NUMBER_RATE"))fingerprint^=0x4e554d424552ULL;
        if(const char* path=std::getenv("PBH_ESCAPE_GRID"))
            fingerprint=(fingerprint*1099511628211ULL)^input_fingerprint(path)^(stationary?0x5347ULL:0x5247ULL);
    }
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
    unsigned flags=escape_grid.check(r.spin(state.data()),alpha*state[N]);
    auto status=[&](){
        traj.flush();std::ofstream f(out/"status.json.tmp");
        f<<std::setprecision(17)<<"{\"fa_GeV\":";
        if (std::isinf(r.fa)) f<<"null"; else f<<r.fa;
        f<<",\"curvature_211\":"<<(r.curvature_211?"true":"false")<<",\"bose_enhancement\":true,\"spectrum_order\":4,\"status\":\""<<reason<<"\",\"end_years\":"<<last_time*r.unit<<",\"end_tau\":"<<last_time<<",\"accepted_steps\":"<<steps<<",\"samples\":"<<samples<<",\"time_unit_years\":"<<r.unit<<",\"mass_ratio\":"<<last[N]<<",\"spin\":"<<last[N+1]<<",\"max_bosenova_ratio\":"<<last_ratio<<",\"restarts\":"<<restarts;
        f<<",\"sr_model\":\""<<r.sr_model()<<"\",\"n_levels\":"<<N
         <<",\"escape_grid\":"<<(escape_grid.enabled?"true":"false")
         <<",\"stationary_fallback\":"<<(stationary?"true":"false")
         <<",\"segment_escape_flags\":"<<flags;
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
    if(reason!="outside_physical_bounds" && reason!="rate_unavailable")write(epoch+t,state.data());
    status();
    if(guard && reason!="rate_unavailable" && reason!="outside_physical_bounds" && reason!="complete" && reason!="bosenova_threshold"){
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
