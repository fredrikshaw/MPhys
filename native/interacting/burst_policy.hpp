// Diagnostic state for one native integration. Time values are in mu*t.
struct Rebound {
    int level;
    double top_time, low_time, time, crest, trough, recovered, spin;
};
struct BurstMonitor {
    std::array<double,N> top{}, top_at{}, bottom{}, bottom_at{};
    std::array<bool,N> falling{};
    std::array<std::vector<Rebound>,N> recent;
    bool seen=false;
    Rebound first{}, last{};
    unsigned long count=0;
    double first_wall=0, trial_start=0, last_period=0, estimated_seconds=0, excursion_ratio=0;
    // Same half-decade and population thresholds as the original first-rebound guard.
    bool next(int i,double t,const State& y,double seed,double spin,Rebound& event) {
        const double amplitude=.5*std::log(10.), minimum=seed+std::log(100.);
        if(top_at[i]<=0 || t>1.2*top_at[i] || (!falling[i] && y[i]>=top[i])){
            top[i]=y[i];top_at[i]=t;falling[i]=false;return false;
        }
        if(!falling[i] && top[i]>=minimum && top[i]-y[i]>=amplitude){
            falling[i]=true;bottom[i]=y[i];bottom_at[i]=t;
        }
        if(!falling[i])return false;
        if(y[i]<bottom[i]){bottom[i]=y[i];bottom_at[i]=t;}
        if(y[i]<minimum || y[i]-bottom[i]<amplitude)return false;
        event={i,top_at[i],bottom_at[i],t,top[i]-seed,bottom[i]-seed,y[i]-seed,spin};
        top[i]=y[i];top_at[i]=t;falling[i]=false;
        return true;
    }
    // Count cycles within one level: simultaneously rebounding levels cannot
    // make a single physical oscillation look like a recurring train.
    bool record(const Rebound& e,double wall,double target) {
        if(!seen){first=e;seen=true;first_wall=wall;trial_start=e.time;}
        ++count;last=e;
        auto& h=recent[e.level];
        h.push_back(e);
        constexpr unsigned count_needed=17;
        if(h.size()<count_needed)return false;
        if(h.size()>count_needed)h.erase(h.begin());
        const auto& a=h.front();const auto& b=h.back();
        double low=INFINITY,high=0,small=a.crest,large=a.crest;
        double minspin=a.spin,maxspin=a.spin;
        for(unsigned k=1;k<h.size();++k){
            auto& v=h[k];double dt=v.top_time-h[k-1].top_time;
            low=std::min(low,dt);high=std::max(high,dt);
            small=std::min(small,v.crest);large=std::max(large,v.crest);
            minspin=std::min(minspin,v.spin);maxspin=std::max(maxspin,v.spin);
        }
        last_period=(b.top_time-a.top_time)/(count_needed-1);
        if(b.time<=trial_start || last_period<=0)return false;
        estimated_seconds=(target-b.time)*(wall-first_wall)/(b.time-trial_start);
        // Compare early and late median log-occupation excursions to avoid
        // labelling a train whose troughs are filling in as persistent.
        std::array<double,4> early{},late{};
        for(int k=0;k<4;++k) {
            early[k]=h[k].crest-h[k].trough;
            late[k]=h[h.size()-4+k].crest-h[h.size()-4+k].trough;
        }
        std::sort(early.begin(),early.end());std::sort(late.begin(),late.end());
        excursion_ratio=(late[1]+late[2])/(early[1]+early[2]);
        return excursion_ratio>=.9 && low>0 && high<1.4*low && large-small<.1*std::log(10.)
            && maxspin-minspin<1.6e-6 && (target-b.time)/last_period>4096
            && estimated_seconds>30.;
    }
};

// Fingerprint the complete rate input (binary FNV-1a). A restart must use
// identical input bytes and physical parameters, but it can request finer tolerances.
std::uint64_t input_fingerprint(const char* path) {
    std::ifstream f(path,std::ios::binary);std::uint64_t h=14695981039346656037ULL;
    char block[16384];
    while(f.read(block,sizeof(block)) || f.gcount()>0) {
        for(std::streamsize k=0;k<f.gcount();++k){h^=static_cast<unsigned char>(block[k]);h*=1099511628211ULL;}
    }
    if(!f.eof())throw std::runtime_error("cannot read rate input");
    return h;
}
void write_checkpoint(const fs::path& dst,std::uint64_t fingerprint,double alpha,double mass,
                      double fa,double tau,double step,const Rates& r,const State& y,
                      const BurstMonitor& monitor,double ratio,const std::string& kind) {
    fs::path tmp=dst;tmp+=".tmp";
    std::ofstream f(tmp);
    f<<std::setprecision(17)<<"AXION_SR_CHECKPOINT 1 "<<N<<" "<<fingerprint<<" "<<kind<<"\n"
     <<alpha<<" "<<mass<<" "<<1./fa<<" "<<tau<<" "<<step<<" "<<r.refm<<" "<<ratio<<"\n";
    for(double z:y)f<<z<<" ";f<<"\n";
    for(bool b:r.parked)f<<int(b)<<" ";f<<"\n";
    const auto& e=monitor.first;
    f<<int(monitor.seen)<<" "<<e.level<<" "<<e.top_time<<" "<<e.low_time<<" "<<e.time<<" "
     <<e.crest<<" "<<e.trough<<" "<<e.recovered<<" "<<e.spin<<"\n";
    f.close();if(!f)throw std::runtime_error("checkpoint write failed");fs::rename(tmp,dst);
}
void load_checkpoint(const fs::path& src,std::uint64_t hash,double alpha,double mass,double fa,
                     double target,double& epoch,double& step,Rates& r,State& y,BurstMonitor& mon,double& ratio){
    std::ifstream f(src);std::string magic,kind;int version,n,ref;std::uint64_t fingerprint;
    double a,m,g;
    f>>magic>>version>>n>>fingerprint>>kind>>a>>m>>g>>epoch>>step>>ref>>ratio;
    if(!f||magic!="AXION_SR_CHECKPOINT"||version!=1||n!=N||fingerprint!=hash||
       a!=alpha||m!=mass||g!=1./fa||!(epoch>0&&epoch<target)||!(step>=0)||ref<1||ref>14||
       kind=="bosenova_threshold" || !(ratio>=0 && ratio<1))
        throw std::runtime_error("incompatible, terminal, or invalid checkpoint");
    r.refm=ref;
    for(auto& z:y){f>>z;if(!std::isfinite(z))throw std::runtime_error("invalid checkpoint state");}
    for(auto& b:r.parked){int i=-1;f>>i;if(i!=0&&i!=1)throw std::runtime_error("invalid parked flag");b=i;}
    auto& e=mon.first;
    int seen=0;f>>seen>>e.level>>e.top_time>>e.low_time>>e.time>>e.crest>>e.trough>>e.recovered>>e.spin;
    if(!f||!(y[N]>=r.qlo&&y[N]<=r.qhi+1e-8)||e.level<0||e.level>=N||(seen!=0&&seen!=1))
        throw std::runtime_error("invalid checkpoint fields");
    if(seen && !(e.top_time>0&&e.top_time<=e.low_time&&e.low_time<=e.time&&e.time<=epoch))
        throw std::runtime_error("invalid checkpoint event time");
    mon.seen=seen;mon.trial_start=epoch;
}
