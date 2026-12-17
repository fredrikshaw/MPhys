#include "../common/burst_monitor.hpp"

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
    f<<std::setprecision(17)<<"AXION_SR_CHECKPOINT 3 "<<N<<" "<<fingerprint<<" "<<kind<<"\n"
     <<alpha<<" "<<mass<<" "<<1./fa<<" "<<tau<<" "<<step<<" "<<r.reference<<" "<<ratio<<"\n";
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
    if(!f||magic!="AXION_SR_CHECKPOINT"||version!=3||n!=N||fingerprint!=hash||
       a!=alpha||m!=mass||g!=1./fa||!(epoch>0&&epoch<target)||!(step>=0)||ref<0||ref>=N||
       kind=="bosenova_threshold" || !(ratio>=0 && ratio<1))
        throw std::runtime_error("incompatible, terminal, or invalid checkpoint");
    r.reference=ref;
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
