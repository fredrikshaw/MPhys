#pragma once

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
    bool next(int i,double t,const State& y,double seed,double spin,Rebound& event,double dex=.5) {
        const double amplitude=dex*std::log(10.), minimum=seed+std::log(100.);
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
    // A changing mean occupation can masquerade as a decaying peak. Use
    // peak-to-trough excursions in log N, not the absolute crest heights.
    // Compare the median of the first and last thirds, and also the
    // recent slope, so a transient that has just started damping survives.
    static bool damping(const std::vector<Rebound>& h, std::size_t window=17) {
        const auto n=std::min(window,h.size());
        if(n<3) return false;
        const auto first=h.size()-n;
        auto size=[&](std::size_t i){return h[i].crest-h[i].trough;};
        auto median=[&](std::size_t start,std::size_t width){
            std::array<double,17> values{};
            for(std::size_t i=0;i<width;++i) values[i]=size(start+i);
            std::sort(values.begin(),values.begin()+width);
            return .5*(values[(width-1)/2]+values[width/2]);
        };
        const auto width=std::max<std::size_t>(1,n/3);
        const double early=median(first,width), late=median(h.size()-width,width);
        if(late < .99*early) return true;
        const auto i=h.size()-1;
        return size(i)<size(i-1) && size(i-1)<size(i-2) && size(i)<.995*size(i-2);
    }

    // A scan may stop at an earlier, explicitly marked window. Require
    // five similar periods in a single level and at least another 32 of
    // those periods before the requested endpoint. Do not assume a steady
    // amplitude, spin or continuation beyond the observed cycles.
    bool repeated(int level, double target, unsigned rebounds=6) const {
        const auto& h = recent[level];
        if (rebounds < 2 || h.size() < rebounds || damping(h,rebounds)) return false;
        double low = INFINITY, high = 0;
        for (auto k = h.size() - rebounds + 1; k < h.size(); ++k) {
            const double period = h[k].top_time - h[k-1].top_time;
            low = std::min(low, period);
            high = std::max(high, period);
        }
        return low > 0 && high < 1.4*low && target - h.back().time >= 32*high;
    }
    // Distinct levels can cycle with quite different periods. Require
    // three separate large drops with recovery in each of three levels
    // within 0.01% of the age. A stop is an observed cluster of rebounds,
    // not a prediction of a stationary cycle or the unobserved signal.
    bool multilevel(double now, double target) const {
        if (target < 1.01*now) return false;
        int levels = 0;
        for (const auto& h : recent) {
            int count_here = 0;
            for (const auto& event : h) {
                if (event.top_time >= now*0.9999 &&
                    event.crest-event.trough >= std::log(10.))
                    ++count_here;
            }
            if (count_here >= 3 && !damping(h,count_here) && ++levels >= 3) return true;
        }
        return false;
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
        return !damping(h) && low>0 && high<1.4*low && large-small<.1*std::log(10.)
            && maxspin-minspin<1.6e-6 && (target-b.time)/last_period>4096
            && estimated_seconds>30.;
    }
};
