#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

// Only the quartic contact terms in the four named continuum channels.
// A closed final state has zero flux. An unavailable WKB solution is never
// silently replaced by zero. Qualities are ORed only over accepted steps.
class EscapeGrid {
    enum Flag : unsigned { sensitive=1, broad=2, stationary=4, edge=8, closed=16, outside=32 };
    struct Node {
        double lograte=0., gap=0.;
        unsigned quality=0;
        bool present=false;
    };
    static constexpr int spins=100, alphas=121, channels=4;
    std::array<Node,spins*alphas*channels> data{};
    bool use_stationary=false;
    static double alpha_at(int i) {return i ? i/100. : .007;}
    const Node& at(int s,int i,int p) const {
        return data[(s*alphas+i)*channels+p];
    }
public:
    bool enabled=false, extended=false;
    static int process(int i,int j,int k) {
        if(i>j) std::swap(i,j);
        if(i==322 && j==322 && k==211) return 0;
        if(i==322 && j==544 && k==211) return 1;
        if(i==544 && j==544 && k==211) return 2;
        if(i==544 && j==544 && k==311) return 3;
        return -1;
    }
    void load(const char* path,bool fallback) {
        if (!path) return;
        use_stationary=fallback;
        const std::array<std::string,4> names={"322_322_211_Inf","322_544_211_Inf","544_544_211_Inf","544_544_311_Inf"};
        std::ifstream input(path);
        std::string line;
        if(!std::getline(input,line) || line.find("spin,alpha,channel,rate,stationary_rate,outer_rate,refined_rate,gap,width_binding,radial_ok,status")!=0)
            throw std::runtime_error("Invalid escape grid header");
        while(std::getline(input,line)) {
            if(line.empty()) continue;
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream row(line);
            double a,x,st,gap;
            std::string name,rate,t1,t2,t3,t4,status;
            if(!(row>>a>>x>>name>>rate>>st>>t1>>t2>>gap>>t3>>t4>>status))
                throw std::runtime_error("Malformed escape grid");
            int s=std::lround(a*100),i=std::abs(x-.007)<1e-10 ? 0 : std::lround(x*100);
            int p=std::find(names.begin(),names.end(),name)-names.begin();
            if(p>=channels || i<0 || i>=alphas || s<0 || s>=spins ||
               std::abs(x-alpha_at(i))>1e-10 || std::abs(a-s/100.)>1e-10)
                throw std::runtime_error("Unexpected escape grid coordinate or channel");
            Node& v=data[(s*alphas+i)*channels+p];
            if(v.present) throw std::runtime_error("Duplicate escape grid coordinate");
            extended|=i==0;
            v.present=true;
            v.gap=gap;
            double r=std::stod(rate);
            if(status=="closed") v.quality=closed;
            else if(status=="sensitive") v.quality=sensitive;
            else if(status=="broad_or_distorted") v.quality=broad;
            else if(status=="wkb_unavailable") {v.quality=stationary; r=st;}
            else if(status!="stable") throw std::runtime_error("Unknown escape grid flag");
            if(!std::isfinite(gap) || !std::isfinite(r) ||
               ((v.quality==closed) ? (gap>0 || r!=0) : (gap<=0 || r<=0)))
                throw std::runtime_error("Invalid escape coefficient");
            if(r>0) v.lograte=std::log(r);
        }
        for(int s=0;s<spins;s++) for(int i=extended?0:1;i<alphas;i++) for(int p=0;p<channels;p++)
            if(!at(s,i,p).present) throw std::runtime_error("Incomplete escape grid");
        enabled=true;
    }
    struct Sample {double value; unsigned flags;};
    Sample sample(double a,double x,int p,bool need_value=true) const {
        const int low=extended?0:1;
        if(!std::isfinite(a)||!std::isfinite(x))return {0.,outside};
        const unsigned invalid=(a<0. || a>.99 || x<alpha_at(low) || x>1.20) ? unsigned(outside) : 0u;
        a=std::clamp(a,0.,.99); x=std::clamp(x,alpha_at(low),1.2);
        int s=std::min(int(100*a),98), i=std::clamp(int(100*x),low,119);
        double fs=100*a-s, fx=std::log(x/alpha_at(i))/std::log(alpha_at(i+1)/alpha_at(i));
        const Node *v[4]={&at(s,i,p),&at(s+1,i,p),&at(s,i+1,p),&at(s+1,i+1,p)};
        double w[4]={(1-fx)*(1-fs),(1-fx)*fs,fx*(1-fs),fx*fs};
        double sum=0, norm=0, gap=0;
        unsigned flags=invalid;
        for(int j=0;j<4;++j) {
            if(w[j]<=1.e-13)continue;
            gap += v[j]->gap*w[j];
            if(v[j]->quality==closed) continue;
            flags|=v[j]->quality;
            norm+=w[j];
            sum+=v[j]->lograte*w[j];
        }
        // Test energy conservation before evaluating the log-rate interpolant.
        // At a mixed boundary retain open-side samples only, and flag it.
        if(norm>0 && norm<1.-1.e-11)flags|=edge;
        if(gap<=0 || norm==0) return {0.,invalid|closed|(flags&edge)};
        return {need_value ? std::exp(sum/norm) : 0.,flags};
    }
    bool allowed(unsigned flags) const {
        return !(flags & outside) && (use_stationary || !(flags & stationary));
    }
    unsigned check(double a,double x) const {
        unsigned flags=0;
        if(enabled)for(int p=0;p<channels;p++)flags|=sample(a,x,p,false).flags;
        return flags;
    }
};
