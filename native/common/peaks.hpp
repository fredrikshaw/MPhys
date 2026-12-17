#pragma once

// Both peak solvers supply their own Rates and Row types. The same eligibility,
// strain and half-maximum calculations apply to either set of trajectories.
static std::vector<Row> trajectory;
static std::ofstream report_file;
static std::string label(const Rates &r, int i) {
    return std::to_string(r.n[i])+std::to_string(r.l[i])+std::to_string(r.m[i]);
}
static void emit(const Rates &r, double mass, int ia, const std::string &strength, int k, const std::string &reason, double bn, bool full) {
    const double distance=3.086e19/1.616e-35;
    double unit=mass*mass_unit/distance;
    double f0=r.alpha0/(mass*mass_unit*5.391e-44*2*M_PI);
    int count=trajectory.size();
    std::vector<double> t(count),h(count);
    std::array<double,N> strongest;
    strongest.fill(-1.e300);
    for(int p=0;p<count;p++) {
        t[p]=trajectory[p][0]*r.unit;
        for(int j=0;j<N;j++) strongest[j]=std::max(strongest[j],trajectory[p][1+j]);
    }
    std::string prefix=strength+","+std::to_string(ia)+","+std::to_string(k)+",";
    for(int c=0;c<N+r.nt;c++) {
        int i=c<N?c:r.pairs[c-N][0], j=c<N?c:r.pairs[c-N][1];
        int ni=r.n[i],nj=r.n[j];
        if(!full && !(ni==4 && nj==3 && r.l[i]==2 && r.l[j]==2))continue;
        if(ni>8 || nj>8 || strongest[i]<=r.seed+1.e-12 || strongest[j]<=r.seed+1.e-12) continue;
        auto eligible=[&](int p){return std::min(trajectory[p][i+1],trajectory[p][j+1])>=r.seed-1.e-12;};
        double best=-1,freq=0;
        int peak=-1;
        bool reversed=false;
        double maxpop=-1.e300;
        for(auto &row:trajectory) if(std::min(row[i+1],row[j+1])>=r.seed-1.e-12)maxpop=std::max(maxpop,row[i+1]+row[j+1]);
        for(int p=0;p<count;p++) {
            const auto& row=trajectory[p];
            double logpop=row[i+1]+row[j+1];
            if(logpop<maxpop-60 || !eligible(p)){ h[p]=0; continue; }
            const double q=row[N+1],a=r.alpha0*q;
            const double gap=i==j ? 2*r.energy(i,a*a) : r.gap(i,j,a*a);
            const int daughter=gap<0 ? i : j;
            if (i!=j && row[daughter+1]-r.seed<37.)
                logpop+=std::log1p(std::exp(r.seed-row[daughter+1]));
            const double omega=std::abs(gap);
            h[p]=omega==0 ? 0 : unit*std::exp(0.5*logpop)*std::sqrt(8*std::abs(r.gw(c,q))/omega);
            if(h[p]>best){best=h[p];peak=p;freq=f0*omega;reversed=gap<0;}
        }
        if(best<=0 || peak<0 || std::min(trajectory[peak][i+1],trajectory[peak][j+1])<=r.seed+1.e-12) continue;
        int left=peak,right=peak;
        while(left>0 && h[left-1]>=.5*best)left--;
        while(right<count-1 && h[right+1]>=.5*best)right++;
        bool lc=!left || !eligible(left-1),rc=right==count-1 || !eligible(right+1);
        auto cross=[&](int a,int b){return t[a]+(t[b]-t[a])*(.5*best-h[a])/(h[b]-h[a]);};
        double t1=lc?t[left]:cross(left,left-1);
        double t2=rc?t[right]:cross(right,right+1);
        if(!(t2>t1))continue;
        report_file<<prefix<<label(r,reversed?j:i)<<(i==j?"":"->"+label(r,reversed?i:j))<<","<<best<<","<<freq<<","<<t2-t1<<","<<t[peak]<<","<<lc<<","<<rc<<","<<(peak==count-1)<<","<<right-left+1<<","<<reason<<","<<t.back()<<"\n";
    }
    report_file.flush();
}
