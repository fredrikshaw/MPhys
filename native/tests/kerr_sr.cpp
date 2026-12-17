#include "../common/kerr_sr.hpp"
#include <iostream>
#include <iomanip>
#include <cassert>
int main(){
    auto &table=KerrSRTable::current();assert(table.enabled());
    GrowthSpectrum<32> r;
    for(int i=0;i<32;i++){
        r.n[i]=table.ids[i][0];r.l[i]=r.m[i]=table.ids[i][1];
    }
    r.setup_growth(.1);
    double rate[32],freq[32];
    std::cout<<std::setprecision(17);
    int n,l;double x,a;
    while(std::cin>>n>>l>>a>>x){
        int j=table.index(n,l,l);
        double v=a/(2*(1+sqrt(1-a*a))*x);
        r.reference=j;
        double vstar=r.threshold(j,x*x);
        r.growth(x,a,v-vstar,rate,freq);
        std::cout<<rate[j]<<" "<<freq[j]<<" "<<vstar<<"\n";
        r.growth(x,a,0.,rate,freq);assert(rate[j]==0.);
        r.growth(x,a,1e-22,rate,freq);assert(rate[j]>0.);
        r.growth(x,a,-1e-22,rate,freq);assert(rate[j]<0.);
    }
}
