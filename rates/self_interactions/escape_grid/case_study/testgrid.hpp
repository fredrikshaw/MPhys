#include <cstdlib>
#include <limits>
struct TestGrid {
    double tab[100][121][4]{};
    bool enabled=false;
    TestGrid() {
        const char *name=std::getenv("EXPERIMENT");
        if(!name)return;
        std::ifstream in(name);
        int spin,alpha,p;
        double val;
        while (in>>spin>>alpha>>p>>val) {
            if (spin<0||spin>=100||alpha<1||alpha>120||p<0||p>=4||!(val>0))
                throw std::runtime_error("Invalid trial coefficients");
            tab[spin][alpha][p]=val;
        }
        enabled=true;
    }
    double lookup(double spin,double alpha,int p)const {
        int s=std::clamp(int(spin*100),0,98), i=std::clamp(int(alpha*100),1,119);
        if(spin<0||spin>.99||alpha<.01||alpha>1.20)throw std::runtime_error("out of range");
        double fs=100*spin-s,fx=std::log(alpha*100/i)/std::log1p(1./i);
        auto row=[&](int j) {
            double l=tab[j][i][p],r=tab[j][i+1][p];
            if(l<=0||r<=0)throw std::runtime_error("no valid coefficient");
            return std::log(l)+fx*std::log(r/l);
        };
        return std::exp((1-fs)*row(s)+fs*row(s+1));
    }
} grid;
