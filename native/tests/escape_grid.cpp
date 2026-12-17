// Standalone checks for the spin-dependent quartic rate lookup.
#include "../interacting/escape_grid.hpp"
#include <cassert>

int main(int argc,char **argv) {
    if(argc!=2) return 1;
    static EscapeGrid strict, approximate;
    strict.load(argv[1],false);
    approximate.load(argv[1],true);
    assert(strict.enabled && strict.extended);
    assert(strict.process(544,322,211)==1);
    assert(strict.process(544,544,311)==3);
    assert(strict.process(322,322,544)==-1);
    const double ref[4]={3.3383841098660886e-12,7.73081486056192e-15,
                         3.724296405127879e-17,5.89233515867139e-15};
    for(int p=0;p<4;p++){
        const auto v=strict.sample(.69,.38,p);
        assert(v.flags==1 && std::abs(v.value/ref[p]-1.)<1e-12);
        assert(strict.sample(.69,.009,p).value>0.);
        const double midpoint=std::sqrt(.1*.11);
        const double a=strict.sample(.69,.10,p).value;
        const double b=strict.sample(.69,.11,p).value;
        assert(std::abs(strict.sample(.69,midpoint,p).value/std::sqrt(a*b)-1.)<1.e-12);
    }
    assert(strict.sample(.69,.85,0).value==0.);
    const auto v=strict.sample(.69,.82,0);
    assert(v.flags&4);
    assert(!strict.allowed(v.flags) && approximate.allowed(v.flags));
    assert(approximate.sample(.69,.82,0).value>0.);
    assert(!strict.allowed(strict.check(.7,.005)));
    assert(!approximate.allowed(approximate.check(1.,.2)));
    return 0;
}
