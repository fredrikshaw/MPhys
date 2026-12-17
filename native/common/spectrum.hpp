#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <istream>
#include <stdexcept>
#include <vector>

// Real scalar spectrum of Baumann et al., arXiv:1908.10370 (2.28-29).
// All modes are indexed by the solver's original table row. No spin or
// occupation-dependent frequency shift enters through this order.
template<int Count>
struct ScalarSpectrum {
    int n[Count], l[Count], m[Count], reference=0;
    double c2[Count], c4[Count];
    struct Phase { double slope, octupole; };
    std::vector<Phase> phase;
    void read_spectrum(std::istream& in, const std::vector<std::array<int,2>>& pairs) {
        for(int i=0;i<Count;++i){
            const double nn=n[i]*n[i];
            c2[i]=-.5/nn;
            c4[i]=(15./8.-3.*n[i]/(l[i]+.5))/(nn*nn);
        }
        for(auto [i,j]:pairs){
            double w;
            if(!(in>>w) || !(w==-1. || (w>=0. && w<=1.)))
                throw std::runtime_error("Missing or invalid transition moment weight");
            phase.push_back({(c4[i]-c4[j])/(c2[i]-c2[j]), w});
        }
    }
    double energy(int i,double a2) const {return 1.+a2*(c2[i]+a2*c4[i]);}
    double gap(int i,int j,double a2) const {
        return a2*((c2[i]-c2[j])+a2*(c4[i]-c4[j]));
    }
    // Apply phase-space changes analytically after interpolation of the
    // positive Bohr coefficients. The sign chooses the physical upper state.
    double correction(int channel,double a2) const {
        if(channel<Count) return (1.+a2*c2[channel])/energy(channel,a2);
        auto [slope,w]=phase[channel-Count];
        double r=1.+a2*slope, r2=r*r;
        return w<0. ? 1./r : r*r2*r2*((1.-w)+w*r2);
    }
    // The spin variable is u = Omega_H/mu - E_ref/m_ref. Tracking the
    // nearest *level* instead of m alone keeps a tiny margin representable
    // even when overtones in one m family have distinct saturation spins.
    double threshold(int i,double a2) const {return energy(i,a2)/m[i];}
    double threshold_slope(double q,double a2) const {
        return (2.*a2/q)*(c2[reference]+2.*a2*c4[reference])/m[reference];
    }
    double margin(int i,double u,double a2) const {
        if(i==reference) return m[i]*u;
        return m[i]*u + (m[i]*threshold(reference,a2)-energy(i,a2));
    }
    int nearest(double v,double a2) const {
        int best=0;
        double d=std::abs(v-threshold(best,a2));
        for(int i=1;i<Count;i++){
            double z=std::abs(v-threshold(i,a2));
            if(z<d){d=z;best=i;}
        }
        return best;
    }
    bool recenter(double& u,double a2){
        const double v=u+threshold(reference,a2);
        const int best=nearest(v,a2);
        const double delta=v-threshold(best,a2);
        if(best==reference || std::abs(delta)>=.75*std::abs(u))return false;
        reference=best;u=delta;return true;
    }
};
