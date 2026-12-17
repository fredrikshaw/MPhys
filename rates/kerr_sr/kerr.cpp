// Massive scalar quasi-bound states on Kerr, in units GM=1, for m=l.
// Local Frobenius series at the future horizon and Taylor matching to a
// decaying exterior solution. See README for units, branch and width checks.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <vector>
#include <string>
#include <sstream>
#include <thread>
#include <atomic>
#include <mutex>
using Z=std::complex<double>;
constexpr Z I(0,1);
struct Pair {Z u,v;};  // R and x dR/dx, x=r-r+
inline bool finite(Z z){return std::isfinite(z.real()) && std::isfinite(z.imag());}
inline double sqr(double x){return x*x;}
inline double ladder(int j,int m){return (double(j*j-m*m))/(4.*j*j-1.);}

// Lowest eigenvalue of L^2+a^2 k^2 cos^2(theta) in the fixed m and parity block.
Z angular(int m,Z u) {
    const Z diag=m*(m+1.)+u*ladder(m+1,m);
    Z E=diag;
    for(int it=0;it<9;it++) {
        Z b=0;
        for(int j=m+24;j>m;j-=2)
            b=u*u*ladder(j,m)*ladder(j-1,m)/
                (j*(j+1.)+u*(ladder(j,m)+ladder(j+1,m))-E-b);
        const Z next=diag-b;
        if(abs(next-E)<1e-15)return next;
        E=next;
    }
    return E;
}
struct Match {Z f,w,k,K,h,dh,g,dg;double x,nn;};
struct Kerr {
    int n,l;
    double al,a;
    bool tight=false;
    Match shoot(Z nu) const {
        double b=std::sqrt(1.-a*a),d=2*b,rp=1+b,aa=al*al;
        Z k=(2*aa)/(nu+sqrt(nu*nu+8*aa)), w=sqrt(aa-k*k);
        Z L=angular(l,a*a*k*k);
        Z K=2*rp*w-a*l, s=-I*K/d;
        // Delta^2 R''+Delta Delta' R'+V R=0, V expanded about x=0.
        Z v4=-k*k, v3=2*aa+4*rp*v4, v2=-a*a*k*k-L+6*aa*rp+6*rp*rp*v4;
        Z v1=2.*(a*a*w*w-2*a*l*w+L)+2*rp*(-a*a*k*k-L)+
             6*aa*rp*rp+4*rp*rp*rp*v4;
        Z v0=K*K;
        int order=tight?66:48;
        Z h[76]{};
        Z v[]={v0/(d*d),v1/d,v2,v3*d,v4*d*d};
        h[0]=1;
        for(int j=1;j<=order;j++) {
            Z q=s+double(j-1);
            Z z=(q*(2.*q+1.)+v[1])*h[j-1];
            if(j>=2)z+=((q-1.)*q+v[2])*h[j-2];
            if(j>=3)z+=v[3]*h[j-3];
            if(j>=4)z+=v[4]*h[j-4];
            h[j]=-z/(double(j)*(double(j)+2.*s));
        }
        auto evaluate=[&](double t){
            Z p=h[order],dp=0;
            for(int j=order-1;j>=0;j--){dp=dp*t+p; p=p*t+h[j];}
            return Pair{p,dp};
        };
        const double x0=tight?.10:.15;
        auto H=evaluate(x0);
        H.v=x0*H.v+s*H.u;
        // The (x/d)^s phase is omitted. Its modulus is one for real w.
        const double xm=(n+std::sqrt(double(n*n-l*(l+1))))/std::abs(k);
        const double xmax=(4*n+(tight?65.:43.))/std::abs(k);
        auto propagate=[&](Pair y,double x){
            bool forward=x<xm;
            for(int pass=0;pass<800;pass++){
                double f=x/(x+d), f2=f*f;
                Z a0=v0/sqr(x+d), a1=v1*(x/sqr(x+d)), a2=v2*f2,a3=v3*(x*f2),a4=v4*(x*x*f2);
                Z c0=a0+a1+a2+a3+a4,c1=a1+2.*a2+3.*a3+4.*a4,c2=a2+3.*a3+6.*a4,c3=a3+4.*a4;
                double u1=2*(1+f),u2=1+4*f+f2,u3=2*f*(1+f),u4=f2;
                h[0]=y.u;h[1]=y.v;
                // Local expansion in t=(x-X)/X. Delta Delta' gives
                // exactly one half the derivative of the leading polynomial.
                h[2]=-0.5*((u1/2)*h[1]+c0*h[0]);
                h[3]=-((3*u1)*h[2]+(c0+u2)*h[1]+c1*h[0])/6.;
                h[4]=-((7.5*u1)*h[3]+(c0+4*u2)*h[2]+(c1+1.5*u3)*h[1]+c2*h[0])/12.;
                h[5]=-((14*u1)*h[4]+(c0+9*u2)*h[3]+(c1+5*u3)*h[2]+(c2+2*u4)*h[1]+c3*h[0])/20.;
                for(int j=4;j<=order-2;j++){
                    h[j+2]=-((u1*(j+1.)*(j+.5))*h[j+1]+(c0+u2*(j*j))*h[j]+
                             (c1+u3*(j-1.)*(j-.5))*h[j-1]+(c2+u4*(j-2.)*(j-1.))*h[j-2]+
                             c3*h[j-3]+a4*h[j-4])/((j+2.)*(j+1.));
                }
                double step=std::min(tight?.235:.3125, (tight?5.5:7.0)/(1.+std::sqrt(abs(c0))));
                double t=xm/x-1.;
                bool done=std::abs(t)<=step;
                if(!done)t=forward?step:-step;
                y=evaluate(t);
                y.v*=1.+t;
                if(done)return y;
                x*=1.+t;
            }
            throw std::runtime_error("radial expansion failed");
        };
        H=propagate(H,d*x0);
        Pair G=propagate({1.,nu-1.-k*xmax},xmax);
        // Scale the Wronskian by real norms to avoid overflow.
        double norm=std::hypot(abs(H.u),abs(H.v))*std::hypot(abs(G.u),abs(G.v));
        return {(H.v*G.u-H.u*G.v)/norm,w,k,K,H.u,H.v,G.u,G.v,xm,norm};
    }
    struct Root {Z nu,w;double error; int it;};
    // In the strongly damped regime the ingoing expansion can become
    // ill-conditioned. Track those poles with the radial continued fraction.
    std::pair<Z,Z> cf(Z nu) const {
        const double b=std::sqrt(1-a*a);
        Z q=-2*al*al/(nu+sqrt(nu*nu+8*al*al));
        Z w=sqrt(al*al-q*q), L=angular(l,a*a*q*q),p=w-I*q,s=2.*I*(w-a*l/2.)/b;
        Z c0=1.-2.*I*w-s;
        Z c1=-4.+4.*I*(w-I*q*(1.+b))+2.*s-2.*(w*w+q*q)/q;
        Z c2=3.-2.*I*w-2.*(q*q-w*w)/q-s;
        Z c3=2.*I*p*p*p/q+2.*p*p*b+q*q*a*a+2.*I*q*a*double(l)-L-1.-
             p*p/q+2.*q*b+s*(p*p/q+1.);
        Z c4=p*p*p*p/(q*q)+2.*I*w*p*p/q-s*p*p/q,t=-1.;
        for(double j=tight?12000:3600;j>0;j--)
            t=(j*(j+c2-3.)+c4)/(j*(-2*j+c1+2.)+c3-(j+1.)*(j+c0)*t);
        return {c3-c0*t,w};
    }
    Root broad(Z seed) const {
        Z z=seed;
        double h=1e-6;
        for(int it=0;it<24;it++) {
            auto [value,w]=cf(z);
            Z grad=(cf(z+h).first-cf(z-h).first)/(2*h);
            Z step=value/grad;
            if(!finite(step))break;
            if(abs(step)<2.e-12)return {z,w,abs(step),it};
            if(abs(step)>.035)step*=.035/abs(step);
            z-=step;
        }
        return {z,0.,1.,25};
    }
    Root solve(Z seed) const {
        return std::abs(seed.imag())>.005 ? broad(seed) : root(seed);
    }
    Root root(Z seed) const {
        Z z=seed;
        double gap=1e-6;
        auto m=shoot(z);
        for(int it=0;it<25;it++) {
            if(!finite(m.f))break;
            Z grad=(shoot(z+gap).f-shoot(z-gap).f)/(2*gap);
            if(!finite(grad)||abs(grad)<1.e-9)break;
            Z step=m.f/grad;
            if(abs(step)<5.e-13) {
                z-=step;
                m=shoot(z);
                if(std::abs(z.imag())<2e-6){
                    // For a real frequency, the conserved radial current
                    // Im(conj(R) Delta R') = -K_+ determines the tiny width.
                    z=Z(z.real(),0);
                    m=shoot(z);
                    auto phase=std::conj(m.h)/abs(m.h);
                    double gradreal=real(phase*(shoot(z+gap).f-shoot(z-gap).f))/(2*gap);
                    double imagF=-real(m.K)*real(m.g)/((m.x+2*std::sqrt(1-a*a))*abs(m.h)*m.nn);
                    double imnu=-imagF/gradreal;
                    double dwdnu=real(m.k*m.k*m.k/(m.w*(al*al+2.*m.k*m.k)));
                    return {{z.real(),imnu},{real(m.w),imnu*dwdnu},abs(real(m.f*phase)/gradreal),it};
                }
                return {z,m.w,abs(m.f/grad),it};
            }
            if(abs(step)>.045)step*=.045/abs(step);
            z-=step;
            m=shoot(z);
        }
        return {z,m.w,1.,25};
    }
};
using Level=std::pair<int,int>;
std::vector<Level> levels(){
    std::vector<Level> states;
    for(int l=1;l<=7;l++)for(int n=l+1;n<=8;n++)states.push_back({n,l});
    for(int l:{8,10,12,14})states.push_back({l+1,l});
    return states;
}
Z hydro_nu(int n,int l,double a,double x){
    return n-6.*x*x/(2*l+1)+2*a*x*x*x/((l+.5)*(l+1));
}
void emit(std::ostream &out,const Kerr& k,Kerr::Root r){
    out<<std::setprecision(17)<<k.n<<" "<<k.l<<" "<<k.a<<" "<<k.al<<" "<<r.nu.real()<<" "<<r.nu.imag()<<" "<<r.w.real()<<" "<<r.w.imag()<<" "<<r.error<<" "<<r.it<<"\n";
}
std::string track(int n,int l,double a,bool tight,double last=1.2) {
    std::ostringstream buf;
    Z z=double(n), dz=0;
    double prev=0,step=0;
    for(int ix=0; ix<=120; ++ix){
        double x=ix==0?.007:ix/100.;
        if(x>last+1e-12)break;
        auto pred=ix<=2?hydro_nu(n,l,a,x):z+dz*((x-prev)/step);
        Kerr k{n,l,x,a,tight};
        auto r=k.solve(pred);
        if (r.error>1.e-8 || !finite(r.nu) || abs(r.nu-pred)>.03 || !finite(r.w)) {
            // Subdivide the continuation step and recompute at higher resolution.
            for(int div:{4,16}){
                auto zi=z;
                for(int j=1;j<=div;j++){
                    Kerr mid{n,l,prev+(x-prev)*j/div,a,true};
                    r=mid.solve(zi+(pred-z)/double(div));
                    if(r.error>1.e-8 || !finite(r.nu) || abs(r.nu-zi)>.05)break;
                    zi=r.nu;
                }
                if(r.error<=1.e-8 && finite(r.nu) && abs(r.nu-pred)<.03)break;
            }
        }
        if (r.error>1.e-8 || !finite(r.nu) || abs(r.nu-pred)>.03 || !finite(r.w) ||
            !(r.w.real()>0 && r.w.real()<x) || (a*l/2./(1+sqrt(1-a*a))-r.w.real())*r.w.imag()<=0.) {
            std::ostringstream s;
            s<<"invalid mode "<<n<<" "<<l<<" spin "<<a<<" alpha "<<x<<" predict "<<pred<<" result "<<r.nu<<" "<<r.w<<" error "<<r.error;
            throw std::runtime_error(s.str());
        }
        dz=r.nu-z;z=r.nu;step=x-prev;prev=x;
        emit(buf,k,r);
    }
    return buf.str();
}
int main(int argc,char** argv) {
    if(argc==1){
        int n,l,refine; double a,x,u,v;
        while(std::cin>>n>>l>>a>>x>>u>>v>>refine){
            Kerr k{n,l,x,a,bool(refine)};
            emit(std::cout,k,k.solve(Z(u,v)));
        }
        return 0;
    }
    // Thread work units are individual spin and (n,l) tracks.
    if(argc<4){std::cerr<<"Usage: kerr OUTPUT WORKERS TIGHT [SPIN_INDEX ...]\n";return 1;}
    auto states=levels();
    std::vector<int> spins;
    for(int i=4;i<argc;i++)spins.push_back(std::stoi(argv[i]));
    if(spins.empty()) for(int i=0;i<100;i++)spins.push_back(i);
    const int total=states.size()*spins.size();
    std::vector<std::string> result(total);
    std::atomic<int> next(0),errors(0);
    std::mutex messages;
    std::vector<std::thread> pool;
    auto work=[&](){
        while(true){
            int j=next++;
            if(j>=total)break;
            auto [n,l]=states[j%states.size()];
            try {
                result[j]=track(n,l,spins[j/states.size()]/100.,std::stoi(argv[3])!=0);
            }catch(const std::exception &e){
                std::lock_guard<std::mutex> lock(messages);
                errors++;
                std::cerr<<e.what()<<"\n";
            }
            if(j%320==319)std::cerr<<"tracks "<<j+1<<"/"<<total<<"\n";
        }
    };
    for(int i=0;i<std::stoi(argv[2]);i++)pool.emplace_back(work);
    for(auto& t:pool)t.join();
    std::ofstream output(argv[1]);
    for(auto &s:result)output<<s;
    if(errors || !output){std::cerr<<"failed tracks "<<errors<<"\n";return 1;}
}
