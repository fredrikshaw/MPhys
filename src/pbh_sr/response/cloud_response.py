"""Frozen-cloud first-order scalar Kerr response for p+p -> j + horizon (m_out=0).
Lengths x=r/a_B with a_B=1/(mu*alpha). Scalar spatial modes have unit L2 norm.
"""
from functools import lru_cache
from math import pi
import numpy as np
from scipy.linalg import solve_banded, eigh
from scipy.special import sph_harm_y, eval_genlaguerre, gammaln, roots_legendre

@lru_cache(None)
def angular_basis(m, lmin, lmax):
    z, weights = roots_legendre(72)
    L=np.arange(lmin,lmax+1,2)
    Y=np.stack([sph_harm_y(int(l),m,np.arccos(z),0).real for l in L])
    w=2*pi*weights
    return L,Y,(Y*(w*z*z))@Y.T,w,z

def angular(m,lmin,lmax,a,alpha,omega):
    L,Y,z2,weights,z=angular_basis(m,lmin,lmax)
    vals,vecs=eigh(np.diag(L*(L+1))+a*a*(alpha*alpha-omega.real**2)*z2)
    signs=np.where(np.diag(vecs)<0,-1.,1.)
    return vals, (vecs*signs).T@Y

def nr_rad(x,n,l):
    u=2*x/n
    return (2/n)**1.5*np.exp(.5*(gammaln(n-l)-np.log(2*n)-gammaln(n+l+1))-u/2)*u**l*eval_genlaguerre(n-l-1,2*l+1,u)

class Radial:
    def __init__(self,alpha,a,points=2200,xmax=210.,inner=1e-7):
        self.alpha,self.a=alpha,a
        self.rplus=1+np.sqrt(1-a*a)
        self.d0=2*np.sqrt(1-a*a)
        self.xp=alpha**2*self.rplus
        s=np.linspace(np.log(inner*alpha**2),np.log(xmax-self.xp),points)
        self.h=s[1]-s[0];self.y=np.exp(s);self.x=self.xp+self.y
        self.r=self.x/alpha**2
        self.d=alpha**2*self.d0;self.g=self.y/(self.y+self.d)
        # dx=x'(s)ds; trapezoidal integral on the uniform log grid.
        self.weight=self.x**2*self.y*self.h
        self.weight[[0,-1]]*=.5

    def matrix(self,w,m,lam):
        a=self.a;alpha=self.alpha;r=self.r;g=self.g;h=self.h
        k=(r*r+a*a)*w-a*m
        v=(alpha**2*k/(self.y+self.d))**2+g*(2*a*m*w-a*a*w*w-alpha**2*r*r-lam)
        b=np.zeros((3,len(r)),complex)
        b[1]=-2/h**2+v
        b[0,1:]=1/h**2+g[:-1]/(2*h);b[2,:-1]=1/h**2-g[1:]/(2*h)
        sigma=(2*self.rplus*w-a*m)/self.d0
        b[1,0]=1;b[0,1]=-np.exp(1j*sigma*h)
        b[1,-1]=1;b[2,-2]=0
        return b

    @staticmethod
    def apply(b,y):
        v=b[1]*y
        v[:-1]+=b[0,1:]*y[1:];v[1:]+=b[2,:-1]*y[:-1]
        return v

    def bound(self,state,lpad,hydrogenic):
        n,l,m=state;alpha=self.alpha
        w=complex(alpha*(1-.5*(alpha/n)**2))
        ref=nr_rad(self.x,n,l);R=ref.astype(complex)
        if hydrogenic:
            ang=angular_basis(m,l,l)[1][0]
        else:
            def matrix(w):
                eig,_=angular(m,l,l+lpad,self.a,alpha,w)
                return self.matrix(w,m,eig[0])
            anchor=int(np.argmax(abs(ref)*self.x))
            for _ in range(14):
                b=matrix(w);dw=alpha*1e-7
                db=(matrix(w+dw)-matrix(w-dw))/(2*dw)
                v=solve_banded((1,1),b,self.apply(db,R))
                corr=-R[anchor]/v[anchor]
                R=-corr*v;w+=corr
                if abs(corr)<1e-13*alpha:break
            else:raise ArithmeticError(f'Bound-mode iteration failed: {state}, {alpha}, {self.a}')
            _,angs=angular(m,l,l+lpad,self.a,alpha,w)
            ang=angs[0]
        R/=np.sqrt(np.sum(abs(R)**2*self.weight))
        overlap=abs(np.sum(R*ref*self.weight))/np.sqrt(np.sum(ref**2*self.weight))
        if overlap<.95 or not 0<w.real<alpha:raise ArithmeticError((state,w,overlap))
        return w,R,ang

def response(alpha,spin,pump,final,points=2200,xmax=210.,inner=1e-7,lpad=4,hydrogenic=False,profile=False,return_flux=False,spatial=False):
    """Dimensionless norm coefficient; multiply by alpha*mu²*Np*sqrt(Nj/Ncloud)/(4F²)."""
    grid=Radial(alpha,spin,points,xmax,inner)
    wp,rp,ap=grid.bound(pump,lpad,hydrogenic); wj,rj,aj=grid.bound(final,lpad,hydrogenic)
    m=2*pump[2]-final[2]
    assert m==0
    w=2*wp.real-wj.real
    if not 0<w<alpha: raise ValueError('Channel does not have a decaying asymptotic solution')
    lmax=2*pump[1]+final[1]+lpad
    eig,ang=angular(0,0,lmax,spin,alpha,w)
    _,_,_,weights,z=angular_basis(0,0,lmax)
    src_ang=ap**2*aj
    c=ang@(weights*src_ang);d=ang@(weights*z*z*src_ang)
    src_r=rp**2*rj.conj()
    radial_power=np.zeros(len(grid.x))
    horizon=[]
    multipoles=[]
    for lam,cc,dd in zip(eig,c,d):
        rhs=-grid.g*src_r*(grid.x**2*cc+spin**2*alpha**4*dd)
        rhs[[0,-1]]=0
        u=solve_banded((1,1),grid.matrix(w,0,lam),rhs)
        radial_power+=abs(u)**2
        horizon.append(abs(u[0])**2)
        if spatial: multipoles.append(u)
    norm=np.sqrt(np.sum(radial_power*grid.weight))
    if spatial:
        return dict(x=grid.x, quadrature_weights_x2_dx=grid.weight, cos_theta=z,
                    angular_modes_m0=ang, driven_radial_modes=np.array(multipoles),
                    pump_radial=rp, final_radial=rj, pump_angular=ap, final_angular=aj,
                    omega_p_GM=wp, omega_j_GM=wj, omega_drive_GM=w, response_norm=norm)
    if return_flux: return norm,np.asarray(horizon)*w*grid.rplus*alpha**10/8
    if profile: return norm,grid.x,radial_power,wp,wj
    return norm
