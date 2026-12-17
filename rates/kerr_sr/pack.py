"""Turn matched scalar eigenvalues into signed rates and a threshold-safe native lookup."""
import argparse
from pathlib import Path
from math import factorial as fac
import numpy as np
from scipy.interpolate import CubicSpline

def analytic(n,l,x,a):
    c=2**(4*l+1)*fac(l+n)/(n**(2*l+4)*fac(n-l-1))*(fac(l)/(fac(2*l)*fac(2*l+1)))**2
    rp=1+np.sqrt(1-a*a)
    E=1-x*x/(2*n*n)+x**4*(15/8-3*n/(l+.5))/n**4
    margin=l*a/(2*rp)-x*E
    factor=2*rp*c*x**(4*l+4)
    for j in range(1,l+1):
        factor=factor*(j*j*(1-a*a)+(2*rp*margin)**2)
    return factor*margin

def critical(spin,x,l,E):
    # A critical value of Omega_H/mu gives a nonsingular spin coordinate.
    # If no zero occurs on [0,.99], reference the real energy at the top edge.
    cs=CubicSpline(spin,E,axis=0)
    lo=np.zeros(len(x));hi=np.full_like(x,spin[-1])
    def values(s):
        i=np.clip((100*s).astype(int),0,len(spin)-2)
        d=s-spin[i]
        a,b,c,e=cs.c[:,i,np.arange(len(x))]
        return ((a*d+b)*d+c)*d+e
    for _ in range(54):
        s=(lo+hi)*.5
        grow=l*s/(2*(1+np.sqrt(1-s*s)))>values(s)*x
        hi=np.where(grow,s,hi)
        lo=np.where(grow,lo,s)
    return values(hi)/l

def pack(file,refined,output):
    raw=np.loadtxt(file).reshape(100,32,121,10)
    high=np.loadtxt(refined).reshape(raw.shape)
    if not (np.isfinite(raw).all() and np.isfinite(high).all() and np.array_equal(raw[...,:4],high[...,:4])):
        raise ValueError("Missing or mismatched coordinates")
    err=abs(raw[...,7]/high[...,7]-1)
    print("Refinement, median and worst",np.median(err),np.max(err),"absolute energy",np.max(abs(raw[...,6]-high[...,6])))
    print("Worst node",raw.reshape(-1,10)[err.argmax()])
    if err.max()>1e-4 or np.max(abs(raw[...,6]-high[...,6]))>1e-10:
        raise ValueError('Check radial convergence')
    arr=high.transpose(2,0,1,3)
    levels=arr[0,0,:,:2].astype(int)
    x=arr[:,0,0,3]
    a=arr[0,:,0,2]
    assert np.array_equal(x,np.r_[.007,np.arange(1,121)/100])
    assert np.array_equal(a,np.arange(100)/100)
    assert np.all(arr[:,:,:,:2]==levels) and np.all(arr[:,:,:,2]==a[None,:,None]) and np.all(arr[:,:,:,3]==x[:,None,None])
    E=arr[...,6]/x[:,None,None]
    sr=2*arr[...,7]/x[:,None,None]
    old=np.stack([analytic(int(n),int(l),x[:,None],a[None,:]) for n,l in levels],axis=-1)
    th=np.stack([critical(a,x,l,E[:,:,j].T) for j,(n,l) in enumerate(levels)],axis=-1)
    thder=CubicSpline(x,th)(x,1)
    H=a/(2*(1+np.sqrt(1-a*a)))
    margin=levels[:,1]*(H[None,:,None]-th[:,None,:]*x[:,None,None])
    assert np.all(margin*sr>0)
    rate=sr.copy()
    # The numerical grid starts at .01. When q falls below one the first
    # initial alpha can enter the guard interval. Validate the corrected
    # small-coupling occupation rate (twice the old amplitude expression)
    # at BOTH endpoints. Keep exact zeros, signs and the corotation region.
    safe=np.all(abs(2*old[:2]/sr[:2]-1)<0.1,axis=0) & (margin[0]*margin[1]>0)
    safe &= np.min(abs(margin[:2]),axis=0)>1e-4
    rate[0,safe]=2*old[0,safe]
    power=4*levels[:,1]+4
    logk=np.log(rate/margin)-np.log(x[:,None,None])*power
    output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(output/"eigenvalues.npz",levels=levels,alpha=x,spin=a,
                        GM_omega_real=arr[...,6],GM_omega_imag=arr[...,7],guard_infill=safe,
                        refinement_error=err.transpose(2,0,1))
    # All doubles IEEE binary64, little endian. The last index varies fastest.
    with (output/"growth.bin").open("wb") as f:
        f.write(b"KERRSR01")
        levels.astype("<i4").tofile(f)
        np.stack([th,thder],axis=-1).astype("<f8").tofile(f)
        np.stack([logk,E],axis=-1).astype("<f8").tofile(f)
    print("Guard infill",safe.sum(),"out of",safe.size)
    for label,ratio in (("old",old[1:]/sr[1:]),("2*old",2*old[1:]/sr[1:])):
        print(label,"within 10%",(abs(ratio-1)<.1).sum(),"sign reversed",(ratio<0).sum())
    print("Maximum |Delta nu| along spin and alpha", *(np.max(abs(np.diff(arr[...,4]+1j*arr[...,5],axis=k))) for k in (1,0)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw")
    p.add_argument("refined")
    p.add_argument("output",type=Path)
    args=p.parse_args()
    pack(args.raw,args.refined,args.output)
