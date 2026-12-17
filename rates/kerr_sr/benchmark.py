"""Compare direct Kerr roots at the original coordinates, without interpolating the rates."""
import argparse
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path
import numpy as np

def references(file):
    data=Path(file).read_bytes()
    expected='ca41eb190d17330046f98f126da6bd554479df94'
    if hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=expected:
        raise ValueError("Expected Axion_SR d51e07a src/rate_sve/Eigs.zip")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for n in range(2,9):
            for l in range(1,n):
                for side,sign in (("pos",1),("neg",-1)):
                    a=np.load(io.BytesIO(z.read(f"Imag_ergC_{side}_{n}{l}{l}.npz")))
                    if hasattr(a,"files"):
                        a=a[a.files[0]]
                    # Both branches store positive magnitudes. 1e-100 is padding.
                    for x,s,g in a.reshape(-1,3):
                        if 0<x<=1.20 and 0<=s<=.99 and np.isfinite(g) and g>1e-96:
                            yield n,l,s,x,sign*g

def query(binary, samples, points, tight=0):
    """Use a nearby continuation solution solely as a seed for a new solve."""
    spins=np.unique(samples[:,2])
    seeds=samples.reshape(len(spins),32,121,10)
    index={(int(r[0]),int(r[1])):i for i,r in enumerate(seeds[0,:,0])}
    lines=[]
    for n,l,a,x,*_ in points:
        z=seeds[np.argmin(abs(spins-a)),index[n,l],max(1,round(x*100))]
        u,v=z[4:6]
        lines.append(f"{n} {l} {a} {x} {u} {v} {tight}\n")
    result=subprocess.run([binary],input="".join(lines),capture_output=True,text=True,check=True)
    return np.loadtxt(io.StringIO(result.stdout),ndmin=2)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('solver')
    parser.add_argument('seeds')
    parser.add_argument('archive')
    parser.add_argument('output')
    parser.add_argument('--sample',action='store_true')
    args=parser.parse_args()
    ref=list(references(args.archive))
    if args.sample:
        ref=ref[::32]
    data=np.loadtxt(args.seeds)
    out=query(args.solver,data,ref)
    raw=np.array(ref)
    same=np.sign(out[:,7])==np.sign(raw[:,4])
    ok=(out[:,8]<1e-8)&(out[:,9]<25)&np.isfinite(out[:,7])
    err=abs(out[:,7]/raw[:,4]-1.)
    print("points",len(ref),"levels",len(set(map(tuple,raw[:,:2]))),"converged",ok.sum(),"same sign",(same&ok).sum())
    for name,mask in [('all',ok),('211/322/544',ok&(raw[:,0]==raw[:,1]+1)&np.isin(raw[:,0],[2,3,5])),('growth',ok&(raw[:,4]>0)),('absorption',ok&(raw[:,4]<0))]:
        print(name,mask.sum(),"within 10%",(mask&(err<.1)).sum(),"median",np.median(err[mask]),"within 1%",(mask&(err<.01)).sum())
    np.savetxt(args.output,np.c_[raw,out[:,6:8],err,ok.astype(int),same.astype(int)],delimiter=",",
        fmt=["%d","%d"]+["%.16g"]*6+["%d","%d"],
        header="n,l,spin,alpha,archive_im,direct_re,direct_im,relative_error,converged,same_sign",comments="")
if __name__=="__main__":main()
