"""Compare the production reader against fresh solutions between table nodes."""
from benchmark import query
import numpy as np
import subprocess,os,io,sys
from pathlib import Path
def main():
    raw=np.loadtxt(sys.argv[1])
    levels=raw.reshape(100,32,121,10)[0,:,0,:2].astype(int)
    rng=np.random.default_rng(37172)
    probes=[]
    for n,l in levels:
        for x,a in zip(rng.uniform(.01,1.20,130),rng.uniform(0,.99,130)):
            probes.append((n,l,a,x))
        for x in [.0075,.0085,.0095,.015,.035,.065,.145,.355,.481,.689,1.105,1.195]:
            for a in [.003,.405,.685,.955,.987]:
                probes.append((n,l,a,x))
    sol=query(sys.argv[2],raw,probes,tight=1)
    assert np.max(sol[:,8])<1e-8
    def test(points):
        inp=''.join(f"{n} {l} {a} {x}\n" for n,l,a,x in points)
        env=dict(os.environ,PBH_KERR_GRID=sys.argv[4])
        return np.loadtxt(io.StringIO(subprocess.run([sys.argv[3]],input=inp,capture_output=True,text=True,check=True,env=env).stdout))
    actual=test(probes)
    direct=2*sol[:,7]/sol[:,3]
    diff=np.abs(actual[:,0]/direct-1)
    print('Traces',len(probes),'wrong sign',np.sum(np.sign(actual[:,0])!=np.sign(direct)),'energy error',np.max(abs(actual[:,1]*sol[:,3]-sol[:,6])))
    for sel in (sol[:,3]>=.01,sol[:,3]<.01,sol[:,2]<=.69):
        print('n,worst percentiles',sel.sum(),np.percentile(diff[sel],[50,95,99,100]),'above 10%',np.sum(diff[sel]>.1))
    for i in np.argsort(diff)[-5:]:
        print(probes[i],direct[i],actual[i,0],diff[i])
    np.savetxt(sys.argv[5],np.c_[sol[:,:4],direct,actual[:,0],diff],delimiter=",",
               fmt=["%d","%d"]+["%.16g"]*5,header="n,l,spin,alpha,direct,interpolated,relative_difference",comments="")
if __name__=="__main__":main()
