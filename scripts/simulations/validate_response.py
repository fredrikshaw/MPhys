"""Independent weak-binding limit and normalisation checks for the driven-field solve."""
import json
from argparse import ArgumentParser
from pathlib import Path
from pbh_sr.paths import RUNS_DIR
import numpy as np
from scipy.linalg import solve_banded
from pbh_sr.response.cloud_response import angular_basis, nr_rad, response

def coulomb_coefficient(p,j,step=.008,outer=220):
    # In Bohr units u=xR has Dirichlet boundaries and obeys
    # u''+[2E+2/x-L(L+1)/x²]u=-x C_L R_p² R_j.
    npump,lp,mp=p; nj,lj,mj=j
    e=-1/npump**2+1/(2*nj**2)
    x=np.arange(step,outer,step)
    ls,Y,_,w,_=angular_basis(0,0,2*lp+lj)
    c=Y@(w*angular_basis(mp,lp,lp)[1][0]**2*angular_basis(mj,lj,lj)[1][0])
    force=-x*nr_rad(x,*p[:2])**2*nr_rad(x,*j[:2])
    power=np.zeros_like(x)
    for l,cc in zip(ls,c):
        ab=np.zeros((3,len(x)));ab[0,1:]=step**-2;ab[2,:-1]=step**-2
        ab[1]=(-2/step**2+2*e) +2/x-l*(l+1)/x**2
        power+=solve_banded((1,1),ab,cc*force)**2
    return float(np.sqrt(power.sum()*step))

if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RUNS_DIR / 'forced_field_response')
    args = parser.parse_args()
    report=[]
    for p,j in [((3,2,2),(6,4,4)),((3,2,2),(5,4,4)),((2,1,1),(3,2,2))]:
        nr=coulomb_coefficient(p,j)
        weak=response(.01,.5,p,j,points=5200,xmax=270,inner=1e-8,lpad=6)
        diff=abs(weak/nr-1)
        assert diff<.01
        report.append(dict(p=p,j=j,coulomb_coefficient=nr,kerr_at_alpha_001=weak,relative_difference=diff))
    print(json.dumps(report,indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    out=args.out / 'weak_binding_check.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
