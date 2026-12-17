"""Optional sensitivity test with the local fourth-order population solver.

Usage: python3 reproduce.py MPhys/native/interacting/peaks.cpp input37 escape.csv SUNDIALS_PREFIX new.csv
No files in the source checkout are edited.
"""
import csv
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

solver, bundle, grid, sundials, output = (Path(p).resolve() for p in sys.argv[1:])
if sha256(solver.read_bytes()).hexdigest() != "bb463e4b167e8a9edd180d615eceee36530fa303e3381a4c54606b5060eeff5a":
    raise ValueError("This optional experiment requires the fourth-order solver from c6275ae")
if sha256(bundle.read_bytes()).hexdigest() != "4bc5d9940dd6610654a025aac617c6b9e9dbed8b9d242099a5b6b25f6d486c26":
    raise ValueError("Expected the alpha=0.38 all-leading reach bundle from c6275ae")
if output.exists():
    raise FileExistsError(output)
include = Path(__file__).resolve().parent
lib = sundials / "lib"
src = solver.read_text()
with TemporaryDirectory() as tmp:
    os.chdir(tmp)
    Path("input37").write_bytes(bundle.read_bytes())
    assert src.count("if(x>c.x.back())")==1
    src=src.replace("struct Channel {", '#include "testgrid.hpp"\nstruct Channel {\n    int extra=-1;')
    src=src.replace("        if(!in)throw",'''        if (grid.enabled) {
                int found=0;
                for(auto& c:channels){
                    if(c.horizon)continue;
                    if(c.i==7 && c.j==7 && c.k==0)c.extra=0;
                    if(c.i==7 && c.j==18 && c.k==0)c.extra=1;
                    if(c.i==18 && c.j==18 && c.k==0)c.extra=2;
                    if(c.i==18 && c.j==18 && c.k==1)c.extra=3;
                    if(c.extra>=0)found++;
                }
                if(found!=4 || n[7]!=3 || m[7]!=2 || n[18]!=5 || m[18]!=4 || n[0]!=2 || n[1]!=3)
                    throw std::runtime_error("unexpected channel basis");
            }
            if(!in)throw''',1)
    src=src.replace("if(x>c.x.back())","if(c.extra>=0){c.base=1;c.power=0;active.push_back(&c);continue;}\n            if(x>c.x.back())")
    src=src.replace("            if(c.horizon){","            if(c.extra>=0)C=grid.lookup(a,al,c.extra)*std::pow(1.22e19/fa/q,4);\n            if(c.horizon){",1)
    Path('trial.cpp').write_text(src)
    names=['322_322_211_Inf','322_544_211_Inf','544_544_211_Inf','544_544_311_Inf']
    for key in ('rate','outer_rate','refined_rate','stationary_rate'):
        with open(key+".txt","w") as dest,grid.open() as inp:
            for r in csv.DictReader(inp):
                if r['status'] in ('stable','sensitive') and .24<=float(r['alpha'])<=.43:
                    print(round(100*float(r['spin'])),round(100*float(r['alpha'])),names.index(r['channel']),r[key],file=dest)
    subprocess.run(["c++", "-O3", "-std=c++17", "-I"+str(sundials/"include"), "-I"+str(include),
                    "-I"+str(solver.parent), "-L"+str(lib), "-Wl,-rpath,"+str(lib), "trial.cpp",
                    "-lsundials_cvode", "-lsundials_nvecserial", "-lsundials_sunmatrixdense",
                    "-lsundials_sunlinsoldense", "-o", "trial"], check=True)
    for prefix, tolerances in (("run_", []), ("tight_", ["3e-11", "3e-10"])):
        for variant in ("baseline","rate","outer_rate","refined_rate","stationary_rate"):
            env = os.environ.copy()
            env.pop("EXPERIMENT", None)
            if variant != "baseline":
                env["EXPERIMENT"] = variant+".txt"
            subprocess.run(["./trial", prefix+variant+".csv", *tolerances], env=env,
                           input="38 16 0 1 30\n", text=True, check=True)
    with output.open("x") as out:
        w=csv.writer(out,lineterminator="\n")
        w.writerow(["variant","rtol","atol","mass_solar","fa_GeV","alpha0","spin0","channel","h_1kpc","frequency_Hz","fwhm_yr","peak_yr","status","end_yr","relative_strain","relative_h_sqrt_width"])
        for prefix,rt in (('run_',3e-9),('tight_',3e-11)):
            for key in ('baseline','rate','refined_rate','outer_rate','stationary_rate'):
                with open(prefix+key+'.csv') as fh:
                    r,=[row for row in csv.DictReader(fh) if row['channel']=='544->322']
                assert r["status"]=="complete" and r["lc"]==r["rc"]==r["last"]=="0"
                h,dt=float(r['h']),float(r['width'])
                if key=='baseline':h0,dt0=h,dt
                w.writerow([key,rt,rt*10,1,1e16,.38,.69,r['channel'],r['h'],r['f'],r['width'],r['peak'],r['status'],r['end'],h/h0-1,h/h0*(dt/dt0)**.5-1])
