"""Integrate additional masses at one-eighth-decade spacing with the original fixed-coupling solver.

Supply the original simulation directory, a scratch directory containing the compiled
solver and generated inputs, and the data/ destination. The previous 53 mass anchors are
reused by the reach analysis. Only newly added masses are integrated here.
"""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys

TAG = 'reach_transition_eighthdex_end1e9yr'


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('simulation_dir',type=Path)
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    sim=args.simulation_dir.resolve()
    work=args.work.resolve()
    output=args.output.resolve()
    sys.path.insert(0,str(sim))
    sys.path.insert(0,str(sim/'sweep_methods'/'fixed_fa_1e18_alpha_0.1_to_1.5'))
    import sweep_jobs as sweep
    from run_storage import run_prefix, artifact
    manifest=json.loads((work/'inputs'/'manifest.json').read_text())
    assert manifest['alphas']==sweep.ALPHAS.tolist() and manifest['fa_GeV']==1e18 and manifest['spin']==.69
    for a in manifest['alpha_inputs']:
        assert hashlib.sha256((work/'inputs'/a['input_file']).read_bytes()).hexdigest()==a['input_sha256']

    def paths(root,i,power):
        prefix=run_prefix(root,alpha=sweep.ALPHAS[i],mass_solar=10.**power,fa_gev=1e18,
                          model='fixed',max_n=8,spin=.69,tag=TAG)
        return artifact(prefix,'populations.npz'),artifact(prefix,'run_settings.json')
    sweep.paths=paths
    tasks=[(i,k/8) for k in range(-112,17) if k < -88 or k % 2 for i in range(10)]
    assert len(tasks)==760
    def one(i,power):
        last_error=None
        for attempt,seconds in enumerate((80,200)):
            cfg=Namespace(work=work/f'scratch{attempt}',inputs=work/'inputs',solver=work/'solver',
                          output=output,retry=True,seconds=seconds,rtol=None)
            try:
                m=sweep.run_one(i,power,cfg)
                if m['status']=='complete': return
                last_error=m['status']
            except Exception as e:
                last_error=repr(e)
        raise RuntimeError(f'alpha index {i}, mass exponent {power}: {last_error}')
    with ThreadPoolExecutor(args.jobs) as pool:
        todo={pool.submit(one,*task):task for task in tasks}
        for count, f in enumerate(as_completed(todo),1):
            f.result()
            if count%25==0 or count==len(tasks):print(f'{count}/{len(tasks)} completed',flush=True)


if __name__=='__main__':
    main()
