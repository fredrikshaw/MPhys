"""Measure transition episodes for new masses and combine them with the saved anchors."""
from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('simulation_dir',type=Path)
    parser.add_argument('rate_inputs',type=Path)
    parser.add_argument('--populations',type=Path,help='Defaults to the simulation data/ folder')
    parser.add_argument('--comparison-dir',type=Path,default=HERE.parent)
    parser.add_argument('--output-dir',type=Path,default=HERE)
    a=parser.parse_args()
    sys.path[:0]=[str(a.comparison_dir.resolve()),str(a.simulation_dir.resolve())]
    import self_interacting_superradiance as sim
    from measure_signal_peaks import archive_peaks,read_tables
    from run_storage import artifact,run_prefix
    from simulate_free import TAG
    output=a.output_dir
    pop_root=a.populations or a.simulation_dir/'data'
    manifest=json.loads((a.rate_inputs/'manifest.json').read_text())
    seen=Counter()
    index=[]
    with (output/'transition_episodes.csv').open('w',newline='') as handle:
        with (a.comparison_dir/'signal_episodes.csv').open(newline='') as original:
            reader=csv.DictReader(original)
            writer=csv.DictWriter(handle,fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row['coupling']=='inf' and row['kind']=='transition' and float(row['alpha']) in [manifest['alphas'][0],manifest['alphas'][3]]:
                    writer.writerow(row)
                    if int(row['episode_rank'])==1:
                        seen[float(row['mass_solar']),float(row['alpha'])]+=1
        for entry in manifest['alpha_inputs']:
            alpha=entry['alpha']
            if entry['index'] not in (0,3): continue
            levels,processes,lo,hi=read_tables(a.rate_inputs,manifest,entry)
            transitions=[item for item in processes if item[0]!=item[1]]
            assert len(transitions)==56
            for k in range(-112,17):
                if k>=-88 and k%8==0:continue
                mass=10.**(k/8)
                prefix=run_prefix(pop_root,alpha=alpha,mass_solar=mass,fa_gev=float("inf"),
                                  model='fixed',max_n=8,spin=.69,tag=TAG)
                archive=artifact(prefix,'populations.npz')
                settings=artifact(prefix,'run_settings.json')
                cfg=json.loads(settings.read_text())
                with archive.open('rb') as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==cfg['archive_sha256']
                batch=list(archive_peaks(archive,'inf',alpha,(levels,transitions,lo,hi),sim,all_episodes=True))
                assert {r['mass_solar'] for r in batch}=={mass} and {r['kind'] for r in batch}=={'transition'}
                seen[mass,alpha]+=sum(r['episode_rank']==1 for r in batch)
                writer.writerows(batch)
                index.append(dict(mass_solar=mass,alpha=alpha,fa_GeV="inf",initial_spin=.69,
                                  actual_end_years=cfg['actual_end_years'],status=cfg['status'],
                                  archive=str(archive.relative_to(pop_root)),bytes=archive.stat().st_size,
                                  sha256=cfg['archive_sha256']))
    assert len(seen)==258 and set(seen.values())=={56}
    assert len({r[0] for r in seen})==129 and len(index)==230
    with (output/'new_run_index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(index[0]))
        w.writeheader();w.writerows(index)
    print('Verified 56 transitions in each of 258 runs, including all 230 new archives.',flush=True)


if __name__=='__main__':
    main()
