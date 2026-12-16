"""Measure GW peaks and contiguous half-amplitude durations from the full free-field grid."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib,json,sys,csv
HERE=Path(__file__).resolve().parent
def main():
    p=ArgumentParser(description=__doc__)
    for name in ('sim','cmp','inputs','newdata'):p.add_argument(name,type=Path)
    a=p.parse_args()
    sys.path[:0]=[str(a.sim.resolve()),str(a.cmp.resolve())]
    import self_interacting_superradiance as sim
    from measure_signal_peaks import archive_peaks,read_tables
    from run_storage import artifact,run_prefix
    from simulate_free import TAG
    mf=json.loads((a.inputs/'manifest.json').read_text()); index=[]; writer=None
    with (HERE/'signal_episodes.csv').open('w',newline='') as f:
        for entry in mf['alpha_inputs']:
            alpha=entry['alpha']; table=read_tables(a.inputs,mf,entry)
            for k in range(-112,17):
                anchor=k>=-88 and k%8==0; prior=entry['index'] in (0,3)
                root=a.sim/'data' if anchor or prior else a.newdata
                tag='sweep_end1e9yr' if anchor else 'free_fixedalpha_eighthdex_end1e9yr' if prior else TAG
                mass=10.**(k/8); prefix=run_prefix(root,alpha=alpha,mass_solar=mass,fa_gev=float('inf'),max_n=8,spin=.69,tag=tag)
                archive=artifact(prefix,'populations.npz'); cfg=json.loads(artifact(prefix,'run_settings.json').read_text())
                with archive.open('rb') as ar:assert hashlib.file_digest(ar,'sha256').hexdigest()==cfg['archive_sha256']
                rows=list(archive_peaks(archive,'inf',alpha,table,sim,all_episodes=True))
                assert len({(r['kind'],r['channel']) for r in rows})==84 and rows[0]['mass_solar']==mass
                if writer is None:writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader()
                writer.writerows(rows)
                index.append(dict(mass_solar=mass,alpha=alpha,status=cfg['status'],end_years=cfg['actual_end_years'],new=int(not(anchor or prior)),archive=str(archive.relative_to(root)),bytes=archive.stat().st_size,sha256=cfg['archive_sha256']))
    assert len(index)==1290 and sum(r['new'] for r in index)==920
    with (HERE/'run_index.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=index[0]);writer.writeheader();writer.writerows(index)
if __name__=='__main__':main()
