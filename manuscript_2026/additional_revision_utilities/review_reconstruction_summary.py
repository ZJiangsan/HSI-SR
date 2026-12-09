#!/usr/bin/env python3
"""Compare seven original-architecture reconstruction runs; checks complete outputs."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from review_diagnostics import readcube,metrics
RUNS=[('base',0),('base',1),('base',2),('shift_0_5',0),('shift_0_15',0),('shift_5_5',0),('rotate_3',0)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--prepared-h5',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with h5py.File(a.prepared_h5,'r') as f:gt=np.asarray(f['hsi_hr'],dtype='float32')
    rows=[];missing=[]
    for mode,seed in RUNS:
        name=f'{mode}_seed{seed}';candidate=Path(a.root)/'reconstruction'/name/'cross_sensor_reconstruction_40band.h5'
        if not candidate.is_file():missing.append(str(candidate));continue
        cube,key=readcube(candidate,['reconstructed_hsi','reconstructed','hsi_reconstructed','reconstruction'],gt.shape)
        for row in metrics(gt,cube):
            row.update(run=name,mode=mode,seed=seed,key=key);rows.append(row)
        del cube
    if not rows:raise RuntimeError('No completed reconstruction cubes found')
    pd.DataFrame(rows).to_csv(out/'reconstruction_runs_metrics.csv',index=False)
    base=pd.DataFrame(rows);base=base[(base['mode']=='base')&(base['subset']=='all')]
    if len(base):
        summary=base[['SAM_degrees','RMSE','MAE','PSNR_dB','ERGAS_standard']].agg(['mean','std'])
        summary.to_csv(out/'three_seed_summary.csv');print('BASE 3-SEED SUMMARY\n',summary)
    if missing:
        (out/'incomplete_runs.txt').write_text('\n'.join(missing)+'\n')
        print('MISSING RUNS:',len(missing),'; see incomplete_runs.txt')
    print(pd.DataFrame(rows).query("subset == 'all'").to_string(index=False))
if __name__=='__main__':main()
