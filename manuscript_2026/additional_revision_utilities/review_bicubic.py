#!/usr/bin/env python3
"""Simple no-learning LR-HSI bicubic upsampling benchmark. Not an HSI fusion baseline."""
import argparse,json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from scipy.ndimage import zoom
from sklearn.metrics import mean_absolute_error

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared-h5',required=True);p.add_argument('--out',required=True);p.add_argument('--border',type=int,default=8)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with h5py.File(a.prepared_h5,'r') as f:
        print('available datasets',list(f.keys()))
        hr=np.asarray(f['hsi_hr'],dtype=np.float32);lr=np.asarray(f['hsi_lr'],dtype=np.float32)
    if hr.ndim!=3 or lr.ndim!=3 or hr.shape[2]!=lr.shape[2]:raise ValueError((hr.shape,lr.shape))
    ratio=hr.shape[0]/lr.shape[0]
    if ratio!=hr.shape[1]/lr.shape[1]:raise ValueError('Different horizontal and vertical ratios')
    rec=zoom(lr,(ratio,ratio,1),order=3,mode='nearest',prefilter=True)
    rec=rec[:hr.shape[0],:hr.shape[1]]
    if rec.shape!=hr.shape:raise ValueError((rec.shape,hr.shape))
    def report(label,gt,pred):
        err=gt-pred; rmse=np.sqrt(np.mean(err**2));mae=np.mean(np.abs(err))
        dot=np.sum(gt*pred,axis=-1);norm=np.linalg.norm(gt,axis=-1)*np.linalg.norm(pred,axis=-1)
        sam=np.degrees(np.arccos(np.clip(dot/np.maximum(norm,1e-12),-1,1))).mean()
        return {'subset':label,'RMSE':float(rmse),'MAE':float(mae),'SAM_deg':float(sam)}
    records=[report('all_pixels',hr,rec)]
    # Artificial 10x10 tiled mosaic => crop 'border' pixels from each 100x100 region.
    if hr.shape[:2]==(1000,1000):
        mask=np.zeros((1000,1000),bool)
        for r in range(10):
            for c in range(10):mask[r*100+a.border:(r+1)*100-a.border,c*100+a.border:(c+1)*100-a.border]=True
        records.append(report('tile_interiors',hr[mask],rec[mask]))
        records.append(report('tile_borders',hr[~mask],rec[~mask]))
    pd.DataFrame(records).to_csv(out/'bicubic_metrics.csv',index=False)
    print(pd.DataFrame(records).to_string(index=False))
if __name__=='__main__':main()
