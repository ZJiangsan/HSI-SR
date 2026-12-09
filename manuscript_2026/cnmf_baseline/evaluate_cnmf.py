#!/usr/bin/env python3
"""Score official CNMF output against SAME 40-band HR reference and explicit mask.
Accepts .npy, .mat, or .h5 reconstruction. Reports normalization/scoring methods.
"""
import argparse,csv,json
from pathlib import Path
import h5py,numpy as np
from scipy.io import loadmat

def read_cube(path,key):
 path=Path(path)
 if path.suffix=='.npy':return np.load(path)
 if path.suffix=='.mat':
  mat=loadmat(path);print('MAT keys:',[k for k in mat if not k.startswith('__')]);return np.asarray(mat[key])
 if path.suffix in ('.h5','.hdf5'):
  with h5py.File(path) as f:return np.asarray(f[key])
 raise ValueError('Use .npy, .mat, or .h5')

def main():
 p=argparse.ArgumentParser();p.add_argument('--prediction',required=True);p.add_argument('--key',default='output');p.add_argument('--reference',default=str(Path.home()/'DronesRevision2026'/'cnmf'/'cnmf_reference.h5'));p.add_argument('--mask',choices=['valid','plots','both','all'],default='both');p.add_argument('--out',default=str(Path.home()/'DronesRevision2026'/'cnmf'/'cnmf_metrics.csv'))
 a=p.parse_args();pred=np.asarray(read_cube(a.prediction,a.key),dtype=np.float64)
 with h5py.File(a.reference) as f:
  gt=np.asarray(f['hsi_hr'],dtype=np.float64)
  vm=np.asarray(f['valid_mask_hr'],dtype=bool);pm=np.asarray(f['plot_mask_hr'],dtype=bool)
 if pred.shape!=gt.shape:
  if pred.shape==(gt.shape[2],gt.shape[0],gt.shape[1]):pred=np.moveaxis(pred,0,-1)
  else:raise ValueError(f'Prediction shape {pred.shape}, expected {gt.shape}, or band-first version')
 mask={'valid':vm,'plots':pm,'both':vm&pm,'all':np.ones(vm.shape,bool)}[a.mask]
 mask=mask & np.isfinite(gt).all(2)&np.isfinite(pred).all(2)
 x=gt[mask];y=pred[mask]
 if len(x)<1:raise ValueError('No valid evaluated pixels')
 d=x-y; rmse=float(np.sqrt(np.mean(d*d)));mae=float(np.mean(np.abs(d)))
 denom=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1)
 sam=float(np.degrees(np.arccos(np.clip(np.sum(x*y,axis=1)/np.maximum(denom,1e-12),-1,1))).mean())
 mean_b=np.mean(x,axis=0);rmse_b=np.sqrt(np.mean(d*d,axis=0))
 ergas=float(100*np.sqrt(np.mean((rmse_b/(np.abs(mean_b)+1e-8))**2)))
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
 result={'method':'CNMF','mask':a.mask,'n_pixels':int(len(x)),'RMSE':rmse,'MAE':mae,'SAM_deg':sam,'ERGAS_scale1':ergas,'prediction_file':a.prediction}
 with open(out,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(result));w.writeheader();w.writerow(result)
 print(json.dumps(result,indent=2));print('Saved',out)
 print('NOTE: Compare only against Gram/bicubic metrics recomputed with exactly this mask, convention and normalization.')
if __name__=='__main__':main()
