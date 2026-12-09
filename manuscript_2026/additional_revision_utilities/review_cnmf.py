#!/usr/bin/env python3
"""Run a published-style CNMF implementation on this dataset (optional dependency).

Install on Trinity: git clone https://github.com/baosen-h/HyperspectralImageFusion.git
WARNING: CNMF assumes sensor registration and compatible radiometry. Sony DN
and independent HSI are not guaranteed to satisfy those assumptions.
Treat this as an alignment-dependent comparator, not a fair robustness metric
unless alignment and response mapping are independently verified.
"""
import argparse,sys,json
from pathlib import Path
import numpy as np,h5py

def main():
    p=argparse.ArgumentParser();p.add_argument('--cnmf-repo',required=True)
    p.add_argument('--prepared-h5',required=True);p.add_argument('--guide-h5',required=True)
    p.add_argument('--mode',choices=['sony_rgb','sony_rgb802','synthetic_rgb'],default='sony_rgb')
    p.add_argument('--out',required=True)
    a=p.parse_args();sys.path.insert(0,str(Path(a.cnmf_repo).resolve()))
    try:from FUNCTION.cnmf import cnmf
    except ImportError as e:raise RuntimeError('Clone/install baosen-h/HyperspectralImageFusion into --cnmf-repo') from e
    with h5py.File(a.prepared_h5,'r') as f:
        lr=np.asarray(f['hsi_lr'],dtype=np.float64)
        hr=np.asarray(f['hsi_hr'],dtype=np.float32)
        wl=np.asarray(f['selected_wavelengths_nm'],dtype=float)
    with h5py.File(a.guide_h5,'r') as f:g=np.asarray(f['hr_guide'],dtype=np.float64)
    if a.mode=='sony_rgb':guide=g[:,:,:3]
    elif a.mode=='sony_rgb802':guide=g
    else:
        # deliberately idealized, co-registered reference-derived RGB; this
        # is NOT physical Sony observation and must never be mixed into real-case table
        idx=[int(np.argmin(abs(wl-t))) for t in (650,550,470)]
        guide=hr[:,:,idx].astype(np.float64)
    if guide.shape[:2]!=hr.shape[:2]:raise ValueError('shape mismatch')
    fused=np.asarray(cnmf(lr,guide),dtype=np.float32)
    if fused.shape!=hr.shape:raise ValueError(f'CNMF output {fused.shape} != {hr.shape}')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(out,'w') as f:
        f.create_dataset('reconstructed_hsi',data=fused,compression='gzip',compression_opts=2)
        f.attrs['baseline']='CNMF from baosen-h/HyperspectralImageFusion; method original Yokoya et al.'
        f.attrs['guide_mode']=a.mode
        f.attrs['cross_sensor_warning']='Cross-sensor registration and radiometric response assumptions unverified'
    print('Saved',out)
if __name__=='__main__':main()
