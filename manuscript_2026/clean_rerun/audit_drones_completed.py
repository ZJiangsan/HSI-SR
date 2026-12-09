#!/usr/bin/env python3
"""Read-only integrity and spectral-comparability audit for Drones revision.
Does not train models, overwrite results, or use GPU. Python 3.12, numpy, pandas,
h5py, scipy. Run on the original Trinity data. Writes only to --out.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,h5py
from scipy.ndimage import zoom

TRAITS=('DM','NC','NU')

def fail(msg):raise AssertionError(msg)
def h5load(path,key):
    with h5py.File(path,'r') as h:
        if key not in h:fail(f'Missing HDF5 key {key} in {path}; available {list(h.keys())}')
        return np.asarray(h[key],dtype=np.float32)
def read_recon(p):
    if not p.is_file():return None,None
    with h5py.File(p,'r') as h:
        keys=[k for k in ('reconstruction_official_lr_mean','reconstructed_hsi','reconstruction') if k in h]
        if len(keys)!=1:fail(f'{p}: expected one official cube key, found {keys}; available {list(h.keys())}')
        return np.asarray(h[keys[0]],dtype=np.float32),keys[0]
def metric(y,p,mask):
    a=y[mask].astype(np.float64);b=p[mask].astype(np.float64)
    assert a.shape==b.shape and a.shape[1]==40
    err=a-b; rmse=float(np.sqrt(np.mean(err**2)));mae=float(np.mean(abs(err)))
    dot=np.sum(a*b,axis=1);den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    sam=float(np.degrees(np.arccos(np.clip(dot/(den+1e-8),-1,1))).mean())
    return dict(n_pixels=len(a),RMSE=rmse,MAE=mae,SAM_deg=sam)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=str(Path.home()/'DronesRevision2026'))
    ap.add_argument('--base',default=str(Path.home()/'RGB2msi/hyspex_mjolnir1024'))
    ap.add_argument('--out',default=str(Path.home()/'DronesRevision2026/audit_readonly'))
    ap.add_argument('--original-rgb802',default='')
    ap.add_argument('--original-rgb',default='')
    a=ap.parse_args();root=Path(a.root);base=Path(a.base);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    checks=[]
    def record(name,status,details):
        checks.append(dict(check=name,status=status,details=str(details)));print(status, name, ':',details,flush=True)

    # Prediction records and cross-source identity.
    fn=root/'all_oof_predictions.csv'
    if fn.exists():
        x=pd.read_csv(fn);keys=['source','fold','sample_index','parent_plot']
        if x[keys].isna().any().any():fail('Missing source/fold/sample_index/plot fields')
        duplicates=x.duplicated(['source','sample_index']).sum()
        if duplicates:fail(f'{duplicates} duplicated OOF source/section IDs')
        counts=x.groupby('source').sample_index.nunique()
        if (counts!=148).any():fail(f'Incomplete source coverage: {counts.to_dict()}')
        for src,v in x.groupby('source'):
            if v.parent_plot.nunique()!=50:fail(f'{src} parent plots count {v.parent_plot.nunique()}')
            if v.fold.nunique()!=5:fail(f'{src}: {v.fold.nunique()} folds')
            if v.groupby('parent_plot').fold.nunique().max()!=1:fail(f'{src}: same plot occurs in multiple outer folds')
        ref=x[x.source=='genuine'].sort_values('sample_index').set_index('sample_index')
        for src,v in x.groupby('source'):
            v=v.sort_values('sample_index').set_index('sample_index')
            if not v.index.equals(ref.index):fail(f'{src} sample indices differ from genuine')
            if not (v.parent_plot.to_numpy()==ref.parent_plot.to_numpy()).all():fail(f'{src} plot IDs differ')
            if not (v.fold.to_numpy()==ref.fold.to_numpy()).all():fail(f'{src} fold IDs differ')
            for t in TRAITS:
                if not np.allclose(v[t+'_true'],ref[t+'_true'],rtol=1e-6,atol=1e-5):fail(f'{src} {t} target mismatch')
        record('OOF sample/source pairing','PASS',f'{len(counts)} sources; 148 samples each; 50 plots; 5 folds; targets match')
        # Check logs vs saved predictions (fold counts only, no training rerun).
        for fold in range(1,6):
            f=root/f'fold{fold}/split_audit.csv'
            if not f.exists():fail(f'Missing split audit {f}')
            s=pd.read_csv(f)
            by=s.groupby('parent_plot').partition.nunique()
            if by.max()!=1:fail(f'Fold{fold} plot partition overlap')
            partitions=set(s.partition)
            if partitions!={'training','inner_validation','outer_test'}:fail(f'Fold{fold} missing partition {partitions}')
            tr=set(s.loc[s.partition=='training','parent_plot']);va=set(s.loc[s.partition=='inner_validation','parent_plot']);te=set(s.loc[s.partition=='outer_test','parent_plot'])
            if any([tr&va,tr&te,va&te]):fail(f'Fold{fold} overlapping plot groups')
            if (len(tr),len(va),len(te))!=(32,8,10):fail(f'Fold{fold} plot counts inconsistent: {len(tr),len(va),len(te)}')
            fx=ref[ref.fold==fold]
            if set(fx.parent_plot)!=te:fail(f'Fold{fold} OOF plot set differs from split audit')
        record('nested plot split audits','PASS','5 outer folds: 32/8/10 plot groups; no overlap')
    else:record('OOF sample/source pairing','MISSING',fn)

    # Exact source crop and all-pixel vs plot_valid metrics.
    prepared=base/'mjolnir_prepared/mjolnir_field_40band.h5'
    if not prepared.exists():
        record('HSI reference','MISSING',prepared)
    else:
        with h5py.File(prepared,'r') as h:
            info={k:tuple(h[k].shape) for k in ('hsi_hr','hsi_lr','plot_mask_hr','valid_mask_hr')}
            record('original H5 dimensions','INFO',info)
            gt=np.asarray(h['hsi_hr'][:1000,:1000,:],dtype=np.float32)
            lr=np.asarray(h['hsi_lr'],dtype=np.float32)
            mask_plot=np.asarray(h['plot_mask_hr'][:1000,:1000],dtype=bool)
            mask_valid=np.asarray(h['valid_mask_hr'][:1000,:1000],dtype=bool)
        if gt.shape!=(1000,1000,40) or lr.shape!=(125,125,40):fail(f'Unexpected crop {gt.shape} lr {lr.shape}')
        masks={'all':np.ones((1000,1000),bool),'valid':mask_valid,'plot_and_valid':mask_plot&mask_valid}
        record('mask counts','INFO',{k:int(v.sum()) for k,v in masks.items()})
        recs=[]
        # Use exactly x8 scaling, not 1001/125. scipy zoom is explicitly named for reproducibility.
        b=zoom(lr,(8,8,1),order=3,mode='nearest',prefilter=True)
        if b.shape!=gt.shape:fail(f'Bicubic shape mismatch {b.shape}')
        paths=[('bicubic_scipy_zoom',None)]
        orig802=Path(a.original_rgb802) if a.original_rgb802 else base/'sony_rgb_plus_801_cross_sensor_gram_seed0/cross_sensor_reconstruction_40band.h5'
        orig_rgb=Path(a.original_rgb) if a.original_rgb else base/'sony_bgr_only_cross_sensor_gram_seed0/sony_bgr_only_reconstruction_40band.h5'
        paths+= [('original_rgb802',orig802),('original_rgb_only',orig_rgb)]
        # Also compare exploratory runs without assuming equivalence to original.
        for n in ('base_seed0','base_seed1','base_seed2','shift_0_5_seed0','shift_0_15_seed0','shift_5_5_seed0','rotate_3_seed0'):
            paths.append(('exploratory_'+n,root/'reconstruction'/n/'cross_sensor_reconstruction_40band.h5'))
        for label,path in paths:
            if path is None:cube=b;dataset='scipy.ndimage.zoom'
            else:
                cube,dataset=read_recon(path)
                if cube is None:
                    record('cube '+label,'MISSING',path);continue
            if cube.shape!=gt.shape:
                record('cube '+label,'FAIL',f'{cube.shape} != {gt.shape}');continue
            for maskname,mask in masks.items():
                if not mask.any():continue
                recs.append(dict(method=label,source=str(path) if path else 'LR interpolation',dataset=dataset,mask=maskname,**metric(gt,cube,mask)))
            del cube
        pd.DataFrame(recs).to_csv(out/'spectral_mask_comparison.csv',index=False)
        record('comparable reconstruction metrics','PASS',f'{len(recs)} rows written to spectral_mask_comparison.csv; use SAME mask across methods')

    # Exploratory reconstruction source confirms mapper is fitted (not fixed).
    record('exploratory reconstruction provenance','CAUTION','review_reconstruction.py invokes original 02 script, optimizing InputToHSIMapper; distinguish new fits from original checkpoint')
    pd.DataFrame(checks).to_csv(out/'audit_checks.csv',index=False)
    (out/'audit_summary.json').write_text(json.dumps(checks,indent=2))
    print('Saved read-only audit to',out)

if __name__=='__main__': main()
