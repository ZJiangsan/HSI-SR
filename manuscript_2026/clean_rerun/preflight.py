#!/usr/bin/env python3
"""Fail-fast input, geometry, identity, and model-code audit; reads only inputs."""
import argparse, hashlib, importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd, h5py

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--repo',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();base=Path(a.base);repo=Path(a.repo);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    import review_validation as rv
    original=rv.import_original(repo)
    data=base/'cross_sensor_functional_validation_sections'
    xs,y,g,manifest=original.load_data(data)
    assert len(y)==148 and len(set(g))==50, (len(y),len(set(g)))
    assert set(['genuine','rgb_only','rgb_plus_802'])==set(xs),list(xs)
    assert manifest['section_file'].is_unique
    assert manifest['parent_plot'].astype(str).equals(pd.Series(g))
    assert np.isfinite(y).all()
    for name,x in xs.items():
        assert x.shape==(148,15,100,40),(name,x.shape)
        assert np.isfinite(x).all(),name
    guide_path=base/'sony_cross_sensor/cross_sensor_hr_guide_1000x1000.h5'
    guide=rv.load_rgb_guide(guide_path,manifest,len(y))
    assert guide.shape==(148,15,100,4) and np.isfinite(guide).all()
    h5=base/'mjolnir_prepared/mjolnir_field_40band.h5'
    with h5py.File(h5,'r') as f:
        assert f['hsi_hr'].shape[0]>=1000 and f['hsi_hr'].shape[1]>=1000
        assert f['hsi_lr'].shape==(125,125,40)
        assert all(v>=1000 for v in f['plot_mask_hr'].shape[:2])
        assert all(v>=1000 for v in f['valid_mask_hr'].shape[:2])
        wave=np.asarray(f['selected_wavelengths_nm'][:]); assert len(wave)==40
        idx=int(np.argmin(abs(wave-802.320)))
        # Guide NIR is derived from the source HSI; this check records the difference,
        # not an assertion of exact equality (may have been normalized differently).
        ref=np.asarray(f['hsi_hr'][:1000,:1000,idx],dtype=np.float32)
    with h5py.File(guide_path,'r') as f: guided=np.asarray(f['hr_guide'][:,:,3],dtype=np.float32)
    finite=np.isfinite(ref)&np.isfinite(guided)
    corr=float(np.corrcoef(ref[finite].ravel(),guided[finite].ravel())[0,1])
    assert np.isfinite(corr)
    assert corr > 0.99, f'NIR channel cannot be verified against HSI reference: corr={corr}'
    from sklearn.model_selection import GroupKFold,GroupShuffleSplit
    splits=[]
    for seed in [42,43,44]:
        for fold,(tv,test) in enumerate(GroupKFold(5).split(y,groups=g),1):
            inner=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+fold)
            tri,vai=next(inner.split(y[tv],groups=g[tv]))
            tr=tv[tri];va=tv[vai]
            gt,gv,ge=map(lambda ids:set(g[ids]),(tr,va,test))
            assert len(gt)==32 and len(gv)==8 and len(ge)==10,(seed,fold,len(gt),len(gv),len(ge))
            assert not(gt&gv or gt&ge or gv&ge)
            splits.append(dict(seed=seed,fold=fold,n_train=len(tr),n_inner=len(va),n_test=len(test),train_plots=len(gt),inner_plots=len(gv),test_plots=len(ge)))
    pd.DataFrame(splits).to_csv(out/'preflight_splits.csv',index=False)
    original_script=repo/'legacy/scripts/restrans_dual15/train_genuine_dual.py'
    local=Path(__file__).resolve().parent
    hashes={str(path):digest(path) for path in [original_script,local/'review_validation.py',local/'review_plsr_audited.py',h5,guide_path,data/'matched_sections_40band.h5',data/'matched_sections_manifest.csv']}
    (out/'input_sha256.json').write_text(json.dumps(hashes,indent=2))
    result=dict(status='PASS',sections=148,plots=50,folds=5,seeds=[42,43,44],spectral_bands=40,wavelength_min_nm=float(wave.min()),wavelength_max_nm=float(wave.max()),nir_reference_index=idx,nir_wavelength_nm=float(wave[idx]),nir_reference_guide_correlation=corr,notes='Mapping and reconstruction are frozen; model outputs exist under original RGB2msi directory.')
    (out/'preflight.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
