#!/usr/bin/env python3
"""Fast plot-grouped crop-trait baseline: per-section guide statistics -> PLSR.
PLSR components selected inside outer train groups; no outer test reuse.
"""
import argparse, sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score
sys.path.insert(0,str(Path(__file__).resolve().parent))
from review_validation import import_original,load_rgb_guide,score,TRAITS

def features(x,source):
    mu=x.mean(axis=(1,2));std=x.std(axis=(1,2));z=[mu,std]
    # Physical NDVI using same high-resolution reference-derived 802 guide,
    # not a physically independent NIR sensor observation.
    if source=='raw_rgb802':
        red=mu[:,0];nir=mu[:,3];z.append(((nir-red)/np.maximum(abs(nir)+abs(red),1e-8))[:,None])
    return np.concatenate(z,axis=-1).astype('float64')

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--data-dir',required=True)
    p.add_argument('--guide-h5',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    orig=import_original(a.repo);xs,y,groups,manifest=orig.load_data(Path(a.data_dir))
    guide=load_rgb_guide(a.guide_h5,manifest,len(y));xs['raw_rgb']=guide[:,:,:,:3];xs['raw_rgb802']=guide
    outer=list(GroupKFold(n_splits=5).split(y,groups=groups));rows=[];tuning=[]
    for fold,(trainval,test) in enumerate(outer,1):
        inner=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42+fold)
        tr_rel,va_rel=next(inner.split(trainval,groups=groups[trainval]))
        tr=trainval[tr_rel];va=trainval[va_rel]
        assert not(set(groups[test])&set(groups[trainval]))
        for source in ['raw_rgb','raw_rgb802','genuine','rgb_only','rgb_plus_802']:
            if source not in xs:continue
            X=features(xs[source],source)
            # Model selection ONLY uses inner train and inner validation.
            s=StandardScaler().fit(X[tr]);xt=s.transform(X[tr]);xv=s.transform(X[va])
            ym=y[tr].mean(axis=0);ys=np.maximum(y[tr].std(axis=0),1e-8)
            candidates=list(range(1,min(8,X.shape[1],len(tr)-1)+1))
            best=None
            for n in candidates:
                model=PLSRegression(n_components=n,scale=False)
                model.fit(xt,(y[tr]-ym)/ys)
                pred=model.predict(xv)*ys+ym
                loss=float(np.mean(((pred-y[va])/ys)**2))
                if best is None or loss<best[0]:best=(loss,n)
            # Refit ONLY on outer training groups (including inner validation).
            scaler=StandardScaler().fit(X[trainval]);xm=scaler.transform(X[trainval]);xte=scaler.transform(X[test])
            ym=y[trainval].mean(axis=0);ys=np.maximum(y[trainval].std(axis=0),1e-8)
            model=PLSRegression(n_components=best[1],scale=False)
            model.fit(xm,(y[trainval]-ym)/ys)
            pred=model.predict(xte)*ys+ym
            score(rows,source+'_plsr',fold,y[test],pred,test,groups)
            tuning.append(dict(fold=fold,source=source,selected_components=best[1],inner_mse=best[0]))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'plsr_oof.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'plsr_inner_selection.csv',index=False)
    print('PLSR finished; outputs',out)
if __name__=='__main__':main()
