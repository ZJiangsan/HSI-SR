#!/usr/bin/env python3
"""Combine outer-fold test predictions and plot-cluster bootstrap comparisons."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
TRAITS=('DM','NC','NU')
def metrics(a,b):
    return dict(R2=float(r2_score(a,b)),RMSE=float(np.sqrt(mean_squared_error(a,b))),MAE=float(mean_absolute_error(a,b)))
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();root=Path(a.root)
    x=pd.concat([pd.read_csv(root/f'fold{i}/outer_oof.csv') for i in range(1,6)],ignore_index=True)
    if (root/'plsr'/'plsr_oof.csv').exists():
        x=pd.concat([x,pd.read_csv(root/'plsr'/'plsr_oof.csv')],ignore_index=True)
    x.to_csv(root/'all_oof_predictions.csv',index=False)
    unique=x.groupby('source').sample_index.nunique()
    print('OOF sections per source:',unique.to_dict())
    scores=[]
    for (s,t),v in x.groupby(['source','fold']):
        for trait in TRAITS:scores.append({'source':s,'fold':int(t),'trait':trait,**metrics(v[trait+'_true'],v[trait+'_pred'])})
    pd.DataFrame(scores).to_csv(root/'fold_metrics.csv',index=False)
    pool=[]
    for source,v in x.groupby('source'):
        assert v.sample_index.is_unique,f'Duplicate outer test predictions for {source}'
        for trait in TRAITS:pool.append({'source':source,'trait':trait,'n_sections':len(v),'n_plots':v.parent_plot.nunique(),**metrics(v[trait+'_true'],v[trait+'_pred'])})
    pooled=pd.DataFrame(pool);pooled.to_csv(root/'pooled_oof_metrics.csv',index=False)
    print(pooled.to_string(index=False))
    rng=np.random.default_rng(a.seed)
    comparisons=[('rgb_plus_802','raw_rgb802'),('rgb_only','raw_rgb'),('rgb_plus_802','genuine'),
                 ('rgb_plus_802','raw_rgb802_plsr'),('rgb_plus_802','rgb_plus_802_plsr'),
                 ('raw_rgb802','raw_rgb802_plsr'),('rgb_plus_802','rgb_only')]
    rows=[]
    for src,base in comparisons:
        aa=x[x.source==src].set_index('sample_index');bb=x[x.source==base].set_index('sample_index')
        if len(aa)==0 or len(bb)==0:continue
        aa=aa.sort_index();bb=bb.reindex(aa.index)
        assert aa.index.is_unique and bb.index.is_unique and aa.index.equals(bb.index) and (aa.parent_plot.values==bb.parent_plot.values).all()
        groups=aa.parent_plot.to_numpy();plots=np.unique(groups);idx_by_plot={p:np.where(groups==p)[0] for p in plots}
        for trait in TRAITS:
            y=aa[trait+'_true'].to_numpy();x1=aa[trait+'_pred'].to_numpy();x0=bb[trait+'_pred'].to_numpy()
            dif=[]
            for _ in range(a.bootstrap):
                sample=rng.choice(plots,size=len(plots),replace=True)
                indices=np.concatenate([idx_by_plot[p] for p in sample])
                if len(np.unique(y[indices]))<=1:continue
                dif.append(r2_score(y[indices],x1[indices])-r2_score(y[indices],x0[indices]))
            d=np.asarray(dif)
            rows.append({'source':src,'baseline':base,'trait':trait,'delta_R2':r2_score(y,x1)-r2_score(y,x0),
                         'bootstrap_95low':float(np.percentile(d,2.5)),'bootstrap_95high':float(np.percentile(d,97.5)),'cluster_n':len(plots), 'bootstrap_two_sided_p':float(min(1.0,2*min(np.mean(d<=0),np.mean(d>=0))))})
    pd.DataFrame(rows).to_csv(root/'paired_plot_bootstrap.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
