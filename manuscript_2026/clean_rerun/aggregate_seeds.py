#!/usr/bin/env python3
"""Build one audited paired OOF + bootstrap per neural seed; never pool seed repetitions as independent plots."""
import argparse,subprocess,sys
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--code',required=True);a=ap.parse_args()
 root=Path(a.root);code=Path(a.code)
 plsr=pd.read_csv(root/'plsr/plsr_oof.csv')
 assert plsr.source.nunique()==5 and len(plsr)==5*148,('PLSR completeness',plsr.source.value_counts().to_dict())
 outputs=[]
 for seed in (42,43,44):
  folder=root/f'seed{seed}'
  src=[]
  for fold in range(1,6):
   part=pd.read_csv(folder/f'fold{fold}/outer_oof.csv')
   assert part.fold.nunique()==1 and int(part.fold.iloc[0])==fold
   src.append(part)
  nn=pd.concat(src,ignore_index=True)
  df=pd.concat([nn,plsr],ignore_index=True)
  names=['genuine','rgb_only','rgb_plus_802','raw_rgb','raw_rgb802', 'frozen_genuine_to_rgb_only','frozen_genuine_to_rgb_plus_802', 'genuine_plsr','rgb_only_plsr','rgb_plus_802_plsr','raw_rgb_plsr','raw_rgb802_plsr']
  assert set(df.source)==set(names),set(names)-set(df.source)
  ref=df[df.source=='genuine'].sort_values('sample_index').set_index('sample_index')
  assert len(ref)==148 and ref.parent_plot.nunique()==50 and ref.index.is_unique
  for name,v in df.groupby('source'):
   v=v.sort_values('sample_index').set_index('sample_index')
   assert len(v)==148 and v.index.equals(ref.index) and v.fold.equals(ref.fold),name
   assert v.parent_plot.equals(ref.parent_plot),name
   assert v.groupby('parent_plot').fold.nunique().max()==1,name
   for trait in ['DM','NC','NU']:
    assert np.allclose(v[f'{trait}_true'],ref[f'{trait}_true'],atol=1e-4), (seed,name,trait)
  df.to_csv(folder/'all_oof_predictions.csv',index=False)
  rows=[]
  for name,v in df.groupby('source'):
   for trait in ('DM','NC','NU'):
    y=v[f'{trait}_true'].values;p=v[f'{trait}_pred'].values
    rows.append(dict(seed=seed,source=name,trait=trait,n_sections=148,n_plots=50,R2=r2_score(y,p),RMSE=np.sqrt(mean_squared_error(y,p)),MAE=mean_absolute_error(y,p)))
  pd.DataFrame(rows).to_csv(folder/'pooled_oof_metrics.csv',index=False)
  subprocess.run([sys.executable,str(code/'paired_plsr_bootstrap.py'),'--input',str(folder/'all_oof_predictions.csv'),'--output',str(folder/'paired_plsr_bootstrap.csv'),'--nboot','10000'],check=True)
  outputs.extend(rows)
  print('Validated seed',seed,flush=True)
 allmetrics=pd.DataFrame(outputs);allmetrics.to_csv(root/'all_seed_pooled_metrics.csv',index=False)
 summary=allmetrics.groupby(['source','trait']).agg(R2_mean=('R2','mean'),R2_sd=('R2','std'),R2_min=('R2','min'),R2_max=('R2','max'),RMSE_mean=('RMSE','mean')).reset_index()
 summary.to_csv(root/'neural_seed_sensitivity.csv',index=False)
 print(summary.to_string(index=False))
 (root/'POSTFLIGHT_PASS.txt').write_text('All 15 neural-fold predictions and 5-fold PLSR validated: 148 sections, 50 parent plots, correct paired labels; 3 separate seed bootstrap results.\n')
if __name__=='__main__':main()
