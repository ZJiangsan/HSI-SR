#!/usr/bin/env python3
"""Make labeled convergence figures from actual CSV histories; never synthesize losses."""
import argparse
from pathlib import Path
import pandas as pd,matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--input',action='append',required=True);p.add_argument('--out',required=True)
a=p.parse_args();dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
for csv in a.input:
    df=pd.read_csv(csv);cols=[c for c in df.columns if any(w in c.lower() for w in ['loss','sam']) and pd.api.types.is_numeric_dtype(df[c])]
    epoch='epoch' if 'epoch' in df else None
    if epoch is None or not cols:print('SKIP',csv,'columns',df.columns.tolist());continue
    fig,ax=plt.subplots(figsize=(7,4))
    for c in cols[:6]:ax.plot(df[epoch],df[c],label=c,linewidth=1)
    ax.set(xlabel='Epoch',ylabel='Reported training/validation statistic',title=Path(csv).parent.name)
    ax.legend(fontsize=7);fig.tight_layout();fig.savefig(dest/(Path(csv).parent.name+'_convergence.png'),dpi=180);plt.close(fig)
