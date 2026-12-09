#!/usr/bin/env python3
"""Minimal leakage-safe revision, reusing ZJiangsan/HSI-SR's actual ResTrans21 Net.

5 outer plot-grouped folds; inner plot-grouped validation; train-only scaling;
outer fold is never observed until the final selected checkpoint is tested.
Evaluates direct Sony RGB (3 ch), RGB+802 (4 ch), reconstructed 40 bands,
genuine 40 bands, and unchanged genuine-model transfer.

Usage:
 python review_validation.py --repo ~/HSI-SR --data-dir ~/RGB2msi/hyspex_mjolnir1024/cross_sensor_functional_validation_sections --guide-h5 ~/RGB2msi/hyspex_mjolnir1024/sony_cross_sensor/cross_sensor_hr_guide_1000x1000.h5 --fold 1 --out ~/DronesRevision/fold1
"""
import argparse, importlib.util, json, random
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from torch.utils.data import DataLoader, TensorDataset

SOURCES_40 = ('genuine','rgb_only','rgb_plus_802')
TRAITS=('DM','NC','NU')

def import_original(repo):
    p=Path(repo)/'legacy/scripts/restrans_dual15/train_genuine_dual.py'
    if not p.is_file(): raise FileNotFoundError(p)
    spec=importlib.util.spec_from_file_location('original_restrans',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def load_rgb_guide(path, manifest, n):
    with h5py.File(path,'r') as f:
        if 'hr_guide' not in f: raise KeyError('Expected hr_guide in '+str(path))
        guide=np.asarray(f['hr_guide'],dtype=np.float32)
    if guide.shape!=(1000,1000,4): raise ValueError(f'Expected 1000x1000x4 RGB+NIR guide; got {guide.shape}')
    need=('global_y0','global_y1','global_x0','global_x1')
    if any(c not in manifest for c in need): raise ValueError('Manifest missing exact section coordinates: '+str(need))
    sections=[]
    for _,r in manifest.iterrows():
        y0,y1,x0,x1=(int(r[c]) for c in need)
        a=guide[y0:y1,x0:x1]
        if a.shape!=(15,100,4): raise ValueError(f'Manifest slice ({y0},{y1},{x0},{x1}) gave {a.shape}, expected (15,100,4)')
        sections.append(a)
    out=np.stack(sections)
    if len(out)!=n:raise ValueError('Guide rows differ from labels')
    return out

def loaders(x,y,train,valid,mean,std,ymin,yrange,batch):
    def make(indices,shuffle):
        xx=(x[indices]-mean)/std
        xx=np.moveaxis(xx,-1,1).copy()
        yy=(y[indices]-ymin)/yrange
        ds=TensorDataset(torch.from_numpy(xx.astype('float32')),torch.from_numpy(yy.astype('float32')))
        return DataLoader(ds,batch_size=batch,shuffle=shuffle,num_workers=0,pin_memory=torch.cuda.is_available())
    return make(train,True),make(valid,False)

@torch.no_grad()
def predict(m,loader,device,ymin,yrange):
    m.eval(); p=[]; t=[]
    for x,y in loader:
        pred=torch.cat(m(x.to(device)),1).cpu().numpy()
        p.append(pred*yrange+ymin);t.append(y.numpy()*yrange+ymin)
    return np.concatenate(t),np.concatenate(p)

def train_one(original,x,y,train_idx,inner_idx,test_idx,args,source,fold_out,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    # Train-only (not inner-val, not outer-test) normalization.
    scalar=float(np.max(np.abs(x[train_idx])))
    if scalar<=0 or not np.isfinite(scalar):raise ValueError('Bad train-only x scaling')
    mean=np.zeros(x.shape[-1],dtype='float32');std=np.full(x.shape[-1],scalar,dtype='float32')
    ymin=y[train_idx].min(axis=0);yrange=np.maximum(y[train_idx].max(axis=0)-ymin,1e-8)
    tr,va=loaders(x,y,train_idx,inner_idx,mean,std,ymin,yrange,args.batch)
    _,te=loaders(x,y,train_idx,test_idx,mean,std,ymin,yrange,args.batch)
    m=original.Net(channel=x.shape[-1]).to(device)
    opt=torch.optim.Adam(m.parameters(),lr=args.lr,weight_decay=1e-4)
    criterion=torch.nn.MSELoss()
    best=float('inf');bad=0; best_epoch=0;history=[];state=None
    for epoch in range(1,args.epochs+1):
        m.train();running=[]
        for xx,yy in tr:
            xx=xx.to(device); yy=yy.to(device)
            opt.zero_grad(set_to_none=True)
            pred=torch.cat(m(xx),dim=1)
            loss=criterion(pred,yy)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            loss.backward();opt.step();running.append(float(loss.item()))
        m.eval();v=[]
        with torch.no_grad():
            for xx,yy in va:
                pp=torch.cat(m(xx.to(device)),dim=1)
                v.append((float(((pp-yy.to(device))**2).sum().item()),len(yy)))
        val_loss=sum(s for s,n in v)/(sum(n for s,n in v)*3)
        history.append({'epoch':epoch,'train_loss':np.mean(running),'inner_val_loss':val_loss})
        if val_loss < best - args.min_delta:
            best=val_loss;bad=0;best_epoch=epoch
            state={k:vv.detach().cpu().clone() for k,vv in m.state_dict().items()}
        else: bad+=1
        if epoch%25==0: print(f'{source} outer={args.fold} epoch={epoch} inner_loss={val_loss:.5g}, best={best:.5g}',flush=True)
        if bad>=args.patience:break
    if state is None:raise RuntimeError('No valid checkpoint')
    m.load_state_dict(state)
    fold_out.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':state,'channel':int(x.shape[-1]),'best_epoch':best_epoch,'source':source},fold_out/(source+'.pth'))
    pd.DataFrame(history).to_csv(fold_out/(source+'_history.csv'),index=False)
    truth,hat=predict(m,te,device,ymin,yrange)
    np.savez(fold_out/(source+'_scaler.npz'),xmean=mean,xstd=std,ymin=ymin,yrange=yrange)
    return truth,hat,{'model':m,'xmean':mean,'xstd':std,'ymin':ymin,'yrange':yrange,'epoch':best_epoch}

def score(rows, source, fold, truth, hat, idx,groups):
    for row_index,index in enumerate(idx):
        rec={'fold':fold,'source':source,'sample_index':int(index),'parent_plot':str(groups[index])}
        for j,t in enumerate(TRAITS):rec.update({t+'_true':float(truth[row_index,j]),t+'_pred':float(hat[row_index,j])})
        rows.append(rec)

def run(args):
    original=import_original(args.repo)
    data=Path(args.data_dir); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    xs,y,groups,manifest=original.load_data(data)
    if args.guide_h5:
        g=load_rgb_guide(Path(args.guide_h5),manifest,len(y))
        # Source guide stored [Sony_R,Sony_G,Sony_B,Mjolnir_NIR].
        xs['raw_rgb']=g[:,:,:,:3];xs['raw_rgb802']=g
    if 'raw_rgb' not in xs: print('WARNING raw guide missing: direct input baselines skipped')
    outer=list(GroupKFold(n_splits=5).split(y,y,groups))
    trainval,test=outer[args.fold-1]
    assert not (set(groups[trainval]) & set(groups[test]))
    inner=GroupShuffleSplit(n_splits=1,test_size=0.20,random_state=args.seed+args.fold)
    tr_rel,va_rel=next(inner.split(y[trainval],groups=groups[trainval]))
    tr=trainval[tr_rel];va=trainval[va_rel]
    assert not (set(groups[tr]) & set(groups[va]))
    print(f'fold={args.fold} groups train/inner/test={len(set(groups[tr]))}/{len(set(groups[va]))}/{len(set(groups[test]))}',flush=True)
    audit=pd.DataFrame({'sample_index':np.arange(len(y)),'parent_plot':groups,
        'partition':np.select([np.isin(np.arange(len(y)),tr),np.isin(np.arange(len(y)),va)],['training','inner_validation'],default='outer_test')})
    audit.to_csv(out/'split_audit.csv',index=False)
    rows=[]
    for source in ('genuine','rgb_only','rgb_plus_802','raw_rgb','raw_rgb802'):
        if source not in xs:continue
        truth,hat,info=train_one(original,xs[source],y,tr,va,test,args,source,out,args.seed+args.fold)
        score(rows,source,args.fold,truth,hat,test,groups)
        if source=='genuine':
            # Transfer: ORIGINAL 40-band genuine-HSI model and same genuine train-only scaler.
            for target in ('rgb_only','rgb_plus_802'):
                if target not in xs:continue
                x=xs[target]; _,loader=loaders(x,y,tr,test,info['xmean'],info['xstd'],info['ymin'],info['yrange'],args.batch)
                true,yp=predict(info['model'],loader,next(info['model'].parameters()).device,info['ymin'],info['yrange'])
                score(rows,'frozen_genuine_to_'+target,args.fold,true,yp,test,groups)
    preds=pd.DataFrame(rows);preds.to_csv(out/'outer_oof.csv',index=False)
    summary=[]
    for source,sub in preds.groupby('source'):
        for t in TRAITS:
            a=sub[t+'_true'];b=sub[t+'_pred']
            summary.append({'fold':args.fold,'source':source,'trait':t,'n_sections':len(sub),'n_plots':sub.parent_plot.nunique(),
            'R2':r2_score(a,b),'RMSE':np.sqrt(mean_squared_error(a,b)),'MAE':mean_absolute_error(a,b)})
    pd.DataFrame(summary).to_csv(out/'outer_metrics.csv',index=False)
    (out/'settings.json').write_text(json.dumps(vars(args),indent=2))
    print(pd.DataFrame(summary).to_string(index=False),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--repo',required=True);a.add_argument('--data-dir',required=True)
    a.add_argument('--guide-h5',default='');a.add_argument('--out',required=True)
    a.add_argument('--fold',type=int,choices=range(1,6),required=True)
    a.add_argument('--epochs',type=int,default=600);a.add_argument('--patience',type=int,default=45)
    a.add_argument('--batch',type=int,default=16);a.add_argument('--lr',type=float,default=5e-5)
    a.add_argument('--min-delta',type=float,default=1e-6);a.add_argument('--seed',type=int,default=42)
    a.add_argument('--cpu',action='store_true')
    run(a.parse_args())
