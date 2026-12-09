#!/usr/bin/env python3
"""Run original 4->40 abundance-Gram source with controlled RGB perturbations/seeds.

This is a runner, NOT a reimplementation: it patches only the original global
configuration immediately before the original script's data loading begins.
Do not interpret these field-specific fits as independent-field validation.
"""
import argparse, os, subprocess, sys, json, re
from pathlib import Path
import h5py, numpy as np
from scipy.ndimage import shift, rotate

ORIGINAL='scripts/02_cross_sensor_gram_sr_rgb_nir.py'
CONFIG='''\n# REVIEWER EXPERIMENT CONFIGURATION (inserted before original data load)\nMJOLNIR_H5 = Path(os.environ['REVIEW_HSI_H5'])\nGUIDE_H5 = Path(os.environ['REVIEW_GUIDE_H5'])\nOUTPUT_ROOT = Path(os.environ['REVIEW_OUT'])\nOUTPUT_ROOT.mkdir(parents=True, exist_ok=True)\nSEED = int(os.environ['REVIEW_SEED'])\nMAX_EPOCHS = int(os.environ['REVIEW_MAX_EPOCHS'])\nEVAL_EVERY = int(os.environ.get('REVIEW_EVAL_EVERY','500'))\nSKIP_COMPLETED = True\nRESUME_INCOMPLETE = True\nrandom.seed(SEED)\nnp.random.seed(SEED)\ntorch.manual_seed(SEED)\nif torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)\nprint('REVIEW CONTROL', 'seed',SEED,'guide',GUIDE_H5,'out',OUTPUT_ROOT, flush=True)\n\n'''

def create_guide(original, dest, mode):
    if mode == 'base':return original
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():return dest
    with h5py.File(original,'r') as f:
        orig=np.asarray(f['hr_guide'], dtype='float32')
        attrs=dict(f.attrs.items())
    if orig.shape!=(1000,1000,4):raise ValueError('Guide shape must be 1000 x 1000 x 4')
    changed=orig.copy()
    if mode.startswith('shift_'):
        parts=mode.split('_');dy,dx=float(parts[1]),float(parts[2])
        changed[:,:,:3]=shift(orig[:,:,:3],(dy,dx,0),order=1,mode='nearest',prefilter=False)
    elif mode.startswith('rotate_'):
        degrees=float(mode.split('_')[1])
        changed[:,:,:3]=rotate(orig[:,:,:3],degrees,axes=(1,0),reshape=False,order=1,mode='nearest',prefilter=False)
    else: raise ValueError(f'Unknown perturbation: {mode}')
    with h5py.File(dest,'w') as f:
        for k,v in attrs.items():f.attrs[k]=v
        f.attrs['review_perturbation']=mode
        f.create_dataset('hr_guide',data=changed,compression='gzip',compression_opts=2)
    return dest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True);p.add_argument('--prepared-h5',required=True)
    p.add_argument('--guide-h5',required=True);p.add_argument('--out-root',required=True)
    p.add_argument('--mode',choices=['base','shift_0_5','shift_0_15','shift_5_5','rotate_3'],default='base')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--max-epochs',type=int,default=100000)
    p.add_argument('--eval-every',type=int,default=500);p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();repo=Path(a.repo).expanduser().resolve();out=Path(a.out_root).expanduser().resolve()
    source=repo/ORIGINAL
    for q in [source,Path(a.prepared_h5),Path(a.guide_h5)]:
        if not q.is_file():raise FileNotFoundError(q)
    guides=out/'guides';guide=create_guide(Path(a.guide_h5),guides/f'{a.mode}.h5',a.mode)
    run_dir=out/'reconstruction'/f'{a.mode}_seed{a.seed}'
    run_dir.mkdir(parents=True,exist_ok=True)
    if a.prepare_only:
        print(guide);return
    text=source.read_text()
    marker='if not MJOLNIR_H5.exists():'
    if text.count(marker)!=1:raise RuntimeError('Original script changed, cannot safely patch configuration')
    if 'REVIEW CONTROL' in text:raise RuntimeError('Refusing to patch already patched file')
    patched=text.replace(marker,CONFIG+marker,1)
    temp=run_dir/'review_original_configured.py';temp.write_text(patched)
    env=os.environ.copy();env.update(REVIEW_HSI_H5=str(Path(a.prepared_h5).resolve()),
        REVIEW_GUIDE_H5=str(guide.resolve()),REVIEW_OUT=str(run_dir),
        REVIEW_SEED=str(a.seed),REVIEW_MAX_EPOCHS=str(a.max_epochs),REVIEW_EVAL_EVERY=str(a.eval_every))
    (run_dir/'review_settings.json').write_text(json.dumps(vars(a),indent=2))
    with (run_dir/'run.log').open('a') as log:
        subprocess.run([sys.executable,'-u',str(temp)],cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('FINISHED',run_dir)
if __name__=='__main__':main()
