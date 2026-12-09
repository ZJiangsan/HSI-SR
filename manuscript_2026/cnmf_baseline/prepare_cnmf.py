#!/usr/bin/env python3
"""Export EXISTING 40-band LR-HSI, Sony RGB(+NIR) guide, and HR HSI reference.
No mapper is loaded/trained. Outputs are for the author's original CNMF implementation.
"""
import argparse,json
from pathlib import Path
import h5py,numpy as np
from scipy.io import savemat

def main():
 p=argparse.ArgumentParser(); root=Path.home()/'RGB2msi'/'hyspex_mjolnir1024'
 p.add_argument('--field',default=str(root/'mjolnir_prepared'/'mjolnir_field_40band.h5'))
 p.add_argument('--guide',default=str(root/'sony_cross_sensor'/'cross_sensor_hr_guide_1000x1000.h5'))
 p.add_argument('--out',default=str(Path.home()/'DronesRevision2026'/'cnmf'))
 p.add_argument('--channels',choices=['rgb','rgb802'],default='rgb802')
 a=p.parse_args(); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 with h5py.File(a.field) as f:
  lr=np.asarray(f['hsi_lr'],dtype=np.float32); hr=np.asarray(f['hsi_hr'],dtype=np.float32)
  wavelengths=np.asarray(f['selected_wavelengths_nm'],dtype=np.float32)
  valid=np.asarray(f['valid_mask_hr'],dtype=np.uint8) if 'valid_mask_hr' in f else np.ones(hr.shape[:2],dtype=np.uint8)
  plot=np.asarray(f['plot_mask_hr'],dtype=np.uint8) if 'plot_mask_hr' in f else np.ones(hr.shape[:2],dtype=np.uint8)
 with h5py.File(a.guide) as f: guide=np.asarray(f['hr_guide'],dtype=np.float32)
 guide=guide[:,:,:3] if a.channels=='rgb' else guide[:,:,:4]
 assert hr.ndim==3 and lr.ndim==3 and guide.ndim==3
 # Match the original published reconstruction protocol: top-left 1000x1000
 # HSI crop paired with the previously prepared 1000x1000 guide.
 target_h,target_w=guide.shape[:2]
 if (target_h,target_w)!=(1000,1000):
  raise ValueError(f'Unexpected guide shape {guide.shape}; original protocol requires 1000x1000')
 if hr.shape[0]<target_h or hr.shape[1]<target_w:
  raise ValueError(f'HSI reference {hr.shape} is smaller than guide {guide.shape}')
 print(f'Raw HR HSI shape: {hr.shape}; applying original [:1000, :1000] crop')
 hr=hr[:target_h,:target_w,:]
 valid=valid[:target_h,:target_w]
 plot=plot[:target_h,:target_w]
 if hr.shape[:2]!=guide.shape[:2] or hr.shape[-1]!=lr.shape[-1]:
  raise ValueError(f'Unmatched shapes: HR {hr.shape}, LR {lr.shape}, guide {guide.shape}')
 assert hr.shape[0]%lr.shape[0]==0 and hr.shape[1]%lr.shape[1]==0
 assert np.isfinite(lr).all() and np.isfinite(guide).all()
 print('LR HSI:',lr.shape,'HR guide:',guide.shape,'HR reference:',hr.shape)
 print('Range LR:',(float(lr.min()),float(lr.max())),'guide:',(float(guide.min()),float(guide.max())))
 if np.min(lr)<0 or np.min(guide)<0: print('WARNING: negative values present; official CNMF expects nonnegative data. Do not silently clip without documenting.')
 savemat(out/'cnmf_inputs.mat',{'HSI_LR':lr,'MSI_HR':guide,'wavelengths_nm':wavelengths},do_compression=True)
 with h5py.File(out/'cnmf_reference.h5','w') as f:
  for k,v in [('hsi_hr',hr),('valid_mask_hr',valid),('plot_mask_hr',plot),('wavelengths_nm',wavelengths)]:f.create_dataset(k,data=v,compression='gzip' if v.ndim>1 else None)
 report={'field':str(a.field),'guide':str(a.guide),'channels':a.channels,'shape_hsi_lr':list(lr.shape),'shape_guide_hr':list(guide.shape),'shape_gt_hr':list(hr.shape),'scale_xy':[hr.shape[0]//lr.shape[0],hr.shape[1]//lr.shape[1]],'input_alignment':'Nominal corresponding locations in constructed mosaic; exact cross-sensor pixel registration NOT established','sensor_spectral_response':'NOT provided; must be supplied/estimated without HR-HSI GT before official CNMF run','warning':'Do not use HR-HSI reference to calibrate CNMF sensor response or tune parameters. Reference is for final scoring only.'}
 (out/'input_audit.json').write_text(json.dumps(report,indent=2)); print('Saved',out/'cnmf_inputs.mat',out/'cnmf_reference.h5',out/'input_audit.json')
if __name__=='__main__':main()
