#!/usr/bin/env python3
"""Report metrics, spatial disagreement, NIR leakage and tile-border sensitivity.
No output is presented as independent validation: reference HSI supplies the NIR guide.
"""
import argparse, json
from pathlib import Path
import h5py, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, zoom

def readcube(path, candidates, shape=None):
    with h5py.File(path,'r') as f:
        for k in candidates:
            if k in f and (shape is None or tuple(f[k].shape)==tuple(shape)):
                return np.asarray(f[k],dtype=np.float32),k
        possibilities=[]
        def cb(name,obj):
            if isinstance(obj,h5py.Dataset) and obj.ndim==3 and (shape is None or tuple(obj.shape)==tuple(shape)):
                possibilities.append(name)
        f.visititems(cb)
        if len(possibilities)!=1:raise KeyError(f'{path}: cannot choose dataset; candidates={possibilities}')
        return np.asarray(f[possibilities[0]],dtype=np.float32),possibilities[0]

def metrics(gt,recon,ratio=8,border=8):
    if gt.shape!=recon.shape:raise ValueError((gt.shape,recon.shape))
    h,w,b=gt.shape
    grid_y,grid_x=np.indices((h,w))
    if h%100==0 and w%100==0:
        interior=((grid_y%100>=border)&(grid_y%100<100-border)&
                  (grid_x%100>=border)&(grid_x%100<100-border))
    else:interior=np.ones((h,w),bool)
    groups={'all':np.ones((h,w),bool),'tile_interior':interior,'tile_border':~interior}
    result=[]
    for name,mask in groups.items():
        if not np.any(mask):continue
        y=gt[mask].astype('float64');p=recon[mask].astype('float64');e=p-y
        denom=np.linalg.norm(y,axis=1)*np.linalg.norm(p,axis=1)
        keep=denom>1e-12
        sam=np.degrees(np.arccos(np.clip(np.sum(y[keep]*p[keep],axis=1)/denom[keep],-1,1))).mean()
        rmse=float(np.sqrt(np.mean(e**2)));mae=float(np.mean(np.abs(e)))
        dynamic=float(gt.max()-gt.min());psnr=float(20*np.log10(max(dynamic,1e-12)/max(rmse,1e-12)))
        mean_band=np.mean(y,axis=0)
        band_rmse=np.sqrt(np.mean(e**2,axis=0))
        good=np.abs(mean_band)>1e-8
        ergas=float(100/ratio *np.sqrt(np.mean((band_rmse[good]/mean_band[good])**2)))
        result.append(dict(subset=name,n_pixels=int(mask.sum()),SAM_degrees=float(sam),RMSE=rmse,MAE=mae,PSNR_dB=psnr,ERGAS_standard=ergas,dynamic_range=dynamic))
    return result

def border_audit(hr):
    # Compare the theoretical input after global vs per-tile Gaussian smoothing.
    if hr.shape[:2]!=(1000,1000):return {'note':'not 1000x1000, skip'}
    total=gaussian_filter(hr,sigma=(0.5,0.5,0),mode='reflect')
    tile=np.empty_like(hr)
    for i in range(10):
        for j in range(10):
            sl=(slice(i*100,(i+1)*100),slice(j*100,(j+1)*100))
            tile[sl]=gaussian_filter(hr[sl],sigma=(0.5,0.5,0),mode='reflect')
    diff=np.abs(total-tile)
    return {'max_absolute_smoothing_difference':float(diff.max()),'mean_absolute_smoothing_difference':float(diff.mean()),
            'n_pixels_affected':int(np.any(diff>1e-7,axis=-1).sum()),
            'note':'This is a potential seam effect, not proof the original input was produced exactly this way.'}

def misalignment(guide,hr,wavelengths):
    try:import cv2
    except ImportError:return {'status':'opencv unavailable'}
    # approximate cross-modal feature matching; no ground-truth alignment claim
    idx=[int(np.argmin(abs(wavelengths-w))) for w in (650,550,470)]
    def to8(arr):
        a=np.asarray(arr,dtype=float)
        lo=np.percentile(a,2,axis=(0,1),keepdims=True);hi=np.percentile(a,98,axis=(0,1),keepdims=True)
        return np.uint8(255*np.clip((a-lo)/np.maximum(hi-lo,1e-7),0,1))
    src=to8(guide[:,:,:3]);tgt=to8(hr[:,:,idx]);
    src=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY);tgt=cv2.cvtColor(tgt,cv2.COLOR_RGB2GRAY)
    orb=cv2.ORB_create(nfeatures=10000,fastThreshold=8)
    kp1,d1=orb.detectAndCompute(src,None);kp2,d2=orb.detectAndCompute(tgt,None)
    if d1 is None or d2 is None:return {'status':'no ORB descriptors'}
    m=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1,d2,k=2)
    good=[x for x,y in m if x.distance<0.7*y.distance]
    if len(good)<12:return {'status':'insufficient cross-modal matches','n_matches':len(good)}
    pts1=np.float32([kp1[x.queryIdx].pt for x in good]);pts2=np.float32([kp2[x.trainIdx].pt for x in good])
    affine,inlier=cv2.estimateAffinePartial2D(pts1,pts2,method=cv2.RANSAC,ransacReprojThreshold=4,maxIters=10000,confidence=0.99)
    if affine is None:return {'status':'RANSAC unsuccessful','n_matches':len(good)}
    ok=inlier.flatten().astype(bool)
    diff=pts2[ok]-pts1[ok]
    if ok.sum()<12:return {'status':'too few inliers','n_matches':len(good),'n_inliers':int(ok.sum())}
    result={'status':'approximate_cross_modal_diagnostic','n_matches':len(good),'n_inliers':int(ok.sum()),
            'inlier_fraction':float(ok.mean()),'median_x_offset_px':float(np.median(diff[:,0])),
            'median_y_offset_px':float(np.median(diff[:,1])),'affine_matrix':affine.tolist(),
            'note':'Requires visual verification; low inlier fraction means offset is not reliable.'}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared-h5',required=True);p.add_argument('--guide-h5',required=True)
    p.add_argument('--reconstruction-h5',action='append',default=[])
    p.add_argument('--out',required=True);p.add_argument('--border',type=int,default=8)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with h5py.File(a.prepared_h5,'r') as f:
        hr=np.asarray(f['hsi_hr'],dtype='float32');lr=np.asarray(f['hsi_lr'],dtype='float32')
        wavelengths=np.asarray(f['selected_wavelengths_nm'])
    with h5py.File(a.guide_h5,'r') as f:guide=np.asarray(f['hr_guide'],dtype='float32')
    results=[]
    for fn in a.reconstruction_h5:
        cube,key=readcube(fn,['reconstructed_hsi','reconstructed','hsi_reconstructed','reconstruction'],hr.shape)
        for item in metrics(hr,cube,border=a.border):
            item.update(method=Path(fn).parent.name,source_key=key,spectral_window='all_40')
            results.append(item)
        for width in (30.,50.):
            keep=np.abs(wavelengths-802.320)>width
            for item in metrics(hr[:,:,keep],cube[:,:,keep],border=a.border):
                item.update(method=Path(fn).parent.name,source_key=key,spectral_window=f'exclude_802_pm_{int(width)}nm')
                results.append(item)
    bicubic=zoom(lr,(hr.shape[0]/lr.shape[0],hr.shape[1]/lr.shape[1],1),order=3,mode='nearest')
    for item in metrics(hr,bicubic,border=a.border):item.update(method='bicubic',spectral_window='all_40');results.append(item)
    pd.DataFrame(results).to_csv(out/'reconstruction_metrics.csv',index=False)
    nir_idx=int(np.argmin(abs(wavelengths-802.320)))
    corr=np.corrcoef(hr.reshape(-1,len(wavelengths)).T)[nir_idx,:]
    pd.DataFrame({'wavelength_nm':wavelengths,'correlation_to_802_band':corr}).to_csv(out/'802_neighbour_correlation.csv',index=False)
    notes={'nir_reference_band_nm':float(wavelengths[nir_idx]),'nii_reference_note':'802 nm is reference-derived, not independent NIR observation',
           'border':border_audit(hr),'spatial_diagnostic':misalignment(guide,hr,wavelengths)}
    (out/'diagnostics.json').write_text(json.dumps(notes,indent=2))
    print(pd.DataFrame(results).to_string(index=False));print(json.dumps(notes,indent=2))
if __name__=='__main__':main()
