#!/usr/bin/env python3
"""Recreate the Drones Mjolnir Figure 3 from SAVED (not retrained) reconstruction HDF5 cubes.

Inputs (default locations on Trinity):
  ~/RGB2msi/hyspex_mjolnir1024/mjolnir_prepared/mjolnir_field_40band.h5
  ~/RGB2msi/hyspex_mjolnir1024/sony_cross_sensor/cross_sensor_hr_guide_1000x1000.h5
  ~/RGB2msi/hyspex_mjolnir1024/sony_bgr_only_cross_sensor_gram_seed0/
      sony_bgr_only_reconstruction_40band.h5
  ~/RGB2msi/hyspex_mjolnir1024/sony_rgb_plus_801_cross_sensor_gram_seed0/
      cross_sensor_reconstruction_40band.h5

Panel (a): Sony RGB; Mjolnir reference false color; RGB-only and RGB+802 false color.
Panel (b): pixelwise SAM RGB-only and RGB+802, with 802.320-nm channel EXCLUDED.
Panel (c): reference / RGB-only / RGB+802 at 548.079 nm, and two absolute errors.
Panel (d): reference / RGB-only / RGB+802 at 933.823 nm, and two absolute errors.

Original Figure 3 spatial crop coordinates were not recovered. Set --crop Y0 X0 H W
if known; otherwise the default center crop is illustrative, not pixel-identical.
The exact displayed false-color band triplet was inferred from the earlier Mjolnir
plotting convention; this script VERIFYs that the source cube contains these bands.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import warnings
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

RGB_NM = (653.282, 548.079, 460.410)
VISIBLE_NM = 548.079
NIR_NM = 933.823
ANCHOR_NM = 802.320


def nearest_band(wavelengths, nominal_nm, tol_nm=1.5):
    idx = int(np.argmin(np.abs(wavelengths - nominal_nm)))
    actual = float(wavelengths[idx])
    if abs(actual - nominal_nm) > tol_nm:
        raise RuntimeError(f'No matching native band for {nominal_nm:.3f} nm; nearest={actual:.3f} nm ' 
                           f'(index {idx}), tolerance={tol_nm} nm')
    return idx, actual


def data_slice(path, dataset_name, y0, x0, height, width):
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, 'r') as file:
        if dataset_name not in file:
            raise KeyError(f'{dataset_name!r} not found in {path}; available datasets={list(file.keys())}')
        ds = file[dataset_name]
        if ds.ndim != 3 or ds.shape[0] < y0+height or ds.shape[1] < x0+width:
            raise ValueError(f'{path}: expected a compatible HWC cube; got {ds.shape}; crop={y0,x0,height,width}')
        out = np.asarray(ds[y0:y0+height, x0:x0+width, :], dtype=np.float32)
    return out


def percentile_limits(reference_channel, lo=1.0, hi=99.0):
    finite = np.asarray(reference_channel)[np.isfinite(reference_channel)]
    if finite.size == 0:
        return 0., 1.
    a,b = np.percentile(finite,[lo,hi])
    if b <= a: b=a+1e-6
    return float(a),float(b)


def composite(cube, indices, limits):
    channels = []
    for i,(low, high) in zip(indices,limits):
        v = np.asarray(cube[...,i],dtype=np.float32)
        channels.append(np.clip((v-low)/(high-low),0.,1.))
    img = np.stack(channels,axis=-1)
    return np.nan_to_num(img,nan=0,posinf=1,neginf=0)


def sam_deg(ref, recon, anchor_idx, valid):
    select = np.ones(ref.shape[-1],dtype=bool)
    select[anchor_idx]=False
    r = np.asarray(ref[...,select],np.float64)
    p = np.asarray(recon[...,select],np.float64)
    numerator = np.einsum('ijk,ijk->ij',r,p)
    denominator = np.linalg.norm(r,axis=-1)*np.linalg.norm(p,axis=-1)
    ok = valid & np.isfinite(denominator) & (denominator>1e-12)
    out = np.full(ref.shape[:2],np.nan,dtype=np.float32)
    out[ok] = np.degrees(np.arccos(np.clip(numerator[ok]/denominator[ok],-1,1))).astype(np.float32)
    return out


def im(ax,arr,title=None,cmap=None,vmin=None,vmax=None):
    ax.imshow(arr, cmap=cmap, vmin=vmin,vmax=vmax,interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])
    if title:ax.set_title(title,fontsize=9,pad=5)
    for spine in ax.spines.values():spine.set_visible(False)


def add_colorbar(fig,axs,cmap,vmax,label):
    sm = ScalarMappable(norm=Normalize(0,vmax),cmap=cmap)
    sm.set_array([])
    bar=fig.colorbar(sm,ax=axs,shrink=.78,fraction=.042,pad=.015)
    bar.set_label(label,fontsize=8)
    bar.ax.tick_params(labelsize=7)


def render_figure(ref, rgb_only, rgb_nir, sony, valid, idx, wl, crop, destination, dpi):
    rgb_ids=[idx['rgb_r'],idx['rgb_g'],idx['rgb_b']]
    # Apply identical GT-derived percentile stretch to HSI/reconstructed false-color panels.
    lims=[percentile_limits(ref[...,k],1,99) for k in rgb_ids]
    genuine_rgb = composite(ref,rgb_ids,lims)
    rgb_only_disp = composite(rgb_only,rgb_ids,lims)
    rgb_nir_disp = composite(rgb_nir,rgb_ids,lims)
    # Sony RGB is an independently acquired camera image; display stretch is separate.
    sony_lims=[percentile_limits(sony[...,k],1,99) for k in range(3)]
    sony_disp=np.stack([np.clip((sony[...,k]-a)/(b-a),0,1) for k,(a,b) in enumerate(sony_lims)],axis=-1)
    sony_disp=np.nan_to_num(sony_disp,nan=0,posinf=1,neginf=0)
    sam0=sam_deg(ref,rgb_only,idx['anchor'],valid)
    sam1=sam_deg(ref,rgb_nir,idx['anchor'],valid)
    fig=plt.figure(figsize=(17.0,11.0),facecolor='white',layout='constrained')
    outer=fig.add_gridspec(2,2,width_ratios=(1.1,1),height_ratios=(1,1.12),hspace=.18,wspace=.08)
    # (a)
    part=outer[0,0].subgridspec(1,4,wspace=.025)
    aaxes=[fig.add_subplot(part[0,i]) for i in range(4)]
    for ax,arr,name in zip(aaxes,[sony_disp,genuine_rgb,rgb_only_disp,rgb_nir_disp],
                            ['Sony RGB','Genuine HSI','RGB-only','RGB+802']):
        im(ax,arr,name)
    aaxes[0].text(-.03,1.14,'(a)',transform=aaxes[0].transAxes,fontsize=15,fontweight='bold')
    # (b)
    part=outer[0,1].subgridspec(1,2,wspace=.055)
    baxes=[fig.add_subplot(part[0,i]) for i in range(2)]
    for ax,arr,name in zip(baxes,[sam0,sam1],['RGB-only','RGB+802']):
        im(ax,arr,name,cmap='magma',vmin=0,vmax=16)
    baxes[0].text(-.03,1.14,'(b)',transform=baxes[0].transAxes,fontsize=15,fontweight='bold')
    add_colorbar(fig,baxes,'magma',16,'Spectral angle (degrees)')
    # (c,d): 3 images above 2 error maps, same color limits per native band.
    for outer_col,band_key,tag,err_max in [(0,'visible','(c)',.07),(1,'nir','(d)',.25)]:
        container=outer[1,outer_col].subgridspec(2,3,hspace=.07,wspace=.05)
        top=[fig.add_subplot(container[0,i]) for i in range(3)]
        idx0=idx[band_key]
        band=ref[...,idx0]
        low, high=percentile_limits(band,1,99)
        for ax,dat,name in zip(top,[band,rgb_only[...,idx0],rgb_nir[...,idx0]],
                               ['Genuine HSI','RGB-only','RGB+802']):
            im(ax,dat,name,cmap='gray',vmin=low,vmax=high)
        top[0].text(-.03,1.16,tag,transform=top[0].transAxes,fontsize=15,fontweight='bold')
        top[1].text(.5,1.24,f'Band {wl[idx0]:.3f} nm',transform=top[1].transAxes,
                    fontsize=11,ha='center')
        axlabel=fig.add_subplot(container[1,0]);axlabel.axis('off')
        axlabel.text(.97,.5,'Absolute error',ha='right',va='center',fontsize=9,transform=axlabel.transAxes)
        err_axes=[fig.add_subplot(container[1,1]),fig.add_subplot(container[1,2])]
        for ax,dat in zip(err_axes,[rgb_only,rgb_nir]):
            err=np.abs(dat[...,idx0]-band).astype(np.float32)
            err[~valid]=np.nan
            im(ax,err,cmap='magma',vmin=0,vmax=err_max)
        add_colorbar(fig,err_axes,'magma',err_max,'Absolute error (normalized units)')
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=dpi,bbox_inches='tight',facecolor='white')
    fig.savefig(destination.with_suffix('.pdf'),bbox_inches='tight',facecolor='white')
    plt.close(fig)
    report={
        'output_png':str(destination), 'output_pdf':str(destination.with_suffix('.pdf')),
        'source': 'Saved reconstruction cubes, no retraining',
        'crop_y0_x0_h_w':list(crop),'processed_GSD_m':.1,
        'false_color_nm_RGB':[float(wl[k]) for k in rgb_ids],
        'single_band_visible_nm':float(wl[idx['visible']]),
        'single_band_NIR_nm':float(wl[idx['nir']]),
        'anchor_excluded_from_SAM_nm':float(wl[idx['anchor']]),
        'SAM_colorbar_range_deg':[0,16],
        'absolute_error_colorbar_max_normalized':{'visible':.07,'NIR':.25},
        'valid_pixel_count_crop':int(valid.sum()),
        'SAM_RGBonly_mean_deg_crop':float(np.nanmean(sam0)),
        'SAM_RGBplus802_mean_deg_crop':float(np.nanmean(sam1)),
        'display_note':'HSI composites share reference-derived 1–99% intensity limits per channel; Sony RGB separately stretched. Crop may differ from original publication figure.'
    }
    info=destination.with_suffix('.json')
    info.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    base=Path.home()/'RGB2msi'/'hyspex_mjolnir1024'
    ap.add_argument('--reference',type=Path,default=base/'mjolnir_prepared'/'mjolnir_field_40band.h5')
    ap.add_argument('--guide',type=Path,default=base/'sony_cross_sensor'/'cross_sensor_hr_guide_1000x1000.h5')
    ap.add_argument('--rgb-only',type=Path,default=base/'sony_bgr_only_cross_sensor_gram_seed0'/'sony_bgr_only_reconstruction_40band.h5')
    ap.add_argument('--rgb-nir',type=Path,default=base/'sony_rgb_plus_801_cross_sensor_gram_seed0'/'cross_sensor_reconstruction_40band.h5')
    ap.add_argument('--crop',nargs=4,type=int,metavar=('Y0','X0','H','W'),default=[300,300,300,300])
    ap.add_argument('--output',type=Path,default=Path.home()/'DronesFigure3Reproduced'/'Figure3_reproduced.png')
    ap.add_argument('--dpi',type=int,default=300)
    args=ap.parse_args()
    y0,x0,height,width=args.crop
    if min(y0,x0)<0 or min(height,width)<=0:ap.error('Invalid crop')
    with h5py.File(args.reference,'r') as f:
        if 'selected_wavelengths_nm' not in f:raise KeyError('Reference has no selected_wavelengths_nm')
        wl=np.asarray(f['selected_wavelengths_nm'][:],dtype=float)
        gtshape=f['hsi_hr'].shape
        if y0+height>gtshape[0] or x0+width>gtshape[1]:
            raise ValueError(f'Crop {args.crop} outside genuine cube {gtshape}')
        gt=np.asarray(f['hsi_hr'][y0:y0+height,x0:x0+width,:],np.float32)
        valid=np.ones((height,width),bool)
        for m in ('plot_mask_hr','valid_mask_hr'):
            if m in f:valid &= np.asarray(f[m][y0:y0+height,x0:x0+width])>0
    index={}
    for key,nm in [('rgb_r',RGB_NM[0]),('rgb_g',RGB_NM[1]),('rgb_b',RGB_NM[2]),
                   ('visible',VISIBLE_NM),('nir',NIR_NM),('anchor',ANCHOR_NM)]:
        index[key],actual=nearest_band(wl,nm)
        print(f'{key:8s}: target {nm:.3f} nm -> native band index={index[key]} actual={actual:.3f} nm')
    rgb0=data_slice(args.rgb_only,'reconstruction_official_lr_mean',y0,x0,height,width)
    rgb1=data_slice(args.rgb_nir,'reconstruction_official_lr_mean',y0,x0,height,width)
    with h5py.File(args.guide,'r') as f:
        if 'sony_rgb_01' in f:
            sony=np.asarray(f['sony_rgb_01'][y0:y0+height,x0:x0+width,:],np.float32)
        elif 'hr_guide' in f:
            sony=np.asarray(f['hr_guide'][y0:y0+height,x0:x0+width,:3],np.float32)
        else:raise KeyError(f'Guide file missing Sony RGB; datasets={list(f.keys())}')
    for name,a in [('genuine',gt),('RGB-only',rgb0),('RGB+802',rgb1)]:
        if a.shape!=(height,width,len(wl)):
            raise ValueError(f'{name} shape {a.shape} does not match desired {(height,width,len(wl))}')
    valid &= np.isfinite(gt).all(-1)&np.isfinite(rgb0).all(-1)&np.isfinite(rgb1).all(-1)
    if valid.sum()<10:raise RuntimeError('Fewer than 10 valid pixels in requested crop')
    render_figure(gt,rgb0,rgb1,sony,valid,index,wl,args.crop,args.output,args.dpi)

if __name__=='__main__':main()