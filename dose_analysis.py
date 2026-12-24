"""Task 13 — initial plan dose analysis, convergence and figures."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from dose_computation import (regions, dose_rate, initial_geometry, head_grid,
                              inside_head, ISOCENTER, OAR_CENTER, AXES)
from beam_directions import load_beam_geometry
from point_dose_one_beam import DOSE_RATE, point_dose_one_beam


def metrics(d):
    p = np.r_[d['ptv_volume'], d['ptv_surface']]
    o = np.r_[d['oar_volume'], d['oar_surface']]
    f = d['falloff_surface']
    return dict(ptv_min_Gy=float(p.min()), ptv_max_Gy=float(p.max()),
                ptv_coverage_fraction=float(np.mean(d['ptv_volume'] >= 40)),
                oar_max_Gy=float(o.max()), falloff_max_Gy=float(f.max()),
                sampled_pass=bool(p.min() >= 40 and o.max() <= 16 and f.max() <= 20))


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def dvh(d, out):
    fig, ax = plt.subplots(figsize=(7,5))
    rows = []
    for name in ('ptv_volume','oar_volume'):
        v = np.sort(d[name]); x = np.unique(np.r_[0., v, 16., 20., 40.])
        y = 100*(len(v)-np.searchsorted(v,x,side='left'))/len(v)
        ax.step(x,y,where='pre',label=name.split('_')[0].upper())
        rows.extend(dict(region=name,dose_Gy=a,volume_percent=b) for a,b in zip(x,y))
    for threshold in (16,20,40):
        ax.axvline(threshold,ls='--',lw=1,label=f'{threshold} Gy')
    ax.set(xlabel='Dose (Gy)',ylabel='Volume receiving at least dose (%)',title='Initial plan — cumulative DVH',ylim=(0,102)); ax.legend(); fig.tight_layout()
    fig.savefig(out/'dvh.png',dpi=180); plt.close(fig)
    write_csv(out/'dvh.csv',rows)


def slices(geometry, irradiation, spacing, out):
    fig, axs = plt.subplots(1,3,figsize=(15,5),layout='constrained')
    panels = []
    for a,b,c,name in [(0,1,2,'Axial'),(0,2,1,'Coronal'),(1,2,0,'Sagittal')]:
        x = np.linspace(-AXES[a],AXES[a],int(np.ceil(2*AXES[a]/spacing))+1)
        y = np.linspace(-AXES[b],AXES[b],int(np.ceil(2*AXES[b]/spacing))+1)
        X,Y = np.meshgrid(x,y); p = np.zeros((X.size,3)); p[:,a]=X.ravel(); p[:,b]=Y.ravel(); p[:,c]=ISOCENTER[c]
        z = irradiation*dose_rate(p,*geometry); z[~inside_head(p)]=np.nan
        panels.append((a,b,c,name,X,Y,z.reshape(X.shape)))
    vmax = max(np.nanmax(q[-1]) for q in panels)
    for ax,(a,b,c,name,X,Y,z) in zip(axs,panels):
        im=ax.pcolormesh(X,Y,z,shading='auto',vmin=0,vmax=vmax)
        levels=[v for v in (16,20,40) if np.nanmin(z)<v<np.nanmax(z)]
        if levels:
            cs=ax.contour(X,Y,z,levels=levels,colors='white',linewidths=.8); ax.clabel(cs,fmt='%g Gy',fontsize=8)
        for center,radius,color,label in [(ISOCENTER,15,'cyan','PTV'),(OAR_CENTER,15,'red','OAR'),(ISOCENTER,35,'lime','Fall-off')]:
            delta=abs(center[c]-ISOCENTER[c])
            if delta<radius: ax.add_patch(Circle((center[a],center[b]),np.sqrt(radius**2-delta**2),fill=False,color=color,ls='--',label=label))
        ax.set(xlabel='RAS '+'XYZ'[a]+' (mm)',ylabel='RAS '+'XYZ'[b]+' (mm)',title=f'{name}: {"XYZ"[c]} = {ISOCENTER[c]:g} mm',aspect='equal'); ax.legend(loc='lower left',fontsize=7)
    fig.colorbar(im,ax=axs,label='Dose (Gy)',shrink=.8); fig.savefig(out/'dose_slices.png',dpi=180); plt.close(fig)


def run(spacings=(4,2,1,.5), head_spacing=2., out=Path('task12_13_results'), time_min=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    s,u,active,ranking=initial_geometry(); geometry=(s,u,active)
    # Compare batched one-minute evaluation with direct Task 10 summation.
    p=regions(4)['ptv_surface'][:20]; reference=sum(point_dose_one_beam(p,s[i],u[i],1.) for i in np.flatnonzero(active))
    error=float(np.max(np.abs(dose_rate(p,*geometry,batch_size=7)-reference)))
    np.testing.assert_allclose(dose_rate(p,*geometry,batch_size=7),reference,rtol=1e-12,atol=1e-12)
    rows=[]; previous=None
    for h in spacings:
        start=time.perf_counter(); points=regions(h); rates={k:dose_rate(v,*geometry) for k,v in points.items()}
        if time_min is None:
            minimum=min(rates['ptv_volume'].min(),rates['ptv_surface'].min())
            if minimum<=0: raise ValueError('PTV has zero dose rate')
            time_min=40/minimum
        d={k:v*time_min for k,v in rates.items()}; m=metrics(d)
        row=dict(spacing_mm=h,time_min=time_min,**m,falloff_in_head_max_Gy=float(d['falloff_surface'][inside_head(points['falloff_surface'])].max()),**{k+'_count':len(v) for k,v in points.items()},elapsed_s=time.perf_counter()-start)
        for key in ('ptv_min_Gy','ptv_max_Gy','ptv_coverage_fraction','oar_max_Gy','falloff_max_Gy'):
            row['delta_'+key]='' if previous is None else abs(m[key]-previous[key])
        rows.append(row); previous=m; print(row,flush=True)
    write_csv(out/'convergence.csv',rows)
    for k,p in points.items():
        np.savetxt(out/(k+'.csv'),np.column_stack((p,d[k],inside_head(p))),delimiter=',',header='x_mm,y_mm,z_mm,dose_Gy,in_head',comments='')
    p=head_grid(head_spacing); start=time.perf_counter(); z=time_min*dose_rate(p,*geometry)
    np.savez_compressed(out/'head_dose.npz',points_mm=p,dose_Gy=z)
    settings=dict(spacings_mm=list(spacings),head_spacing_mm=head_spacing,head_count=len(p),head_elapsed_s=time.perf_counter()-start,time_min=time_min,dose_rate_Gy_per_min=DOSE_RATE,active_beams=int(active.sum()),blocked_beams=int((~active).sum()),reference_max_abs_error_Gy_per_min=error,falloff_radius_mm=35,ptv_limit_Gy=40,oar_limit_Gy=16,falloff_limit_Gy=20,head_outside_dose_zero=True,convergence_tolerance_Gy=.1)
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    write_csv(out/'beam_mask.csv',[dict(beam_id=str(b),active=int(a)) for b,a in zip(load_beam_geometry()['beam_id'],active)])
    dvh(d,out); slices(geometry,time_min,head_spacing,out)
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--spacings',nargs='+',type=float,default=[4,2,1,.5]); parser.add_argument('--head-spacing',type=float,default=2); parser.add_argument('--time-min',type=float); parser.add_argument('--out',type=Path,default=Path('task12_13_results')); args=parser.parse_args()
    if args.time_min is not None and (not np.isfinite(args.time_min) or args.time_min<0): parser.error('Time must be finite and nonnegative')
    run(args.spacings,args.head_spacing,args.out,args.time_min)
