"""Validate fixed final plan at independent finer sampling, without retuning."""
import json,time
from pathlib import Path
import numpy as np
from adjust_plan import geometry,rates
from dose_computation import regions,inside_head
from dose_analysis import metrics,write_csv,dvh,slices
from beam_directions import load_beam_geometry
import csv

def run():
    out=Path('validation'); out.mkdir(exist_ok=True)
    plan=json.loads(Path('final/plan.json').read_text())
    g=geometry(np.array(plan['isocenter_mm']),plan['diameter_mm'])
    with open('final/beam_mask.csv') as f: mask_by_id={r['beam_id']:bool(int(r['active'])) for r in csv.DictReader(f)}
    mask=np.array([mask_by_id[str(n)] for n in load_beam_geometry()['beam_id']]); t=plan['time_min']
    rows=[]; previous=None
    for h in (.5,.25):
        start=time.perf_counter(); p=regions(h); d={k:t*rates(v,g,mask) for k,v in p.items()}; m=metrics(d)
        row=dict(spacing_mm=h,elapsed_s=time.perf_counter()-start,**m,falloff_in_head_max_Gy=float(d['falloff_surface'][inside_head(p['falloff_surface'])].max()),sample_count=sum(map(len,p.values())))
        for k in ('ptv_min_Gy','ptv_max_Gy','oar_max_Gy','falloff_max_Gy','ptv_coverage_fraction'): row['change_'+k]='' if previous is None else m[k]-previous[k]
        rows.append(row); previous=m; print(row,flush=True); write_csv(out/'fine_validation.csv',rows)
    dvh(d,out); slices((g[0],g[1],mask),t,1,out)
    # Correct inherited plot title without changing shared plotting code.
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots();
    for k in ('ptv_volume','oar_volume'):
        v=np.sort(d[k]); ax.step(v,100*(len(v)-np.arange(len(v)))/len(v),where='pre',label=k)
    for x in (16,20,40): ax.axvline(x,ls='--',label=f'{x} Gy')
    ax.set(xlabel='Dose (Gy)',ylabel='Volume receiving at least dose (%)',title='Fixed final plan — 0.25 mm DVH'); ax.legend(); fig.tight_layout(); fig.savefig(out/'dvh.png',dpi=180); plt.close(fig)
if __name__=='__main__': run()
