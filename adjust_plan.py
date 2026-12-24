"""Task 14: forward planning in the assignment's simplified dose model.
Stop at the first sampled feasible plan; escalate only when necessary.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from beam_directions import generate_beams, load_beam_geometry, ISOCENTER
from beam_safety import beam_safety
from point_dose_one_beam import RDF_TABLE, DOSE_RATE
from point_dose_all_beams import point_dose_all_beams
from dose_computation import regions, inside_head, head_grid
from dose_analysis import metrics, write_csv, dvh, slices


def geometry(center=ISOCENTER, diameter=30.):
    if not np.isfinite(diameter) or diameter <= 0:
        raise ValueError('Diameter must be positive')
    _, s, u = generate_beams(center)
    distance, overlap, ranking = beam_safety(s, u, beam_radius=diameter/2)
    # Preserve normalized profile: half dose at diameter/2, unchanged peak.
    table = RDF_TABLE.copy(); table[:, 0] *= diameter/30
    return s, u, overlap, ranking, table


def rates(points, g, mask, batch=10000):
    s,u,_,_,table = g
    result = np.zeros(len(points)); ids = np.flatnonzero(inside_head(points))
    for start in range(0,len(ids),batch):
        ix=ids[start:start+batch]
        result[ix]=point_dose_all_beams(points[ix],s,u,1.,mask,rdf_table=table)
    return result


def time_bounds(r):
    p=min(r['ptv_volume'].min(),r['ptv_surface'].min())
    o=max(r['oar_volume'].max(),r['oar_surface'].max()); f=r['falloff_surface'].max()
    return (40/p if p>0 else np.inf, min(16/o if o>0 else np.inf,20/f if f>0 else np.inf))


def run(out, spacings=(4,2,1,.5), baseline_time=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    g=geometry(); s,u,overlap,ranking,_=g; mask=overlap==0
    points=[regions(h) for h in spacings]; rows=[]
    # Cache one-minute rates; time-only changes do not change geometry.
    rr=[{k:rates(v,g,mask) for k,v in p.items()} for p in points]
    if baseline_time is None: baseline_time=time_bounds(rr[0])[0]
    def record(stage, time, rr, mask, added=''):
        for h,r in zip(spacings,rr):
            m=metrics({k:v*time for k,v in r.items()})
            row=dict(stage=stage,spacing_mm=h,time_min=time,active_beams=int(mask.sum()),added_beam=added,**m)
            rows.append(row); print(row,flush=True)
        return all(x['sampled_pass'] for x in rows[-len(spacings):])
    record('initial',baseline_time,rr,mask)
    # Use all resolutions, with a small explicit target margin (0.1 Gy).
    # Margin is a design choice, not a change to the acceptance limits.
    names=load_beam_geometry()['beam_id']; selected=None
    for step,i in enumerate([-1]+list(ranking[overlap[ranking]>0])):
        if i>=0:
            mask[i]=True
            one=np.zeros(len(mask),bool); one[i]=True
            for p,r in zip(points,rr):
                for k in r: r[k]+=rates(p[k],g,one)
        lo=max(time_bounds(r)[0] for r in rr); hi=min(time_bounds(r)[1] for r in rr)
        if not np.isfinite(lo): continue
        t=min(lo*40.1/40,hi) if hi>=lo else lo
        stage='time_only' if i<0 else f'unblock_{step}'
        if record(stage,t,rr,mask,'' if i<0 else str(names[i])):
            selected=(stage,t,mask.copy()); break
    write_csv(out/'planning_history.csv',rows)
    if selected is None:
        (out/'plan.json').write_text(json.dumps({'sampled_pass':False,'status':'No feasible tested single-segment plan; additional segments/isocenters/diameters not implemented'},indent=2)); return
    stage,t,mask=selected
    # Recompute final rates directly rather than trusting incremental sums.
    final=[{k:rates(v,g,mask) for k,v in p.items()} for p in points]
    passed=record('final_direct_recompute',t,final,mask)
    write_csv(out/'planning_history.csv',rows)
    d={k:v*t for k,v in final[-1].items()}
    write_csv(out/'beam_mask.csv',[dict(beam_id=str(n),active=int(a),overlap_mm3=float(v),safety_rank=int(rank)) for n,a,v,rank in zip(names,mask,overlap,np.argsort(ranking)+1)])
    plan=dict(sampled_pass=passed,stage=stage,isocenter_mm=ISOCENTER.tolist(),diameter_mm=30.,time_min=t,active_beams=int(mask.sum()),blocked_beams=int((~mask).sum()),dose_rate_Gy_per_min=DOSE_RATE,spacings_mm=list(spacings),limits_Gy=dict(ptv_min=40,oar_max=16,falloff_max=20),target_margin_Gy=.1,segments=1,metrics=metrics(d),escalation='Not needed' if passed else 'Required; not executed')
    (out/'plan.json').write_text(json.dumps(plan,indent=2))
    for k,p in points[-1].items():
        np.savetxt(out/(k+'.csv'),np.column_stack((p,d[k],inside_head(p))),delimiter=',',header='x_mm,y_mm,z_mm,dose_Gy,in_head',comments='')
    p=head_grid(2); np.savez_compressed(out/'head_dose.npz',points_mm=p,dose_Gy=t*rates(p,g,mask))
    # Existing plotting helpers are valid for the unchanged nominal geometry.
    dvh(d,out); slices((s,u,mask),t,2,out)
    # Replace the inherited initial-plan DVH title with an accurate label.
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,5))
    for k in ('ptv_volume','oar_volume'):
        v=np.sort(d[k]); ax.step(v,100*(len(v)-np.arange(len(v)))/len(v),where='pre',label=k.split('_')[0].upper())
    for threshold in (16,20,40): ax.axvline(threshold,ls='--',label=f'{threshold} Gy')
    ax.set(xlabel='Dose (Gy)',ylabel='Volume receiving at least dose (%)',title='Adjusted plan — cumulative DVH',ylim=(0,102)); ax.legend(); fig.tight_layout(); fig.savefig(out/'dvh.png',dpi=180); plt.close(fig)
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',default='task14_results'); args=parser.parse_args(); run(args.out)
