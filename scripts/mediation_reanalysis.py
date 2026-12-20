#!/usr/bin/env python3
"""Reproduce KAP statistical mediation associations with a village-stratified cluster bootstrap."""
from pathlib import Path
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from score_and_regression import prepare_data
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
BOOTSTRAP_REPS=1000
SEED=20261209
COVARIATES=("C(age_grp, Treatment(reference='20-39')) + C(gender_grp, Treatment(reference='Female')) + "
"C(family_grp, Treatment(reference='3-4')) + C(education_grp, Treatment(reference='Higher secondary')) + "
"C(farm_size_grp, Treatment(reference='1-2')) + C(experience_grp, Treatment(reference='10orless')) + "
"C(occupation_grp, Treatment(reference='Agriculture')) + C(income_grp, Treatment(reference='Low')) + "
"C(training_grp, Treatment(reference='No'))")

def point_effects(d,adjusted):
    cov=f' + {COVARIATES}' if adjusted else ''
    a_fit=smf.ols(f'attitude_z ~ knowledge_z{cov}',data=d).fit()
    total_fit=smf.ols(f'practice_z ~ knowledge_z{cov}',data=d).fit()
    direct_fit=smf.ols(f'practice_z ~ knowledge_z + attitude_z{cov}',data=d).fit()
    a=float(a_fit.params['knowledge_z']); b=float(direct_fit.params['attitude_z'])
    total=float(total_fit.params['knowledge_z']); direct=float(direct_fit.params['knowledge_z']); indirect=a*b
    return {'covariate_adjustment':'adjusted' if adjusted else 'unadjusted','a_path':a,'b_path':b,
            'total_effect':total,'direct_effect':direct,'indirect_effect_ab':indirect,
            'proportion_mediated_percent':100*indirect/total if total else np.nan,
            'n':len(d),'n_villages':int(d.village_cluster.nunique())}

def design_matrix(d,adjusted):
    return np.asarray(patsy.dmatrix(COVARIATES,d,return_type='dataframe'),dtype=float) if adjusted else np.ones((len(d),1))

def indirect_for_sample(ix,k,a,p,cov):
    def z(v):
        s=v.std(ddof=1)
        if s==0 or not np.isfinite(s): raise ValueError('No outcome variation')
        return (v-v.mean())/s
    kz,az,pz=z(k[ix]),z(a[ix]),z(p[ix]); c=cov[ix,:]
    ba=np.linalg.lstsq(np.column_stack([c,kz]),az,rcond=None)[0]
    bt=np.linalg.lstsq(np.column_stack([c,kz]),pz,rcond=None)[0]
    bd=np.linalg.lstsq(np.column_stack([c,kz,az]),pz,rcond=None)[0]
    total=bt[-1]; direct=bd[-2]; indirect=ba[-1]*bd[-1]
    return total,direct,indirect,100*indirect/total if total else np.nan

def cluster_bootstrap(d,k,a,p,adjusted):
    rng=np.random.default_rng(SEED+int(adjusted)); cov=design_matrix(d,adjusted)
    cluster_rows={c:g.index.to_numpy() for c,g in d.groupby('village_cluster',sort=False)}
    strata={}
    for cluster in sorted(cluster_rows): strata.setdefault(cluster.split('|',1)[0],[]).append(cluster)
    assert len(strata)==17 and len(cluster_rows)==44
    results=[]
    for _ in range(BOOTSTRAP_REPS):
        ix=[]
        for clusters in strata.values():
            draws=rng.choice(clusters,size=len(clusters),replace=True)
            for c in draws: ix.extend(cluster_rows[c].tolist())
        try: results.append(indirect_for_sample(np.asarray(ix,dtype=int),k,a,p,cov))
        except (ValueError,np.linalg.LinAlgError): continue
    arr=np.asarray(results,float)
    if arr.shape[0]<BOOTSTRAP_REPS*.9: raise RuntimeError(f'Only {len(arr)} valid bootstrap replicates')
    names=['total_effect','direct_effect','indirect_effect_ab','proportion_mediated_percent']; out={}
    for j,name in enumerate(names):
        vals=arr[:,j]
        out[name+'_bootstrap_se']=float(np.std(vals,ddof=1))
        out[name+'_bootstrap_ci_low']=float(np.percentile(vals,2.5))
        out[name+'_bootstrap_ci_high']=float(np.percentile(vals,97.5))
        if name in ('indirect_effect_ab','proportion_mediated_percent'):
            out[name+'_bootstrap_two_sided_p']=float(min(1,2*min(np.mean(vals<=0),np.mean(vals>=0))))
    out['bootstrap_valid_replicates']=len(arr)
    return out

def main():
    df,_,_,_=prepare_data(); k=df.knowledge_score.to_numpy(float); a=df.attitude_score.to_numpy(float); p=df.practice_score.to_numpy(float)
    d=df.copy()
    d['knowledge_z']=(k-k.mean())/k.std(ddof=1); d['attitude_z']=(a-a.mean())/a.std(ddof=1); d['practice_z']=(p-p.mean())/p.std(ddof=1)
    rows=[]
    for adjusted in [False,True]:
        row=point_effects(d,adjusted); row['knowledge_coding']='corrected_0_13'; row.update(cluster_bootstrap(d,k,a,p,adjusted)); rows.append(row)
    out=pd.DataFrame(rows); out.to_csv(OUT/'mediation_cluster_bootstrap.csv',index=False)
    print(out.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
if __name__=='__main__':main()
