#!/usr/bin/env python3
"""Run one-predictor-at-a-time OLS models with village-clustered SEs."""
from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf
from score_and_regression import prepare_data
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
REFERENCE={'age_grp':'20-39','gender_grp':'Female','family_grp':'3-4','education_grp':'Higher secondary',
'farm_size_grp':'1-2','experience_grp':'10orless','farm_type_grp':'Buffalo','farmer_type_grp':'Large-scale',
'occupation_grp':'Agriculture','income_grp':'Low','training_grp':'No'}

def main():
    df,_,_,_=prepare_data()
    df['farm_type_grp']=df['A_Q6_Farm_type'].astype(str).str.strip()
    df['farmer_type_grp']=pd.to_numeric(df['A_Q8_Farmer_type']).map({1:'Smallholder',2:'Medium-scale',3:'Large-scale'})
    rows=[]
    for outcome in ['knowledge_score','attitude_score','practice_score']:
        for predictor,reference in REFERENCE.items():
            fit=smf.ols(f"{outcome} ~ C({predictor}, Treatment(reference={reference!r}))",data=df).fit(
                cov_type='cluster',cov_kwds={'groups':df['village_cluster'],'use_correction':True,'df_correction':True},use_t=True)
            ci=fit.conf_int()
            for term in fit.params.index:
                if term=='Intercept':continue
                rows.append({'outcome':outcome,'predictor':predictor,'reference':reference,
                    'category':term.rsplit('[T.',1)[1].rstrip(']'),'term':term,'estimate':float(fit.params[term]),
                    'cluster_se':float(fit.bse[term]),'ci_low':float(ci.loc[term,0]),'ci_high':float(ci.loc[term,1]),
                    'p_value':float(fit.pvalues[term]),'n':int(fit.nobs),'n_village_clusters':44})
    out=pd.DataFrame(rows)
    assert len(out)==3*(2+1+2+3+2+2+5+2+2+2+1)
    out.to_csv(OUT/'corrected_univariable_clustered_ols.csv',index=False)
    print(f'Wrote {len(out)} aggregate coefficient rows to {OUT}/corrected_univariable_clustered_ols.csv')
if __name__=='__main__':main()
