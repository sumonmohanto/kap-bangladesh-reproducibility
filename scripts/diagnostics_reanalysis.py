#!/usr/bin/env python3
"""Recalculate aggregate VIF and Cook's distance diagnostics for corrected OLS models."""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from score_and_regression import prepare_data
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
COVARS=("C(age_grp, Treatment(reference='20-39')) + C(gender_grp, Treatment(reference='Female')) + "
"C(family_grp, Treatment(reference='3-4')) + C(education_grp, Treatment(reference='Higher secondary')) + "
"C(farm_size_grp, Treatment(reference='1-2')) + C(experience_grp, Treatment(reference='10orless')) + "
"C(occupation_grp, Treatment(reference='Agriculture')) + C(income_grp, Treatment(reference='Low')) + "
"C(training_grp, Treatment(reference='No'))")

def main():
    df,*_=prepare_data(); n=len(df); threshold=4/n; rows=[]
    for outcome in ['knowledge_score','attitude_score','practice_score']:
        fit=smf.ols(f'{outcome} ~ {COVARS}',data=df).fit()
        X=np.asarray(fit.model.exog,dtype=float); names=list(fit.model.exog_names)
        vifs=[variance_inflation_factor(X,i) for i,name in enumerate(names) if name!='Intercept']
        cooks=np.asarray(fit.get_influence().cooks_distance[0],dtype=float)
        rows.append({'outcome':outcome,'n':n,'n_village_clusters':df.village_cluster.nunique(),
          'max_vif':float(np.max(vifs)),'mean_vif':float(np.mean(vifs)),'cook_screen_4_over_n':threshold,
          'max_cooks_d':float(np.max(cooks)),'n_cooks_d_gt_4_over_n':int((cooks>threshold).sum()),
          'n_cooks_d_gt_1':int((cooks>1).sum())})
    out=pd.DataFrame(rows); out.to_csv(OUT/'corrected_regression_diagnostics.csv',index=False)
    print(out.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
if __name__=='__main__':main()
