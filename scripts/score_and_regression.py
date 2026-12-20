#!/usr/bin/env python3
"""Reproduce corrected KAP score summaries and village-clustered OLS models.

Input: ../data/deidentified_survey.csv. No raw-workbook path or respondent
identifier is used. Outputs are aggregate summaries in ../results/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'deidentified_survey.csv'
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)


def prepare_data():
    df = pd.read_csv(DATA)
    df.columns = [str(c).strip() for c in df.columns]
    assert len(df) == 550
    assert not ({'Serial_no', 'Name_of_respondent', 'Contact_number', 'Upazila'} & set(df.columns))
    assert df['Union'].nunique() == 17 and df['Village'].nunique() == 44
    assert set(pd.to_numeric(df['A_Q5_Education']).unique()).issubset({1, 2, 3, 4})

    knowledge_cols = [next(c for c in df.columns if c.startswith(f'A_S{i}_Knowledge_')) for i in range(1, 14)]
    k = pd.DataFrame(index=df.index)
    for col in knowledge_cols:
        k[col] = (pd.to_numeric(df[col], errors='raise') == 1).astype(int)
    df['knowledge_score'] = k.sum(axis=1)

    attitude_cols = [c for c in df.columns if c.startswith('B_S') and '_Att_' in c]
    practice_cols = [c for c in df.columns if c.startswith('C_S') and '_Prac_' in c]
    assert len(attitude_cols) == 10 and len(practice_cols) == 12
    df['attitude_score'] = df[attitude_cols].apply(pd.to_numeric, errors='raise').sum(axis=1)
    df['practice_score'] = df[practice_cols].apply(pd.to_numeric, errors='raise').sum(axis=1)

    age = pd.to_numeric(df['A_Q1_Age'])
    df['age_grp'] = pd.cut(age, bins=[-np.inf, 39, 59, np.inf], labels=['20-39', '40-59', '60plus'])
    df['gender_grp'] = pd.to_numeric(df['A_Q2_Gender']).map({1: 'Male', 2: 'Female'})
    family = pd.to_numeric(df['A_Q4_Family_size'])
    df['family_grp'] = pd.cut(family, bins=[-np.inf, 4, 6, np.inf], labels=['3-4', '5-6', '7-8'])
    df['education_grp'] = pd.to_numeric(df['A_Q5_Education']).map({1:'Illiterate',2:'Primary',3:'Secondary',4:'Higher secondary'})
    farm_size = pd.to_numeric(df['A_Q7_Farm_size'])
    df['farm_size_grp'] = pd.cut(farm_size, bins=[-np.inf,2,4,np.inf], labels=['1-2','3-4','5-8'])
    experience = pd.to_numeric(df['A_Q10_Farming_Experience'])
    df['experience_grp'] = pd.cut(experience, bins=[-np.inf,10,20,np.inf], labels=['10orless','11-20','over20'])
    df['occupation_grp'] = pd.to_numeric(df['A_Q9_Occupation']).map({1:'Agriculture',2:'Business',3:'Job'})
    income = pd.to_numeric(df['A_Q11_Annual_Agricultural_Income_(BDT)'])
    df['income_grp'] = pd.cut(income, bins=[-np.inf,100000,200000,np.inf], labels=['Low','Medium','High'])
    df['training_grp'] = pd.to_numeric(df['A_Q12_Received_Training_on_Animal_Health']).map({0:'No',1:'Yes'})
    df['village_cluster'] = df['Union'].astype(str) + '|' + df['Village'].astype(str)
    assert df['village_cluster'].nunique() == 44
    assert df['knowledge_score'].between(0,13).all()
    assert df['attitude_score'].between(10,50).all()
    assert df['practice_score'].between(0,48).all()
    return df, knowledge_cols, attitude_cols, practice_cols


def describe_scores(df):
    rows=[]
    for domain in ['knowledge','attitude','practice']:
        x=df[f'{domain}_score']
        rows.append({'domain':domain,'n':int(x.notna().sum()),'min':int(x.min()),'max':int(x.max()),
                     'mean':float(x.mean()),'sd':float(x.std(ddof=1)),'median':float(x.median()),
                     'n_unique_scores':int(x.nunique())})
    return pd.DataFrame(rows)


def clustered_models(df):
    covars=("C(age_grp, Treatment(reference='20-39')) + "
            "C(gender_grp, Treatment(reference='Female')) + "
            "C(family_grp, Treatment(reference='3-4')) + "
            "C(education_grp, Treatment(reference='Higher secondary')) + "
            "C(farm_size_grp, Treatment(reference='1-2')) + "
            "C(experience_grp, Treatment(reference='10orless')) + "
            "C(occupation_grp, Treatment(reference='Agriculture')) + "
            "C(income_grp, Treatment(reference='Low')) + "
            "C(training_grp, Treatment(reference='No'))")
    rows=[]
    for outcome in ['knowledge_score','attitude_score','practice_score']:
        fit=smf.ols(f'{outcome} ~ {covars}',data=df).fit(cov_type='cluster',
            cov_kwds={'groups':df['village_cluster'],'use_correction':True,'df_correction':True},use_t=True)
        ci=fit.conf_int()
        for term in fit.params.index:
            rows.append({'outcome':outcome,'term':term,'estimate':float(fit.params[term]),
                         'cluster_se':float(fit.bse[term]),'ci_low':float(ci.loc[term,0]),
                         'ci_high':float(ci.loc[term,1]),'p_value':float(fit.pvalues[term]),
                         'n':int(fit.nobs),'n_village_clusters':44,'r_squared':float(fit.rsquared),
                         'adj_r_squared':float(fit.rsquared_adj)})
    return pd.DataFrame(rows)


def main():
    df,k_cols,a_cols,p_cols=prepare_data()
    desc=describe_scores(df)
    corr=[]
    domains=['knowledge_score','attitude_score','practice_score']
    for i,x in enumerate(domains):
        for y in domains[i+1:]:
            rho,p=spearmanr(df[x],df[y])
            corr.append({'x':x,'y':y,'spearman_rho':float(rho),'p_value':float(p),'n':len(df)})
    models=clustered_models(df)
    education=(df['education_grp'].value_counts(dropna=False).rename_axis('education_category').reset_index(name='n'))
    education['percent']=education['n']/len(df)*100
    desc.to_csv(OUT/'corrected_score_descriptives.csv',index=False)
    pd.DataFrame(corr).to_csv(OUT/'corrected_score_spearman.csv',index=False)
    models.to_csv(OUT/'corrected_clustered_ols.csv',index=False)
    education.to_csv(OUT/'corrected_education_counts.csv',index=False)
    print('Corrected score descriptives:');print(desc.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nSpearman correlations:');print(pd.DataFrame(corr).to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nAdjusted village-clustered OLS models written to results/corrected_clustered_ols.csv')

if __name__=='__main__': main()
