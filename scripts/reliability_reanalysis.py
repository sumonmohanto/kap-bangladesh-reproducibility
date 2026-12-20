#!/usr/bin/env python3
"""Recalculate Cronbach's alpha from the released corrected item responses."""
from pathlib import Path
import pandas as pd
from score_and_regression import prepare_data
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def alpha(items):
    x=items.dropna(axis=0,how='any'); k=x.shape[1]
    if k<2: raise ValueError('Cronbach alpha requires at least two items')
    return float((k/(k-1))*(1-x.var(axis=0,ddof=1).sum()/x.sum(axis=1).var(ddof=1))),len(x)

def main():
    df,k_cols,a_cols,p_cols=prepare_data()
    k=pd.DataFrame({c:(pd.to_numeric(df[c],errors='raise')==1).astype(int) for c in k_cols},index=df.index)
    domains=[('Knowledge',k),('Attitude',df[a_cols].apply(pd.to_numeric,errors='raise')),
             ('Practice',df[p_cols].apply(pd.to_numeric,errors='raise'))]
    rows=[]
    for name,items in domains:
        value,n=alpha(items); rows.append({'domain':name,'n_complete':n,'n_items':items.shape[1],'cronbach_alpha':value})
    result=pd.DataFrame(rows); result.to_csv(OUT/'reliability_reanalysis.csv',index=False)
    print(result.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
if __name__=='__main__':main()
