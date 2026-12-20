#!/usr/bin/env python3
"""Export integer-score frequencies for Supplementary Table S1."""
from pathlib import Path
import numpy as np
import pandas as pd
from score_and_regression import prepare_data
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)

def main():
    df,*_=prepare_data(); specs=[('knowledge_score','Knowledge',0,13),('attitude_score','Attitude',10,50),('practice_score','Practice',0,48)]
    rows=[]
    for col,label,lo,hi in specs:
        counts=df[col].value_counts().reindex(np.arange(lo,hi+1),fill_value=0)
        for score,n in counts.items():
            if n: rows.append({'domain':label,'score':int(score),'frequency':int(n),'percentage':100*n/len(df),'n':len(df)})
    result=pd.DataFrame(rows)
    assert result.groupby('domain').frequency.sum().eq(550).all()
    result.to_csv(OUT/'corrected_score_frequency.csv',index=False,float_format='%.6f')
    print(result.to_string(index=False,float_format=lambda x:f'{x:.2f}'))
if __name__=='__main__':main()
