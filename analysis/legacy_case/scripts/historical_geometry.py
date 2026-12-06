"""Recalculate historical geometry from the saved delayed-window matrix.

No uncertainty simulations or clinical fitting are performed. Imports are pure.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from model_parameters import PK,RECEPTORS

def calculate(frame):
    first=['olanzapine','olanzapine_10','quetiapine','risperidone','aripiprazole']
    breakers=['lumateperone','pimavanserin','xanomeline']
    sets=[first,[d for d in PK if d not in breakers],list(PK)]
    ranks=[];coefficients=[]
    for name,ds in zip(['S1','S2','S3'],sets):
        x=np.array([[frame[(frame.drug==d)&(frame.receptor==('A1' if r=='alpha1' else r))&(frame.window=='delayed')]['median'].iloc[0] for r in RECEPTORS] for d in ds])
        xc=x-x.mean(0);sv=np.linalg.svd(xc,compute_uv=False);rank=np.linalg.matrix_rank(xc)
        ranks.append(dict(scenario=name,profiles=len(ds),rank=rank,nullity=8-rank,condition=sv[0]/sv[-1] if rank==8 else np.inf))
        design=np.column_stack([np.ones(len(x)),x]);_,s,vt=np.linalg.svd(np.sqrt(100*.65*.35)*design,full_matrices=True)
        tol=np.finfo(float).eps*max(design.shape)*s[0];rank_full=int(np.sum(s>tol));null=vt[rank_full:]
        estimable=np.sum(null**2,axis=0)<1e-12;var=np.sum((vt[:rank_full]/s[:rank_full,None])**2,axis=0)
        se=np.where(estimable,np.sqrt(var),np.inf)[1:]
        for r,ss in zip(RECEPTORS,se):coefficients.append(dict(scenario=name,receptor=r,se=ss,mde80=(norm.ppf(.975)+norm.ppf(.8))*ss,estimable=np.isfinite(ss)))
    return pd.DataFrame(ranks),pd.DataFrame(coefficients)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    import revision_analysis as R
    rank,coef=calculate(pd.read_csv(a.input));R.atomic_csv(rank,a.output/'historical_design_rank.csv');R.atomic_csv(coef,a.output/'historical_coefficient_estimability.csv')
    print(rank.to_string(index=False))
