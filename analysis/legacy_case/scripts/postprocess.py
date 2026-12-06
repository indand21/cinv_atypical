"""Reproducible summary tables and deterministic clinical density for figures."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import beta
from numpy.polynomial.legendre import leggauss
import revision_analysis as R

def run(output):
    output=Path(output);c=pd.read_csv(output/'comparison_summary.csv');rows=[]
    k,_,_,_=R.calibration();table=R.E.build_ec50_table(k);assignments=[]
    for species,values in table.items():
        for receptor,(ec50,grade) in values.items():
            active_moiety_alias=species=='met:paliperidone' and receptor=='D2'
            assignments.append(dict(species=species,receptor=receptor,ec50_ng_ml=ec50,grade=grade,
                                    implemented_ec50_ng_ml=table['risperidone']['D2'][0] if active_moiety_alias else ec50,
                                    implemented_grade='A' if active_moiety_alias else grade,
                                    implementation_note='Risperidone D2 uses parent active-moiety EC50 and the same parent potency draw; the nominal metabolite table entry is not used for this relation' if active_moiety_alias else 'nominal table assignment used',
                                    source_qualification='source-confirmed scalar PET relation only' if receptor=='D2' and species in ['olanzapine','olanzapine_10','risperidone'] else 'unverified exact-value model input',
                                    exposure_definition='parent plus 9-hydroxyrisperidone for implemented risperidone D2' if species=='risperidone' and receptor=='D2' else 'parent or separately represented metabolite plasma',clinical_qualified=False))
    R.atomic_csv(assignments,output/'potency_assignments.csv')
    for (width,rho,fn),group in c[c.drug.isin(R.NON_OLANZAPINE)].groupby(['width','rho','feature_set'],sort=False):
        med=group.loc[group.median_pp.idxmin()];prob=group.loc[group.p_closest.idxmax()]
        rows.append(dict(width=width,rho=rho,feature_set=fn,features=int(med.features),closest_median=med.drug,smallest_median_pp=med.median_pp,
                         probability_at_smallest_median=med.p_closest,largest_p_closest=prob.p_closest,probability_leader=prob.drug,
                         top6_median_spread_pp=group.nsmallest(6,'median_pp').median_pp.max()-group.median_pp.min(),
                         mean_top6_interval_width_pp=(group.nsmallest(6,'median_pp').hi_pp-group.nsmallest(6,'median_pp').lo_pp).mean()))
    R.atomic_csv(rows,output/'feature_summary.csv')
    stress=pd.read_csv(output/'round_input_stress.csv');sr=[]
    for (scope,factor,fn),group in stress.groupby(['scope','factor','feature_set']):
        r=group.loc[group.nominal_distance_pp.idxmin()]
        baseline=stress[(stress.scope==scope)&(stress.factor==1)&(stress.feature_set==fn)].set_index('drug').nominal_distance_pp
        changes=group.set_index('drug').nominal_distance_pp-baseline
        sr.append(dict(scope=scope,factor=factor,feature_set=fn,closest_nominal=r.drug,smallest_nominal_pp=r.nominal_distance_pp,max_abs_distance_change_pp=changes.abs().max()))
    R.atomic_csv(sr,output/'round_stress_summary.csv')
    nodes,w=leggauss(400);x=(nodes+1)/2;w=w/2;rr=[]
    for y1,y2 in [(29,30),(23,22)]:
        p=beta(y1+.5,32-y1+.5);q=beta(y2+.5,32-y2+.5)
        for delta in np.linspace(-.4,.4,401):rr.append(dict(counts=f'{y1}/32 vs {y2}/32',risk_difference=delta,density=float(np.dot(w,q.pdf(x)*p.pdf(x+delta)))))
    R.atomic_csv(rr,output/'clinical_density.csv')
    source=R.ROOT/'historical_outputs'
    if not source.exists():source=R.ROOT/'legacy_reference'
    g=pd.read_csv(source/'structural_sensitivity.csv');g=g[g.window=='delayed'];b=[]
    for name,group in g.groupby('case'):
        r=group.loc[group.change.abs().idxmax()];b.append(dict(scenario=name,max_change_pp=100*abs(r.change),drug=r.drug,receptor=r.receptor.replace('A1','alpha1')))
    R.atomic_csv(b,output/'historical_structural_extrema.csv')
    print(pd.DataFrame(rows).query("rho == 0 and feature_set in ['core_8','core_no5ht3_6','legacy_32']").to_string(index=False))
    print(json.dumps(json.loads((output/'run_metadata.json').read_text()),indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
