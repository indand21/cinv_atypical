"""Conditional source scenarios and bounds for unresolved receptor potencies.
No uncertainty distributions or efficacy predictions are assigned to missing data.
"""
from pathlib import Path
import sys,json,copy
import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import minimize_scalar
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inputs/legacy_model'))
from model_parameters import PK,RECEPTORS
import model_engine as E
DRUGS=['olanzapine','asenapine','amisulpride','haloperidol']
RR=['D2','5HT3','H1','M1'];WW={'acute':(0,24),'delayed':(24,120)}
T=np.linspace(0,120,1201)
HAL_SCHEDULE=[(0,1.),(24,.5),(36,.5),(48,.5),(60,.5),(72,.5),(84,.5)]

def concentration(p,t=T,schedule=None):
    """Exact linear compartment solution; concentration in ng/mL."""
    if schedule is None:schedule=[(x,p['dose']) for x in p['regimen']]
    ka=p['ka'];v=p['V'];cl=p['CL'];f=p.get('F',1.)
    if 'Q' in p:
        q=p['Q'];vp=p['Vp'];matrix=np.array([[-ka,0.,0.],[ka,-cl/v-q/v,q/vp],[0.,q/v,-q/vp]])
    else:matrix=np.array([[-ka,0.],[ka,-cl/v]])
    lam,vec=np.linalg.eig(matrix);inverse=np.linalg.inv(vec);out=np.zeros(len(t))
    for dt,dose in schedule:
        tau=t-dt-p.get('tlag',0.);active=tau>=0
        initial=np.zeros(len(matrix));initial[0]=dose*f*1e6
        amount=vec@(np.exp(lam[:,None]*tau[active][None,:])*(inverse@initial)[:,None])
        out[active]+=np.real(amount[1])/(v*1000)
    if out.min() < -1e-8:raise AssertionError('Negative concentration')
    return np.maximum(out,0)

def windows(value,t=T):
    return np.array([np.trapezoid(value[(t>=a)&(t<=b)],t[(t>=a)&(t<=b)])/(b-a) for a,b in WW.values()])

def profile(cp,ec50,emax=1.):return windows(emax*cp/(ec50+cp))

def contribution_envelope(cp,target,lower_ec50=0.,grid_points=1001):
    """Min/max paired-window squared difference over ONE constant EC50.
    Both windows share the same unknown potency; endpoints include EC50=infinity.
    This is conditional on fixed exposure and instantaneous unit-Hill binding.
    """
    def fun(logec):return float(np.sum((profile(cp,np.exp(logec))-target)**2))
    left=np.log(lower_ec50) if lower_ec50>0 else -25.
    right=max(30.,left+20.)
    grid=np.linspace(left,right,grid_points);ys=np.array([fun(x) for x in grid])
    values=[(float(np.sum(target**2)),'infinity')]
    if lower_ec50==0:
        # Correct zero-concentration periods: limit is 0 there even at EC50->0.
        values.append((float(np.sum((windows((cp>0).astype(float))-target)**2)),'zero_limit'))
    else:values.append((fun(left),str(lower_ec50)))
    for mode in ['min','max']:
        k=int(np.argmin(ys) if mode=='min' else np.argmax(ys));a=grid[max(k-1,0)];b=grid[min(k+1,len(grid)-1)]
        if a<b:
            opt=minimize_scalar((lambda x:fun(x)) if mode=='min' else (lambda x:-fun(x)),bounds=(a,b),method='bounded',options={'xatol':1e-10})
            values.append((fun(opt.x),str(float(np.exp(opt.x)))))
        values.append((float(ys[k]),str(float(np.exp(grid[k])))))
    return min(values,key=lambda x:x[0]),max(values,key=lambda x:x[0])

def pk_set(name):
    pars={d:copy.deepcopy(PK[d]) for d in DRUGS if d in PK}
    pars['haloperidol']=dict(ka=.36,V=672.,CL=26.,F=.6,tlag=0.)
    if name=='published_PK':
        pars['olanzapine']=dict(ka=.54,V=1121.,CL=20.6,dose=5.,regimen=[0,24,48,72],tlag=0.)
        pars['asenapine']=dict(ka=2.33,V=1070.,CL=138.,Vp=1430.,Q=65.3,dose=5.,regimen=[0,24,48,72],tlag=0.)
    return pars

def source_potencies(olanz_anchor,ami_region):
    d2={'olanzapine':(olanz_anchor,1.),'asenapine':(.528,1.),'haloperidol':(.532,1.),'amisulpride':((143.6,.957) if ami_region=='putamen' else (59.9,.901))}
    # Receptor Ki ratios mapped through each molecule's own PET D2 relation.
    # This is an explicit, unvalidated cross-receptor partition assumption.
    ki={'olanzapine':{'D2':11.,'5HT3':57.,'H1':7.,'M1':1.9},'asenapine':{'D2':10**.1,'H1':1.},'haloperidol':{'D2':1.,'H1':3630.,'M1':1475.}}
    out={d:{} for d in DRUGS}
    for d in DRUGS:
        out[d]['D2']=dict(ec50=d2[d][0],emax=d2[d][1],status='source_D2_scenario')
        for r in RR[1:]:
            if d in ki and r in ki[d]:out[d][r]=dict(ec50=d2[d][0]*ki[d][r]/ki[d]['D2'],emax=1.,status='unvalidated_cross_receptor_scaling')
            elif d=='asenapine' and r=='M1':out[d][r]=dict(lower_ec50=d2[d][0]*10000/ki[d]['D2'],status='lower_bound_after_unvalidated_scaling')
            else:out[d][r]=dict(lower_ec50=0.,status='unresolved_no_numeric_prior')
    return out

def run(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Output directory must be empty')
    output.mkdir(parents=True,exist_ok=True)
    rows=[];boundrows=[];priority=[];expos=[];potency=[];gridchecks=[]
    for pk_name in ['legacy_PK','published_PK']:
        pars=pk_set(pk_name);cp={d:concentration(pars[d],schedule=HAL_SCHEDULE if d=='haloperidol' else None) for d in DRUGS}
        for d,c in cp.items():expos.append(dict(pk_scenario=pk_name,drug=d,cmax_ng_ml=c.max(),tmax_h=T[c.argmax()],auc0_120_ng_h_ml=np.trapezoid(c,T),ami_pk_unqualified_legacy=True,zero_lag_assumed_for_published_models=pk_name=='published_PK' or d=='haloperidol'))
        for olanz_anchor in [10.3,5.29]:
            for region in ['putamen','caudate']:
                scenario=f'{pk_name}_OLN{olanz_anchor}_AMI{region}';pot=source_potencies(olanz_anchor,region)
                reference={r:profile(cp['olanzapine'],pot['olanzapine'][r]['ec50'],pot['olanzapine'][r]['emax']) for r in RR}
                for d in DRUGS:
                    for r in RR:
                        p=pot[d][r];potency.append(dict(scenario=scenario,drug=d,receptor=r,**p))
                        if 'ec50' in p:
                            vals=profile(cp[d],p['ec50'],p['emax'])
                            for i,w in enumerate(WW):rows.append(dict(scenario=scenario,drug=d,receptor=r,window=w,occupancy=vals[i],status=p['status']))
                        elif d!='olanzapine':
                            lo,hi=contribution_envelope(cp[d],reference[r],p['lower_ec50'])
                            if scenario=='legacy_PK_OLN10.3_AMIputamen':
                                ll,hh=contribution_envelope(cp[d],reference[r],p['lower_ec50'],2001)
                                gridchecks.append(dict(drug=d,receptor=r,max_contribution_difference=max(abs(ll[0]-lo[0]),abs(hh[0]-hi[0]))))
                            priority.append(dict(scenario=scenario,drug=d,receptor=r,min_sum_squared_fraction=lo[0],max_sum_squared_fraction=hi[0],span_sum_squared_fraction=hi[0]-lo[0],argmin_ec50_ng_ml=lo[1],argmax_ec50_ng_ml=hi[1],status=p['status'],interpretation='conditional worst-case contribution span; not expected value of information'))
                    if d=='olanzapine':continue
                    for panel,rr in [('core_6',['D2','H1','M1']),('core_8',RR)]:
                        low=0.;high=0.;n_unknown=0
                        for r in rr:
                            p=pot[d][r]
                            if 'ec50' in p:
                                v=float(np.sum((profile(cp[d],p['ec50'],p['emax'])-reference[r])**2));low+=v;high+=v
                            else:
                                n_unknown+=1;lo,hi=contribution_envelope(cp[d],reference[r],p['lower_ec50']);low+=lo[0];high+=hi[0]
                        k=2*len(rr)
                        boundrows.append(dict(scenario=scenario,drug=d,panel=panel,dimensions=k,unknown_receptor_potencies=n_unknown,distance_lower_pp=100*np.sqrt(low/k),distance_upper_pp=100*np.sqrt(high/k),qualification='conditional on fixed PK, D2 source model and unvalidated cross-receptor scaling; no probability or efficacy interpretation'))
    # Historical point comparison is kept separate from source-informed bounds.
    table=E.build_ec50_table(E.qualified_calibration()[0]);baseline=[]
    cp={d:concentration(PK[d]) for d in ['olanzapine','asenapine','amisulpride']}
    for panel,rr in [('core_6',['D2','H1','M1']),('core_8',RR)]:
        ref=np.concatenate([profile(cp['olanzapine'],table['olanzapine'][r][0]) for r in rr])
        for d in ['asenapine','amisulpride']:
            candidate=np.concatenate([profile(cp[d],table[d][r][0]) for r in rr]);baseline.append(dict(drug=d,panel=panel,distance_pp=100*np.sqrt(np.mean((candidate-ref)**2)),qualification='legacy point assumptions; not source-qualified'))
    # A half-Emax EC50 is not an absolute 50%-occupancy concentration.
    converted=E.ki_predicted_ec50(2.8,PK['amisulpride']['MW'],PK['amisulpride']['fu'],E.qualified_calibration()[0])
    residuals=[dict(source_model='legacy_unit_Hill',fitted_ec50_ng_ml=250.,emax=1.,absolute_50pct_concentration_ng_ml=250.,frozen_conversion_ng_ml=converted,absolute50_to_conversion_ratio=250./converted)]
    for region,ec,em in [('putamen',143.6,.957),('caudate',59.9,.901)]:
        absolute=.5*ec/(em-.5)
        residuals.append(dict(source_model=region,fitted_ec50_ng_ml=ec,emax=em,absolute_50pct_concentration_ng_ml=absolute,frozen_conversion_ng_ml=converted,absolute50_to_conversion_ratio=absolute/converted))
    pd.DataFrame(residuals).to_csv(output/'source_residual_diagnostics.csv',index=False)
    # External published healthy-volunteer anchor; source independence is not established.
    check=[];single_t=np.linspace(0,240,2401)
    tests={'pooled2011':dict(ka=.36,V=672.,CL=26.,F=.6,tlag=0.),'Holley1983_70kg':dict(ka=np.log(2)/.37,V=17.8*70,CL=11.8*70*.06,F=.65,tlag=.82),'Chang1992':dict(ka=np.log(2)/.37,V=1754.3,CL=21.7,F=.35,tlag=.82)}
    for name,p in tests.items():
        c=concentration(p,single_t,[(0,5.)]);mask=single_t<=60
        check.append(dict(pk_scenario=name,predicted_cmax_ng_ml=c.max(),reported_cmax_ng_ml=.85,cmax_ratio=c.max()/.85,predicted_auc0_60_ng_h_ml=np.trapezoid(c[mask],single_t[mask]),reported_auc0_60_ng_h_ml=17.31,predicted_auc_inf_ng_h_ml=5*p['F']*1000/p['CL'],reported_auc_inf_ng_h_ml=21.77,source='PMID:15918525; Korean healthy volunteers n=24',interpretation='external transfer stress check across populations and studies; not independent validation of pooled source model'))
    tables={'source_profile_windows.csv':rows,'conditional_distance_bounds.csv':boundrows,'missing_parameter_priority.csv':priority,'source_scenario_exposures.csv':expos,'source_scenario_potencies.csv':potency,'bound_grid_checks.csv':gridchecks,'legacy_nominal_selected_panel.csv':baseline,'haloperidol_external_pk_check.csv':check}
    for name,data in tables.items():pd.DataFrame(data).to_csv(output/name,index=False)
    metadata={'dt_h':.1,'windows':WW,'scenario_count':8,'no_new_parameter_fitting':True,'cross_receptor_scaling':'EC50_r=EC50_D2*Ki_r/Ki_D2; explicit unvalidated source sensitivity','source_amisulpride_models':{'putamen':{'EC50':143.6,'Emax':.957},'caudate':{'EC50':59.9,'Emax':.901}},'published_pk_source':'de Greef 2011 Table I; amisulpride retains legacy PK; lag zero assumed where unpublished','legacy_PK_haloperidol_exception':'haloperidol is absent from main inventory; pooled2011 source PK used in both sets','missingness_bounds':'Optimize one fixed positive EC50 per unresolved receptor across both windows; no IC50-to-Ki conversion; no probability prior. Finite EC50 grid [-25,30] in natural log plus analytic zero/infinity limits, with local refinement.','source_selection_not_independent_validation':True,'clinical_candidate_selection_allowed':False}
    (output/'reassessment_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    return pd.DataFrame(boundrows)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    frame=run(args.output);print(frame[frame.scenario=='published_PK_OLN5.29_AMIputamen'].to_string(index=False))
