"""Pure vectorized exposure-binding calculations and explicit output pipeline.

Importing this module performs no file writes. The historical parameter values
are unchanged. alpha1 identifies the adrenergic family, not a single subtype.
"""
from pathlib import Path
import argparse,copy,hashlib,json,os,tempfile,sys,time
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import quad
from scipy.stats import beta
from scipy.linalg import expm
import model_engine as E
from model_parameters import PK,KI,KI_MET,RECEPTORS,DISPLAY

ROOT=Path(__file__).resolve().parents[1]
WINDOWS={'acute':(0,24),'delayed':(24,120),'persistent14':(120,336),'persistent21':(120,504)}
FEATURES={
 'core_8':('D2 5HT3 H1 M1'.split(),['acute','delayed']),
 'core_no5ht3_6':('D2 H1 M1'.split(),['acute','delayed']),
 'core_12':('D2 5HT3 H1 M1'.split(),['acute','delayed','persistent14']),
 'core_no5ht3_9':('D2 H1 M1'.split(),['acute','delayed','persistent14']),
 'all_noalpha1_21':(RECEPTORS[:-1],['acute','delayed','persistent14']),
 'all_24':(RECEPTORS,['acute','delayed','persistent14']),
 'legacy_noalpha1_28':(RECEPTORS[:-1],list(WINDOWS)),
 'legacy_no5ht3_28':([r for r in RECEPTORS if r!='5HT3'],list(WINDOWS)),
 'legacy_32':(RECEPTORS,list(WINDOWS))}
NON_OLANZAPINE=[d for d in PK if d not in ['olanzapine','olanzapine_10','xanomeline']]
SEED=20261030

def atomic_csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.stem+'_',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf8',newline='') as f:pd.DataFrame(frame).to_csv(f,index=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def calibration():
    k,g,rows,_=E.qualified_calibration()
    h=[r for r in rows if r['held_out_for_uncertainty']]
    loo=[]
    for i,r in enumerate(h):
        gg=float(np.exp(np.std(np.log([x['anchor_to_prediction_ratio'] for j,x in enumerate(h) if j!=i]),ddof=1)))
        loo.append({**r,'gsd_without':gg,'change_from_full':g-gg})
    reduced=next(r['gsd_without'] for r in loo if r['drug']=='amisulpride' and r['receptor']=='D2')
    return k,{'full':g,'minus_amisulpride':reduced},pd.DataFrame(rows),pd.DataFrame(loo)

def feature_array(values,name):
    rr,ww=FEATURES[name]
    return values[:,[list(WINDOWS).index(w) for w in ww]][:,:,[RECEPTORS.index(r) for r in rr]].reshape(len(values),-1)

def latent(n,rep,drug,kind):
    molecule='olanzapine' if drug=='olanzapine_10' else drug
    identity=list(PK).index(molecule)+1 if molecule in PK else 77
    return np.random.default_rng(np.random.SeedSequence([SEED,rep,identity,kind])).normal(size=(n,20))

def draws(n,rep,drug,rho,independent_copy=False):
    # Drug-level shared normal is used only for the potency slots. PK remains
    # independent across molecules. Both olanzapine doses use the same identity.
    shared=np.random.default_rng(np.random.SeedSequence([SEED,rep,0,1])).normal(size=(n,16))
    individual=latent(n,rep,drug,11 if independent_copy else 1)
    z=individual.copy()
    z[:,:16]=np.sqrt(rho)*shared+np.sqrt(1-rho)*individual[:,:16]
    if independent_copy:z=latent(n,rep,drug,11)
    return z

def weights(t):
    out=[]
    for a,b in WINDOWS.values():
        ix=np.flatnonzero((t>=a)&(t<=b));q=np.zeros(len(t));q[ix]=np.diff(t)[0]/(b-a);q[ix[[0,-1]]]*=.5;out.append(q)
    return np.array(out)

def exposures(drug,t,z):
    p=PK[drug];n=len(z)
    cv=np.array([.3,.3,.4,.3]);scale=np.exp(z[:,16:20]*np.sqrt(np.log1p(cv*cv)))
    cl=p['CL']*scale[:,0];v=p['V']*scale[:,1];ka=p['ka']*scale[:,2];ke=cl/v
    cp=np.zeros((n,len(t)));cm=np.zeros_like(cp)
    for dose_time in p['regimen']:
        tt=np.clip(t-dose_time-p['tlag'],0,None)[None,:]
        delta=np.abs(ka-ke)[:,None]
        factor=np.divide(-np.expm1(-delta*tt),delta,out=np.broadcast_to(tt,cp.shape).copy(),where=delta!=0)
        cp+=(p['dose']*1e6/(v[:,None]*1000))*ka[:,None]*np.exp(-np.minimum(ka,ke)[:,None]*tt)*factor
        if 'met' in p:
            m=p['met'];kem=m['CLm']*scale[:,3]/m['Vm'];a=ka[:,None];b=ke[:,None];c=kem[:,None]
            term=np.exp(-a*tt)/((b-a)*(c-a))+np.exp(-b*tt)/((a-b)*(c-b))+np.exp(-c*tt)/((a-c)*(b-c))
            addition=(m['fm']*p['dose']*1e6/p['MW']*m['MWm']/(m['Vm']*1000))*a*b*term
            rates=np.stack([ka,ke,kem],axis=1)
            sep=np.abs(rates[:,:,None]-rates[:,None,:]);sep[:,np.arange(3),np.arange(3)]=np.inf
            close=np.min(sep,axis=(1,2))<1e-5*np.max(rates,axis=1)
            for j in np.flatnonzero(close):
                system=np.array([[-ka[j],0,0],[ka[j],-ke[j],0],[0,m['fm']*ke[j],-kem[j]]])
                addition[j]=np.array([expm(system*float(x))[2,0] for x in tt[0]])*p['dose']*1e6/p['MW']*m['MWm']/(m['Vm']*1000)
            cm+=np.maximum(addition,0)
    return np.maximum(cp,0),cm

def window_draws(drug,z,gsd,table=None,t=None,chunk=200):
    if table is None:table=E.build_ec50_table(calibration()[0])
    if t is None:t=np.arange(0,504.25,.5)
    w=weights(t);out=np.empty((len(z),4,8));p=PK[drug]
    for lo in range(0,len(z),chunk):
        zz=z[lo:lo+chunk];cp,cm=exposures(drug,t,zz)
        for j,r in enumerate(RECEPTORS):
            ep,g=table[drug][r];ep=ep*np.exp(zz[:,j]*np.log({'A':1.25,'B':1.8,'C':gsd}[g]))
            up=cp/ep[:,None];um=np.zeros_like(up);am=0
            if 'met' in p:
                met=p['met']['name'];em,gm=table['met:'+met][r]
                em=em*np.exp(zz[:,8+j]*np.log({'A':1.25,'B':1.8,'C':gsd}[gm]))
                if drug=='risperidone' and r=='D2':em=ep
                um=cm/em[:,None];am=E._alpha(met,r)
            b=((1-E._alpha(drug,r))*up+(1-am)*um)/(1+up+um)
            out[lo:lo+len(zz),:,j]=b@w.T
    return out

def provenance(table):
    rows=[]
    for role,values in [('parent',KI),('metabolite',KI_MET)]:
        for d,kis in values.items():
            for r,ki in zip(RECEPTORS,kis):
                status=('declared operational sentinel; empirical censoring bound unverified' if ki==10000 else
                        'unresolved round input; measurement or censoring status unverified' if ki in [1000,5000] else 'unverified numeric model assumption')
                source='';subtype='not applicable' if r!='alpha1' else 'unresolved or mixed subtype source'
                if role=='parent' and r=='alpha1' and d=='brexpiprazole':
                    source='10.1124/jpet.114.213793; EMA/556923/2018';subtype='alpha1B match at 0.17 nM; matrix otherwise not harmonized'
                if role=='parent' and r=='alpha1' and d=='iloperidone':
                    source='FDA FANAPT prescribing information section 12.2';subtype='alpha1 family; subtype not specified by label'
                rows.append(dict(role=role,drug=d,receptor=r,ki_nM=ki,affinity_status=status,source_check=source,subtype_status=subtype,clinical_qualified=False))
    return pd.DataFrame(rows)

def clinical_results():
    reference=ROOT/'historical_outputs/olanzapine_clinical_comparison.csv'
    if not reference.exists():reference=ROOT/'legacy_reference/olanzapine_clinical_comparison.csv'
    old=pd.read_csv(reference);rows=[];sens=[]
    for _,r in old.iterrows():
        p=beta(r.candidate_events+.5,r.candidate_n-r.candidate_events+.5)
        q=beta(r.reference_events+.5,r.reference_n-r.reference_events+.5)
        def cdf(d):return quad(lambda x:q.pdf(x)*p.cdf(np.clip(x+d,0,1)),0,1,epsabs=1e-10)[0]
        from scipy.optimize import brentq
        qs=[brentq(lambda x:cdf(x)-a,-1,1,xtol=1e-10) for a in [.025,.5,.975]]
        pb=1-cdf(.1);pw=cdf(-.1);ps=1-pb-pw
        rows.append({**r.to_dict(),'risk_difference_lo':qs[0],'risk_difference_median':qs[1],'risk_difference_hi':qs[2],
                     'probability_better_by_10pp':pb,'probability_similar_within_10pp':ps,'probability_worse_by_10pp':pw,
                     'classification':('similar' if ps>=.8 else 'better' if pb>=.8 else 'worse' if pw>=.8 else 'indeterminate'),
                     'posterior_sd_difference':np.sqrt(p.var()+q.var()),'method':'deterministic beta quadrature, Jeffreys priors'})
        for margin in [.05,.075,.1,.125,.15]:sens.append(dict(endpoint=r.endpoint,candidate=r.candidate,margin=margin,probability_similar=cdf(margin)-cdf(-margin)))
    for y1,y2 in [(29,30),(23,22)]:
        p=beta(y1+.5,32-y1+.5);q=beta(y2+.5,32-y2+.5)
        sens.append(dict(endpoint=f'illustrative counts {y1}/32 versus {y2}/32',candidate='illustration',margin=.1,
                         probability_similar=quad(lambda x:p.pdf(x)*(q.cdf(min(1,x+.1))-q.cdf(max(0,x-.1))),0,1)[0]))
    return pd.DataFrame(rows),pd.DataFrame(sens)

def run(outdir,replicates=10,n=1000):
    outdir=Path(outdir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError('Use an empty output directory for a new run; preserve prior generations separately.')
    outdir.mkdir(parents=True,exist_ok=True);start=time.time()
    k,gsds,anchors,loo=calibration();table=E.build_ec50_table(k)
    atomic_csv(anchors,outdir/'potency_anchors.csv');atomic_csv(loo,outdir/'potency_leave_one_out.csv')
    atomic_csv(provenance(table),outdir/'affinity_provenance.csv')
    gradeaudit=[]
    for d in PK:
        for r in RECEPTORS:
            g=table[d][r][1];go=table['olanzapine'][r][1];ratio={'A':1.25,'B':1.8,'C':gsds['full']}[g]/{'A':1.25,'B':1.8,'C':gsds['full']}[go]
            gradeaudit.append(dict(drug=d,receptor=r,grade=g,reference_grade=go,plus_one_sd_multiplier_ratio=ratio))
    atomic_csv(gradeaudit,outdir/'grade_coupling_audit.csv')
    nominal={d:window_draws(d,np.zeros((1,20)),gsds['full'],table)[0] for d in PK}
    nominalrows=[];stress=[]
    for d in PK:
        for fn in FEATURES:
            v=feature_array(nominal[d][None],fn);ref=feature_array(nominal['olanzapine'][None],fn)
            nominalrows.append(dict(drug=d,feature_set=fn,features=v.shape[1],nominal_distance_pp=100*np.sqrt(np.mean((v-ref)**2))))
    for scope in ['all_round','5HT3_round']:
        for factor in [.1,1,10]:
            tb=copy.deepcopy(table)
            for role,kis in [('parent',KI),('metabolite',KI_MET)]:
                for d,vals in kis.items():
                    key=d if role=='parent' else 'met:'+d
                    for j,r in enumerate(RECEPTORS):
                        if vals[j] in [1000,5000,10000] and (scope=='all_round' or r=='5HT3') and tb[key][r][1]=='C':
                            v,g=tb[key][r];tb[key][r]=(v*factor,g)
            profiles={d:window_draws(d,np.zeros((1,20)),gsds['full'],tb) for d in PK}
            for fn in FEATURES:
                ref=feature_array(profiles['olanzapine'],fn)
                for d in NON_OLANZAPINE:
                    dist=100*np.sqrt(np.mean((feature_array(profiles[d],fn)-ref)**2))
                    stress.append(dict(scope=scope,factor=factor,drug=d,feature_set=fn,nominal_distance_pp=dist))
    atomic_csv(nominalrows,outdir/'nominal_distances.csv');atomic_csv(stress,outdir/'round_input_stress.csv')
    # Every simulation is staged in an explicitly selected output directory.
    # No scientific release file is modified by importing or testing functions.
    storage={};reprows=[];nullstore={};nullrep=[]
    for rep in range(replicates):
        for width,gsd in gsds.items():
            for rho in [0.,.5,1.]:
                profiles={d:window_draws(d,draws(n,rep,d,rho),gsd,table) for d in PK}
                if rho==0:
                    for d in PK:
                        other=window_draws(d,draws(n,rep,d,0,True),gsd,table)
                        for fn in FEATURES:
                            v=100*np.sqrt(np.mean((feature_array(profiles[d],fn)-feature_array(other,fn))**2,axis=1))
                            key=(width,d,fn);nullstore.setdefault(key,[]).append(v)
                            nullrep.append(dict(replicate=rep,width=width,gsd=gsd,drug=d,feature_set=fn,median_pp=np.median(v)))
                for fn in FEATURES:
                    ref=feature_array(profiles['olanzapine'],fn)
                    distances={d:100*np.sqrt(np.mean((feature_array(profiles[d],fn)-ref)**2,axis=1)) for d in PK}
                    matrix=np.column_stack([distances[d] for d in NON_OLANZAPINE]);best=np.argmin(matrix,axis=1)
                    for d in PK:
                        x=feature_array(profiles[d],fn);key=(width,rho,fn,d)
                        cell=storage.setdefault(key,{'distance':[],'xsum':np.zeros(x.shape[1]),'rsum':np.zeros(x.shape[1]),'x2':np.zeros(x.shape[1]),'r2':np.zeros(x.shape[1]),'xr':np.zeros(x.shape[1]),'best':0})
                        cell['distance'].append(distances[d]);cell['xsum']+=x.sum(0);cell['rsum']+=ref.sum(0);cell['x2']+=(x*x).sum(0);cell['r2']+=(ref*ref).sum(0);cell['xr']+=(x*ref).sum(0)
                        pbest=float(np.mean(best==NON_OLANZAPINE.index(d))) if d in NON_OLANZAPINE else np.nan
                        cell['best']+=pbest*n if np.isfinite(pbest) else 0
                        reprows.append(dict(replicate=rep,width=width,gsd=gsd,rho=rho,feature_set=fn,drug=d,median_pp=np.median(distances[d]),p_closest=pbest))
                del profiles
        print('Completed replicate',rep+1,'of',replicates,'elapsed_s',round(time.time()-start),flush=True)
    reps=pd.DataFrame(reprows);rows=[]
    for (width,rho,fn,d),cell in storage.items():
        v=np.concatenate(cell['distance']);total=len(v);xm=cell['xsum']/total;rm=cell['rsum']/total
        nominal_mean=10000*np.mean((xm-rm)**2)
        vx=cell['x2']/total-xm*xm;vr=cell['r2']/total-rm*rm;cov=cell['xr']/total-xm*rm
        component=10000*np.mean(vx+vr-2*cov);expected=np.mean(v*v)
        assert abs(expected-nominal_mean-component)<1e-7
        rr=reps[(reps.width==width)&(reps.rho==rho)&(reps.feature_set==fn)&(reps.drug==d)]
        q=np.quantile(v,[.025,.5,.975]);ps=cell['best']/total if d in NON_OLANZAPINE else np.nan
        rows.append(dict(width=width,gsd=gsds[width],rho=rho,feature_set=fn,features=len(xm),drug=d,label=DISPLAY[d],draws=total,
                         median_pp=q[1],lo_pp=q[0],hi_pp=q[2],median_mcse_pp=rr.median_pp.std(ddof=1)/np.sqrt(replicates),
                         p_closest=ps,p_closest_mcse=rr.p_closest.std(ddof=1)/np.sqrt(replicates),
                         distance_between_mean_profiles_pp=np.sqrt(max(0,nominal_mean)),mean_squared_distance_pp2=expected,
                         squared_mean_profile_distance_pp2=nominal_mean,dispersion_component_pp2=component,
                         variance_candidate_pp2=10000*np.mean(vx),variance_reference_pp2=10000*np.mean(vr),covariance_component_pp2=20000*np.mean(cov)))
    frame=pd.DataFrame(rows);atomic_csv(frame,outdir/'comparison_summary.csv');atomic_csv(reps,outdir/'replicate_summary.csv')
    nulls=[];nr=pd.DataFrame(nullrep)
    for (width,d,fn),chunks in nullstore.items():
        q=np.quantile(np.concatenate(chunks),[.025,.5,.975]);rr=nr[(nr.width==width)&(nr.drug==d)&(nr.feature_set==fn)]
        nulls.append(dict(width=width,gsd=gsds[width],drug=d,feature_set=fn,median_pp=q[1],lo_pp=q[0],hi_pp=q[2],median_mcse_pp=rr.median_pp.std(ddof=1)/np.sqrt(replicates)))
    atomic_csv(nulls,outdir/'independent_same_drug.csv');atomic_csv(nr,outdir/'null_replicates.csv')
    clinical,clinicalsens=clinical_results();atomic_csv(clinical,outdir/'clinical_exact.csv');atomic_csv(clinicalsens,outdir/'clinical_margin_sensitivity.csv')
    core=frame[(frame.feature_set.isin(['core_8','core_no5ht3_6']))&frame.drug.isin(NON_OLANZAPINE)]
    metadata=dict(seed=SEED,replicates=replicates,draws_per_replicate=n,total_draws=replicates*n,kappa=k,gsds=gsds,
                  rho_scenarios=[0,.5,1],cross_drug_pk='independent',same_molecule_parameters='shared',
                  rank_population=NON_OLANZAPINE,excluded_rank_population=['both olanzapine regimens','xanomeline algebraic stress test'],
                  mcse_method='sample SD of independent replicate medians or probabilities divided by sqrt(replicates); median MCSE is asymptotic for the pooled quantile',
                  max_core_median_mcse_pp=float(core.median_mcse_pp.max()),max_core_p_closest_mcse=float(core.p_closest_mcse.max()),
                  mcse_targets_met=bool(core.median_mcse_pp.max()<=.25 and core.p_closest_mcse.max()<=.01),
                  elapsed_seconds=time.time()-start,python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                  no_clinical_model_fit=True,grade_c_scenarios_not_clinically_qualified=True)
    (outdir/'run_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print(json.dumps(metadata,indent=2),flush=True)
    return frame

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--replicates',type=int,default=10);parser.add_argument('--draws',type=int,default=1000)
    args=parser.parse_args();run(args.output,args.replicates,args.draws)
