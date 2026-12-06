"""Known-truth Bayesian benchmark. Pure functions; explicit fresh output directory."""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
from scipy.special import expit

METHODS=['complete_correct','complete_independent','complete_high_correlation','complete_understated_noise','missing_5HT3_propagated','missing_5HT3_fixed_placeholder']
FEATURES=['D2_acute','5HT3_acute','H1_acute','M1_acute','D2_delayed','5HT3_delayed','H1_delayed','M1_delayed']
MU=np.log(np.array([.4,.15,1.3,.7,.3,.1,.9,.5]))[None,:]+np.array([0,.08,.30,.70,1.10])[:,None]
TAU=.55
SIGMA=np.array([.45,.30,.80,.50,1.10])[:,None]*np.array([1,.8,1.2,.7,1,.8,1.2,.7])[None,:]

def error_cov(sd,rho):
    return rho*np.outer(sd,sd)+(1-rho)*np.diag(sd**2)

def posterior_operator(sd,rho,observed,tau=TAU):
    """Conjugate posterior for independent N(mu,tau^2) latent coordinates."""
    observed=np.asarray(observed,dtype=int);prior=np.eye(len(sd))*tau**2
    if not len(observed):return np.zeros((len(sd),0)),prior
    cross=prior[:,observed]
    cov_y=prior[np.ix_(observed,observed)]+error_cov(sd,rho)[np.ix_(observed,observed)]
    gain=np.linalg.solve(cov_y,cross.T).T
    covariance=prior-gain@cross.T
    return gain,(covariance+covariance.T)/2

def factor(cov):
    values,vectors=np.linalg.eigh(cov)
    if values.min() < -1e-10:raise ValueError('Non-positive covariance')
    return vectors@np.diag(np.sqrt(np.maximum(values,0)))

def operators(method):
    rho={'complete_independent':0.,'complete_high_correlation':.9}.get(method,.5)
    sd=SIGMA.copy()
    if method=='complete_understated_noise':sd*=.5
    if method=='missing_5HT3_fixed_placeholder':sd[1:,[1,5]]=.02
    output=[]
    for j in range(8):
        observed=np.arange(5)
        if method=='missing_5HT3_propagated' and j in [1,5]:observed=np.array([0])
        gain,cov=posterior_operator(sd[:,j],rho,observed)
        output.append((observed,gain,factor(cov)))
    return output

def distances(profile):
    return 100*np.sqrt(np.mean((profile[...,1:,:]-profile[...,0:1,:])**2,axis=-1))

def summarize_draws(profile,truth):
    d=distances(profile);p=np.bincount(d.argmin(axis=1),minlength=4)/len(d)
    mean=profile.mean(axis=0);center_dist=distances(mean)
    delta=profile[:,1:,:]-profile[:,0:1,:]
    squared_mean=10000*np.mean((mean[1:]-mean[0])**2,axis=1)
    dispersion=10000*np.mean(np.var(delta,axis=0,ddof=0),axis=1)
    total=np.mean(d*d,axis=0)
    if not np.allclose(total,squared_mean+dispersion,atol=1e-8,rtol=1e-10):raise AssertionError('Distance identity')
    low,median,high=np.quantile(d,[.025,.5,.975],axis=0)
    return dict(probability=p,mean_distance=center_dist,low=low,median=median,high=high,
                covered=(truth>=low)&(truth<=high),expected_squared=total,
                squared_mean=squared_mean,dispersion=dispersion)

def run(out,n_cases=1000,n_draws=4000,seed=20261031):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Output directory must be empty')
    out.mkdir(parents=True,exist_ok=True);start=time.time()
    rng=np.random.default_rng(seed)
    truth=MU[None,:,:]+TAU*rng.normal(size=(n_cases,5,8))
    measurement=np.empty_like(truth)
    for j in range(8):measurement[:,:,j]=rng.normal(size=(n_cases,5))@factor(error_cov(SIGMA[:,j],.5)).T
    observations=truth+measurement
    true_distance=distances(expit(truth));true_closest=true_distance.argmin(axis=1)
    records=[];datasets=[];convergence=[]
    for mi,method in enumerate(METHODS):
        ops=operators(method)
        for case in range(n_cases):
            obs=observations[case].copy()
            if method=='missing_5HT3_fixed_placeholder':obs[1:,[1,5]]=np.log(.001)
            mu=np.empty((5,8));chols=np.empty((8,5,5))
            for j,(indices,gain,chol) in enumerate(ops):
                mu[:,j]=MU[:,j]+gain@(obs[indices,j]-MU[indices,j]);chols[j]=chol
            # The same base normals couple numerical estimates across methods only;
            # each method's full posterior covariance remains explicitly specified.
            draw_rng=np.random.default_rng(np.random.SeedSequence([seed,case,123]))
            z=draw_rng.normal(size=(n_draws,8,5))
            logs=mu.T[None,:,:]+np.einsum('nkj,kij->nki',z,chols)
            profile=expit(logs.transpose(0,2,1))
            result=summarize_draws(profile,true_distance[case])
            y=np.eye(4)[true_closest[case]];p=result['probability']
            picks={'p_closest':int(p.argmax()),'median':int(result['median'].argmin()),'mean_profile':int(result['mean_distance'].argmin()),'posterior_center':int(distances(expit(mu)).argmin())}
            dat=dict(method=method,case=case,true_closest=int(true_closest[case]),brier=float(np.sum((p-y)**2)),coverage=float(result['covered'].mean()),interval_width_pp=float((result['high']-result['low']).mean()))
            for name,pick in picks.items():dat['correct_'+name]=int(pick==true_closest[case]);dat['pick_'+name]=pick
            datasets.append(dat)
            for k in range(4):
                records.append(dict(method=method,case=case,candidate=k+1,true_distance_pp=true_distance[case,k],is_true_closest=int(k==true_closest[case]),p_closest=p[k],median_pp=result['median'][k],lo_pp=result['low'][k],hi_pp=result['high'][k],covered=int(result['covered'][k]),mean_profile_distance_pp=result['mean_distance'][k],posterior_center_distance_pp=distances(expit(mu))[k],mean_squared_distance_pp2=result['expected_squared'][k],squared_mean_profile_distance_pp2=result['squared_mean'][k],dispersion_component_pp2=result['dispersion'][k]))
            if case<20 and method in ['complete_correct','missing_5HT3_fixed_placeholder']:
                # Independent, larger numerical reference; not a second dataset.
                cr=np.random.default_rng(np.random.SeedSequence([seed,case,999,mi]))
                zz=cr.normal(size=(16000,8,5));ll=mu.T[None,:,:]+np.einsum('nkj,kij->nki',zz,chols)
                ref=summarize_draws(expit(ll.transpose(0,2,1)),true_distance[case])
                convergence.append(dict(method=method,case=case,max_p_change=float(np.max(np.abs(ref['probability']-p))),max_median_change_pp=float(np.max(np.abs(ref['median']-result['median']))),top_p_changed=int(ref['probability'].argmax()!=p.argmax())))
        print('Finished benchmark method',method,flush=True)
    frame=pd.DataFrame(records);data=pd.DataFrame(datasets);summary=[]
    columns=['brier','coverage','interval_width_pp','correct_p_closest','correct_median','correct_mean_profile','correct_posterior_center']
    for method,g in data.groupby('method',sort=False):
        row=dict(method=method,n_cases=len(g))
        for col in columns:row[col]=g[col].mean();row[col+'_mcse']=g[col].std(ddof=1)/np.sqrt(len(g))
        summary.append(row)
    calibration=[]
    for method,g in frame.groupby('method',sort=False):
        for i in range(10):
            b=g[(g.p_closest>=i/10)&(g.p_closest<(i+1)/10 if i<9 else g.p_closest<=1)]
            if len(b):calibration.append(dict(method=method,bin_low=i/10,bin_high=(i+1)/10,n_predictions=len(b),mean_probability=b.p_closest.mean(),observed_frequency=b.is_true_closest.mean()))
    paired=[];reference=data[data.method=='complete_correct'].set_index('case')
    for method,g in data.groupby('method',sort=False):
        if method=='complete_correct':continue
        g=g.set_index('case')
        for col in columns:
            difference=g[col]-reference[col];paired.append(dict(method=method,metric=col,mean_difference=difference.mean(),paired_mcse=difference.std(ddof=1)/np.sqrt(n_cases)))
    truth_rows=[]
    for case in range(n_cases):
        for drug in range(5):
            for j,name in enumerate(FEATURES):truth_rows.append(dict(case=case,synthetic_drug=drug,feature=name,true_log_u=truth[case,drug,j],observed_log_u=observations[case,drug,j]))
    outputs={'benchmark_draw_summary.csv':frame,'benchmark_datasets.csv':data,'benchmark_summary.csv':pd.DataFrame(summary),'benchmark_calibration.csv':pd.DataFrame(calibration),'benchmark_paired_differences.csv':pd.DataFrame(paired),'benchmark_truth.csv':pd.DataFrame(truth_rows),'benchmark_numerical_check.csv':pd.DataFrame(convergence)}
    for name,table in outputs.items():table.to_csv(out/name,index=False)
    metadata=dict(seed=seed,outer_datasets=n_cases,posterior_draws=n_draws,methods=METHODS,max_binomial_mcse_for_p_closest=float(.5/np.sqrt(n_draws)),truth_prior_sd_log_u=TAU,true_measurement_correlation=.5,mu_prior_log_u=MU.tolist(),measurement_sd_log_u=SIGMA.tolist(),interpretation='Coverage and calibration apply to the declared prior-predictive synthetic experiment, not the real drug model.',calibration_bins_are_descriptive_with_correlated_candidates=True,elapsed_seconds=time.time()-start,numpy=np.__version__,pandas=pd.__version__)
    (out/'benchmark_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    return pd.DataFrame(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--cases',type=int,default=1000);p.add_argument('--draws',type=int,default=4000);a=p.parse_args()
    print(run(a.output,a.cases,a.draws).to_string(index=False))
