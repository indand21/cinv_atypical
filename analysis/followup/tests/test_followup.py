"""Independent analytical and numerical checks for the follow-up."""
from pathlib import Path
import sys,unittest,json,hashlib,tempfile
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import source_audit as A
import benchmark as B
import reassessment as R

class FollowupTests(unittest.TestCase):
    def test_scalar_conjugate_posterior(self):
        gain,cov=B.posterior_operator(np.array([2.]),.5,[0],tau=1.)
        np.testing.assert_allclose(gain,[[.2]],atol=1e-12);np.testing.assert_allclose(cov,[[.8]],atol=1e-12)
    def test_missing_coordinate_retains_prior(self):
        gain,cov=B.posterior_operator(np.array([.4,.8]),.5,[0],tau=.7)
        self.assertEqual(gain[1,0],0.);self.assertAlmostEqual(cov[1,1],.49)
    def test_noiseless_posterior(self):
        gain,cov=B.posterior_operator(np.zeros(3),.5,[0,1,2])
        np.testing.assert_allclose(gain,np.eye(3));np.testing.assert_allclose(cov,0,atol=1e-12)
    def test_scalar_prior_predictive_coverage(self):
        rng=np.random.default_rng(458);latent=rng.normal(size=30000);observed=latent+2*rng.normal(size=30000)
        low=.2*observed+norm.ppf(.025)*np.sqrt(.8);high=.2*observed+norm.ppf(.975)*np.sqrt(.8)
        self.assertLess(abs(np.mean((latent>=low)&(latent<=high))-.95),.01)
    def test_one_compartment_matches_bateman(self):
        t=np.linspace(0,60,601);p=dict(ka=.8,CL=20.,V=500.,F=.7,tlag=.2)
        got=R.concentration(p,t,[(0,5.)]);tau=np.maximum(t-.2,0);ke=.04
        expected=5*.7*1000/500*.8/(.8-ke)*(np.exp(-ke*tau)-np.exp(-.8*tau))
        np.testing.assert_allclose(got,expected,atol=1e-12)
    def test_two_compartment_independent_ode(self):
        p=dict(ka=2.33,CL=138.,V=1070.,Vp=1430.,Q=65.3,tlag=0.);t=np.linspace(0,48,481)
        def rhs(t,y):
            gut,central,peripheral=y
            return [-p['ka']*gut,p['ka']*gut-(p['CL']+p['Q'])/p['V']*central+p['Q']/p['Vp']*peripheral,p['Q']/p['V']*central-p['Q']/p['Vp']*peripheral]
        independent=solve_ivp(rhs,[0,48],[5e6,0,0],t_eval=t,rtol=1e-10,atol=1e-8,method='DOP853')
        np.testing.assert_allclose(R.concentration(p,t,[(0,5.)]),independent.y[1]/1070000,rtol=1e-8,atol=1e-9)
    def test_auc_units(self):
        t=np.linspace(0,2000,20001);p=dict(ka=1.,CL=25.,V=500.,F=.6,tlag=0.)
        auc=np.trapezoid(R.concentration(p,t,[(0,5.)]),t)
        self.assertAlmostEqual(auc,5*.6*1000/25,delta=.006)
    def test_one_potency_couples_both_windows(self):
        c=np.ones(len(R.T));lo,hi=R.contribution_envelope(c,np.array([.2,.8]),grid_points=501)
        self.assertAlmostEqual(lo[0],.18,places=8);self.assertAlmostEqual(hi[0],.68,places=8)
    def test_source_grid_refinement(self):
        g=pd.read_csv(ROOT/'results/bound_grid_checks.csv');self.assertLess(g.max_contribution_difference.max(),1e-7)
    def test_source_audit_complete_receptor_panel(self):
        a=pd.read_csv(ROOT/'results/parameter_source_audit.csv');a=a[a.parameter.isin(R.RR+['D3','5HT2A','5HT2C','alpha1'])]
        self.assertEqual(len(a),32);self.assertEqual(a[['drug','parameter']].drop_duplicates().shape[0],32)
        r=a[(a.drug=='amisulpride')&(a.parameter=='M1')].iloc[0]
        self.assertEqual(r.source_value,100000);self.assertIn('IC50',r.source_parameter_type);self.assertIn('non-subtyped',r.source_parameter_type)
    def test_benchmark_results_complete_and_decomposed(self):
        a=pd.read_csv(ROOT/'results/benchmark/benchmark_draw_summary.csv');self.assertEqual(len(a),24000)
        np.testing.assert_allclose(a.groupby(['method','case']).p_closest.sum(),1.,atol=1e-12)
        np.testing.assert_allclose(a.mean_squared_distance_pp2,a.squared_mean_profile_distance_pp2+a.dispersion_component_pp2,atol=1e-8)
        self.assertTrue(((a.p_closest>=0)&(a.p_closest<=1)).all())
    def test_partial_bounds_and_qualification(self):
        a=pd.read_csv(ROOT/'results/conditional_distance_bounds.csv');self.assertEqual(len(a),48)
        self.assertTrue((a.distance_lower_pp<=a.distance_upper_pp+1e-9).all())
        self.assertTrue((a.distance_lower_pp>=0).all() and (a.distance_upper_pp<=100).all())
        self.assertTrue((a[a.panel=='core_8'].unknown_receptor_potencies>=1).all())
    def test_original_submission_untouched(self):
        snapshot=json.loads((ROOT/'qa_checks/submission_before_hashes.json').read_text());workspace=ROOT.parents[1]
        if not (workspace/'OCCUPY_CINV_study/submission_packages/JPKPD_2026-10-30_Revised_v2').is_dir():self.skipTest('Original submission is outside this portable extraction')
        for rel,value in snapshot.items():self.assertEqual(hashlib.sha256((workspace/rel).read_bytes()).hexdigest(),value,rel)
    def test_absolute_50pct_is_not_half_emax(self):
        a=pd.read_csv(ROOT/'results/source_residual_diagnostics.csv')
        for r in a.itertuples():
            concentration=r.absolute_50pct_concentration_ng_ml
            self.assertAlmostEqual(r.emax*concentration/(r.fitted_ec50_ng_ml+concentration),.5,places=12)
    def test_scientific_runs_reject_nonempty_output(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'fixture').write_text('preserve')
            with self.assertRaises(FileExistsError):B.run(folder,2,20)
            with self.assertRaises(FileExistsError):A.run(folder)
            with self.assertRaises(FileExistsError):R.run(folder)

if __name__=='__main__':unittest.main(verbosity=2)
