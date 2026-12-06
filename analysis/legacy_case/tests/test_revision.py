import copy,importlib,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import revision_analysis as R

class RevisionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k,cls.widths,_,_=R.calibration();cls.table=R.E.build_ec50_table(cls.k)

    def test_calibration_influence(self):
        self.assertAlmostEqual(self.widths['full'],7.477501761,places=8)
        self.assertAlmostEqual(self.widths['minus_amisulpride'],2.793997057,places=8)

    def test_vectorized_profiles_match_reference(self):
        t=np.arange(0,504.25,.5)
        for d in R.PK:
            z=R.draws(2,0,d,.5);actual=R.window_draws(d,z,self.widths['full'],self.table)
            for i in range(2):
                tb=copy.deepcopy(self.table)
                keys=[d]+(['met:'+R.PK[d]['met']['name']] if 'met' in R.PK[d] else [])
                for ik,key in enumerate(keys):
                    for j,(r,(v,g)) in enumerate(self.table[key].items()):tb[key][r]=(v*np.exp(z[i,ik*8+j]*np.log({'A':1.25,'B':1.8,'C':self.widths['full']}[g])),g)
                scales=dict(zip(['CL','V','ka','CLm'],np.exp(z[i,16:20]*np.sqrt(np.log1p(np.array([.3,.3,.4,.3])**2)))))
                b=R.E.effective_blockade(d,t,tb,scales)
                expected=np.stack([[np.trapezoid(b[r][(t>=a)&(t<=bb)],t[(t>=a)&(t<=bb)])/(bb-a) for r in R.RECEPTORS] for a,bb in R.WINDOWS.values()])
                np.testing.assert_allclose(actual[i],expected,rtol=1e-10,atol=1e-10)

    def test_same_molecule_shared_parameters(self):
        for rho in [0,.5,1]:np.testing.assert_array_equal(R.draws(20,2,'olanzapine',rho),R.draws(20,2,'olanzapine_10',rho))

    def test_pk_never_shared_across_molecules(self):
        a=R.draws(20,1,'olanzapine',1);b=R.draws(20,1,'asenapine',1)
        np.testing.assert_array_equal(a[:,:16],b[:,:16])
        self.assertFalse(np.array_equal(a[:,16:],b[:,16:]))

    def test_provenance_never_certifies_round_values(self):
        p=R.provenance(self.table);self.assertEqual(len(p),200)
        self.assertEqual(int(p.ki_nM.isin([1000,5000,10000]).sum()),52)
        self.assertTrue(p[p.ki_nM.isin([1000,5000,10000])].affinity_status.str.contains('unverified').all())
        self.assertTrue((p.receptor!='A1').all())

    def test_feature_dimensions(self):
        expected=[8,6,12,9,21,24,28,28,32]
        self.assertEqual([R.feature_array(np.zeros((3,4,8)),name).shape[1] for name in R.FEATURES],expected)

    def test_squared_distance_identity(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(500,8));y=.6*x+rng.normal(size=(500,8))
        lhs=np.mean((x-y)**2);xm=x.mean(0);ym=y.mean(0)
        rhs=np.mean((xm-ym)**2+x.var(0)+y.var(0)-2*np.mean((x-xm)*(y-ym),axis=0))
        self.assertAlmostEqual(lhs,rhs,places=12)

    def test_hill_bound(self):
        for k in [2,5,self.widths['full']]:
            u=np.sqrt(k);actual=u/(1+u)-u/(k+u)
            self.assertAlmostEqual(actual,(np.sqrt(k)-1)/(np.sqrt(k)+1),places=12)

    def test_clinical_quadrature_and_source_counts(self):
        c,s=R.clinical_results();self.assertEqual(len(c),8)
        self.assertEqual(int((c.candidate=='haloperidol').sum()),6)
        self.assertEqual(c.classification.tolist().count('similar'),1)
        q=c[(c.candidate=='haloperidol')&(c.endpoint=='acute complete emesis prevention')].iloc[0]
        self.assertEqual([q.candidate_events,q.reference_events],[29,30])
        self.assertAlmostEqual(q.probability_similar_within_10pp,.82050128753,places=9)
        self.assertTrue(np.allclose(c[['probability_better_by_10pp','probability_similar_within_10pp','probability_worse_by_10pp']].sum(axis=1),1))

    def test_atomic_writer_uses_selected_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'result.csv';R.atomic_csv([{'x':1}],p)
            self.assertIn('x',p.read_text());self.assertEqual(len(list(Path(directory).iterdir())),1)

    def test_simulation_refuses_mixed_output_generations(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'existing.csv';p.write_text('preserve me')
            with self.assertRaises(FileExistsError):R.run(directory,replicates=2,n=2)
            self.assertEqual(p.read_text(),'preserve me')

if __name__=='__main__':unittest.main(verbosity=2)
