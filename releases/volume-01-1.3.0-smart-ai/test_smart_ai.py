import math,unittest
from smart_ai_labs import run_all
from mini_projects import retail_data,demand,fraud,segment,pca_project
class TestSmartAI(unittest.TestCase):
 @classmethod
 def setUpClass(cls): cls.r=run_all()
 def test_c01(self): self.assertAlmostEqual(self.r['V1C01-SMART01']['cosine'],24/25)
 def test_c02(self):
  x=self.r['V1C02-SMART01'];self.assertAlmostEqual(x['gradient'],x['finite_difference'],6);self.assertAlmostEqual(x['loss_after'],.04)
 def test_c03(self): self.assertAlmostEqual(self.r['V1C03-SMART01']['precision'],9/59)
 def test_c04(self):
  x=self.r['V1C04-SMART01'];self.assertEqual(x['mean'],50);self.assertLess(x['ci95'][0],50);self.assertGreater(x['ci95'][1],50)
 def test_c05(self): self.assertEqual(self.r['V1C05-SMART01']['least_cost'],'store_b')
 def test_c06(self):
  x=self.r['V1C06-SMART01'];self.assertAlmostEqual(x['entropy_bits'],1.5);self.assertAlmostEqual(x['cross_entropy_bits']-x['entropy_bits'],x['kl_bits']);self.assertEqual(x['original_tone_peak_hz'],440)
 def test_c07(self):
  x=self.r['V1C07-SMART01'];self.assertLess(x['degree_12_train_mse'],x['degree_1_train_mse']);self.assertGreater(x['degree_12_clean_grid_mse'],x['degree_1_clean_grid_mse'])
 def test_c08(self): self.assertEqual(self.r['V1C08-SMART01']['confusion_matrix'],[[4,1],[1,2]])
 def test_c09(self): self.assertEqual(self.r['V1C09-SMART01']['toy_value_estimates'],[1.,0.,.5])
 def test_c10(self): self.assertAlmostEqual(self.r['V1C10-SMART01']['prediction_at_5'],5.5)
 def test_c11(self): self.assertEqual(self.r['V1C11-SMART01']['prediction'],1)
 def test_c12(self): self.assertAlmostEqual(self.r['V1C12-SMART01']['gain'],.5)
 def test_c13(self):
  x=self.r['V1C13-SMART01'];self.assertAlmostEqual(x['inertia'],8/3);self.assertGreater(x['first_component_variance_ratio'],.98)
 def test_project1(self):
  d,s=retail_data(None);x=demand(d,s);self.assertIn('SYNTHETIC',x['source']);self.assertLess(x['train_end'],x['test_start']);self.assertTrue(math.isfinite(x['regression_MAE']))
 def test_project2(self):
  x=fraud(False);self.assertIn('SYNTHETIC',x['source']);self.assertGreater(x['positive_test'],0)
  for m in x['models'].values(): self.assertTrue(0<=m['average_precision']<=1)
 def test_project3(self):
  d,s=retail_data(None);x=segment(d,s);self.assertEqual(sum(x['cluster_sizes']),x['customers'])
 def test_project4(self):
  x=pca_project();self.assertEqual(x['components'],16);self.assertTrue(0<x['pca_accuracy']<=1);self.assertTrue(0<x['explained_variance_training']<=1)
if __name__=='__main__': unittest.main(verbosity=2)
