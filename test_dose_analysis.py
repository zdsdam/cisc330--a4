import unittest
import numpy as np
from dose_analysis import metrics

class TestDoseAnalysis(unittest.TestCase):
    def test_limits(self):
        d=dict(ptv_volume=np.array([40,50]),ptv_surface=np.array([40]),oar_volume=np.array([10]),oar_surface=np.array([16]),falloff_surface=np.array([20]))
        self.assertTrue(metrics(d)['sampled_pass'])
        d['ptv_surface']=np.array([39.9]); self.assertFalse(metrics(d)['sampled_pass']); self.assertEqual(metrics(d)['ptv_coverage_fraction'],1)
        d['ptv_surface']=np.array([40]); d['oar_surface']=np.array([16.1]); self.assertFalse(metrics(d)['sampled_pass'])
        d['oar_surface']=np.array([16]); d['falloff_surface']=np.array([20.1]); self.assertFalse(metrics(d)['sampled_pass'])
    def test_coverage(self):
        d=dict(ptv_volume=np.array([39,40,50,60]),ptv_surface=np.array([35]),oar_volume=np.array([10]),oar_surface=np.array([15]),falloff_surface=np.array([19]))
        m=metrics(d); self.assertEqual(m['ptv_coverage_fraction'],.75); self.assertEqual(m['ptv_min_Gy'],35); self.assertEqual(m['ptv_max_Gy'],60)

if __name__=='__main__': unittest.main()
