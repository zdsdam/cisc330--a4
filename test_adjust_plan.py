import unittest
import numpy as np
from adjust_plan import geometry, rates, time_bounds
from dose_computation import regions, dose_rate
from radial_dose_function import lookup_rdf

class ForwardPlanningTests(unittest.TestCase):
    def test_time_bounds(self):
        r={k:np.array([v]) for k,v in zip(('ptv_volume','ptv_surface','oar_volume','oar_surface','falloff_surface'),(.5,.4,.1,.2,.1))}
        self.assertEqual(time_bounds(r),(100.,80.))
    def test_nominal_rate(self):
        g=geometry(); mask=g[2]==0; p=regions(4)['ptv_surface'][:12]
        self.assertEqual(mask.sum(),122)
        np.testing.assert_allclose(rates(p,g,mask),dose_rate(p,g[0],g[1],mask),atol=1e-12)
    def test_scaled_profile_and_geometry(self):
        g=geometry(diameter=28.)
        np.testing.assert_allclose(lookup_rdf(np.array([0.,7.,14.,21.]),g[4]),[1,1,.5,0])
        self.assertTrue(np.all(np.diff(g[2][g[3]])>=0))
        shifted=geometry(np.array([-29.,60.,0.]),28.)
        np.testing.assert_allclose(shifted[0]-g[0],np.tile([1.,0.,0.],(201,1)))
        self.assertFalse(np.array_equal(shifted[2],g[2]))

if __name__=='__main__': unittest.main()
