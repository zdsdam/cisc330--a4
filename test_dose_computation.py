import unittest
import numpy as np
from dose_computation import *
from point_dose_one_beam import point_dose_one_beam

class TestDoseComputation(unittest.TestCase):
    def test_surface(self):
        for radius in (15,35):
            p=sphere_surface(ISOCENTER,radius,2)
            np.testing.assert_allclose(np.linalg.norm(p-ISOCENTER,axis=1),radius)
    def test_volume(self):
        p=sphere_volume(ISOCENTER,15,4)
        self.assertTrue(np.all(np.linalg.norm(p-ISOCENTER,axis=1)<=15))
        self.assertTrue(np.any(np.all(p==ISOCENTER,axis=1)))
    def test_head(self):
        self.assertTrue(inside_head(head_grid(4)).all())
        self.assertFalse(inside_head([[81,0,0]])[0])
    def test_batch_reference(self):
        s,u,a,_=initial_geometry(); p=regions(4)['oar_surface'][:30]
        expected=sum(point_dose_one_beam(p,s[i],u[i],1.) for i in np.flatnonzero(a))
        np.testing.assert_allclose(dose_rate(p,s,u,a,7),expected,atol=1e-12)
    def test_outside_and_blocked(self):
        s,u,a,_=initial_geometry()
        np.testing.assert_array_equal(dose_rate([[100,0,0]],s,u,a),[0])
        np.testing.assert_array_equal(dose_rate([ISOCENTER],s,u,np.zeros_like(a)),[0])

if __name__=='__main__': unittest.main()
