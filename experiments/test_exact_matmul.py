"""Algebraic oracle: concatenated centered products split to the original columns."""
import unittest
import numpy as np

class PartitionProofTests(unittest.TestCase):
    def test_integer_identity(self):
        rng=np.random.default_rng(412)
        for k in (1,16,192,512):
            for az in (0,127,255):
                for bz in (-128,0,127):
                    a=rng.integers(0,256,(3,4,k),dtype=np.int64)-az
                    weights=[rng.integers(-128,128,(k,n),dtype=np.int64)-bz for n in (2,5,11)]
                    joint=a @ np.concatenate(weights,axis=1)
                    parts=np.split(joint,[2,7],axis=-1)
                    for w,p in zip(weights,parts):np.testing.assert_array_equal(a@w,p)
                    self.assertLessEqual(int(np.max(np.abs(joint))),k*255**2)
    def test_wrong_zero_point_negative(self):
        a=np.array([[1,2]],dtype=np.int64)
        b=np.array([[3],[4]],dtype=np.int64)
        self.assertNotEqual((a @ b).item(),(a @ (b-1)).item())
if __name__=='__main__':unittest.main()
