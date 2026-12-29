import unittest
import numpy as np,onnx,onnxruntime as ort
from onnx import helper as h,TensorProto as T,numpy_helper as nh
from implicit_broadcast import rewrite
def fixture(public=False,shrink=False):
 # Test graph dynamic N, with Expand driven by a concrete positive shape in the fixture.
 n=[h.make_node('Expand',['mask','shape'],['expanded']),h.make_node('Where',['expanded','yes','no'],['out'])]
 inp=[h.make_tensor_value_info('mask',T.BOOL,[1,1,4]),h.make_tensor_value_info('yes',T.FLOAT,[1,1,4] if shrink else [2,3,4])]
 init=[nh.from_array(np.array([2,3,4],np.int64),'shape'),nh.from_array(np.array(0.,np.float32),'no')]
 out=[h.make_tensor_value_info('out',T.FLOAT,[2,3,4])]
 if public:out.append(h.make_tensor_value_info('expanded',T.BOOL,[2,3,4]))
 m=h.make_model(h.make_graph(n,'broadcast',inp,out,init),opset_imports=[h.make_opsetid('',18)]);m.ir_version=10
 s=dict(mask=(1,1,4),yes=(1,1,4) if shrink else (2,3,4),no=(),expanded=(2,3,4),out=(2,3,4))
 return m,s
def run(m):
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 return ort.InferenceSession(m.SerializeToString(),o,providers=['CPUExecutionProvider'])
class TestBroadcast(unittest.TestCase):
 def test_equal(self):
  m,s=fixture();b=onnx.ModelProto();b.CopyFrom(m)
  self.assertEqual(rewrite(b,s),{'Where':1})
  a,c=run(m),run(b);r=np.random.default_rng(9)
  for _ in range(64):
   x=r.random((1,1,4))>.5;y=r.normal(size=(2,3,4)).astype(np.float32)
   inp=dict(mask=x,yes=y)
   np.testing.assert_array_equal(a.run(None,inp)[0].view(np.uint8),c.run(None,inp)[0].view(np.uint8))
 def test_public(self):
  m,s=fixture(public=True);self.assertEqual(rewrite(m,s),{})
 def test_shrink(self):
  m,s=fixture(shrink=True);self.assertEqual(rewrite(m,s),{})
if __name__=='__main__':unittest.main()
