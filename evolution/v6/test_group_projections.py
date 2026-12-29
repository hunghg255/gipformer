import unittest
import numpy as np,onnx,onnxruntime as ort
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from group_projections import group
def fixture(z2=0,extra_consumer=False,scale_dtype=np.float32):
 rng=np.random.default_rng(40);i=[];n=[h.make_node('DynamicQuantizeLinear',['x'],['q','sx','zx'])]
 for j,width in [(1,5),(2,7)]:
  pref=f'p{j}';w=rng.integers(-127,128,(8,width),dtype=np.int8)
  for suffix,arr in [('w',w),('z',np.array(z2 if j==2 else 0,np.int8)),('s',np.array(.023 if j==1 else .071,dtype=scale_dtype)),('b',rng.normal(size=width).astype(np.float32))]:i.append(nh.from_array(arr,pref+suffix))
  n.extend([h.make_node('MatMulInteger',['q',pref+'w','zx',pref+'z'],[pref+'i']),h.make_node('Cast',[pref+'i'],[pref+'f'],to=T.FLOAT),
            h.make_node('Mul',['sx',pref+'s'],[pref+'scale']),h.make_node('Mul',[pref+'f',pref+'scale'],[pref+'y']),h.make_node('Add',[pref+'b',pref+'y'],[pref+'out'])])
 outputs=[h.make_tensor_value_info('p1out',T.FLOAT,['N',3,5]),h.make_tensor_value_info('p2out',T.FLOAT,['N',3,7])]
 if extra_consumer:outputs.append(h.make_tensor_value_info('p1i',T.INT32,['N',3,5]))
 m=h.make_model(h.make_graph(n,'fixture',[h.make_tensor_value_info('x',T.FLOAT,['N',3,8])],outputs,i),opset_imports=[h.make_opsetid('',18)]);m.ir_version=10;return m
def session(m):
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 return ort.InferenceSession(m.SerializeToString(),sess_options=o,providers=['CPUExecutionProvider'])
class TestGroup(unittest.TestCase):
 def test_group_exact(self):
  for bias in [False,True]:
   A=fixture();B=onnx.ModelProto();B.CopyFrom(A);self.assertEqual(group(B,bias)['groups'],1);a,b=session(A),session(B);rng=np.random.default_rng(10)
   for batch in range(1,9):
    for scale in (0.,.001,1.,99.):
     x=(rng.normal(size=(batch,3,8))*scale).astype(np.float32)
     for p,q in zip(a.run(None,{'x':x}),b.run(None,{'x':x})):np.testing.assert_array_equal(p.view(np.uint8),q.view(np.uint8))
 def test_unequal_zero_point(self):
  self.assertEqual(group(fixture(z2=1))['groups'],0)
 def test_public_intermediate_output(self):
  self.assertEqual(group(fixture(extra_consumer=True))['groups'],0)
if __name__=='__main__':unittest.main()
