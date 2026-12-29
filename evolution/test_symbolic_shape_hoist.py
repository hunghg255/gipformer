"""Property and negative controls for symbolic shape rewriting."""
import unittest
import numpy as np,onnx,onnxruntime as ort
from onnx import helper,numpy_helper,TensorProto
from symbolic_shape_hoist import rewrite

def make_model():
 nodes=[
  helper.make_node('Shape',['x'],['s']),
  helper.make_node('Gather',['s','scalar0'],['n'],axis=0),
  helper.make_node('Gather',['s','indices'],['v'],axis=-1),
  helper.make_node('Identity',['n'],['n_public']),
  helper.make_node('Identity',['v'],['v_public']),
  helper.make_node('Identity',['s'],['s_public']),
  helper.make_node('Shape',['other'],['os']),
  helper.make_node('Gather',['os','scalar0'],['on'],axis=0),
  helper.make_node('Identity',['on'],['other_public']),
 ]
 ins=[helper.make_tensor_value_info('x',TensorProto.FLOAT,['N',77,80]),helper.make_tensor_value_info('other',TensorProto.FLOAT,['M',3])]
 out=[helper.make_tensor_value_info('n_public',TensorProto.INT64,[]),helper.make_tensor_value_info('v_public',TensorProto.INT64,[3]),helper.make_tensor_value_info('s_public',TensorProto.INT64,[3]),helper.make_tensor_value_info('other_public',TensorProto.INT64,[])]
 ini=[numpy_helper.from_array(np.array(0,dtype=np.int64),name='scalar0'),numpy_helper.from_array(np.array([-1,0,1],dtype=np.int64),name='indices')]
 m=helper.make_model(helper.make_graph(nodes,'property',ins,out,ini),opset_imports=[helper.make_opsetid('',13)]);m.ir_version=8
 return m
def session(m):
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 return ort.InferenceSession(m.SerializeToString(),sess_options=o,providers=['CPUExecutionProvider'])

class ShapeProperties(unittest.TestCase):
 def test_partial_and_full(self):
  for full in (False,True):
   a=make_model();b=make_model()
   counts=rewrite(b,{'x':('N',77,80),'other':('M',3)},full)
   self.assertEqual(counts['gather_replaced'],2)
   self.assertTrue(any(n.output[0]=='os' for n in b.graph.node))
   onnx.checker.check_model(b);A=session(a);B=session(b)
   rng=np.random.default_rng(772)
   for n in range(1,9):
    batch=int(rng.integers(1,9));other=n+9
    x={'x':np.zeros((batch,77,80),np.float32),'other':np.zeros((other,3),np.float32)}
    ax,bx=A.run(None,x),B.run(None,x)
    self.assertTrue(all(y.dtype==z.dtype and y.shape==z.shape and np.array_equal(y,z) for y,z in zip(ax,bx)))
    self.assertEqual(int(bx[3]),other) # unknown symbol must not be aliased to x batch
 def test_invalid_input_contract(self):
  with self.assertRaises(AssertionError):rewrite(make_model(),{'x':('M',77,80)},False)

if __name__=='__main__':unittest.main()
