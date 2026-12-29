import unittest
import numpy as np
import onnx
from onnx import helper,numpy_helper,TensorProto
import onnxruntime as ort
from deduplicate_graph import eliminate
class TestDedup(unittest.TestCase):
 def make(self):
  c=lambda name,v:helper.make_node('Constant',[],[name],value=numpy_helper.from_array(np.array(v,dtype=np.float32)))
  ns=[c('c1',1),c('c2',1),c('c3',2),helper.make_node('Add',['x','c1'],['a']),helper.make_node('Add',['x','c2'],['b']),helper.make_node('Add',['x','c3'],['c']),helper.make_node('Sub',['a','c'],['d']),helper.make_node('Sub',['c','a'],['e']),helper.make_node('Add',['a','b'],['y']),helper.make_node('Add',['d','e'],['z'])]
  g=helper.make_graph(ns,'test',[helper.make_tensor_value_info('x',TensorProto.FLOAT,[2,3])],[helper.make_tensor_value_info('y',TensorProto.FLOAT,[2,3]),helper.make_tensor_value_info('z',TensorProto.FLOAT,[2,3])])
  m=helper.make_model(g,opset_imports=[helper.make_opsetid('',18)]);m.ir_version=10;return m
 def test_exact_duplicates_and_negative_controls(self):
  m=self.make();other=onnx.ModelProto();other.CopyFrom(m);counts=eliminate(other);onnx.checker.check_model(other)
  self.assertEqual(counts['Constant'],1);self.assertEqual(counts['Add'],1);self.assertEqual(sum(n.op_type=='Sub' for n in other.graph.node),2)
  opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
  A=ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider']);B=ort.InferenceSession(other.SerializeToString(),opts,providers=['CPUExecutionProvider'])
  rng=np.random.default_rng(42)
  for i in range(128):
   x=rng.uniform(-200,200,(2,3)).astype('float32')
   for y,z in zip(A.run(None,{'x':x}),B.run(None,{'x':x})):np.testing.assert_array_equal(y.view(np.uint8),z.view(np.uint8))
 def test_output_name_preserved(self):
  m=self.make();m.graph.output.extend([helper.make_tensor_value_info('b',TensorProto.FLOAT,[2,3])]);eliminate(m);onnx.checker.check_model(m);self.assertIn('b',[v for n in m.graph.node for v in n.output])
if __name__=='__main__':unittest.main()
