import unittest
import numpy as np,onnx,onnxruntime as ort
from onnx import helper as h,numpy_helper as nh,TensorProto as T
from partition_slices import rewrite
def model(intervals):
 init=[];nodes=[];outputs=[]
 for i,(lo,hi) in enumerate(intervals):
  names=[f'p{i}_{s}' for s in ['start','end','axis','step']]
  init.extend(nh.from_array(np.array([v],np.int64),name=k) for k,v in zip(names,[lo,hi,-1,1]))
  y=f'y{i}';nodes.append(h.make_node('Slice',['x',*names],[y]));outputs.append(h.make_tensor_value_info(y,T.FLOAT,['N',hi-lo]))
 m=h.make_model(h.make_graph(nodes,'partition',[h.make_tensor_value_info('x',T.FLOAT,['N',7])],outputs,init),opset_imports=[h.make_opsetid('',18)]);m.ir_version=10;return m
def run(m):
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 return ort.InferenceSession(m.SerializeToString(),o,providers=['CPUExecutionProvider'])
class TestPartition(unittest.TestCase):
 def test_exact_shuffled(self):
  a=model([(2,5),(0,2),(5,7)]);b=onnx.ModelProto();b.CopyFrom(a);self.assertEqual(rewrite(b,{'x':('N',7)})['net_nodes_removed'],2);x,y=run(a),run(b)
  rng=np.random.default_rng(33)
  for batch in range(1,9):
   for _ in range(8):
    z=rng.normal(size=(batch,7)).astype(np.float32)
    for p,q in zip(x.run(None,{'x':z}),y.run(None,{'x':z})):np.testing.assert_array_equal(p.view(np.uint8),q.view(np.uint8))
 def test_gap(self):self.assertEqual(rewrite(model([(0,2),(3,7)]),{'x':('N',7)})['groups'],0)
 def test_overlap(self):self.assertEqual(rewrite(model([(0,4),(3,7)]),{'x':('N',7)})['groups'],0)
if __name__=='__main__':unittest.main()
