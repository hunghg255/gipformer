"""Export ORT BASIC (standard-ONNX canonicalization) as a research candidate.
Reject nonstandard graph ops, changed model metadata or graph signature.
Requires validating FP/state behavior and downstream runtime; not a proof that
all ORT fusions preserve bitwise behavior across runtimes.
"""
import argparse,collections,hashlib,json,shutil
from pathlib import Path
import onnx,onnxruntime as ort
def signature(m):
 return ([v.SerializeToString() for v in m.graph.input],[v.SerializeToString() for v in m.graph.output])
def export(src,dst):
 a=onnx.load(src);o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC;o.optimized_model_filepath=str(dst)
 s=ort.InferenceSession(str(src),sess_options=o,providers=['CPUExecutionProvider']);del s
 b=onnx.load(dst);onnx.checker.check_model(b)
 domains=collections.Counter(n.domain for n in b.graph.node)
 assert set(domains)<= {'','ai.onnx'},domains
 # Optimizer may refine symbolic output dimensions to concrete values.
 # Do not change the public interface: verify no incompatible concrete or shared
 # input-symbol dimensions changed, then restore original IO declarations.
 assert [(v.name,v.type.SerializeToString()) for v in a.graph.input]==[(v.name,v.type.SerializeToString()) for v in b.graph.input]
 assert len(a.graph.output)==len(b.graph.output)
 input_symbols={d.dim_param for v in a.graph.input for d in v.type.tensor_type.shape.dim if d.HasField('dim_param')}
 for old,new in zip(a.graph.output,b.graph.output):
  assert old.name==new.name and old.type.tensor_type.elem_type==new.type.tensor_type.elem_type
  ds,ts=old.type.tensor_type.shape.dim,new.type.tensor_type.shape.dim;assert len(ds)==len(ts)
  for d,t in zip(ds,ts):
   if d.HasField('dim_value') or d.dim_param in input_symbols:assert d.SerializeToString()==t.SerializeToString()
   elif t.HasField('dim_value'):assert t.dim_value>=0
   else:assert d.SerializeToString()==t.SerializeToString()
 del b.graph.output[:];b.graph.output.extend(a.graph.output)
 # All nodes are standard ONNX; strip unused domain imports added by ORT.
 del b.opset_import[:];b.opset_import.extend(a.opset_import)
 onnx.checker.check_model(b);onnx.save(b,dst)
 assert {p.key:p.value for p in a.metadata_props}=={p.key:p.value for p in b.metadata_props},'model metadata changed'
 return {'before_nodes':len(a.graph.node),'after_nodes':len(b.graph.node),'domains':dict(domains),'sha256':hashlib.sha256(dst.read_bytes()).hexdigest(),'bytes':dst.stat().st_size}
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 a.out.mkdir();print(json.dumps(export(a.base/'encoder.int8.onnx',a.out/'encoder.int8.onnx')))
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
if __name__=='__main__':main()
