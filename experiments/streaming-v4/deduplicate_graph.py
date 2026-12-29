"""Exact common-subexpression elimination in this flat deterministic ONNX encoder.

No rewriting arithmetic order, no approximating weights, no changing graph I/O.
Only same op, domain, ordered inputs, byte-identical attributes and output arity.
Graph output-producing nodes are preserved. Exclude any unknown/stateful/control-flow op.
"""
import argparse,collections,json,hashlib,shutil
from pathlib import Path
import onnx
PURE={'Constant','Mul','Add','Unsqueeze','Shape','Cast','Gather','Slice','Concat','Sub','MatMulInteger','DynamicQuantizeLinear','Transpose','Reshape','Where','Exp','Equal','Log','MatMul','Conv','Expand','Div','Pow','Neg','Range','Sigmoid','ConstantOfShape','ReduceMean','Tile','GatherElements','Softmax','Tanh','ReduceSum','Max','Abs','LessOrEqual','Split'}
def eliminate(m):
 g=m.graph;outputs={v.name for v in g.output};inputs={v.name for v in g.input};seen={};alias={};removed=collections.Counter();kept=[]
 # Only byte-identical initializer payloads, with names stripped, no external data.
 for tensor in g.initializer:
  if tensor.name in inputs or tensor.name in outputs or tensor.data_location==onnx.TensorProto.EXTERNAL:continue
  c=onnx.TensorProto();c.CopyFrom(tensor);c.name='';key=hashlib.sha256(c.SerializeToString()).digest()
  if key in seen and c.SerializeToString()==seen[key][1]:alias[tensor.name]=seen[key][0];removed['initializer']+=1
  else:seen[key]=(tensor.name,c.SerializeToString())
 def resolve(x):
  while x in alias:x=alias[x]
  return x
 seen={}
 for n in g.node:
  for i,v in enumerate(n.input):n.input[i]=resolve(v)
  eligible=n.domain in ('','ai.onnx') and n.op_type in PURE and all(n.output) and not outputs.intersection(n.output)
  key=(n.domain,n.op_type,tuple(n.input),tuple(sorted(v.SerializeToString() for v in n.attribute)),len(n.output))
  if eligible and key in seen:
   for x,y in zip(n.output,seen[key]):alias[x]=y
   removed[n.op_type]+=1
  else:
   if eligible:seen[key]=tuple(n.output)
   kept.append(n)
 del g.node[:];g.node.extend(kept)
 used={v for n in g.node for v in n.input}|inputs|outputs
 init=[v for v in g.initializer if v.name in used]
 # value_info names for removed intermediates should not remain stale.
 infos=[v for v in g.value_info if v.name not in alias]
 del g.initializer[:];g.initializer.extend(init);del g.value_info[:];g.value_info.extend(infos)
 return dict(removed)
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('--metrics',type=Path,required=True);a=p.parse_args()
 a.out.mkdir();m=onnx.load(a.base/'encoder.int8.onnx');before=len(m.graph.node);ib=len(m.graph.initializer);counts=eliminate(m)
 onnx.checker.check_model(m);onnx.save(m,a.out/'encoder.int8.onnx')
 for n in ['decoder.int8.onnx','joiner.int8.onnx','tokens.txt']:shutil.copyfile(a.base/n,a.out/n)
 out={'before_nodes':before,'after_nodes':len(m.graph.node),'before_initializers':ib,'after_initializers':len(m.graph.initializer),'eliminated':counts,'before_bytes':(a.base/'encoder.int8.onnx').stat().st_size,'after_bytes':(a.out/'encoder.int8.onnx').stat().st_size}
 a.metrics.write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
