#!/usr/bin/env python3
"""Pin-checked, shape-only symbolic rewrite (dynamic batch N preserved).
No activation/weight changes. Shapes inferred from graph stripped of intermediate hints.
For valid inputs all recurrent cache batch dimensions share x.shape[0]; shape
vectors contain only concrete dimensions or N. Replace Gather(Shape(T), idx)
by concrete values or Gather(Shape(x), 0); optionally hoist remaining shape
vectors once per unique shape. No claim for invalid/nonmatching cache shapes.
"""
import argparse,collections,hashlib,json,shutil
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

PIN='77f296c1b90146325aa00184898945d67d6482c16d58ceca8f63b9df706607e9'
PREFIX='evolver_shape_'
def concrete_shapes(model):
 clean=onnx.ModelProto();clean.CopyFrom(model);del clean.graph.value_info[:]
 inferred=SymbolicShapeInference.infer_shapes(clean,auto_merge=False,guess_output_rank=False,verbose=0)
 result={}
 for v in [*inferred.graph.input,*inferred.graph.value_info,*inferred.graph.output]:
  t=v.type.tensor_type
  if t.HasField('shape'):
   result[v.name]=tuple(d.dim_value if d.HasField('dim_value') else d.dim_param if d.HasField('dim_param') else None for d in t.shape.dim)
 return result
def rewrite(m,shapes,full=False):
 g=m.graph;nodes=list(g.node);graph_inputs={v.name for v in g.input};graph_outputs={v.name for v in g.output};reserved={x for n in nodes for x in [*n.input,*n.output]}|graph_inputs|graph_outputs|{v.name for v in g.initializer}
 assert not any(x.startswith(PREFIX) for x in reserved)
 assert shapes['x']==('N',77,80)
 shape_nodes={n.output[0]:n for n in nodes if n.op_type=='Shape' and n.domain in ('','ai.onnx') and not n.attribute and len(n.input)==len(n.output)==1 and n.output[0] not in graph_outputs}
 eligible={k:shapes.get(n.input[0]) for k,n in shape_nodes.items()}
 eligible={k:v for k,v in eligible.items() if v is not None and all(d=='N' or type(d)==int and d>=0 for d in v)}
 constants={t.name:numpy_helper.to_array(t) for t in g.initializer}
 for n in nodes:
  if n.op_type=='Constant' and n.domain in ('','ai.onnx') and len(n.attribute)==1 and n.attribute[0].name=='value' and n.attribute[0].type==onnx.AttributeProto.TENSOR:
   constants[n.output[0]]=numpy_helper.to_array(n.attribute[0].t)
 # Hoisted nodes and initializer values shared across occurrences.
 prefix=[];initializers=[];cache={};alias={};drop=set();counts=collections.Counter()
 def init(arr):
  # ascontiguousarray turns scalar into (1,); retain original rank.
  a=np.asarray(arr,dtype=np.int64)
  key=('int',a.shape,a.tobytes())
  if key not in cache:
   name=PREFIX+'const_'+str(len(cache));cache[key]=name;initializers.append(numpy_helper.from_array(a,name=name))
  return cache[key]
 def batch(rank):
  assert rank in (0,1)
  if ('N',rank) not in cache:
   if ('x_shape',) not in cache:
    name=PREFIX+'x_shape';prefix.append(helper.make_node('Shape',['x'],[name],name=name));cache[('x_shape',)]=name
   name=PREFIX+'batch_'+str(rank)
   prefix.append(helper.make_node('Gather',[cache[('x_shape',)],init(np.array(0 if rank==0 else [0],dtype=np.int64))],[name],axis=0,name=name))
   cache[('N',rank)]=name
  return cache[('N',rank)]
 def vec(v):
  k=('vec',v)
  if k in cache:return cache[k]
  if all(type(d)==int for d in v):return init(np.array(v,dtype=np.int64))
  parts=[batch(1) if d=='N' else init([d]) for d in v]
  if len(parts)==1:return parts[0]
  name=PREFIX+'vector_'+str(len(cache));prefix.append(helper.make_node('Concat',parts,[name],axis=0,name=name));cache[k]=name;return name
 # Only scalar or rank-1 Gather of int indices from a known Shape.
 for n in nodes:
  if n.op_type!='Gather' or n.domain not in ('','ai.onnx') or len(n.input)!=2 or n.input[0] not in eligible or n.output[0] in graph_outputs or n.input[1] not in constants:continue
  attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
  if set(attrs)-{'axis'} or attrs.get('axis',0) not in (0,-1):continue
  idx=constants[n.input[1]];shape=eligible[n.input[0]]
  if idx.dtype not in (np.dtype('int32'),np.dtype('int64')) or idx.ndim>1 or np.any(idx>=len(shape)) or np.any(idx< -len(shape)):continue
  if idx.ndim==0:
   d=shape[int(idx)];out=batch(0) if d=='N' else init(d)
  else:
   selected=tuple(shape[int(i)] for i in idx);out=vec(selected)
  alias[n.output[0]]=out;drop.add(n.output[0]);counts['gather_replaced']+=1
 if full:
  for k,shape in eligible.items():
   alias[k]=vec(shape);drop.add(k);counts['shape_replaced']+=1
 def resolve(x):return alias.get(x,x)
 kept=[]
 for n in nodes:
  if n.output and n.output[0] in drop:continue
  for i,x in enumerate(n.input):n.input[i]=resolve(x)
  kept.append(n)
 # Reverse prune only now dead Shape/Constant nodes (not other ops).
 live=graph_inputs|graph_outputs
 final=[]
 for n in reversed(kept):
  if n.op_type in ('Shape','Constant') and n.domain in ('','ai.onnx') and not live.intersection(n.output):
   counts['dead_'+n.op_type]+=1;continue
  final.append(n);live.update(n.input)
 kept=prefix+list(reversed(final))
 del g.node[:];g.node.extend(kept);g.initializer.extend(initializers)
 used={x for n in kept for x in n.input}|graph_inputs|graph_outputs
 all_init=[v for v in g.initializer if v.name in used];del g.initializer[:];g.initializer.extend(all_init)
 # Original value_info may mention removed tensors. The graph I/O contract is unchanged.
 del g.value_info[:]
 counts['eligible_shapes']=len(eligible);counts['hoisted_ops']=len(prefix);counts['hoisted_initializers']=len(initializers)
 return dict(counts)

def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('--full',action='store_true');a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN,'unexpected model'
 m=onnx.load(src);before=len(m.graph.node);shapes=concrete_shapes(m);counts=rewrite(m,shapes,a.full);onnx.checker.check_model(m)
 a.out.mkdir();onnx.save(m,a.out/src.name)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'before_nodes':before,'after_nodes':len(m.graph.node),'counts':counts,'sha256':hashlib.sha256((a.out/src.name).read_bytes()).hexdigest(),'bytes':(a.out/src.name).stat().st_size}))
if __name__=='__main__':main()
