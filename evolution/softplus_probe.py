"""Exploratory real-arithmetic identity: overflow-guarded log(1+exp(z)).
This is not a bitwise-preserving transformation, and must never be promoted
when recurrent state diverges or any quality/performance gate fails.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
PIN='77f296c1b90146325aa00184898945d67d6482c16d58ceca8f63b9df706607e9'

def rewrite(m):
 g=m.graph;nodes=list(g.node);p={o:n for n in nodes for o in n.output};outputs={v.name for v in g.output}
 def op(x,k):
  n=p.get(x);return n if n is not None and n.op_type==k and n.domain in ('','ai.onnx') else None
 def scalar(x):
  n=op(x,'Constant')
  if n is None or len(n.attribute)!=1 or n.attribute[0].name!='value':return None
  a=numpy_helper.to_array(n.attribute[0].t)
  return float(a.item()) if a.size==1 and a.dtype==np.float32 else None
 def one_of(inputs,func):
  a,b=inputs
  return b if func(a) else a if func(b) else None
 changes={}
 for n in nodes:
  if n.op_type!='Where' or n.domain not in ('','ai.onnx') or len(n.input)!=3:continue
  cond,z,v=n.input;eq=op(cond,'Equal');cast=op(v,'Cast')
  if eq is None or cast is None or len(cast.input)!=1 or [(a.name,a.i) for a in cast.attribute]!=[('to',onnx.TensorProto.FLOAT)]:continue
  if one_of(eq.input,lambda x:scalar(x)==float('inf'))!=v:continue
  log=op(cast.input[0],'Log')
  if log is None:continue
  add=op(log.input[0],'Add')
  if add is None:continue
  e=one_of(add.input,lambda x:scalar(x)==1.0);exp=op(e,'Exp')
  if exp is None or len(exp.input)!=1 or exp.input[0]!=z:continue
  changes[n.output[0]]=helper.make_node('Softplus',[z],list(n.output),name=n.name+'_research_softplus')
 new=[changes.get(n.output[0],n) if n.output else n for n in nodes]
 # prune only dead pure nodes related to the replaced expression
 live=set(outputs)|{v.name for v in g.input};kept=[]
 for n in reversed(new):
  if n.op_type in ('Constant','Equal','Cast','Log','Add','Exp') and n.domain in ('','ai.onnx') and not live.intersection(n.output):continue
  kept.append(n);live.update(n.input)
 del g.node[:];g.node.extend(reversed(kept));del g.value_info[:]
 return len(changes)

def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src);n=rewrite(m);assert n>0;onnx.checker.check_model(m);a.out.mkdir();onnx.save(m,a.out/src.name)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'softplus_replacements':n,'after_nodes':len(m.graph.node),'bytes':(a.out/src.name).stat().st_size,'sha256':hashlib.sha256((a.out/src.name).read_bytes()).hexdigest()}))
if __name__=='__main__':main()
