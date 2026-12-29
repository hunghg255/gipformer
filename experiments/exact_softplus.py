#!/usr/bin/env python3
"""Recognize stable softplus pattern by the actual graph, retaining shared nodes."""
import argparse, collections,json,shutil
from pathlib import Path
import numpy as np
import onnx
from onnx import helper,numpy_helper

def rewrite(src,dst):
 m=onnx.load(src);nodes=list(m.graph.node)
 prod={out:i for i,n in enumerate(nodes) for out in n.output};cons=collections.defaultdict(set)
 for i,n in enumerate(nodes):
  for inp in n.input:cons[inp].add(i)
 const={t.name:numpy_helper.to_array(t) for t in m.graph.initializer}
 for n in nodes:
  if n.op_type=='Constant':
   for a in n.attribute:
    if a.name=='value':const[n.output[0]]=numpy_helper.to_array(a.t)
 def value(a,v):return a in const and const[a].size==1 and const[a].item()==v
 def producer(a,op):
  if a not in prod:return None
  n=nodes[prod[a]]
  return n if n.op_type==op else None
 def args(n,v):
  if n is None or len(n.input)!=2:return None
  a,b=n.input
  if value(a,v):return b
  if value(b,v):return a
 def pattern(n):
  if n.op_type!='Add':return None
  for x,y in (n.input,tuple(reversed(n.input))):
   mx=producer(x,'Max');log=producer(y,'Log');z=args(mx,0)
   if z is None or log is None:continue
   add=producer(log.input[0],'Add');e=args(add,1)
   if e is None:continue
   exp=producer(e,'Exp')
   if exp is None:continue
   neg=producer(exp.input[0],'Neg')
   if neg is None:continue
   absn=producer(neg.input[0],'Abs')
   if absn is None:continue
   sub=producer(absn.input[0],'Sub')
   if sub is None or not value(sub.input[0],0) or sub.input[1]!=z:continue
   return z,[mx,log,add,exp,neg,absn,sub]
 changes={};remove=set();out_names={o.name for o in m.graph.output}
 for i,n in enumerate(nodes):
  found=pattern(n)
  if found is None:continue
  z,chain=found;idx={prod[x.output[0]] for x in chain}
  if idx&remove or any(x.output[0] in out_names or not cons[x.output[0]]<=(idx|{i}) for x in chain):continue
  changes[i]=helper.make_node('Softplus',[z],list(n.output),name=n.name+'_exact_softplus')
  remove.update(idx)
 new=[changes.get(i,n) for i,n in enumerate(nodes) if i not in remove]
 if not changes:raise ValueError('No matched pattern')
 del m.graph.node[:];m.graph.node.extend(new);onnx.checker.check_model(m);onnx.save(m,dst)
 return {'patterns':len(changes),'removed_operator_calls':len(remove),'note':'real algebra equality, float implementations may differ'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir()
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps(rewrite(a.base/'encoder.int8.onnx',a.out/'encoder.int8.onnx')))
