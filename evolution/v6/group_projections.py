"""Exact column-wise grouping of quantized projections, with optional bias grouping.

MatMulInteger(qX,[W1 W2],za,zb) = concat(I1,I2) if K and zero points agree.
The int32 accumulator is bounded by K*255*255 <= INT32_MAX.
Preserve cast then (sx*sw) then output multiplication, with per-column sw.
This guarantees real/integer identity, not different ORT kernels' FP bit parity.
"""
import argparse,collections,hashlib,json,shutil
from pathlib import Path
import numpy as np,onnx
from onnx import helper as h,numpy_helper as nh
PIN='738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d'
def group(m,with_bias=False):
 g=m.graph;nodes=list(g.node);initial={t.name:nh.to_array(t) for t in g.initializer};prod={y:(i,n) for i,n in enumerate(nodes) for y in n.output};use=collections.defaultdict(list)
 for i,n in enumerate(nodes):
  for inp in n.input:use[inp].append((i,n))
 outputs={v.name for v in g.output};inputs={v.name for v in g.input}
 def constant(x):return initial.get(x) if x not in inputs else None
 def one(x,op):
  if x in outputs or len(use[x])!=1:return None
  i,n=use[x][0]
  return (i,n) if n.op_type==op and n.domain in ('','ai.onnx') and len(n.output)==1 else None
 groups=collections.defaultdict(list)
 for i,n in enumerate(nodes):
  if n.op_type!='MatMulInteger' or n.domain not in ('','ai.onnx') or len(n.input)!=4 or len(n.output)!=1:continue
  a,w,az,bz=n.input;W,Z=constant(w),constant(bz)
  if W is None or Z is None or W.ndim!=2 or W.dtype not in (np.int8,np.uint8) or Z.shape!=() or Z.dtype!=W.dtype or W.shape[0]*255*255>np.iinfo(np.int32).max:continue
  if a not in prod:continue
  dq_i,dq=prod[a]
  if dq.op_type!='DynamicQuantizeLinear' or len(dq.output)!=3 or list(dq.output)!=[a,dq.output[1],az]:continue
  sx=dq.output[1]
  cc=one(n.output[0],'Cast')
  if cc is None:continue
  ci,c=cc
  if {x.name:h.get_attribute_value(x) for x in c.attribute}!={'to':onnx.TensorProto.FLOAT}:continue
  mm=one(c.output[0],'Mul')
  if mm is None:continue
  mi,mul=mm
  if len(mul.input)!=2 or mul.input[0]!=c.output[0] or mul.input[1] not in prod:continue
  si,scale=prod[mul.input[1]]
  if scale.op_type!='Mul' or scale.domain not in ('','ai.onnx') or len(scale.input)!=2 or scale.input[0]!=sx or scale.output[0] in outputs or len(use[scale.output[0]])!=1:continue
  S=constant(scale.input[1])
  if S is None or S.shape!=() or S.dtype!=np.float32 or not np.isfinite(S) or S<=0:continue
  final=mul.output[0];skip={i,ci,mi,si};removed=[n.output[0],c.output[0],scale.output[0]]
  B=None
  if with_bias:
   bb=one(final,'Add')
   if bb is None:continue
   bi,b=bb
   if b.input[1]!=final:continue
   B=constant(b.input[0])
   if B is None or B.shape!=(W.shape[1],) or B.dtype!=np.float32:continue
   removed.append(final);final=b.output[0];skip.add(bi)
  groups[(a,az,sx,W.shape[0],W.dtype.str,Z.tobytes())].append(dict(i=i,skip=skip,removed=removed,w=W,z=bz,s=S,b=B,out=final))
 start={};skip=set();removed=set();count=0
 for key,rs in groups.items():
  if len(rs)<2:continue
  # All inputs available at first original MatMul: activation and scales are
  # from one DQL; other operands are immutable initializers.
  i=min(r['i'] for r in rs)
  if any(r['skip']&skip for r in rs):raise AssertionError('overlap')
  prefix=f'v6_joint_{count}_';assert not any(x.startswith(prefix) for x in (*prod,*initial,*inputs,*outputs))
  a,az,sx,_,_,_=key
  W=np.concatenate([r['w'] for r in rs],axis=1)
  S=np.concatenate([np.full(r['w'].shape[1],r['s'],dtype=np.float32) for r in rs])
  sizes=np.array([r['w'].shape[1] for r in rs],dtype=np.int64)
  for suffix,arr in [('w',W),('s',S),('sizes',sizes)]:g.initializer.append(nh.from_array(arr,name=prefix+suffix))
  ops=[h.make_node('MatMulInteger',[a,prefix+'w',az,rs[0]['z']],[prefix+'i'],name=prefix+'matmul'),
       h.make_node('Cast',[prefix+'i'],[prefix+'f'],to=onnx.TensorProto.FLOAT,name=prefix+'cast'),
       h.make_node('Mul',[sx,prefix+'s'],[prefix+'scale'],name=prefix+'scale_mul'),
       h.make_node('Mul',[prefix+'f',prefix+'scale'],[prefix+'y'],name=prefix+'output_mul')]
  y=prefix+'y'
  if with_bias:
   g.initializer.append(nh.from_array(np.concatenate([r['b'] for r in rs]),name=prefix+'bias'))
   ops.append(h.make_node('Add',[prefix+'bias',y],[prefix+'yb'],name=prefix+'add'));y=prefix+'yb'
  ops.append(h.make_node('Split',[y,prefix+'sizes'],[r['out'] for r in rs],axis=-1,name=prefix+'split'))
  start[i]=ops;count+=1
  for r in rs:skip.update(r['skip']);removed.update(r['removed'])
 kept=[]
 for i,n in enumerate(nodes):
  if i in start:kept.extend(start[i])
  if i not in skip:kept.append(n)
 del g.node[:];g.node.extend(kept)
 used={x for n in kept for x in n.input}|inputs|outputs
 init=[t for t in g.initializer if t.name in used];del g.initializer[:];g.initializer.extend(init)
 vi=[v for v in g.value_info if v.name not in removed];del g.value_info[:];g.value_info.extend(vi)
 onnx.checker.check_model(m)
 return {'groups':count,'removed_nodes':len(skip),'inserted_nodes':sum(map(len,start.values())),'with_bias':with_bias}
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('--bias',action='store_true');a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src);before=len(m.graph.node);stats=group(m,a.bias);assert stats['groups']>0
 a.out.mkdir();onnx.save(m,a.out/src.name)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'before':before,'after':len(m.graph.node),**stats,'sha256':hashlib.sha256((a.out/src.name).read_bytes()).hexdigest(),'bytes':(a.out/src.name).stat().st_size}))
if __name__=='__main__':main()
