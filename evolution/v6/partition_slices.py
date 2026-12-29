"""Replace contiguous, disjoint full-axis Slice partitions with one Split."""
import argparse,collections,hashlib,json,shutil,sys
from pathlib import Path
import numpy as np,onnx
from onnx import helper as h,numpy_helper as nh
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from symbolic_shape_hoist import concrete_shapes
PIN='738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d'
def rewrite(m,shapes):
 assert any(x.domain in ('','ai.onnx') and x.version>=13 for x in m.opset_import)
 g=m.graph;nodes=list(g.node);init={t.name:nh.to_array(t) for t in g.initializer if t.name not in {v.name for v in g.input}};groups=collections.defaultdict(list)
 for i,n in enumerate(nodes):
  if n.op_type!='Slice' or n.domain not in ('','ai.onnx') or len(n.input)!=5 or len(n.output)!=1:continue
  x=n.input[0];sh=shapes.get(x)
  if not sh or not all(t in init and init[t].shape==(1,) and init[t].dtype in (np.int64,np.int32) for t in n.input[1:]):continue
  lo,hi,axis,step=[int(init[t][0]) for t in n.input[1:]]
  if step!=1 or not -len(sh)<=axis<len(sh):continue
  axis%=len(sh);d=sh[axis]
  if type(d)!=int or d<1:continue
  lo,hi,_=slice(lo,hi,1).indices(d)
  if hi>lo:groups[(x,axis,d)].append((lo,hi,i,n))
 skip=set();starts={};reserved={x for n in nodes for x in [*n.input,*n.output]}|set(init)|{v.name for v in g.input}|{v.name for v in g.output}
 for (x,axis,d),rs in groups.items():
  rr=sorted(rs,key=lambda r:(r[0],r[1],r[2]))
  if len(rr)<2 or rr[0][0]!=0 or rr[-1][1]!=d or any(a[1]!=b[0] for a,b in zip(rr,rr[1:])):continue
  idx=min(r[2] for r in rr);prefix=f'v6_partition_{len(starts)}';assert prefix not in reserved
  g.initializer.append(nh.from_array(np.array([r[1]-r[0] for r in rr],np.int64),name=prefix))
  starts[idx]=h.make_node('Split',[x,prefix],[r[3].output[0] for r in rr],axis=axis,name=prefix+'_split')
  skip.update(r[2] for r in rr)
 kept=[]
 for i,n in enumerate(nodes):
  if i in starts:kept.append(starts[i])
  if i not in skip:kept.append(n)
 del g.node[:];g.node.extend(kept)
 used={x for n in kept for x in n.input}|{v.name for v in g.input}|{v.name for v in g.output}
 kept_init=[t for t in g.initializer if t.name in used];del g.initializer[:];g.initializer.extend(kept_init)
 onnx.checker.check_model(m)
 return {'groups':len(starts),'slices_replaced':len(skip),'net_nodes_removed':len(skip)-len(starts)}
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args();src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src);before=len(m.graph.node);counts=rewrite(m,concrete_shapes(m));assert counts['groups']
 a.out.mkdir();dest=a.out/src.name;onnx.save(m,dest)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'before':before,'after':len(m.graph.node),'counts':counts,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}))
if __name__=='__main__':main()
