"""Remove materialized Expand when every pointwise consumer already broadcasts.

For each valid output index, Expand and multidirectional pointwise broadcasting
read the same source coordinate (0 on dimensions of size 1). The shape of the
consumer must be provably identical before and after, including dynamic N.
No Expand output can be publicly observable or used by nonpointwise ops.
"""
import argparse,collections,hashlib,json,shutil,sys
from pathlib import Path
import onnx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from symbolic_shape_hoist import concrete_shapes
PIN='738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d'
OPS={'Where','Add','Sub','Mul','Div','Equal','Less','LessOrEqual','Greater','GreaterOrEqual','And','Or','Xor','Max','Min'}
def known(s):return s is not None and all(d=='N' or type(d)==int and d>0 for d in s)
def broadcast(ss):
 if not ss or not all(known(s) for s in ss):return None
 rank=max(map(len,ss));result=[1]*rank
 for s in ss:
  for i,d in enumerate((1,)*(rank-len(s))+s):
   if result[i]==1:result[i]=d
   elif d!=1 and d!=result[i]:return None
 return tuple(result)
def rewrite(m,shapes):
 g=m.graph;nodes=list(g.node);init={t.name:tuple(t.dims) for t in g.initializer};s={**init,**shapes};use=collections.defaultdict(list);public={v.name for v in g.output}
 for n in nodes:
  for x in n.input:use[x].append(n)
 drop=set();counts=collections.Counter()
 for n in nodes:
  if n.op_type!='Expand' or n.domain not in ('','ai.onnx') or len(n.input)!=2 or len(n.output)!=1:continue
  old=n.output[0];src=n.input[0]
  if old in public or not use[old] or not known(s.get(src)) or not known(s.get(old)) or broadcast([s[src],s[old]])!=s[old]:continue
  valid=True
  for c in use[old]:
   if c.domain not in ('','ai.onnx') or c.op_type not in OPS or len(c.output)!=1:valid=False;break
   before=broadcast([s.get(x) for x in c.input]);after=broadcast([s.get(src if x==old else x) for x in c.input])
   if before is None or before!=after or before!=s.get(c.output[0]):valid=False;break
  if not valid:continue
  for c in use[old]:
   for i,x in enumerate(c.input):
    if x==old:c.input[i]=src
   counts[c.op_type]+=1
  drop.add(old)
 kept=[n for n in nodes if not (n.op_type=='Expand' and n.output[0] in drop)]
 del g.node[:];g.node.extend(kept)
 used={x for n in kept for x in n.input}|{v.name for v in g.input}|public
 init2=[t for t in g.initializer if t.name in used];del g.initializer[:];g.initializer.extend(init2)
 vi=[v for v in g.value_info if v.name not in drop];del g.value_info[:];g.value_info.extend(vi)
 onnx.checker.check_model(m);return dict(counts)
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args();src=a.base/'encoder.int8.onnx'
 assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src);before=len(m.graph.node);s=concrete_shapes(m);c=rewrite(m,s);assert c
 a.out.mkdir();dest=a.out/src.name;onnx.save(m,dest)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'before':before,'after':len(m.graph.node),'removed_by_consumer':c,'bytes':dest.stat().st_size,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}))
if __name__=='__main__':main()
