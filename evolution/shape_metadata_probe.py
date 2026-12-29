"""Third-generation probe: preserve valid original intermediate ValueInfo.
Also supports metadata-only negative control. Reuses pinned shape rewrite; native
and browser evaluators must re-check outputs. Changes in deployment runtime are separate."""
import argparse,hashlib,json,shutil
from pathlib import Path
import onnx
from symbolic_shape_hoist import PIN,concrete_shapes,rewrite

def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('--metadata-only-strip',action='store_true');a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src)
 if a.metadata_only_strip:
  del m.graph.value_info[:];counts={'metadata_only':True}
 else:
  hints=list(m.graph.value_info);shapes=concrete_shapes(m);counts=rewrite(m,shapes,False)
  # None of the retained node outputs or tensors changed shape or dtype.
  names={o for n in m.graph.node for o in n.output}|{v.name for v in m.graph.input}|{v.name for v in m.graph.output}|{v.name for v in m.graph.initializer}
  retained=[v for v in hints if v.name in names];m.graph.value_info.extend(retained);counts['hints_restored']=len(retained)
 onnx.checker.check_model(m);a.out.mkdir();onnx.save(m,a.out/src.name)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'counts':counts,'nodes':len(m.graph.node),'bytes':(a.out/src.name).stat().st_size,'sha256':hashlib.sha256((a.out/src.name).read_bytes()).hexdigest()}))
if __name__=='__main__':main()
