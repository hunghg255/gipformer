"""Hoist remaining shape vectors from V5; reuse proof and constraints of V5 pass."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
import onnx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import symbolic_shape_hoist as v5
from portable_basic_fold import export
PIN='738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d'
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);p.add_argument('--fold',action='store_true');a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src);before=len(m.graph.node);s=v5.concrete_shapes(m);v5.PREFIX='v6_shape_';counts=v5.rewrite(m,s,full=True)
 onnx.checker.check_model(m);a.out.mkdir();dest=a.out/src.name
 if a.fold:
  tmp=a.out/'pre-fold.onnx';onnx.save(m,tmp);stats=export(tmp,dest);tmp.unlink()
 else:onnx.save(m,dest);stats={}
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'before':before,'after_before_fold':len(m.graph.node),'counts':counts,'fold':stats,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}))
if __name__=='__main__':main()
