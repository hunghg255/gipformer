"""Specialize N=1 for explicitly single-stream native deployments only.
Keep dynamic V5 for all other batching. Do not restore dynamic IO after folding.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import onnx,onnxruntime as ort
PIN='738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d'
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert hashlib.sha256(src.read_bytes()).hexdigest()==PIN
 m=onnx.load(src);before=len(m.graph.node);count=0
 for v in [*m.graph.input,*m.graph.output,*m.graph.value_info]:
  for d in v.type.tensor_type.shape.dim:
   if d.HasField('dim_param') and d.dim_param=='N':d.ClearField('dim_param');d.dim_value=1;count+=1
 a.out.mkdir();tmp=a.out/'specialized-pre.onnx';onnx.save(m,tmp)
 dest=a.out/src.name;opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC;opt.optimized_model_filepath=str(dest)
 s=ort.InferenceSession(str(tmp),sess_options=opt,providers=['CPUExecutionProvider']);del s;tmp.unlink()
 b=onnx.load(dest);assert set(n.domain for n in b.graph.node)<= {'','ai.onnx'}
 assert [v.SerializeToString() for v in m.graph.input]==[v.SerializeToString() for v in b.graph.input]
 for v in b.graph.input:
  assert not any(d.dim_param=='N' for d in v.type.tensor_type.shape.dim)
 assert {p.key:p.value for p in m.metadata_props}=={p.key:p.value for p in b.metadata_props}
 del b.opset_import[:];b.opset_import.extend(m.opset_import);onnx.checker.check_model(b);onnx.save(b,dest)
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'before':before,'after':len(b.graph.node),'fixed_dimensions':count,'single_stream_only':True,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'bytes':dest.stat().st_size}))
if __name__=='__main__':main()
