"""Lossless ONNX external_data layout. No op or tensor payload is changed.

An external file can avoid protobuf weight copies / permit mapped reads depending
on the runtime. This is native-only and requires preserving the relative path.
It is not quantization or a reduction of actual uncompressed weight bytes.
"""
import argparse,hashlib,json,shutil
from pathlib import Path
import onnx
PIN='738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 src=a.base/'encoder.int8.onnx';assert sha(src)==PIN
 m=onnx.load(src);a.out.mkdir()
 dest=a.out/src.name
 # Save one contiguous local external tensor file; no absolute paths.
 onnx.save_model(m,dest,save_as_external_data=True,all_tensors_to_one_file=True,location='encoder.weights.bin',size_threshold=1024,convert_attribute=False)
 onnx.checker.check_model(str(dest))
 orig=onnx.load(src);back=onnx.load(dest,load_external_data=True)
 for t in back.graph.initializer:
  # ONNX load sets the optional DEFAULT data_location explicitly; normalize only this field.
  if t.data_location==onnx.TensorProto.DEFAULT:t.ClearField('data_location')
 for t in orig.graph.initializer:
  if t.data_location==onnx.TensorProto.DEFAULT:t.ClearField('data_location')
 assert orig.SerializeToString()==back.SerializeToString(),'round-trip graph/tensor bytes differ'
 for f in ('decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):shutil.copyfile(a.base/f,a.out/f)
 print(json.dumps({'identical_loaded_model':True,'nodes':len(back.graph.node),'files':{f.name:{'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(a.out.iterdir())}}))
if __name__=='__main__':main()
