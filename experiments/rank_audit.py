#!/usr/bin/env python3
"""Representative rank/weight-error calculation on original quantized encoder."""
import argparse,json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from threadpoolctl import threadpool_limits

def audit(path):
 m=onnx.load(path);init={t.name:numpy_helper.to_array(t) for t in m.graph.initializer}
 seen=set();rows=[]
 for n in m.graph.node:
  if n.op_type!='MatMulInteger' or n.input[1] not in init:continue
  w=init[n.input[1]]
  if w.ndim!=2:continue
  shape=tuple(w.shape)
  if shape in seen or min(shape)<192:continue
  seen.add(shape); k,h=shape
  w=w.astype(np.float64)-init[n.input[3]]
  with threadpool_limits(limits=2):s=np.linalg.svd(w,compute_uv=False)
  p=s*s;total=p.sum(); choices=[]
  for r in (min(shape)//2,int(min(shape)*.75)):
   choices.append(dict(rank=r,params_ratio=(k+h)*r/(k*h),relative_frobenius_error=float(np.sqrt(p[r:].sum()/total))))
  rows.append(dict(name=n.name,shape=shape,numeric_rank=int(np.sum(s>1e-10*s[0])),choices=choices))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('encoder',type=Path);p.add_argument('--json',type=Path,required=True);a=p.parse_args()
 a.json.write_text(json.dumps(audit(a.encoder),indent=2))
