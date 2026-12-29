"""Fixed-N characterization: exact batch 1, deliberate batch-2 rejection."""
import argparse,json
from pathlib import Path
import numpy as np,onnxruntime as ort
def session(p):
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
 return ort.InferenceSession(str(p/'encoder.int8.onnx'),o,providers=['CPUExecutionProvider'])
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 A,B=session(a.base),session(a.candidate);ins=A.get_inputs();rng=np.random.default_rng(9211);bad=0;n=0;elements=0
 def state(batch):
  return {i.name:np.zeros([batch if isinstance(d,str) else d for d in i.shape],np.int64 if i.type=='tensor(int64)' else np.float32) for i in ins[1:]}
 for scale in (0.,.2,1.,4.):
  states=[state(1),state(1)]
  for _ in range(8):
   x=rng.normal(-4,scale,(1,77,80)).astype(np.float32)
   outs=[m.run(None,dict(x=x,**s)) for m,s in zip([A,B],states)]
   bad+=not all(np.array_equal(x.view(np.uint8),y.view(np.uint8)) for x,y in zip(*outs));n+=len(outs[0]);elements+=sum(v.size for v in outs[0])
   states=[dict(zip([i.name for i in ins[1:]],o[1:])) for o in outs]
 try:B.run(None,dict(x=np.zeros((2,77,80),np.float32),**state(2)));reject=False
 except ort.capi.onnxruntime_pybind11_state.InvalidArgument:reject=True
 d=dict(batch_1_chunks=32,different_chunks=bad,outputs=n,elements=elements,batch_2_rejected=reject);a.out.write_text(json.dumps(d));print(d);assert bad==0 and reject
if __name__=='__main__':main()
