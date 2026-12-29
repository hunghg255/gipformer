"""Verify every output and recurrent cache through consecutive causal encoder chunks."""
import argparse,json
from pathlib import Path
import numpy as np, onnxruntime as ort
def session(p):
    o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1
    return ort.InferenceSession(str(p),sess_options=o,providers=['CPUExecutionProvider'])
def main():
    p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    A,B=session(a.baseline/'encoder.int8.onnx'),session(a.candidate/'encoder.int8.onnx')
    ins=A.get_inputs();outs=A.get_outputs();assert [x.name for x in ins]==[x.name for x in B.get_inputs()];assert [x.name for x in outs]==[x.name for x in B.get_outputs()]
    assert len(ins)==len(outs);assert all(y.name=='new_'+x.name for x,y in zip(ins[1:],outs[1:]))
    rng=np.random.default_rng(9211);cases=[];arrays=0;elements=0;bad=0
    for batch in (1,2):
      for scale in (0.0,0.2,1.0,4.0):
        astate={x.name:np.zeros([batch if isinstance(d,str) else d for d in x.shape],dtype=np.int64 if x.type=='tensor(int64)' else np.float32) for x in ins[1:]}
        bstate={k:v.copy() for k,v in astate.items()}
        for step in range(8):
          features=(rng.normal(-4,scale,(batch,77,80))).astype(np.float32);aout=A.run(None,{'x':features,**astate});bout=B.run(None,{'x':features,**bstate})
          delta=max(float(np.max(np.abs(x-y))) if x.size else 0 for x,y in zip(aout,bout));same=all(x.shape==y.shape and x.dtype==y.dtype and np.array_equal(x.view(np.uint8),y.view(np.uint8)) for x,y in zip(aout,bout));arrays+=len(aout);elements+=sum(x.size for x in aout);bad+=not same
          cases.append({'batch':batch,'scale':scale,'step':step,'all_outputs_bit_identical':same,'max_abs_diff':delta})
          astate={x.name:y for x,y in zip(ins[1:],aout[1:])};bstate={x.name:y for x,y in zip(ins[1:],bout[1:])}
    result={'chunks':len(cases),'output_arrays':arrays,'elements':elements,'different_chunks':bad,'max_abs_diff':max(q['max_abs_diff'] for q in cases),'batches':[1,2],'synthetic_features':True,'cases':cases}
    a.out.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='cases'}));assert not bad
if __name__=='__main__':main()
