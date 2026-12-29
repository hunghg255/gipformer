"""Actual ORT native CPU optimized-node histogram; synthetic profiling only."""
import argparse,collections,json
from pathlib import Path
import numpy as np,onnx,onnxruntime as ort
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=False)
 src=a.model/'encoder.int8.onnx';opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1;opt.enable_profiling=True;opt.profile_file_prefix=str(a.work/'profile');opt.optimized_model_filepath=str(a.work/'optimized.onnx')
 s=ort.InferenceSession(str(src),opt,providers=['CPUExecutionProvider']);ins=s.get_inputs();rng=np.random.default_rng(433)
 state={i.name:np.zeros([1 if isinstance(d,str) else d for d in i.shape],np.int64 if i.type=='tensor(int64)' else np.float32) for i in ins[1:]}
 for _ in range(21):
  x=rng.normal(-4,1,(1,77,80)).astype(np.float32);out=s.run(None,dict(x=x,**state));state=dict(zip([i.name for i in ins[1:]],out[1:]))
 f=Path(s.end_profiling());optimized=onnx.load(a.work/'optimized.onnx');nodes=collections.Counter(n.op_type for n in optimized.graph.node)
 sums=collections.Counter();counts=collections.Counter()
 for e in json.loads(f.read_text()):
  if e.get('cat')=='Node' and e.get('name','').endswith('_kernel_time'):
   k=e['args']['op_name'];sums[k]+=e['dur'];counts[k]+=1
 result={'optimized_nodes':len(optimized.graph.node),'node_histogram':dict(nodes),'synthetic_chunks':21,'total_profiled_kernel_us':sum(sums.values()),'ops':[{'op':k,'total_us':v,'calls':counts[k]} for k,v in sums.most_common()],'scope':'instrumented synthetic profile, not end-to-end timing gate'}
 a.out.write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['optimized_nodes','total_profiled_kernel_us']}),flush=True)
if __name__=='__main__':main()
