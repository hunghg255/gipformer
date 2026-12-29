import collections,json,time
import numpy as np, onnx,onnxruntime as ort
from pathlib import Path
src=Path('model/encoder.int8.onnx')
model=onnx.load(src)
print('nodes',len(model.graph.node),'initializers',len(model.graph.initializer),'ops',collections.Counter(n.op_type for n in model.graph.node).most_common(20))
o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1;o.enable_profiling=True;o.profile_file_prefix='enc_profile';o.optimized_model_filepath='optimized-profile.onnx'
s=ort.InferenceSession(str(src),sess_options=o,providers=['CPUExecutionProvider'])
ins=s.get_inputs();rng=np.random.default_rng(433)
state={x.name:np.zeros([1 if isinstance(d,str) else d for d in x.shape],dtype=np.int64 if x.type=='tensor(int64)' else np.float32) for x in ins[1:]}
for step in range(21):
 x=rng.normal(-4,1,(1,77,80)).astype('float32');out=s.run(None,{'x':x,**state});state={i.name:y for i,y in zip(ins[1:],out[1:])}
profile=s.end_profiling();ev=json.load(open(profile));tot=collections.Counter();counts=collections.Counter()
for e in ev:
 if e.get('cat')=='Node' and e.get('name','').endswith('_kernel_time'):
  op=e['args'].get('op_name');tot[op]+=e.get('dur',0);counts[op]+=1
print('CPU op sums us and calls:',[(k,v,counts[k]) for k,v in tot.most_common(20)])
print('total us',sum(tot.values()))
