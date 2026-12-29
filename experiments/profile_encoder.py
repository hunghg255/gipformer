#!/usr/bin/env python3
"""ORT encoding profile on real bundled audio through separate Kaldi frontend.
Not a claim of exact sherpa frontend parity: use benchmark_symbolic for actual entry point."""
import argparse,collections,json,tempfile,time
from pathlib import Path
import numpy as np
import soundfile as sf
import kaldi_native_fbank as k
import onnxruntime as ort

def features(path):
    s,sr=sf.read(path,dtype='float32')
    if s.ndim>1:s=s.mean(axis=1)
    o=k.FbankOptions()
    o.mel_opts.num_bins=80
    o.frame_opts.dither=0
    o.frame_opts.snip_edges=False
    o.frame_opts.samp_freq=sr
    f=k.OnlineFbank(o)
    f.accept_waveform(sr,s.tolist());f.input_finished()
    return np.array([f.get_frame(i) for i in range(f.num_frames_ready)],np.float32)[None,:,:]

def main():
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('--candidate',type=Path);p.add_argument('--json',type=Path,required=True);a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    inputs=[features(x) for x in sorted((root/'data').glob('*.wav'))]
    result={}
    outputs={}
    with tempfile.TemporaryDirectory() as d:
      for label,model in [('base',a.base),('candidate',a.candidate)]:
        if model is None:continue
        opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
        opt.enable_profiling=True;opt.profile_file_prefix=str(Path(d)/label)
        sess=ort.InferenceSession(str(model/'encoder.int8.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
        sess.run(None,{'x':inputs[0],'x_lens':np.array([inputs[0].shape[1]],np.int64)})
        outputs[label]=[]
        for x in inputs:
            outputs[label].append(sess.run(None,{'x':x,'x_lens':np.array([x.shape[1]],np.int64)}))
        profile=json.loads(Path(sess.end_profiling()).read_text())
        sums=collections.Counter();count=collections.Counter()
        for x in profile:
          if x.get('cat')=='Node' and 'dur' in x:
            op=x.get('args',{}).get('op_name','unknown');sums[op]+=x['dur'];count[op]+=1
        result[label]={'profile_op_us':dict(sums),'profile_counts':dict(count),'op_total_us':sum(sums.values())}
    if 'candidate' in outputs:
        result['agreement']={'all_exact':all(np.array_equal(b,c) for bs,cs in zip(outputs['base'],outputs['candidate']) for b,c in zip(bs,cs)), 'max_absolute_error':max(float(np.max(np.abs(b.astype(float)-c.astype(float)))) for bs,cs in zip(outputs['base'],outputs['candidate']) for b,c in zip(bs,cs))}
    a.json.write_text(json.dumps(result,indent=2));print(json.dumps({k:(v if k=='agreement' else {'top':sorted(v['profile_op_us'].items(),key=lambda p:p[1],reverse=True)[:8]}) for k,v in result.items()}))
if __name__=='__main__':main()
