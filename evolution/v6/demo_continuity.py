"""16 kHz native replay diagnostic using repo public samples, not a holdout.
Preserves recognizer across repeated fresh streams; one long stream includes
endpoint resets, variable gain, silence and late speech. No labels, only parity.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,sherpa_onnx,soundfile as sf
from measure import measure,digest
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--demo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 rec=sherpa_onnx.OnlineRecognizer.from_transducer(encoder=str(a.model/'encoder.int8.onnx'),decoder=str(a.model/'decoder.int8.onnx'),joiner=str(a.model/'joiner.int8.onnx'),tokens=str(a.model/'tokens.txt'),num_threads=1,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',enable_endpoint_detection=True)
 paths=[a.demo/f'audio{i}.wav' for i in range(1,19)];clips=[]
 for f in paths:
  x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1;clips.append(x)
 measure(rec,clips[0],16000)
 parts=[np.zeros(16000,dtype=np.float32)]
 for i,x in enumerate(clips*2):
  parts.extend([x*(1 if i<18 else .25),np.zeros(round([.3,1.4,2.8][i%3]*16000),dtype=np.float32)])
 parts.extend([np.zeros(32000,dtype=np.float32),clips[-1]])
 continuous=np.concatenate(parts);m=measure(rec,continuous,16000)
 restarts=[measure(rec,x[:round(16000*([.2,.4,1.,2.][i%4]))],16000) for i,x in enumerate(clips[:12])]
 late=measure(rec,clips[-1],16000)
 def key(v):return [digest(v['text']),v['trace'],v['ends'],v['first'],v['calls'],v['changes'],v['endpoint_count']]
 out={'sample_rate':16000,'seconds':len(continuous)/16000,'public_demo_hashes':[hashlib.sha256(f.read_bytes()).hexdigest() for f in paths],
      'continuous_sha256':digest(key(m)),'restart_sha256':digest([key(v) for v in restarts]),'isolated_late_sha256':digest(key(late)),'isolated_late_nonempty':bool(late['text']),'continuous_text_nonempty':bool(m['text']),'endpoint_count':m['endpoint_count'],'decode_calls':m['calls'],'partial_changes':m['changes'],'wall_seconds':m['wall'],'tail_ms':m['tail_ms'],'restart_count':len(restarts)}
 a.out.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='public_demo_hashes'}),flush=True)
if __name__=='__main__':main()
