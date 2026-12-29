"""Frozen evaluator: native one-thread streaming, clip and continuous checks."""
import argparse,hashlib,json,math,resource,time,unicodedata
from pathlib import Path
import numpy as np
import sherpa_onnx,soundfile as sf

def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def words(t):return ''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in unicodedata.normalize('NFC',t.casefold())).split()
def dist(a,b):
 d=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  v=[i]
  for j,y in enumerate(b,1):v.append(min(d[j]+1,v[-1]+1,d[j-1]+(x!=y)))
  d=v
 return d[-1]
def q(values,p):
 v=sorted(values);return v[max(0,math.ceil(len(v)*p)-1)]
def measure(rec,x,sr=8000):
 s=rec.create_stream();step=sr//10;last='';sent=[];trace=[];ends=[];calls=0;chunks=[];first=None
 def drain():
  nonlocal calls
  while rec.is_ready(s):rec.decode_stream(s);calls+=1
  return rec.get_result(s).strip()
 t=time.perf_counter();cpu=time.process_time()
 for start in range(0,len(x),step):
  c=time.perf_counter()
  s.accept_waveform(sr,x[start:start+step]);partial=drain()
  if rec.is_endpoint(s):
   ends.append((min(start+step,len(x)),partial))
   if partial:sent.append(partial)
   rec.reset(s);partial=''
  current=' '.join(sent+[partial]).strip()
  if current!=last:
   last=current;trace.append((start,current))
   if current and first is None:first=min(start+step,len(x))/sr
  chunks.append((time.perf_counter()-c)*1000)
 stop=time.perf_counter()
 s.accept_waveform(sr,np.zeros(sr,dtype=np.float32));s.input_finished();partial=drain()
 if partial:sent.append(partial)
 tail=(time.perf_counter()-stop)*1000
 return dict(text=' '.join(sent),trace=digest(trace),ends=digest(ends),endpoint_count=len(ends),first=first,calls=calls,changes=len(trace),
             wall=time.perf_counter()-t,cpu=time.process_time()-cpu,tail_ms=tail,chunks_ms=chunks)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--continuous',action='store_true');p.add_argument('--limit',type=int);a=p.parse_args()
 rows=[json.loads(l) for l in (a.input/'manifest.jsonl').read_text().splitlines()]
 if a.limit:rows=rows[:a.limit]
 t=time.perf_counter();rec=sherpa_onnx.OnlineRecognizer.from_transducer(encoder=str(a.model/'encoder.int8.onnx'),decoder=str(a.model/'decoder.int8.onnx'),joiner=str(a.model/'joiner.int8.onnx'),tokens=str(a.model/'tokens.txt'),num_threads=1,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',enable_endpoint_detection=True)
 load=time.perf_counter()-t
 def audio(row):
  x,sr=sf.read(a.input/row['file'],dtype='float32');assert sr==8000 and x.ndim==1
  return x
 measure(rec,audio(rows[0]))
 accum=[];seconds=0;we=wn=ce=cn=0;quality=[]
 for r in rows:
  x=audio(r);m=measure(rec,x);seconds+=len(x)/8000;accum.append(m)
  ref,hyp=words(r['text']),words(m['text']);we+=dist(ref,hyp);wn+=len(ref)
  chars,hychars=''.join(ref),''.join(hyp);ce+=dist(chars,hychars);cn+=len(chars)
  quality.append([digest(m['text']),m['trace'],m['ends'],m['first'],m['calls'],m['changes'],m['endpoint_count']])
 # Continuous check intentionally excludes reference score: segmentation can change.
 continuity=None
 if a.continuous:
  parts=[]
  for i,r in enumerate(rows):
   parts.extend([audio(r),np.zeros(int([.3,1.4,2.8][i%3]*8000),dtype=np.float32)])
  x=np.concatenate(parts);m=measure(rec,x)
  continuity={'audio_seconds':len(x)/8000,'quality_sha256':digest([m['text'],m['trace'],m['ends'],m['first'],m['calls'],m['changes'],m['endpoint_count']]),'endpoint_count':m['endpoint_count'],'decode_calls':m['calls'],'decode_seconds':m['wall'],'tail_ms':m['tail_ms'],'chunk_p95_ms':q(m['chunks_ms'],.95),'chunk_p99_ms':q(m['chunks_ms'],.99)}
 wall=[m['wall'] for m in accum];chunks=[v for m in accum for v in m['chunks_ms']];tail=[m['tail_ms'] for m in accum]
 out={'clips':len(rows),'groups':len({r['speaker'] for r in rows}),'audio_seconds':seconds,'word_errors':we,'reference_words':wn,'char_errors':ce,'reference_chars':cn,'wer_pp':100*we/wn,'cer_pp':100*ce/cn,'raw_trace_sha256':digest(quality),
      'decode_seconds':sum(wall),'cpu_seconds':sum(m['cpu'] for m in accum),'rtf':sum(wall)/seconds,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'load_seconds':load,'p50_ms':1000*q(wall,.5),'p95_ms':1000*q(wall,.95),'p99_ms':1000*q(wall,.99),'chunk_p95_ms':q(chunks,.95),'chunk_p99_ms':q(chunks,.99),'tail_p95_ms':q(tail,.95),'continuity':continuity,'decode_calls':sum(m['calls'] for m in accum),'endpoints':sum(m['endpoint_count'] for m in accum)}
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
