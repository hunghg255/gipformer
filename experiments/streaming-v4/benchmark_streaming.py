"""CPU streaming RNN-T benchmark. Aggregate only; no reference or hypothesis in output."""
import argparse,collections,hashlib,json,math,resource,time,unicodedata,re
from pathlib import Path
import numpy as np,soundfile as sf,sherpa_onnx
def words(t):
 t=unicodedata.normalize('NFC',t.casefold());return ''.join(' ' if unicodedata.category(c)[0] in 'PS' else c for c in t).split()
def distance(a,b):
 d=list(range(len(b)+1))
 for i,x in enumerate(a,1):
  n=[i]
  for j,y in enumerate(b,1):n.append(min(d[j]+1,n[-1]+1,d[j-1]+(x!=y)))
  d=n
 return d[-1]
CUES={'negation':r'(?<!\w)(?:không|chưa|ngừng|ngưng|âm tính|dương tính)(?!\w)','numeric_literal':r'(?<!\d)\d+(?:[.,]\d+)?(?:\s*(?:mg|mcg|µg|μg|ml|mmhg|%))?(?!\d)','unit':r'(?<!\w)(?:mg|mcg|µg|μg|ml|miligam|microgam|mililit|gam|đơn vị|phần trăm)(?!\w)','spoken_numeric_cues':r'(?<!\w)(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mươi|trăm|nghìn|ngàn|phẩy|chấm)(?!\w)','laterality':r'(?<!\w)(?:bên trái|bên phải|trái|phải)(?!\w)'}
def cues(t):return {k:collections.Counter(re.sub(r'\s+',' ',m.group()).strip() for m in re.finditer(p,unicodedata.normalize('NFC',t.casefold()),re.I)) for k,p in CUES.items()}
def quantile(v,q):return sorted(v)[min(len(v)-1,max(0,math.ceil(q*len(v))-1))] if v else None
def infer(rec,x,sr,chunk=.1):
 s=rec.create_stream();step=round(sr*chunk);sentences=[];last='';first=None;changes=0;total_cpu=0.;decode_calls=0;trace=hashlib.sha256()
 def drain():
  nonlocal decode_calls
  while rec.is_ready(s):rec.decode_stream(s);decode_calls+=1
  return rec.get_result(s).strip()
 t=time.perf_counter();cpu=time.process_time()
 for start in range(0,len(x),step):
  s.accept_waveform(sr,x[start:start+step]);partial=drain()
  if rec.is_endpoint(s):
   if partial:sentences.append(partial)
   rec.reset(s);partial=''
  current=' '.join(sentences+[partial]).strip()
  if current!=last:
   last=current;changes+=1;trace.update((str(start)+':'+current+'\0').encode())
   if current and first is None:first=min(start+step,len(x))/sr
 s.accept_waveform(sr,np.zeros(sr,dtype=np.float32));s.input_finished();partial=drain()
 if partial:sentences.append(partial)
 text=' '.join(sentences)
 return text,time.perf_counter()-t,time.process_time()-cpu,first,changes,decode_calls,trace.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--chunk-ms',type=int,default=100);p.add_argument('--threads',type=int,default=1);p.add_argument('--limit',type=int);a=p.parse_args()
 labeled=(a.input/'manifest.jsonl').exists()
 rows=[json.loads(l) for l in (a.input/'manifest.jsonl').read_text().splitlines()] if labeled else [{'file':x.name} for x in sorted(a.input.glob('*.wav'))]
 if a.limit:rows=rows[:a.limit]
 t0=time.perf_counter();rec=sherpa_onnx.OnlineRecognizer.from_transducer(encoder=str(a.model/'encoder.int8.onnx'),decoder=str(a.model/'decoder.int8.onnx'),joiner=str(a.model/'joiner.int8.onnx'),tokens=str(a.model/'tokens.txt'),num_threads=a.threads,sample_rate=16000,feature_dim=80,decoding_method='greedy_search',enable_endpoint_detection=True)
 load=time.perf_counter()-t0
 x,sr=sf.read(a.input/rows[0]['file'],dtype='float32');infer(rec,x,sr,a.chunk_ms/1000)
 dur=0;lat=[];cpus=[];firsts=[];we=wn=ce=cn=changes=calls=0;dig=hashlib.sha256();partialdig=hashlib.sha256();cue_tot=collections.defaultdict(collections.Counter)
 for row in rows:
  x,sr=sf.read(a.input/row['file'],dtype='float32');x=x.mean(axis=1) if x.ndim==2 else x
  text,wall,cpu,first,n,c,trace=infer(rec,x,sr,a.chunk_ms/1000);dur+=len(x)/sr;lat.append(wall);cpus.append(cpu);changes+=n;calls+=c
  if first is not None:firsts.append(first)
  dig.update((text+'\n').encode());partialdig.update((trace+'\n').encode())
  if labeled:
   ref,hyp=words(row['text']),words(text);we+=distance(ref,hyp);wn+=len(ref);rc,hc=''.join(ref),''.join(hyp);ce+=distance(rc,hc);cn+=len(rc)
   R,H=cues(row['text']),cues(text)
   for k in R:cue_tot[k].update(hits=sum((R[k]&H[k]).values()),missed=sum((R[k]-H[k]).values()),inserted=sum((H[k]-R[k]).values()))
 out={'clips':len(rows),'speaker_groups':len({r.get('speaker') for r in rows}) if labeled else None,'duration_seconds':dur,'threads':a.threads,'chunk_ms':a.chunk_ms,'load_seconds':load,'decode_seconds':sum(lat),'cpu_seconds':sum(cpus),'rtf':sum(lat)/dur,'cpu_rtf':sum(cpus)/dur,'p50_ms':quantile(lat,.5)*1000,'p95_ms':quantile(lat,.95)*1000,'first_partial_audio_p50_s':quantile(firsts,.5),'first_partial_audio_p95_s':quantile(firsts,.95),'first_partial_clips':len(firsts),'partial_changes':changes,'decode_calls':calls,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'raw_transcript_digest':dig.hexdigest(),'partial_trace_digest':partialdig.hexdigest(),'word_errors':we if labeled else None,'reference_words':wn if labeled else None,'WER':we/wn if wn else None,'CER':ce/cn if cn else None,'critical_cues':cue_tot if labeled else None}
 a.out.write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
