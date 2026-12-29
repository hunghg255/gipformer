#!/usr/bin/env python3
"""Run each model via upstream inference API; demo agreement is not ground-truth WER."""
import argparse,json,sys,resource,time,statistics,unicodedata
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import infer_onnx as io

def main():
 p=argparse.ArgumentParser();p.add_argument('model_dir',type=Path);p.add_argument('--threads',type=int,default=2);p.add_argument('--reps',type=int,default=3);p.add_argument('--manifest',type=Path);p.add_argument('--json',type=Path,required=True);a=p.parse_args()
 samples=sorted((Path(__file__).resolve().parents[1]/'data').glob('*.wav'))
 refs={}
 if a.manifest:
  refs={Path(row['audio']):row['text'] for row in (json.loads(line) for line in a.manifest.read_text().splitlines() if line.strip())};samples=list(refs)
 recognizer=io.create_recognizer(io.load_model('int8',model_dir=str(a.model_dir)),a.threads)
 io.transcribe(recognizer,str(samples[0])) # warmup not timed
 rows=[]; total_audio=sum(len(io.read_audio(str(s))[0])/io.read_audio(str(s))[1] for s in samples)
 for i in range(a.reps):
  start=time.perf_counter();texts=[io.transcribe(recognizer,str(s)) for s in samples];elapsed=time.perf_counter()-start
  rows.append(dict(seconds=elapsed,rtf=elapsed/total_audio,texts=texts))
 def norm(s):return unicodedata.normalize('NFC',s).casefold().split()
 def edit(a,b):
  d=list(range(len(b)+1))
  for i,x in enumerate(a,1):
   new=[i]
   for j,y in enumerate(b,1):new.append(min(d[j]+1,new[-1]+1,d[j-1]+(x!=y)))
   d=new
  return d[-1]
 result=dict(model=str(a.model_dir),samples=[str(s) for s in samples],audio_seconds=total_audio,reps=rows,median_seconds=statistics.median(r['seconds'] for r in rows),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,model_bytes=sum(x.stat().st_size for x in a.model_dir.glob('*.onnx')))
 if refs:
  result['wer']=sum(edit(norm(refs[s]),norm(t)) for s,t in zip(samples,rows[0]['texts']))/sum(len(norm(refs[s])) for s in samples)
 a.json.write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print({k:v for k,v in result.items() if k not in ('reps','samples')})
if __name__=='__main__': main()
