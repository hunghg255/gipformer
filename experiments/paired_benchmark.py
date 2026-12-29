#!/usr/bin/env python3
"""Paired AB/BA block timing through actual Gipformer API; no raw transcripts exported."""
import argparse,json,sys,time,statistics,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import infer_onnx as io

def main():
 p=argparse.ArgumentParser();p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('--pairs',type=int,default=6);p.add_argument('--threads',type=int,default=2);p.add_argument('--json',type=Path,required=True);a=p.parse_args()
 files=sorted((Path(__file__).resolve().parents[1]/'data').glob('*.wav'))
 total=sum(len(io.read_audio(str(s))[0])/io.read_audio(str(s))[1] for s in files)
 recognizers={k:io.create_recognizer(io.load_model('int8',model_dir=str(v)),a.threads) for k,v in [('baseline',a.baseline),('candidate',a.candidate)]}
 for r in recognizers.values():io.transcribe(r,str(files[0]))
 records=[];first={}
 for i in range(a.pairs):
  for k in (('baseline','candidate') if i%2==0 else ('candidate','baseline')):
   r=recognizers[k];start=time.perf_counter();cpu=time.process_time()
   words=[io.transcribe(r,str(s)) for s in files]
   rec=dict(pair=i,model=k,wall_seconds=time.perf_counter()-start,cpu_seconds=time.process_time()-cpu)
   if k not in first:first[k]=words
   rec['deterministic']=words==first[k];records.append(rec)
 result=dict(audio_seconds=total,clips=len(files),threads=a.threads,cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,records=records,exact_agreement=sum(x==y for x,y in zip(first['baseline'],first['candidate'])),median={})
 for k in recognizers:
  result['median'][k]={m:statistics.median(r[m] for r in records if r['model']==k) for m in ('wall_seconds','cpu_seconds')}
 result['bytes']={k:sum(f.stat().st_size for f in v.glob('*.onnx')) for k,v in [('baseline',a.baseline),('candidate',a.candidate)]}
 a.json.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='records'}))
if __name__=='__main__':main()
