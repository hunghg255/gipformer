"""Randomized, balanced repeated triads; reports both comparisons, no labels."""
import argparse, hashlib,itertools,json,subprocess,sys,statistics
from pathlib import Path
import numpy as np
KEYS=('decode_seconds','cpu_seconds','load_seconds','peak_rss_kib','p95_ms','p99_ms','chunk_p95_ms','chunk_p99_ms','tail_p95_ms')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def upper(delta):
 d=np.asarray(delta);r=np.random.default_rng(6291)
 return float(max(d.mean(),np.quantile(d[r.integers(0,len(d),(20000,len(d)))].mean(1),.95,method='higher')))
def main():
 p=argparse.ArgumentParser()
 for k in ('upstream','v5','candidate','input','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--screen',action='store_true');p.add_argument('--continuous',action='store_true');a=p.parse_args()
 paths={k:getattr(a,k) for k in ('upstream','v5','candidate')};evaluator=Path(__file__).with_name('measure.py')
 a.out.mkdir(parents=True,exist_ok=False);runs=[]
 orders=list(itertools.permutations(paths));np.random.default_rng(8927).shuffle(orders)
 if a.screen:orders=orders[:2]
 for i,order in enumerate(orders):
  row={}
  for label in order:
   f=a.out/f'{i:02d}-{label}.json';cmd=['taskset','-c','0',sys.executable,str(evaluator),'--model',str(paths[label]),'--input',str(a.input),'--out',str(f)]
   if a.screen:cmd+=['--limit','12']
   if a.continuous:cmd+=['--continuous']
   with (a.out/f'{i:02d}-{label}.log').open('w') as log:subprocess.run(cmd,check=True,stdout=log,stderr=log,timeout=300)
   row[label]=json.loads(f.read_text())
  runs.append({'order':order,'data':row});print('round',i+1,order,[(k,round(v['decode_seconds'],3),round(v['peak_rss_kib']/1024,1)) for k,v in row.items()],flush=True)
 pairs=[r['data'] for r in runs];anchor=pairs[0]['upstream']
 parity=all(v['raw_trace_sha256']==anchor['raw_trace_sha256'] and v['word_errors']==anchor['word_errors'] and v['char_errors']==anchor['char_errors'] for r in pairs for v in r.values())
 if a.continuous:parity=parity and all(v['continuity']['quality_sha256']==anchor['continuity']['quality_sha256'] for r in pairs for v in r.values())
 keys=KEYS+(('continuity.decode_seconds','continuity.chunk_p95_ms','continuity.chunk_p99_ms','continuity.tail_ms') if a.continuous else ())
 def get(v,k):return v[k] if '.' not in k else v['continuity'][k.split('.')[1]]
 comps={}
 for b in ('upstream','v5'):
  met={}
  for k in keys:
   x=[get(r[b],k) for r in pairs];y=[get(r['candidate'],k) for r in pairs];d=[v-u for u,v in zip(x,y)]
   met[k]=dict(baseline=statistics.mean(x),candidate=statistics.mean(y),upper_delta=upper(d) if not a.screen else None,paired_delta=d,n=len(d))
  for k in ('wer_pp','cer_pp'):
   met[k]=dict(baseline=pairs[0][b][k],candidate=pairs[0]['candidate'][k],upper_delta=0 if parity else None)
  comps[b]=met
 result={'screen':a.screen,'continuous':a.continuous,'parity':parity,'clips':anchor['clips'],'groups':anchor['groups'],'audio_seconds':anchor['audio_seconds'],'words':anchor['reference_words'],'errors':anchor['word_errors'],'data_sha256':sha(a.input/'manifest.jsonl'),'evaluator_sha256':sha(evaluator),'model_sha256':{k:sha(v/'encoder.int8.onnx') for k,v in paths.items()},'comparisons':comps,'runs':runs}
 (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k!='runs'}),flush=True)
if __name__=='__main__':main()
