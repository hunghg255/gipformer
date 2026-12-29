"""Independent stage gate from raw six-triad evaluator observations.
Immutable stage policy comes from contract.json; do not tune on fresh/sealed.
"""
import argparse,hashlib,itertools,json,statistics
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def upper(delta):
 d=np.asarray(delta,dtype=float);r=np.random.default_rng(6291)
 return float(max(d.mean(),np.quantile(d[r.integers(0,len(d),(20000,len(d)))].mean(1),.95,method='higher')))
def check(stage,contract,manifest,model_dirs,state):
 errors=[];benefits={};metrics={}
 if stage['screen'] or len(stage['runs'])!=6:raise ValueError('six full triads required')
 labels=['upstream','v5','candidate'];expected=set(itertools.permutations(labels))
 assert {tuple(x['order']) for x in stage['runs']}==expected
 assert stage['data_sha256']==sha(manifest)
 for row in manifest.read_text().splitlines():
  r=json.loads(row);assert sha(manifest.parent/r['file'])==r['audio_sha256']
 for label,d in model_dirs.items():assert sha(d/'encoder.int8.onnx')==stage['model_sha256'][label]
 assert stage['model_sha256']['upstream']==contract['upstream_encoder_sha256']
 assert stage['model_sha256']['v5']==contract['v5_encoder_sha256']
 assert stage['evaluator_sha256']==contract['frozen_hashes']['measure.py']
 assert state['different_chunks']==0 and state['batches']==[1,2] and state['chunks']>=64
 raw=[x['data'] for x in stage['runs']];first=raw[0]['upstream']
 quality=('raw_trace_sha256','word_errors','reference_words','char_errors','reference_chars','clips','groups','audio_seconds','decode_calls','endpoints')
 if not all(v[k]==first[k] for row in raw for v in row.values() for k in quality):errors.append('transcript/partial/endpoint or workload mismatch')
 if stage['continuous']:
  if not all(v['continuity']['quality_sha256']==first['continuity']['quality_sha256'] and v['continuity']['audio_seconds']==first['continuity']['audio_seconds'] for row in raw for v in row.values()):errors.append('continuous mismatch')
 defs=dict(contract['metrics'])
 if stage['continuous']:defs.update(('continuity.'+k,v) for k,v in contract['continuity_metrics'].items())
 def value(v,k):return v[k] if '.' not in k else v['continuity'][k.split('.')[1]]
 for base in ['upstream','v5']:
  met={};wins=[]
  for k,defn in defs.items():
   a=[value(row[base],k) for row in raw];b=[value(row['candidate'],k) for row in raw];diff=[v-u for u,v in zip(a,b)]
   hi=upper(diff);delta=statistics.mean(diff)
   met[k]={'baseline':statistics.mean(a),'candidate':statistics.mean(b),'mean_delta':delta,'upper_delta':hi,'n':len(diff)}
   if hi>defn['max_regression'] or delta>defn['max_regression']:errors.append(f'{base}:{k} non-regression not established ({hi:+.5g})')
   if 'min_improvement' in defn and hi<=-defn['min_improvement']:wins.append(k)
  metrics[base]=met;benefits[base]=wins
 if not benefits['v5']:errors.append('no confirmed material improvement over V5')
 return {'verdict':'pass' if not errors else 'inconclusive_or_rejected','errors':errors,'benefits':benefits,'metrics':metrics}
def main():
 p=argparse.ArgumentParser()
 for k in ('contract','summary','manifest','state','upstream','v5','candidate','out'):p.add_argument('--'+k,type=Path,required=True)
 a=p.parse_args();contract=json.loads(a.contract.read_text())
 for f,h in contract['frozen_hashes'].items():assert sha(a.contract.parent/f)==h
 result=check(json.loads(a.summary.read_text()),contract,a.manifest,{k:getattr(a,k) for k in ('upstream','v5','candidate')},json.loads(a.state.read_text()))
 result.update(contract_sha256=sha(a.contract),summary_sha256=sha(a.summary),state_sha256=sha(a.state),artifact_manifests={k:{f.name:sha(f) for f in sorted(getattr(a,k).iterdir()) if f.is_file()} for k in ('upstream','v5','candidate')})
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','artifact_manifests')},ensure_ascii=False));return 0 if result['verdict']=='pass' else 1
if __name__=='__main__':raise SystemExit(main())
