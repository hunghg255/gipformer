#!/usr/bin/env python3
"""Independent paired sweep wrapper. Run in isolated evaluator cwd, no model weights
or utterance-level text in results. Uses existing pinned streaming benchmark."""
import argparse,hashlib,json,random,statistics,subprocess,sys
from pathlib import Path
import numpy as np
METRICS=('decode_seconds','p95_ms','peak_rss_kib','load_seconds')
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def paired_upper(d,seed=8421):
 d=np.asarray(d,dtype=float)
 r=np.random.default_rng(seed)
 samples=d[r.integers(0,len(d),size=(10000,len(d)))].mean(1)
 return float(max(d.mean(),np.quantile(samples,.95,method='higher')))
def main():
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pairs',type=int,default=5);p.add_argument('--cpu',type=int,default=0);p.add_argument('--evaluator',type=Path,required=True);a=p.parse_args()
 if a.pairs<5:raise ValueError('five pairs minimum')
 a.out.mkdir(parents=True,exist_ok=False)
 pairs=[]
 for i in range(a.pairs):
  record={}
  for tag,model in ([('base',a.base),('candidate',a.candidate)] if i%2==0 else [('candidate',a.candidate),('base',a.base)]):
   result=a.out/f'{i:02d}-{tag}.json'
   with (a.out/f'{i:02d}-{tag}.log').open('w') as f:
    subprocess.run(['taskset','-c',str(a.cpu),sys.executable,str(a.evaluator),'--model',str(model),'--input',str(a.input),'--threads','1','--chunk-ms','100','--out',str(result)],check=True,stdout=f,stderr=f)
   d=json.loads(result.read_text());record[tag]=d
  pairs.append(record)
  print('pair',i+1,'base',round(record['base']['decode_seconds'],3),'candidate',round(record['candidate']['decode_seconds'],3),flush=True)
 base=pairs[0]['base'];all_runs=[d for pair in pairs for d in pair.values()]
 parity=all(d[k]==base[k] for d in all_runs for k in ('raw_transcript_digest','partial_trace_digest','decode_calls','WER','CER','clips','duration_seconds','first_partial_clips','partial_changes','first_partial_audio_p50_s','first_partial_audio_p95_s'))
 metrics={}
 for k in METRICS:
  x=[p['base'][k] for p in pairs];y=[p['candidate'][k] for p in pairs];delta=[b-a for a,b in zip(x,y)]
  metrics[k]={'baseline':statistics.mean(x),'candidate':statistics.mean(y),'baseline_median':statistics.median(x),'candidate_median':statistics.median(y),'paired_delta':delta,'upper_delta':paired_upper(delta),'method':'paired_ci','confidence':.95,'n_pairs':len(pairs)}
 for metric,src in [('wer_pp','WER'),('cer_pp','CER')]:
  metrics[metric]={'baseline':base[src]*100,'candidate':pairs[0]['candidate'][src]*100,'upper_delta':0.0 if parity else None,'method':'exact' if parity else 'not_verified','n_pairs':base['clips']}
 summary={'clips':base['clips'],'source_groups':base['speaker_groups'],'duration_seconds':base['duration_seconds'],'word_errors':base['word_errors'],'reference_words':base['reference_words'],'parity':parity,'data_sha256':sha(a.input/'manifest.jsonl'),'baseline_encoder_sha256':sha(a.base/'encoder.int8.onnx'),'candidate_encoder_sha256':sha(a.candidate/'encoder.int8.onnx'),'evaluator_sha256':sha(a.evaluator),'metrics':metrics,'pairs':pairs}
 (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
 print(json.dumps({k:v for k,v in summary.items() if k!='pairs'}),flush=True)
if __name__=='__main__':main()
