#!/usr/bin/env python3
"""Run the published Sherpa WASM runtime under Node; not browser-process RSS."""
import argparse,hashlib,json,statistics,subprocess
from pathlib import Path
from benchmark_pairs import paired_upper

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cpu',type=int,default=0);p.add_argument('--pairs',type=int,default=5);a=p.parse_args()
 if a.pairs<5:raise ValueError('five pairs minimum')
 a.out.mkdir(parents=True,exist_ok=False);rows=[]
 for i in range(a.pairs):
  r={}
  for name,model in ([('base',a.base),('candidate',a.candidate)] if i%2==0 else [('candidate',a.candidate),('base',a.base)]):
   dest=a.out/f'{i:02d}-{name}.json'
   with (a.out/f'{i:02d}-{name}.log').open('w') as f:
    subprocess.run(['taskset','-c',str(a.cpu),'node','--expose-gc',str(a.repo/'experiments/streaming-v4/benchmark_wasm.cjs'),str(a.repo/'docs'),str(model),str(a.input),str(dest),'100','release'],check=True,stdout=f,stderr=f)
   r[name]=json.loads(dest.read_text())
  rows.append(r);print('pair',i+1,'base',round(r['base']['decode_seconds'],3),'candidate',round(r['candidate']['decode_seconds'],3),flush=True)
 base=rows[0]['base'];parity=all(d[k]==base[k] for r in rows for d in r.values() for k in ('raw_transcript_digest','partial_trace_digest','clips','duration_seconds','decode_calls','partial_changes','first_partial_audio_p50_s','first_partial_audio_p95_s'))
 metrics={}
 get={'decode_seconds':lambda d:d['decode_seconds'],'p95_ms':lambda d:d['p95_ms'],'load_seconds':lambda d:d['load_seconds'],'peak_rss_kib':lambda d:d['peak_rss_kib'],'post_load_rss_mib':lambda d:d['memory_after_gc']['rss']/1048576,'post_inference_rss_mib':lambda d:d['memory_after_inference']['rss']/1048576}
 for k,f in get.items():
  x=[f(r['base']) for r in rows];y=[f(r['candidate']) for r in rows];ds=[b-a for a,b in zip(x,y)]
  metrics[k]={'baseline':statistics.mean(x),'candidate':statistics.mean(y),'baseline_median':statistics.median(x),'candidate_median':statistics.median(y),'paired_delta':ds,'upper_delta':paired_upper(ds),'n_pairs':len(rows)}
 out={'runtime':'Node Sherpa-ONNX WASM, memfs release for both models, GC requested','wasm_sha256':hashlib.sha256((a.repo/'docs/sherpa-onnx-wasm-web.wasm').read_bytes()).hexdigest(),'clips':base['clips'],'duration_seconds':base['duration_seconds'],'parity':parity,'metrics':metrics,'pairs':rows}
 (a.out/'summary.json').write_text(json.dumps(out,indent=2))
 print(json.dumps({k:v for k,v in out.items() if k!='pairs'}),flush=True)
if __name__=='__main__':main()
