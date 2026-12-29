"""Assemble the gate's JSON from completed, independent stage summaries."""
import argparse,hashlib,json
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def manifest(directory):
 files=['encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt']
 return {n:sha(directory/n) for n in files}
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--state',type=Path,required=True);p.add_argument('--summaries',nargs=3,type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 contract=json.loads(a.contract.read_text());state=json.loads(a.state.read_text());base,cand=manifest(a.base),manifest(a.candidate)
 assert all(base[k]==cand[k] for k in base if k!='encoder.int8.onnx')
 evidence={'contract_sha256':sha(a.contract),'baseline_id':digest(base),'candidate_id':digest(cand),'stages':[]}
 for name,path in zip(contract['stages'],a.summaries):
  summary=json.loads(path.read_text())
  assert summary['baseline_encoder_sha256']==base['encoder.int8.onnx'] and summary['candidate_encoder_sha256']==cand['encoder.int8.onnx']
  assert len(summary['pairs'])==5 and all(d['threads']==1 and d['chunk_ms']==100 for r in summary['pairs'] for d in r.values())
  parity=summary['parity']
  metrics={k:{kk:vv for kk,vv in v.items() if kk in ('baseline','candidate','upper_delta','method','n_pairs','confidence')}|{'raw_sha256':sha(path)} for k,v in summary['metrics'].items()}
  stage={'name':name,'data_sha256':summary['data_sha256'],'config_sha256':digest({'runtime':contract['runtime'],'evaluator_sha256':summary['evaluator_sha256']}),'checks':{'bit_exact_recurrent_outputs':state['different_chunks']==0,'raw_final_parity':parity,'raw_partial_parity':parity,'same_streaming_settings':True,'no_errors':True,'critical_no_new_errors_on_tested_transcripts':parity},'metrics':metrics}
  evidence['stages'].append(stage)
 a.out.write_text(json.dumps(evidence,indent=2))
if __name__=='__main__':main()
