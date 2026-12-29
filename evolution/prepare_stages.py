import argparse,collections,hashlib,io,json
from pathlib import Path
import pyarrow.parquet as pq
import numpy as np,soundfile as sf
p=argparse.ArgumentParser();p.add_argument('stage',choices=['search','fresh','sealed']);a=p.parse_args()
s=a.stage
fname='test.parquet' if s=='sealed' else 'dev.parquet'
expected={'dev.parquet':'ddbce77039a150053a3a6dbe7c92c8f07a7924537a4681a1a1788aa2f917b18b','test.parquet':'275b205059e1e4e0ef88eb7bae3cf14287de456752e74a57e0c10476725b4a22'}
assert hashlib.sha256(Path(fname).read_bytes()).hexdigest()==expected[fname]
groups=collections.defaultdict(list);sp=collections.defaultdict(list)
for r in pq.read_table(fname).to_pylist():
 groups[r['audio_name']].append(r);sp[r['speaker_name']].append(r)
# Remove previous run's historical evaluation utterances from this cycle's sealed slice.
exclude={r['utterance_id'] for rs in sp.values() for r in sorted(rs,key=lambda r:hashlib.sha256(('medical-pilot-v1:'+str(r['utterance_id'])).encode()).digest())[10:15]} if s=='sealed' else set()
keys=sorted([k for k in groups if k!='VietMed_019'], key=lambda k:hashlib.sha256(('evolver-split-v1:'+k).encode()).digest())
if s=='search':keys=keys[:5]
elif s=='fresh':keys=keys[5:]
out=Path('data')/s;out.mkdir(parents=True,exist_ok=False)
n=0
with (out/'manifest.jsonl').open('w') as f:
 for key in keys:
  rs=[r for r in groups[key] if r['utterance_id'] not in exclude and 0.7<=r['duration']<=20]
  rs=sorted(rs,key=lambda r:hashlib.sha256(('evolver-clip-v1:'+s+':'+str(r['utterance_id'])).encode()).digest())
  for r in rs[:(5 if s=='sealed' else 8)]:
   x,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32');x=x.mean(axis=1) if x.ndim==2 else x
   dest=out/f'{n:04d}.wav';sf.write(dest,x,sr,subtype='FLOAT')
   f.write(json.dumps({'file':dest.name,'speaker':key,'text':r['text'],'audio_sha256':hashlib.sha256(dest.read_bytes()).hexdigest()},ensure_ascii=False)+'\n');n+=1
print(s,n,len(keys),hashlib.sha256((out/'manifest.jsonl').read_bytes()).hexdigest())
