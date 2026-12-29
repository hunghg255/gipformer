"""Materialize deterministic public VietMed held-out data locally; never commit outputs."""
import argparse,collections,hashlib,io,json
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
import numpy as np
p=argparse.ArgumentParser();p.add_argument('parquet',type=Path);p.add_argument('out',type=Path);p.add_argument('--skip',type=int,default=10);p.add_argument('--take',type=int,default=5);a=p.parse_args()
expected='275b205059e1e4e0ef88eb7bae3cf14287de456752e74a57e0c10476725b4a22'
assert hashlib.sha256(a.parquet.read_bytes()).hexdigest()==expected,'Unexpected test parquet'
groups=collections.defaultdict(list)
for row in pq.read_table(a.parquet).to_pylist():groups[row['speaker_name']].append(row)
rows=[(sp,r) for sp,rs in sorted(groups.items(),key=lambda x:str(x[0])) for r in sorted(rs,key=lambda r:hashlib.sha256(('medical-pilot-v1:'+str(r['utterance_id'])).encode()).digest())[a.skip:a.skip+a.take]]
a.out.mkdir(parents=True,exist_ok=False);speaker_ids={sp:i for i,sp in enumerate(sorted({sp for sp,r in rows},key=str))}
with (a.out/'manifest.jsonl').open('w') as f:
 for i,(sp,r) in enumerate(rows):
    x,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32');x=x.mean(axis=1) if x.ndim==2 else x;dest=a.out/f'{i:04}.wav';sf.write(dest,x,sr,subtype='FLOAT')
    f.write(json.dumps({'file':dest.name,'text':r['text'],'speaker':speaker_ids[sp]},ensure_ascii=False)+'\n')
print('selected',len(rows),'speakers',len(speaker_ids))
