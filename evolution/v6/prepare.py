"""Prepare V6 source-disjoint within-cycle research sets, private files only."""
import argparse, collections, hashlib, io, json
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf
PINS={'dev':'ddbce77039a150053a3a6dbe7c92c8f07a7924537a4681a1a1788aa2f917b18b',
      'train':'9195aab5dca0c6f07492f4966886a0aca8c63f3e7f7c2bdfaea8efdc4cb8912a',
      'test':'275b205059e1e4e0ef88eb7bae3cf14287de456752e74a57e0c10476725b4a22'}
PLAN={'search':('dev',6,4),'fresh':('train',6,5),'sealed':('test',4,13)}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def h(s): return hashlib.sha256(s.encode()).digest()
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=PLAN);a=p.parse_args()
 split,n,ng=PLAN[a.stage];f=Path(split+'.parquet');assert sha(f)==PINS[split]
 groups=collections.defaultdict(list);speaker=collections.defaultdict(list)
 for r in pq.read_table(f).to_pylist():
  groups[r['audio_name']].append(r);speaker[r['speaker_name']].append(r)
 # Prior medical pilot selected up to first 15 per speaker, plus V5 stage.
 excluded={r['utterance_id'] for rs in speaker.values() for r in sorted(rs,key=lambda r:h('medical-pilot-v1:'+str(r['utterance_id'])))[:15]} if split=='test' else set()
 keys=sorted([k for k in groups if k!='VietMed_019'],key=lambda k:h('evolver-v6-source:'+k))[:ng]
 oldkeys=sorted([k for k in groups if k!='VietMed_019'],key=lambda k:h('evolver-split-v1:'+k))
 if split in ('dev','test'):
  for key in oldkeys:
   oldstage='sealed' if split=='test' else 'search' if key in oldkeys[:5] else 'fresh'
   oldexclude={r['utterance_id'] for rs in speaker.values() for r in sorted(rs,key=lambda r:h('medical-pilot-v1:'+str(r['utterance_id'])))[10:15]} if split=='test' else set()
   oldrows=[r for r in groups[key] if r['utterance_id'] not in oldexclude and .7<=r['duration']<=20]
   excluded.update(r['utterance_id'] for r in sorted(oldrows,key=lambda r:h('evolver-clip-v1:'+oldstage+':'+str(r['utterance_id'])))[:5 if split=='test' else 8])
 out=Path('data-v6')/a.stage;out.mkdir(parents=True,exist_ok=False);i=0
 with (out/'manifest.jsonl').open('w') as dest:
  for k in keys:
   eligible=[r for r in groups[k] if r['utterance_id'] not in excluded and 0.7<=r['duration']<=20]
   for r in sorted(eligible,key=lambda r:h('evolver-v6-clip:'+a.stage+':'+str(r['utterance_id'])))[:n]:
    x,sr=sf.read(io.BytesIO(r['audio']['bytes']),dtype='float32');x=x.mean(axis=1) if x.ndim==2 else x
    assert sr==8000
    path=out/f'{i:04d}.wav';sf.write(path,x,sr,subtype='FLOAT')
    dest.write(json.dumps({'file':path.name,'speaker':k,'text':r['text'],'audio_sha256':sha(path),'id_sha256':hashlib.sha256(str(r['utterance_id']).encode()).hexdigest()},ensure_ascii=False)+'\n');i+=1
 print(a.stage,i,len(keys),sha(out/'manifest.jsonl'))
if __name__=='__main__':main()
