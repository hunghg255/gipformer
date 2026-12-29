"""Gate negative controls: synthetic fixtures, not model benchmark data."""
import copy,hashlib,itertools,json,tempfile,unittest
from pathlib import Path
from judge import check,sha
class TestGate(unittest.TestCase):
 def setUp(self):
  self.dir=tempfile.TemporaryDirectory();r=Path(self.dir.name);self.models={}
  for k in ['upstream','v5','candidate']:
   d=r/k;d.mkdir();(d/'encoder.int8.onnx').write_bytes(k.encode());self.models[k]=d
  f=r/'audio.fixture';f.write_bytes(b'not real audio');self.manifest=r/'manifest.jsonl';self.manifest.write_text(json.dumps({'file':f.name,'audio_sha256':sha(f)})+'\n')
  self.contract={'frozen_hashes':{'measure.py':'fixture'},'upstream_encoder_sha256':sha(self.models['upstream']/'encoder.int8.onnx'),'v5_encoder_sha256':sha(self.models['v5']/'encoder.int8.onnx'),'metrics':{'decode_seconds':{'max_regression':0,'min_improvement':.5}},'continuity_metrics':{}}
  self.state={'different_chunks':0,'batches':[1,2],'chunks':64}
  val=dict(raw_trace_sha256='same',word_errors=1,reference_words=10,char_errors=1,reference_chars=30,clips=1,groups=1,audio_seconds=1,decode_calls=1,endpoints=0)
  self.stage={'screen':False,'continuous':False,'data_sha256':sha(self.manifest),'evaluator_sha256':'fixture','model_sha256':{k:sha(v/'encoder.int8.onnx') for k,v in self.models.items()},'runs':[{'order':list(order),'data':{k:{**val,'decode_seconds':9 if k=='candidate' else 10} for k in order}} for order in itertools.permutations(self.models)]}
 def tearDown(self):self.dir.cleanup()
 def gate(self):return check(self.stage,self.contract,self.manifest,self.models,self.state)
 def test_pass(self):self.assertEqual(self.gate()['verdict'],'pass')
 def test_trace_mismatch(self):
  self.stage['runs'][0]['data']['candidate']['raw_trace_sha256']='different'
  self.assertNotEqual(self.gate()['verdict'],'pass')
 def test_positive_upper_bound(self):
  self.stage['runs'][0]['data']['candidate']['decode_seconds']=15
  self.assertNotEqual(self.gate()['verdict'],'pass')
 def test_unbalanced(self):
  self.stage['runs'][0]['order']=self.stage['runs'][1]['order']
  with self.assertRaises(AssertionError):self.gate()
 def test_changed_artifact(self):
  (self.models['candidate']/'encoder.int8.onnx').write_bytes(b'mutated')
  with self.assertRaises(AssertionError):self.gate()
if __name__=='__main__':unittest.main()
