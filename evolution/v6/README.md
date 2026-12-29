# Model Evolver — Gipformer Streaming V6 research

Research on native CPU only. V5 was merged into the fork at
`1feda7854ac4ecb9b52a94be63bb17baa1cb6d7d`; use the pinned V5 encoder
`738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d` as the current research champion, not a browser/default model.
Upstream and V5 were reconstructed and checked on the AMD host used for this cycle; do not compare historical Intel-host timings to this run.

The frozen policy is [contract.json](contract.json); [prepare.py](prepare.py),
[measure.py](measure.py), and [compare.py](compare.py) are fingerprinted in the
contract. A new stage is opened only after a candidate passes the previous one.
The data group split is distinct *within this cycle*. Some source groups
appeared in prior research; train-split material is not a model-training
holdout; there is no independent escrow or permission-separated proposer/evaluator.
No clinical validation or production approval follows.

## Mutations

| ID | Mathematical hypothesis | Constraint |
| --- | --- | --- |
| H | Concatenate integer weights and column scales for 16 pairs; split after float output multiplication | Same quantized activation/zero point, safe int32 bound, preserve cast and multiplication order |
| I | H plus bias concatenation before split | Preserve each original bias operand order |
| J | Set dynamic N to 1 and BASIC-fold | Single-stream characterization only; batch 2 fails by design; no general promotion |
| K | Infer remaining Shape dimensions symbolically, hoist shape vectors and BASIC-fold a second time | All shapes expressed in N and constants; valid matching recurrent input shapes |
| L | V5 + exact common subexpression/initializer dedup | Byte equality, pure operators, preserve graph interface |
| M | Export external ONNX initializer payload, unchanged loaded model | Keep relative `encoder.weights.bin`; may reduce parse/copy, not weight size |
| N | Remove materialized Expand when pointwise consumer broadcasts identically | Check exact output shape and every consumer; no public output removed |
| O | Replace 52 contiguous Slice operations by 18 Split operations | Static axis, step=1, complete partition without gap/overlap |

All dynamic candidates preserve the public input/output signature and are
tested against V5 with the pinned state probe. This verifies finite-precision
behavior for the tested 64 recurrent chunks, not a formal proof of all possible
provider/device kernels. Fewer graph nodes are not fewer FLOPs; external storage
does not shrink uncompressed tensor data. `J` only passes the batch-1 state
probe, and fails the batch-2 compatibility guard.

The native CPU evaluator accepts 8 kHz public VietMed audio into a 16 kHz
recognizer with 100 ms PCM chunks, endpoint detection and 1 second tail, 1 thread.
A fresh model process is started for each sweep; OS cache is not evicted.
Each full comparison uses all six permutations of the three models once (balanced
order); pairing is by triad. Bootstrap upper bounds quantify repeat-run variation
on that fixed workload, not generalization across new speakers. The small
screening set uses two triads and is deliberately *not* acceptance evidence;
both of those orders happen to run V5 first.

Quality compares exact raw text/partial/endpoint/first-partial trace and error
counts, not just aggregate WER. Identical transcripts imply no *new*
transcript errors for the tested clips, not medically correct recognition.
No hospital audio is used or published. The model license remains CC BY-NC 4.0;
internal use is not automatically non-commercial. The dataset card is MIT.

## Reproduce (private working directory)

Use pinned public upstream and dataset from the contract, four model files as
recorded by V5, and the exact V5 requirements. The pinned V5 generation commands
are in [the V5 README](../README.md). Run the V5 state probe with upstream/V5 again
before judging any V6 candidate. Do not put weights or audio in Git.

```sh
python -m pip install -r "$REPO/evolution/requirements.txt"
# in a private working directory, with official/ and v5/ already prepared:
python "$REPO/evolution/v6/prepare.py" search
python "$REPO/evolution/v6/shape_again.py" v5 k --fold
python "$REPO/experiments/streaming-v4/state_equivalence.py" v5 k --out state-k.json
python "$REPO/evolution/v6/compare.py" --upstream official --v5 v5 --candidate k --input data-v6/search --out confirm-search-k
python "$REPO/evolution/v6/judge.py" --contract "$REPO/evolution/v6/contract.json" --summary confirm-search-k/summary.json --manifest data-v6/search/manifest.jsonl --state state-k.json --upstream official --v5 v5 --candidate k --out verdict-search-k.json
# Only open fresh/sealed-style if the prior gate passes; no threshold changes.
```

Unit tests: `test_group_projections.py`, `test_implicit_broadcast.py`,
`test_partition_slices.py`, and previous `test_symbolic_shape_hoist.py`.
Optional 16 kHz public demo replay uses `demo_continuity.py`, which is a
diagnostic rather than a new held-out data source. The browser's V4 release
remains unchanged; prior V5 C had failed strict WASM parity.


## Outcome

No candidate passed the frozen stage gate against both upstream and V5. Keep V5. See [Vietnamese report](REPORT_VI.md), evidence, and lessons.jsonl. The archive contains reproducible research only, no model weights or audio.

### Candidate generation commands

Run in the private evaluator directory with the pinned V5 files:

```sh
python "$REPO/evolution/v6/group_projections.py" v5 h
python "$REPO/evolution/v6/group_projections.py" v5 i --bias
python "$REPO/evolution/v6/single_stream.py" v5 j
python "$REPO/evolution/v6/shape_again.py" v5 k --fold
python "$REPO/experiments/streaming-v4/deduplicate_graph.py" v5 l --metrics l.json
python "$REPO/evolution/v6/external_weights.py" v5 m
python "$REPO/evolution/v6/implicit_broadcast.py" v5 n
python "$REPO/evolution/v6/partition_slices.py" v5 o
python "$REPO/evolution/v6/single_stream_probe.py" v5 j --out state-j.json
```

For the other seven candidates use the existing state-equivalence script with
V5 first and the candidate second. Replace `k` with `l` above to reproduce the
best-balanced L research case. The archive omits public audio; use the
fork's `data/` demo clips at the recorded commit and verify hashes in
`evidence/demo-*.json` before rerunning. No clinical or deployment approval.
