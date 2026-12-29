# Model Evolver — Gipformer Streaming V5 (research, native CPU)

This is a reproducible research cycle, not a new trained checkpoint, default model replacement, or clinical approval. Upstream model is pinned as in [contract.json](contract.json). All weights and source dataset remain outside Git. Only code and aggregate metrics are included.

## Three-stage native confirmation

Intel Xeon Platinum 8573C, CPU affinity 0, 1 thread, Sherpa-ONNX 2.0.4, 100 ms PCM, original endpoint policy, 1 s tail, same warmup and per-stage audio, five alternating AB/BA sweeps per stage. The model is evaluated continuously, not offline STT. Values below are means of 5 runs, not the best run.

| Preselected split | Clips / audio s | WER gốc → C | Decode s gốc → C | p95 ms gốc → C | Load s gốc → C | Peak RSS MiB gốc → C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Search | 40 / 224 | 16.594 → 16.594% | 17.266 → 15.323 | 569.8 → 511.2 | 3.878 → 1.124 | 183.6 → 168.8 |
| Fresh | 32 / 200 | 17.632 → 17.632% | 15.551 → 13.226 | 675.2 → 584.3 | 3.543 → 1.156 | 183.9 → 169.1 |
| Sealed-style | 65 / 396 | 17.528 → 17.528% | 27.522 → 25.296 | 570.2 → 513.3 | 3.417 → 1.167 | 184.3 → 169.3 |

137 distinct clips from 22 source groups, 820 seconds, 537 word errors / 3,108 reference word units (17.278% corpus-weighted WER) for both. Sum of per-stage mean decode times 60.339 → 53.845 s (-10.76%). Every raw transcript, partial trace digest, decoder call count, first-partial audio-time quantile and WER/CER matched within each stage over all 15 pairs. The search and fresh splits are separately grouped by source, excluding overlapping VietMed_019. Final test excludes the previous historical test130 selection. The dataset model-training overlap is unknown. A true externally escrowed sealed holdout and restricted evaluator boundary were not available, so the gate passes the supplied experimental evidence only and does not establish generalization or clinical safety.

Paired one-sided 95% bootstrap upper bounds are reported per metric in the stage JSON. On every stage the upper bound was ≤0 for all required metrics, including the four speed/memory metrics. There was one fresh decode sweep slower than baseline and one final p95 sweep worse; the paired mean and empirical bootstrap bounds still improved. Small sample of run repetitions, no production SLA or 100× claim. Raw/partial parity means no new transcript errors on tested audio, not that either model recognizes medical meaning safely.

## Mathematics and generations

The causal graph contract has feature tensor x of shape [N,77,80] and recurrent tensors whose dynamic batch dimensions share N. With shape-only symbolic inference from the graph (without trusting existing value_info), 493 Shape nodes have dimensions composed only of constants and N. For valid inputs,

`Gather(Shape(T),i) = d_i`, where `d_i = c_i` or `N = Gather(Shape(x),0)`.

Hoist a shared batch dimension from x; replace a Gather by a precomputed int64 constant when its index denotes a static dimension or by the shared N when it denotes the same batch symbol. Do not replace an unknown independent symbol. This is a shape identity, not a learned waveform-to-text formula, nor an assertion that arbitrary malformed cache shapes are valid. No change to float arithmetic, tensors, checkpoint weights or vocabulary at this step. Portable ORT BASIC canonicalization afterward folds shape-only constants and eliminates redundant logic; standard ONNX ops only, metadata preserved, declared graph inputs/outputs restored exactly after compatible optimizer refinements. Device-specific ORT extended/all fusions are excluded. Runtime finite-precision equivalence is tested, not claimed as a universal formal proof.

| Candidate | Mutation | Result |
|---|---|---|
| A | Hoist Gather(Shape) | 9,168 nodes; exact recurrent probe; preliminary speed gain |
| B | A + shared entire shape vectors | 9,165 nodes; exact probe, worse p95 in screening vs original; not selected |
| C | A + portable basic fold | **4,233 nodes** (-59.44%); encoder 70,102,144 → 67,587,451 bytes (-3.59%); passed native gate |
| D | BASIC fold without A (ablation) | 6,321 nodes; exact probe, slower decode in screening |
| E | Replace overflow-guarded log(1+exp(z)) with Softplus (80 occurrences) | real arithmetic identity but 64/64 recurrent chunks differed, max abs error 3.3749; rejected before any transcript benchmark |

C retained exact bytes for all 6,336 encoder outputs and recurrent tensors (45,207,648 elements) across 64 consecutive synthetic chunks distributed over batch sizes 1 & 2 and input scales 0/.2/1/4. Controlled negative tests ensure a separate dynamic shape symbol is not incorrectly aliased to batch N; random batch sizes 1–8 checked on a small ONNX graph. Signed/float precision or other runtime/provider behavior needs its own gate.

## Reproduce

Create a private evaluator directory outside the repo. Use the [pinned upstream model](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt-streaming/tree/47cc0a000218901e012ac84fa7d176e2b5916e8a) (CC BY-NC 4.0) with four files encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt; verify the upstream file hashes against docs/streaming-worker.js. Dataset: [VietMed](https://huggingface.co/datasets/leduckhai/VietMed/tree/3cec171fa8653db0549783a47268f8680014df84) dev/test parquet names as originally distributed (put them in evaluator cwd as dev.parquet/test.parquet). Dataset card MIT; model CC BY-NC 4.0; confirm intended-use rights. No real patient audio on a public playground.

From the private evaluator cwd, with REPO set to the absolute path of this repository and a fresh Python env using requirements.txt:

```sh
python "$REPO/evolution/symbolic_shape_hoist.py" model candidate-a
python "$REPO/evolution/portable_basic_fold.py" candidate-a candidate-c
python "$REPO/experiments/streaming-v4/state_equivalence.py" model candidate-c --out state-c.json
python "$REPO/evolution/test_symbolic_shape_hoist.py"
# Only generate search initially; freeze finalist; open fresh and final once.
python "$REPO/evolution/prepare_stages.py" search
python "$REPO/evolution/benchmark_pairs.py" --base model --candidate candidate-c --input data/search --out paired-search-c --evaluator "$REPO/experiments/streaming-v4/benchmark_streaming.py"
# Repeat for fresh and sealed only when prior stage passes; never tune using sealed.
python "$REPO/evolution/gate.py" "$REPO/evolution/contract.json" "$REPO/evolution/evidence/gate-input.json"
```

**C encoder SHA-256:** 738c34bae4c55ed115db63b4f5324b2d43f4b9baddf62eda5f567cf2f661904d. Reproduction may serialize differently with different ONNX/ORT versions; rerun all checks for any difference. Other three files remain bit-identical to upstream. Use a new model directory; the unchanged model/runtime is rollback. Never publish model weights, dataset, or PHI. No change to production or main.

## Browser/WASM transfer gate — rejected

The deployed pages use the pinned Sherpa WASM runtime. Native gate results do **not** transfer to this runtime. Same runtime binary and both MEMFS release paths, Node WASM, five alternating paired sweeps on 18 upstream demo clips (83.816 s); this is not browser RSS and no physical microphone was used.

| Metric | Original | C | Verdict |
|---|---:|---:|---|
| Mean decode (s) | 15.262 | 14.442 | -5.37% |
| Mean load (s) | 6.047 | 3.096 | -48.8% |
| Mean p95 (ms) | 1286.8 | 1283.6 | CI inconclusive (upper +165.1 ms) |
| Mean peak RSS (MiB) | 352.1 | 332.2 | CI inconclusive (upper +566 KiB) |
| Raw final/partial parity | — | different in all 5 sweeps | **FAIL** |

Generation 3 investigated shape metadata. Shapes and operator algebra alone do not guarantee a different runtime chooses the same finite-precision kernels. A with intermediate ValueInfo removed shows the same altered WASM output digest as C; F restores retained intermediate metadata and recovers original digest in a screening sweep but is slower and uses more peak memory (16.405 s, 425,608 KiB vs the nearby baseline 14.743 s, 347,928 KiB). G strips only intermediate metadata without rewriting operations and matches baseline digest; D (basic only) also matches in one WASM screening sweep, but neither demonstrated a no-regression multi-run improvement. These probes suggest an interaction between the structural rewrite and metadata/runtime optimization, not a proven internals-level root cause. No browser variant is approved or enabled; the original deployed worker is unchanged. Do not use C as local browser model. If targeting WASM, keep the current release and separately re-profile the deployed runtime.

The numeric native gate in `evidence/gate-verdict.json` is a pass only for **native experimental CPU**. The cross-runtime gate failed; no global champion, deployment, or clinical approval follows. This PR contains reproducible candidate generation and evidence only (native improvement documented, browser rejection explicit). No model weights or audio published.

Per-clip diagnostic of A against original on the same 18 public samples: 3 final transcripts changed (audio8/12/13), 4 partial traces changed (audio8/11/12/13). The aggregate digests of A and C match one another, but per-clip diagnostic was run for A only. No reference labels are supplied for this demo set; changing output is a failure of the parity gate, not evidence of an exact WER increase.
