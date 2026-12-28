# Gipformer — thử nghiệm công thức toán học (research only)

Upstream: `ggroup-ai-lab/gipformer` commit `4c76b74162785c42c3409769ea545e28a24846c0`.
Model: `g-group-ai-lab/gipformer1.5-68M-rnnt`, HF revision `c9afce3d7b1920daf60b32685e7aa3dca2c6fe52` (offline, INT8). Repo and model declare CC BY-NC 4.0; no commercial deployment or model redistribution is implied. This archive contains original scripts and experimental logs only, no model weights or demo audio.

## Công thức

A small exhaustive symbolic expression search (not PySR/Astra) evaluates 3255 rational expressions with input/output clamp against tanh on 24,001 evenly spaced points in [-12,12]. The best expression in this specified family uses `q=clip(x,-3.5,3.5)` and `clip(q*(20+q²)/(20+7.5*q²),-1,1)`. Maximum absolute deviation on the sampled grid 0.0054486731. This is not a proof of uniform error. The replacement uses ordinary ONNX ops; no native custom kernel. Encoder has 16 Tanh and joiner has 1. Scope `both` replaces all; `joiner` replaces only the joiner Tanh. Decoder and all weights remain untouched. ONNX checker and upstream runtime accept both variants.

## Kết quả thực nghiệm

18 upstream demo WAV files, 83.816 s total; actual `infer_onnx.create_recognizer/transcribe`, 2 threads, 3 sweeps in each fresh process after warm-up, cloud Linux CPU. Times in seconds:

| Model scope | Initial median | Repeat median | Exact text matches vs baseline | Max RSS KiB (first run) | ONNX bytes |
|---|---:|---:|---:|---:|---:|
| INT8 baseline | 9.555 | 3.816 | 18/18 | 293848 | 73218466 |
| Both | 8.256 | 2.692 | 17/18 | 294572 | 73232736 |
| Joiner only | 3.968 | — | 18/18 | 293932 | 73219503 |

All transcripts repeat deterministically within each process and between baseline runs. Both-scope variant changed one demo ending from `NẾU MUỐN` to `NẾU MUA`, so do not use as default. Joiner-only matched demo transcripts, but was not demonstrably faster than nearby baseline. CPU timings wildly varied (baseline median changed by 2.5x without changes), so these runs **do not demonstrate speedup**. Net size and RSS did not improve. Public bundled demo files have no reference manifest; agreement is NOT WER or measured accuracy. No streaming, external labeled test-set, GPU or peak mobile RAM test. No retraining, pruning or model-size reduction has been established.

## Reproduce

Use isolated environment; exact versions measured: Python 3.12.16, sherpa-onnx/core 2.0.4, numpy 2.6.0, ONNX 1.24.0, ONNX Runtime 1.32.0, soundfile 0.14.0, huggingface-hub 2.8.0. Install these via your approved package registry. Download exactly the four pinned files into a new local folder, e.g. with Python:

```python
from huggingface_hub import snapshot_download
snapshot_download('g-group-ai-lab/gipformer1.5-68M-rnnt',
                  revision='c9afce3d7b1920daf60b32685e7aa3dca2c6fe52',
                  allow_patterns=['encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'],local_dir='baseline-model')
```

From upstream root (apply/copy `experiments/` here):

```bash
python infer_onnx.py --audio data/audio1.wav --quantize int8 --model-dir baseline-model --num-threads 2
python experiments/symbolic_tanh.py baseline-model candidate-both --scope both
python experiments/symbolic_tanh.py baseline-model candidate-joiner --scope joiner
python experiments/benchmark_symbolic.py baseline-model --json baseline.json
python experiments/benchmark_symbolic.py candidate-joiner --json joiner.json
python experiments/benchmark_symbolic.py candidate-both --json both.json
```

For quality, pass `--manifest labelled.jsonl` to all runs. Each line is `{"audio":"path/to/sample.wav","text":"reference transcription"}`. WER here uses casefold/NFC/whitespace tokenization, NOT upstream's full normalization; use identical agreed normalization for production. Run alternating fixed-core baseline vs candidate, report p50/p95 RTF plus reference WER/CER by accent/domain and outliers; reject variants above quality/memory/timing tolerances agreed in advance. Next hypothesis: profile quantized matrix multiplication before choosing symbolic replacements; matrix weights account for most of model size and activation substitutions do not remove them. Fitting more ambitious low-rank or symbolic approximations would require calibration and held-out validation, not a shortcut from MNIST.

## Pass 2 — từ công thức activation sang Encoder

**Profiling trên 18 file thật:** ORT CPU encoder, với log-mel features tái tạo bằng Kaldi (không khẳng định giống hoàn toàn frontend Sherpa). Tổng thời lượng operator 6,588,562 µs, DynamicQuantizeMatMul 1,202,801 µs (~18.26%), toàn bộ operator có "MatMul" ~23.39%, Tanh 9,589 µs (~0.15%). Đây là tỷ lệ cộng thời gian operator theo profiler, không phải wall-clock. Tối ưu riêng Tanh khó tạo ra cải thiện lớn.

**Coalescing projection chính xác:** với cùng input A, activation zero point za và weight zero point zb, đặt Cᵢ=(A−za)(Wᵢ−zb). Nối các W theo chiều cột tạo (A−za)([W₁,W₂,...]−zb)=[C₁,C₂,...]. Split trả về đúng từng cột. Điều kiện K×255² ≤ 2³¹−1 loại nguy cơ tràn int32. Unit test 36 tổ hợp shape/zero-point và một negative control sai zero-point. Trên graph thô, 48 MatMulInteger được gộp còn 22, tức giảm 26 lời gọi trong tổng 290; số phép nhân vô hướng và weights không giảm. ORT có tối ưu kernel khác nên không được suy luận thời gian từ đếm node. Hai graph cho đầu ra encoder bit-identical (max abs diff 0) trên 18 file thật qua frontend kiểm thử riêng. Model bytes 73,218,466 → 73,213,447 (~5 KB metadata reduction), không phải giảm tham số.

**Low-rank audit:** 40 shape trọng số đại diện, 34 full-rank. Với ma trận đầu vào 2432×192, rank96 giảm 46.1% số hệ số/phép nhân lý thuyết, nhưng sai số Frobenius tương đối 43.6%; rank144 giảm 19.1%, lỗi 21.1%. SVD chỉ kiểm tra ma trận integer với zero point được trừ, không phải WER. Không deploy factorization không huấn luyện; cần calibration, fine-tuning và tập test giữ riêng.

**Softplus:** 4 chuỗi stable softplus của conv embedding khớp chính xác về đại số thực. Dùng ONNX Softplus thay thế giảm 28 lời gọi operator. Tuy nhiên floating point và dynamic quantization làm giá trị encoder khác (max abs 0.28367). 18/18 transcript demo giống baseline, nhưng không đảm bảo WER. Chỉ thử stable chain 4 vị trí; không thay 80 chuỗi thresholded khác. Kết quả không đủ để bật mặc định. Một lần đo riêng lẻ 14.60 s không so sánh được; không khẳng định nhanh hơn.

```bash
python experiments/profile_encoder.py baseline-model --json profile.json
python experiments/rank_audit.py baseline-model/encoder.int8.onnx --json rank-audit.json
python experiments/test_exact_matmul.py
python experiments/exact_matmul.py baseline-model candidate-joint
python experiments/profile_encoder.py baseline-model --candidate candidate-joint --json joint-profile.json
python experiments/paired_benchmark.py baseline-model candidate-joint --pairs 6 --json paired.json
python experiments/exact_softplus.py baseline-model candidate-softplus
python experiments/profile_encoder.py baseline-model --candidate candidate-softplus --json softplus-profile.json
```

Optional CPU dependencies: kaldi-native-fbank 1.24.0, threadpoolctl 3.8.0. Use taskset (Linux) on two allowed cores for fixed affinity. No runtime changes outside these experiment scripts. Research branch only; retain original model as default.

### Paired benchmark (coalescing)
6 cặp AB/BA, cùng process, CPU affinity cores 0/1, 2 threads mỗi recognizer, 18 file thật/83.816 s audio mỗi sweep, warm-up cả hai. Median wall 14.740→11.861 s (**1.243×**, giảm 19.5%); CPU process time 29.416→23.666 s (1.243×). RTF median 0.176→0.142. Candidate nhanh hơn 4/6 cặp; ratios wall từng cặp: 1.290,1.774,0.855,1.492,0.969,1.072. Tải máy biến động, không đảm bảo tốc độ ở môi trường khác; median của paired ratios khoảng 1.181×. Cả 12 sweeps ổn định text, candidate khớp baseline 18/18. Peak RSS không được so sánh trong paired test do hai recognizers cùng process. Guarded final graph tái tạo byte-identical với graph benchmark (SHA256 a68b5cacd3ba8a4c38c46c8816cf7703e4bfdc574aef1a882bc71e16543caae9). Giữ original mặc định tới khi có bộ test reference WER/CER độc lập và đo thêm trên thiết bị mục tiêu.
