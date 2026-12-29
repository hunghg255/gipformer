# Gipformer Streaming V4 (research)

**Không thay model gốc mặc định.** Hai bản toán học giữ nguyên trọng số và khớp cả partial/final trên tập kiểm thử; chưa chứng minh không chậm hơn mọi workload. Runtime trình duyệt mới bỏ bản sao file ONNX trong MEMFS sau khi recognizer tạo thành công, không ép GC.

## Phép biến đổi

- **Coalescing**: với cùng activation A và zero points, `(A-zₐ)([W₁ W₂]-zᵦ) = [(A-zₐ)(W₁-zᵦ), (A-zₐ)(W₂-zᵦ)]`. Chỉ nhóm ma trận hợp lệ và không tràn int32. 48 MatMulInteger → 22, giảm 26 lời gọi.
- **Exact common subexpression elimination (CSE)**: node trùng hệt về op, domain, input có thứ tự, attribute bytes, số output → dùng lại output; initializer trùng byte được dùng chung. Không đổi thứ tự số học hoặc graph I/O. Graph 10.435 → 6.647 nodes (−36,3%), không có nghĩa giảm số phép nhân 36%. File tất cả model 72,470,098 → 71,982,834 byte (−0,67%).
- **MEMFS release sau load**: bỏ bản sao file ảo (69,1 MiB gốc; 68,6 MiB CSE) khi Sherpa-ONNX đã khởi tạo recognizer. Không giảm capacity WASM 512 MiB. RAM thực phụ thuộc runtime và GC. Bản gốc và CSE decode liên tiếp nhiều stream sau unlink; Chromium local thử file rồi mic giả.
- **UI**: ghi nhận first partial chỉ khi chữ xuất hiện trước Stop; đo Stop→final; hiển thị giới hạn 5 phút khi auto-stop; khuôn mẫu local kiểm tra SHA-256 riêng cho encoder V4. Download từ Hugging Face vẫn là model causal gốc.

## So sánh trên cùng CPU

Xeon Platinum 8573C, một thread, Sherpa-ONNX 2.0.4, 100 ms PCM và endpoint, flush 1 s. WER/CER theo NFC/casefold/bỏ dấu câu/ký hiệu, không phải chuẩn upstream. 130 mẫu VietMed test (813 s, 26 nhóm người nói, 2.996 reference word units), chọn theo hash ID skip10/take5, cùng split đã dùng để đánh giá V4 offline trước đó. Chưa biết overlap với upstream training. Không dữ liệu bệnh nhân riêng hoặc triển khai y tế.

| Native, VietMed 130 clip, 1 sweep | Gốc | V4 coalesced | V4 coalesced + CSE |
|---|---:|---:|---:|
| WER | 19,025% | 19,025% | 19,025% |
| CER | 15,776% | 15,776% | 15,776% |
| Tổng decode s | 58,506 | 60,304 | 62,900 |
| Peak RSS MiB | 175,59 | 173,95 | 168,16 |
| Partial đầu (median audio time) | 0,8 s | 0,8 s | 0,8 s |
| P95 partial đầu (audio time) | 1,5 s | 1,5 s | 1,5 s |

Tất cả raw final và partial trace digests giống nhau; các số đếm heuristic cue (phủ định, đơn vị, số, bên trái/phải) không đổi. Baseline còn 570 lỗi word units; không kết luận an toàn lâm sàng. Native demo 18 clips 83,816 s, 3 sweeps xen kẽ cùng core: gốc median 6,657 s → CSE 6,067 s (−8,86%), peak RSS median 173,61 → 165,71 MiB (−4,55%), load median 3,497 → 2,951 s. Lượt VietMed dài hơn chậm hơn 7,5%, vì vậy tốc độ chưa ổn định.

| Node WASM cùng runtime web, 18 clip | Gốc giữ MEMFS (1 sweep) | Gốc release (2 sweeps median) | CSE giữ (1 sweep) | CSE release (2 sweeps median) |
|---|---:|---:|---:|---:|
| Decode s | 15,909 | 16,192 | 15,684 | 18,956 |
| RSS sau load/GC MiB | 316,01 | 257,24 | 314,47 | 245,27 |
| RSS sau infer MiB | 415,32 | 326,76 | 409,66 | 330,49 |
| JS ArrayBuffers sau load/GC MiB | 69,28 | 0,17 | 68,81 | 0,17 |

Raw transcript/partial digests giống nhau trên tất cả WASM sweeps. So trong cùng original model, MEMFS release giảm RSS sau load ~18,6%, sau infer ~21,3% (một control vs hai repeats); CPU timing chênh nhẹ, chưa đủ kết luận tốc độ không đổi. Node dùng `--expose-gc` để so sánh sau GC; browser không ép GC, không suy luận browser RSS. Một số smoke trên core khác chạy gần lượt cuối, timing CSE thiếu ổn định. Đây là nghiên cứu, không tuyên bố 10x, 100x hay WER y tế.

Chromium headless local: gốc release file mẫu 5,08 s partial trước Stop 1.152 ms, Stop→final 276 ms; CSE release 1.334 ms và 312 ms; mic giả partial lần lượt 996 ms/1.052 ms trước Stop. Cùng final file mẫu đã kiểm, reset pass, viewport 390px không tràn, không có request upload audio. Test mock 5 UI controls và 2 unit test CSE (128 input random). ORT state: 64 chunks liên tiếp/batch 1 và 2, 6.336 tensors mỗi biến thể khớp bit-by-bit (45.207.648 elements). Chưa test mic vật lý, mobile Safari, clinical WER.

## Tái tạo local

Model original và dataset công khai:
- Model: https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt-streaming/tree/47cc0a000218901e012ac84fa7d176e2b5916e8a (CC BY-NC 4.0, G-Group AI Lab); lấy encoder/decoder/joiner.int8.onnx và tokens.txt, không commit weights.
- Test parquet: https://huggingface.co/datasets/leduckhai/VietMed/resolve/3cec171/data/test-00000-of-00001.parquet , SHA-256 `275b205059e1e4e0ef88eb7bae3cf14287de456752e74a57e0c10476725b4a22`.

Cần Python 3.12, numpy 2.6.0, onnx 1.24.0, onnxruntime 1.32.0, pyarrow 27.0.0, soundfile 0.14.0, sherpa-onnx 2.0.4. Từ repo root, các đường dẫn model/dataset chỉ là thư mục local mới, không ghi đè model gốc.

```bash
python experiments/streaming-v4/exact_streaming_matmul.py model-original model-exact
python experiments/streaming-v4/deduplicate_graph.py model-exact model-cse --metrics local-cse.json
python experiments/streaming-v4/state_equivalence.py model-original model-cse --out local-state.json
python experiments/streaming-v4/prepare_test.py test.parquet local-test
python experiments/streaming-v4/benchmark_streaming.py --model model-original --input local-test --out local-base.json
python experiments/streaming-v4/benchmark_streaming.py --model model-cse --input local-test --out local-cse-eval.json
node --expose-gc experiments/streaming-v4/benchmark_wasm.cjs docs model-original data local-wasm-original.json 100 retain
node --expose-gc experiments/streaming-v4/benchmark_wasm.cjs docs model-original data local-wasm-release.json 100 release
python -m unittest discover -s experiments/streaming-v4 -p 'test_*.py'
node experiments/streaming-v4/test_streaming_ui.cjs docs/streaming.js
```

Chọn 4 file trong model-exact hoặc model-cse ở Live Playground (local file). Encoder hashes pin: exact `9022ce2387419989701ca77d1a490f273584cdc859a4c36a47b449008d71751a`, CSE `bbab1de77333259636ef61b9eb98859a225e2cb878e910308004c66525fd76a8`. [Full aggregate JSON](benchmark.json). Artifact model CC BY-NC 4.0; cần kiểm tra quyền sử dụng và xác minh lâm sàng trước triển khai nội bộ.
