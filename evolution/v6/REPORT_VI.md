# Báo cáo Model Evolver — Gipformer Streaming V6 (nghiên cứu)

**Kết luận: chưa chọn V6 làm champion. Giữ V5 native và nguyên bản browser hiện hành. Không push/PR thay model.** Đã hoàn thành ngân sách 8 ứng viên. Ba ứng viên K/I/L đã được kiểm chứng đủ 6 vòng đối chứng cân bằng trên tập search; cả ba chưa đáp ứng toàn bộ gate không đánh đổi so với V5. Không mở fresh hoặc sealed-style để tránh chọn theo dữ liệu kiểm chứng.

## Phạm vi
- Fork main: `1feda7854ac4ecb9b52a94be63bb17baa1cb6d7d` (đã merge PR #4). Đã tái tạo chính xác V5 encoder và kiểm chứng lại upstream đối V5 trên cùng AMD CPU.
- AMD EPYC 9V74, Linux x86_64, CPU 0, 1 thread, Sherpa-ONNX 2.0.4, ORT Python 1.32.0; 8 kHz file → recognizer 16 kHz, chunk 100 ms, endpoint và đệm 1 s. Mỗi lượt tiến trình mới, không xóa OS page cache.
- 24 clip VietMed public, 147 giây, 4 nhóm nguồn ghi âm; 627 đơn vị từ whitespace, 77 lỗi. 54 lượt model trong 3 phép xác nhận (3 model × 6 lượt × 3 ứng viên); thêm 48 lượt model ở 8 screen nhỏ (12 clip mỗi lượt, không phải mẫu độc lập). Tập này không đại diện tất cả giọng hay bệnh viện; không có holdout escrow/isolated evaluator.
- Không dùng bệnh án/audio bệnh nhân; không train/fine-tune trọng số. Không suy ra an toàn lâm sàng từ parity. Model CC BY-NC 4.0; triển khai tổ chức cần kiểm tra quyền sử dụng.

## Bản L có điểm trung bình cân bằng nhất
Số liệu là mean 6 lượt cho cùng 24 clip, không lấy lượt nhanh nhất. Cột upper là cận trên bootstrap 95% của hiệu số L − V5. Với metric càng thấp càng tốt, upper > 0 nghĩa là chưa chứng minh được không thoái hóa. Đây là search, **không phải V6 đạt gate**.

| Chỉ số | Gipformer gốc | V5 | L | L so V5 | Upper Δ |
|---|---:|---:|---:|---:|---:|
| Giải mã (s) | 16.345 | 12.647 | 12.142 | -3.99% | +0.380 |
| Nạp (s) | 6.465 | 2.101 | 1.432 | -31.82% | -0.376 |
| Peak RSS (MiB) | 184.240 | 168.019 | 166.555 | -0.87% | -0.762 |
| p95/clip (ms) | 976.040 | 720.284 | 695.751 | -3.41% | +69.511 |
| p99/clip (ms) | 1082.272 | 802.320 | 779.007 | -2.91% | +50.143 |
| p95/chunk (ms) | 66.215 | 51.037 | 48.523 | -4.93% | +3.141 |
| p99/chunk (ms) | 95.082 | 70.264 | 67.798 | -3.51% | +2.805 |
| Stop-to-final p95 (ms) | 164.315 | 136.322 | 120.007 | -11.97% | -7.109 |
| WER (%) | 12.281 | 12.281 | 12.281 | +0.00% | +0.000 |
| CER (%) | 9.980 | 9.980 | 9.980 | +0.00% | +0.000 |

L giảm initializer 1504 → 1162 (-342 đối tượng; không phải giảm 342 tham số học được), encoder 67,587,451 → 67,571,872 bytes. Gate search so upstream: mọi cận trên đo được đều ≤ 0. So V5: load và tail p95 cải thiện có ý nghĩa; RSS mean giảm, upper < 0 nhưng không đủ ngưỡng gain 1 MiB; decode/p95/p99 chưa chứng minh không thoái hóa. Vì vậy chưa promote.

## 8 phương án toán học
| ID | Phép biến đổi | Node ONNX | Δ decode screen so V5 | Kết luận |
|---|---|---:|---:|---|
| H | Gộp INT8 projection sau scale | 4,185 | -3.3% | Load và p95 xấu hơn khi sàng lọc. |
| I | Gộp projection + bias | 4,169 | -10.9% | Full search không qua: decode/CPU/p95/tail CI. |
| J | Chuyên biệt batch N=1 | 4,137 | +34.0% | Không hỗ trợ batch 2; batch 1 chậm hơn trong screen. |
| K | Hoist Shape lần 2 + BASIC | 4,147 | -20.5% | Full search: load/tail tốt hơn nhưng p95/p99 và RAM chưa chứng minh không thoái hóa. |
| L | Dedup initializer và CSE | 4,229 | -6.7% | Full search: tất cả point estimates tốt hơn V5, nhưng các upper bound decode/latency dương. |
| M | ONNX external data lossless | 4,233 | -8.5% | Đọc lại tensor byte-identical; layout thêm tệp; p95/tail chưa đủ tốt. |
| N | Broadcast ngầm thay Expand | 4,200 | +19.9% | Ít Expand nhưng chậm hơn trong screen. |
| O | Partition Slice → Split | 4,199 | +2.7% | 52 Slice thành 18 Split; decode point không cải thiện. |

Screen có hai triad đều đặt V5 trước; không dùng số đó làm kết luận. Trong profile thực, I đổi 242 DynamicQuantizeMatMul + 32 MatMulIntegerToFloat thành 258 DynamicQuantizeMatMul (ít 16 kernel matmul, nhưng vẫn chậm hơn ở full search). K giảm Shape 33→1 và Gather 33→2 trong graph tối ưu ORT. N giảm Expand 38→5 nhưng không có speedup; cùng phép toán không đồng nghĩa cùng hiệu năng.

## Kiểm chứng streaming và tính chất
- 7 ứng viên dynamic giữ nguyên toàn bộ khai báo input/output; mỗi ứng viên so V5 trên 64 chunk liên tiếp, batch 1 và 2, 6.336 tensor, 45.207.648 phần tử, **0 sai khác bit**. Upstream với V5 cũng khớp trên host này. J batch 1 khớp 32 chunk nhưng batch 2 bị từ chối theo thiết kế.
- 18/18 unit test pass (14 mới gồm gộp projection, broadcast, partition và negative tests của gate; 4 test shape/dedup kế thừa). Counterexample gap/overlap của Split, dimension broadcast co lại, zero point khác nhau và đổi artifact không được chấp nhận.
- Demo 16 kHz: 228,784 giây PCM, 2 vòng public sample với gain khác nhau, silence, 12 lần tạo stream ngắn; upstream/V5/K/I/L cùng 28 endpoint, 358 decode call, 244 lần đổi partial, hash final/partial/endpoint và restart giống nhau. Không kiểm tra mic thật, không có nhãn demo, không suy ra độ chính xác y khoa. Một lần decode: gốc 21,71 s, V5 16,03 s, K 19,19 s, I 18,79 s, L 15,68 s. Chỉ là diagnostic, không phải gate tốc độ.

## Hướng vòng sau
Profile encoder V5: quantized MatMul (DynamicQuantizeMatMul + MatMulIntegerToFloat) và Conv chiếm khoảng 47% tổng thời gian kernel đã profile trong synthetic probe; đây không phải 47% latency sản phẩm. Tập trung kernel INT8/Conv và memory traffic hoặc runtime scheduling, dùng máy đo ít nhiễu và lên kế hoạch số lượt trước khi xem kết quả. Không tiếp tục chỉ đếm node để tuyên bố 10×. Nếu nghiên cứu approximation/distillation, cần contract riêng cho sai số, WER và tuple y khoa, không nới gate hậu nghiệm.

## Bằng chứng và tái lập
- `contract.json` cố định trước khi search (SHA-256: `94a925a7909d638f231bcbb1ffb07167f8fc512371cfc13b2aed5867488e29ee`). Xem `README.md` để chạy lại.
- `evidence/confirm-search-{k,i,l}.json`: 6 triad mỗi phép, raw aggregate/hash/CI; `evidence/verdict-search-{k,i,l}.json`: verdict độc lập.
- `evidence/graph-signatures.json`, `model-manifests.json`, `state-*.json`, `demo-*.json`, `profile-v6-*.json`: fingerprint và test.
- Archive này là **mã nguồn và kết quả nghiên cứu**, không chứa model weights, audio, nhãn hoặc dữ liệu bệnh nhân; V5 vẫn là nghiên cứu native được kiểm chứng trước đó. Không tự merge, không thay browser.
