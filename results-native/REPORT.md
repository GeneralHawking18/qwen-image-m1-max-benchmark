# Qwen-Image-2.1 Native Backend (qwen-image-cplus) — Benchmark trên M1 Max

**Máy:** Apple M1 Max, GPU 32 nhân, unified memory 64 GiB, macOS 15.7.4, cắm nguồn AC.
**Ngày đo:** 2026-09-27.
**Backend native:** `qwen-image-cplus` release `v0.2.2`, commit `9e46edc50adb08c6fbd6273e10530baafe090064`.
**Model native:** `netdur/Qwen-Image-2.1-QIPACK` revision `258313345ede30f53f46d94d82a018cfbb6f6846`, file `qwen-image-2.1-fp16-v4.qipack` — `pack-metadata` xác nhận `base=Qwen/Qwen-Image-2.1@b3179ad355be050328e483a9dfdd9e60cd62adfa`, `kind=base` (không phải distilled/LoRA).
**Backend/model đối chứng:** `stable-diffusion.cpp` (commit `2f88688`), `qwen-image-2.1-Q4_K_M.gguf` + `qwen_image_2.1_vae_bf16.safetensors` + `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` — cùng bộ đã dùng cho baseline lịch sử trong `results/`.

## Kết luận chính

Trên máy này, với cùng prompt/seed và **cùng tổng số lượt forward transformer (40 lượt)**, backend native FP16 (`qwen-image-cplus`) nhanh hơn rõ rệt so với đường GGUF Q4_K_M hiện có, cả khi so sánh fresh-process lẫn khi quy về thời gian mỗi forward pass:

| So sánh | Native FP16 (`none`) | GGUF Q4_K_M (control, fresh) | Chênh lệch |
|---|---:|---:|---:|
| Tổng thời gian fresh-process (median/1 mẫu) | 484,75 s | 1039,15 s | native nhanh hơn ~2,14× |
| Thời gian transformer/diffusion thuần (lượt median, base-2) | 478,50 s (40 pass) | 1012,20 s (40 pass) | native nhanh hơn ~2,12× |
| Thời gian mỗi forward pass | ~11,96 s/pass | ~25,31 s/pass | native nhanh hơn ~2,12× |

Bật cache xấp xỉ `cache-dit-0.16` trên native đưa tổng thời gian xuống **160,08 s** (nhanh hơn ~3,03× so với native `none`), với 27/40 bước (67,5%) dùng nhánh cache rẻ (`mode=dbcache`, ~0,35 s/bước), ảnh vẫn giữ bố cục/chi tiết/chữ "QWEN IMAGE" gần như không đổi so với `none` — nhưng đây là xấp xỉ, chỉ có 1 mẫu, không dùng để khẳng định chất lượng tương đương tuyệt đối.

**Quan trọng — con số ~3,03× này gộp hai hiệu ứng, không chỉ riêng cache.** Đọc trực tiếp mã nguồn `qwen_image/src/transformer_block.cplus` (dòng ~7424-7430): chế độ nạp trọng số "weight-ring streaming" chỉ bật khi **đồng thời** `target_rows=(width/16)×(height/16)≥4096` **và** `cache_dit_enabled=false`. Ở 1024×1024 thì target_rows=4096, nên `base-1/2/3` (cache tắt) bật streaming, còn `cache-1` (cache-dit bật) **bắt buộc** chạy resident — đây là ràng buộc cứng trong mã nguồn, không phải runtime "tự chọn" ngẫu nhiên, và không thể tách rời cache-dit khỏi resident bằng tham số CLI thông thường.

Để đo riêng hiệu ứng bộ nhớ, tôi chạy thêm 1 lượt `base-resident-1`: **cùng hệt cấu hình `base-1/2/3`** (cache=none, 1024×1024, seed 42, 40 bước) nhưng ép biến môi trường có thật `QI_DISABLE_WEIGHT_RING=1` (đọc trực tiếp từ mã nguồn) để tắt streaming, buộc resident toàn bộ 14,2 GB — đây là phép đo trực tiếp, không phải ước tính:

| Case | Chế độ bộ nhớ | Tổng thời gian | Transformer | Peak RSS | Peak footprint | Ảnh (sha256) |
|---|---|---:|---:|---:|---:|---|
| `base-1/2/3` (median) | weight-ring streaming | 484,75 s | 478,50 s | 1,69 GB | 7,41 GB | `d6a44d30...` |
| `base-resident-1` | resident (ép `QI_DISABLE_WEIGHT_RING=1`) | 469,13 s | 463,81 s | 14,35 GB | 17,86 GB | `d6a44d30...` (giống hệt) |
| `cache-1` (cache-dit-0.16) | resident (bắt buộc do cache-dit) | 160,08 s | 154,84 s | 14,35 GB | 18,13 GB | `b06bc9fb...` |

Ảnh `base-resident-1` **byte-giống hệt** `base-1/2/3` — đổi chế độ bộ nhớ không đổi kết quả, chỉ đổi tốc độ/bộ nhớ. `base-resident-1` chỉ có **1 mẫu**, nhanh hơn median streaming ~3,2% (469,13 s so với 484,75 s) — nhưng bản thân 3 lượt streaming đã dao động ~7% với nhau (base-3 chậm hơn base-1/2, xem mục "Độ lặp lại"), tức là biên độ dao động tự nhiên giữa các lượt còn lớn hơn chênh lệch 3,2% này. Vì vậy **không nên chốt residency là "~3-4%"** như một con số chính xác từ 1 mẫu; kết luận đúng mức là: hiệu ứng residency **nhỏ** (~3%, có thể nằm trong nhiễu đo), và **nhỏ hơn nhiều** so với khoảng cách tới cache-dit (160,08 s so với 469-485 s). Vậy cache-dit-0.16 mới là yếu tố chính tạo ra tốc độ 3,03×; đóng góp của riêng việc đổi bộ nhớ là phụ và chưa đo được chính xác chỉ với 1 mẫu (cần thêm `base-resident-2/3` để có median mới kết luận chắc). Đổi lại, resident tốn thêm bộ nhớ đáng kể: peak footprint ~17,9-18,1 GB so với ~7,4 GB khi streaming — vẫn thoải mái trong 64 GB unified memory của máy này, nhưng là đánh đổi thật cần biết trước khi bật cache-dit hoặc ép resident trên máy có ít RAM hơn.

**Không quy toàn bộ chênh lệch cho một nguyên nhân duy nhất.** Native dùng FP16 với kernel Metal viết riêng (`steel_attention`, `direct_fp16_activations`, không CFG/guidance-free), còn GGUF dùng lượng tử hoá Q4_K_M qua ggml. FP16 "nhanh hơn" Q4_K_M ở đây phản ánh mức tối ưu kernel của từng backend trên phần cứng này, không phải kết luận tổng quát rằng FP16 luôn nhanh hơn quantized.

## Q4 quantize trong chính native backend — không giúp tốc độ (thử nghiệm thêm, 2026-09-30)

Câu hỏi: quantize có giúp nhanh hơn không, nếu quantize **trong cùng một backend/kernel** (không đổi backend như GGUF ở trên)? `qwen-image-cplus` có sẵn lệnh `quantize-transformer-q4` (rotated-Q4/H256) và `benchmark-q4-inference-1024`/`benchmark-q4-eager-1024` để thử.

1. Chạy `quantize-transformer-q4` trên transformer FP16 gốc (tải riêng 2 file `transformer/diffusion_pytorch_model-0000{1,2}-of-00002.safetensors` từ `Qwen/Qwen-Image-2.1`, 14,2 GB) → `transformer-q4.qipack` 3,56 GB (297 tensors, 231 ma trận rotated-Q4), 124,15 s, round-trip verify qua chính binary đạt.
2. Chạy `benchmark-q4-inference-1024` (dequant Q4→FP16 theo từng tile 32×64 ngay trong SIMD-group GEMM lúc suy luận), cùng prompt/seed 42/40 bước/1024×1024 như `base-1/2/3`:

| Case | Precision | Tổng thời gian | Transformer | Peak RSS | Peak footprint | Ảnh (sha256) |
|---|---|---:|---:|---:|---:|---|
| `native-base-fp16` (median) | FP16 | 484,75 s | 478,50 s | 1,69 GB | 7,41 GB | `d6a44d30...` |
| `native-q4-inference` (1 mẫu) | rotated-Q4 (H256), dequant per-tile | **572,37 s** | 567,30 s | 3,70 GB | 9,22 GB | `91a74393...` |

**Kết quả: Q4 chậm hơn FP16 ~18% (572,37 s vs 484,75 s), dù file trên đĩa nhỏ hơn ~4× (3,56 GB vs 14,2 GB).** Đây không phải lỗi đo — README của chính upstream `qwen-image-cplus` (đọc trực tiếp, dòng ~737-780) giải thích: Q4 ở bản backend này là **"storage-only"** — không có kernel GEMM low-bit hợp nhất (khác Nunchaku/SVDQuant, vốn viết kernel CUDA riêng cho compute ở 4-bit). Phải dequant Q4→FP16 mới nhân được, và chi phí dequant (dù làm 1 lần lúc khởi động — `benchmark-q4-eager-1024` — hay theo từng tile lúc suy luận — `benchmark-q4-inference-1024`) tốn hơn phần băng thông đọc trọng số tiết kiệm được. Chính upstream cũng tự đo (prompt "CASABLANCA"/seed 1301 — khác của chúng ta, không so trực tiếp được, nhưng cùng hướng): FP16 gốc 418,59 s, eager-Q4 539,55 s (+29%), destination-tile-Q4 709,73 s (+70%) — cả hai đường Q4 đều chậm hơn FP16 trên M1 Max. README ghi rõ: artifact Q4 này "initially kept inference-disabled... production generation still requires the matching H256 transform" — nói cách khác, lệnh `generate-1024` sản xuất **không chấp nhận** file Q4_PACKED; Q4 chỉ truy cập được qua các lệnh `benchmark-q4-*`, không phải đường dẫn dùng thật.

**Trả lời câu hỏi "quantize có giúp không":** giúp giảm dung lượng đĩa (~4×), nhưng **không giúp tốc độ** trên backend/phần cứng này — vì thiếu kernel compute low-bit hợp nhất. Muốn quantize giúp tốc độ thật (như Nunchaku NVFP4 report ~3,2× trên RTX 5060 Ti) cần kernel viết riêng cho việc tính toán ở độ chính xác thấp, không chỉ nén lưu trữ — và các kernel đó hiện chỉ có cho CUDA, chưa có cho Metal/Apple Silicon.

## Bảng đầy đủ

Xem `comparison.csv`. Tóm tắt:

| Case | Backend | Precision | Res | Steps | CFG | Scheduler | RNG | Cache | Phạm vi đo | Mẫu | Median/giá trị (s) |
|---|---|---|---|---:|---:|---|---|---|---|---:|---:|
| GGUF lịch sử (warm) | sd-server | Q4_K_M | 1024² | 20 | 6.0 | Flux (auto flow-shift) | cuda (mặc định sd.cpp) | tắt | HTTP request, model đã resident (không tính load) | 3 (run 2-4) | 1067,15 |
| Native base | qwen-image-cplus | FP16 | 1024² | 40 | không có (guidance-free) | FlowMatch Euler, exp. dynamic shift mu=0,6935484@4096 token, terminal shift 0,02 | native PyTorch CPU MT19937 (BF16-rounded noise) | `none` | fresh process (load + suy luận + ghi PNG) | 3 | 484,75 |
| GGUF control | sd-cli | Q4_K_M | 1024² | 40 | 1.0 | Flux (auto flow-shift) | cuda (mặc định, không truyền `--rng`) | tắt | fresh process (cùng phạm vi native) | 1 | 1039,15 |
| Native cache-dit | qwen-image-cplus | FP16 | 1024² | 40 | không có | như native base | như native base | `cache-dit-0.16` | fresh process | 1 | 160,08 |
| Native Q4 (storage-only) | qwen-image-cplus | rotated-Q4 (H256), dequant per-tile | 1024² | 40 | không có | như native base | như native base | tắt | fresh process | 1 | 572,37 |

Chi tiết CFG/scheduler/RNG/precision của native lấy từ mã nguồn đã pin của `qwen-image-cplus` (đọc trực tiếp, không suy đoán; file ghi chép `source-contract.json` không đưa vào repo này).

**Vì sao so GGUF lịch sử (20 bước/CFG 6) với GGUF control (40 bước/CFG 1) hợp lý:** CFG 6 cần 2 forward pass/bước (conditional + unconditional) → 20×2=40 pass; CFG 1 không cần nhánh unconditional → 40×1=40 pass. Cả hai case GGUF vì vậy có cùng 40 forward pass, và thời gian đo được gần nhau (1067,15 s warm-request vs 1012,20 s fresh-diffusion) — nhất quán, xác nhận phép quy đổi hợp lệ và không có bất thường lớn giữa hai lần đo GGUF.

**Peak RSS/memory footprint:** đo bằng `/usr/bin/time -l` (macOS), theo tiến trình đơn lẻ, không phải tổng unified/GPU memory. RSS ~1,69 GB khi streaming khớp với log: `resident_pack_bytes=271679488` (272 MB) cộng 3 ring slot × `ring_slot_bytes=436224000` (436 MB/slot ⇒ ~1,31 GB cho 3 slot) ≈ 1,58 GB tổng — gần đúng với RSS 1,69 GB đo được, không phải số bất thường. Xem bảng residency ở mục "Kết luận chính" để có số liệu đầy đủ. `peak memory footprint` phản ánh tổng bộ nhớ dùng thực tế sát hơn RSS cổ điển khi có mmap read-only, và là con số nên dùng khi ước lượng ngân sách RAM.

## Ảnh

Ảnh output của từng lượt (thư mục `runs/`) không đưa vào repo này. Ảnh native base 40 bước với cùng prompt mèo và seed 42 nằm ở ô đầu tiên của [`distilled-comparison.png`](distilled-comparison.png).

- Ba ảnh `base-1`, `base-2`, `base-3` **byte-giống hệt nhau** (cùng sha256 `d6a44d30...`), xác nhận RNG tái lập đúng qua 3 tiến trình độc lập.
- Có thêm một lượt smoke 512×512/3 bước (không thuộc baseline, chỉ kiểm tra pipeline).

Nhận xét chủ quan (một prompt, không đại diện toàn diện chất lượng model): cả 3 ảnh (native `none`, GGUF control, native cache-dit) đều đúng chủ thể (mèo cam), đúng bối cảnh (bàn gỗ, quán cà phê), chữ "QWEN IMAGE" trên biển hiệu đọc được và đúng chính tả ở cả 3. Không thấy lỗi hình (không NaN, không mảng đen, không nhiễu vỡ cấu trúc) ở bất kỳ ảnh nào trong log hay khi xem trực tiếp.

## Độ lặp lại giữa 3 lượt base

Ảnh giống hệt nhau tuyệt đối (xem trên), nhưng thời gian không hoàn toàn ổn định: base-1=484,73 s, base-2=484,75 s, base-3=518,87 s — **base-3 chậm hơn ~7% so với hai lượt đầu** (transformer 512,56 s so với ~478,6 s). Không có swap, không lỗi trong log của base-3; nhiều khả năng là biến động nhiệt/lịch CPU-GPU nền của máy trong lúc benchmark chạy tuần tự dài, không phải lỗi cấu hình. Vì vậy dùng median (484,75 s) thay vì trung bình, và không mô tả 3 lượt là "hoàn toàn ổn định".

## Các lượt kiểm thử wrapper (không phải số đo model)

`wrapper-test-fail` và `wrapper-test-timeout` (trong `runs/`, không đưa vào repo) là hai lượt cố ý cho tiến trình thất bại (`/usr/bin/false`, exit 1) và vượt timeout (`sleep 30` với `timeout_s=3`) để xác nhận `native_benchmark.run_case` báo đúng `status=failed`, giữ log, và dừng tiến trình khi vượt timeout (SIGTERM, exit -15). Đây là kiểm thử hạ tầng đo, không phải kết quả model, không tính vào bảng so sánh.

## Giới hạn phép so sánh

- Baseline GGUF lịch sử đo trên HTTP server đã resident (loại trừ thời gian nạp model); native và GGUF-control đo trên fresh-process (bao gồm nạp model). Không so trực tiếp hai cột này theo nghĩa "tổng trải nghiệm người dùng" mà chỉ theo nghĩa "thời gian tính toán diffusion cho cùng số forward pass".
- Chỉ một prompt, một seed (42), một cấu hình kích thước (1024×1024) được thử — không phải đánh giá chất lượng toàn diện qua nhiều prompt/độ phân giải.
- `cache-dit-0.16` và bất kỳ nhánh distilled/MLX nào **không bắt buộc phải chạy hết** để coi baseline native đã hoàn tất (theo tiêu chí đặt ra trước khi đo); ở đây mới thử 1 mẫu cache-dit để có góc nhìn sơ bộ, chưa lặp lại để tính phương sai.
- `inspect` CLI báo lỗi "header exceeds the Safetensors limit" trên file qipack (không chặn benchmark, `pack-metadata` vẫn đọc được metadata cần thiết; đây là giới hạn công cụ, không phải lỗi model).
- Không thử độ phân giải khác 1024×1024, không thử batch>1, không thử negative prompt (native không hỗ trợ).
- `base-resident-1` (ép `QI_DISABLE_WEIGHT_RING=1`) chỉ có 1 mẫu — nằm ngoài phạm vi đo ban đầu, chạy thêm để tách hiệu ứng cache-dit khỏi hiệu ứng bộ nhớ. Không đủ mẫu để chốt chính xác % hiệu ứng residency (xem mục "Kết luận chính").

## Lệnh đã chạy (đã xác minh)

```bash
# Native FP16, cache tắt tường minh — baseline chính
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-fp16-v4.qipack models-native \
  OUTPUT.png "PROMPT" 42 40 none

# Native FP16 với cache-dit-0.16 (xấp xỉ, nhanh hơn nhưng có thể đổi ảnh)
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-fp16-v4.qipack models-native \
  OUTPUT.png "PROMPT" 42 40 cache-dit-0.16

# Đọc metadata pack (không sửa)
vendor/qwen-image-cplus-release/bin/qwen-image-cplus pack-metadata \
  models-native/qwen-image-2.1-fp16-v4.qipack

# Ép resident (tắt weight-ring) để đo riêng hiệu ứng bộ nhớ — biến môi trường thật, đọc từ mã nguồn
QI_DISABLE_WEIGHT_RING=1 vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-fp16-v4.qipack models-native \
  OUTPUT.png "PROMPT" 42 40 none
```

Sinh lại `comparison.csv` từ toàn bộ `results-native/runs/*/metrics.json` cộng `results/summary.json` (cần thư mục `runs/` của một lượt đo mới, vì `runs/` không đưa vào repo):

```bash
cd experiment && python3 compare_backends.py
```

## Đề xuất

Cho khối lượng công việc benchmark (Qwen-Image-2.1, 1024×1024, FP16 base) trên máy M1 Max này: **ưu tiên native `qwen-image-cplus` với cache=`none` làm baseline chính xác**, vì đã nhanh hơn đường GGUF hiện có ~2,1× ở cùng số forward pass và cho ảnh đúng/không lỗi, chỉ cần ~7,4 GB peak footprint (chế độ streaming mặc định ở 1024×1024). Nếu cần thêm tốc độ và chấp nhận xấp xỉ, `cache-dit-0.16` cho thêm ~3,03× nữa (160 s) với ảnh gần như không đổi ở phép thử 1 mẫu này — phần lớn mức tăng tốc đó đến từ chính xấp xỉ cache (1 mẫu đo riêng cho thấy hiệu ứng residency chỉ nhỏ, ~3%, nhưng nằm trong biên độ dao động tự nhiên giữa các lượt đã thấy nên chưa chốt được số chính xác — xem "Kết luận chính"), nhưng đổi lại tốn thêm bộ nhớ đáng kể (~18 GB peak footprint, do cache-dit bắt buộc chạy resident theo mã nguồn) — vẫn thoải mái trên máy 64 GB này nhưng cần cân nhắc trên máy ít RAM hơn; nên chạy thêm mẫu cache-dit (và base-resident-2/3) trước khi dùng cho sản xuất. Chưa cần thử distilled hay MLX vì mục tiêu tốc độ đã đạt được chỉ bằng cách đổi backend/precision.
