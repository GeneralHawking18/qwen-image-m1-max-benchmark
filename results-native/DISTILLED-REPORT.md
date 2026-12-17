# Qwen-Image-2.1 distilled (Viggle) trên M1 Max — spike, 2026-10-03

**Câu hỏi:** dùng model distilled thì inference 1024×1024 nhanh hơn bao nhiêu, và chất lượng còn chấp nhận được không?

**Máy:** MacBook Pro 14" (`MacBookPro18,4`), M1 Max 32 GPU cores, 64 GB, macOS 15.7.4, cắm sạc. Backend `qwen-image-cplus` v0.2.2 (`vendor/qwen-image-cplus-release`), đo fresh-process qua `experiment/run_distilled.py` → `native_benchmark.run_case`, seed 42.

## Kết quả

| Case | Bước | Trung vị end-to-end | Tăng tốc so với base | Peak footprint | Mẫu |
|---|---:|---:|---:|---:|---:|
| Base FP16, `none` (đo trước đây) | 40 | 484,75 s | 1× | 7,4 GB | 3 |
| Base FP16, `cache-dit-0.16` (xấp xỉ, đo trước đây) | 40 | 160,08 s | 3,0× | 18,1 GB | 1 |
| **Viggle v0.2.1 6-step LoRA** | 6 | **99,6 s** (cat-2/3/4: 95,4 / 99,6 / 99,9) | **4,9×** | 9,1 GB | 3 |
| **Viggle v0.1 4-step (full fine-tune)** | 4 | **55,5 s** (52,4 / 55,8 / 55,5) | **8,7×** | 7,4 GB | 3 |
| Viggle 4-step, resident (`QI_DISABLE_WEIGHT_RING=1`) | 4 | 54,3 s | 8,9× | 17,9 GB | 3 |

- Base vẫn ổn định ở các lượt chạy lại hôm nay: 467 s (face), 505 s (poster). Mốc 485 s vì vậy vẫn dùng được để tính tỉ lệ tăng tốc.
- Mỗi pack cho ảnh **giống hệt từng byte** giữa các lượt (cùng sha256), nên RNG tái lập đúng.
- Face/poster với 1 mẫu: 6-step mất 96,3 / 97,3 s; 4-step mất 55,2 / 55,0 s. Tốc độ không phụ thuộc prompt.
- Resident ở 4-step chỉ nhanh hơn khoảng 2%, trong khi tốn thêm khoảng 10 GB, nên không đáng.
- Thử binary v0.2.3 (`vendor/qwen-image-cplus-v0.2.3`, CLI đổi thành `generate … 1024 1024 SEED`): 6-step mất 95,5 / 98,0 / 97,6 s, ảnh byte-giống hệt v0.2.2, **không nhanh hơn**.

## Chất lượng (chủ quan, 3 prompt, 1 seed)

Ảnh so sánh: [`distilled-comparison.png`](distilled-comparison.png). Hàng: mèo/"QWEN IMAGE", chân dung ông lão đánh cá, poster "HA NOI" có dòng chữ dài. Cột: base 40 bước, 6-step, 4-step.

- **Chữ:** cả 3 cấu hình đều viết đúng "QWEN IMAGE", "HA NOI" và "OLD QUARTER NIGHT MARKET - OPEN 6PM TO MIDNIGHT".
- **6-step:** bố cục bám rất sát base cùng seed. Chân dung gần như giống hệt, chi tiết da tốt. Poster có một biển chữ nhỏ ở hậu cảnh bị nhòe (ở base biển đó không có chữ).
- **4-step:** bố cục khác base nhiều hơn (là model fine-tune riêng). Chất lượng nhìn vẫn tốt, da và vải chi tiết, không thấy lỗi hình.
- PSNR so với ảnh base cùng seed (đo độ *giống base*, **không** phải chất lượng): 6-step 18,2 / 20,9 / 13,1 dB; 4-step 13,3 / 15,6 / 11,4 dB (mèo/mặt/poster).
- Model card Viggle v0.1 tự ghi là "preview; text may garble more often than the 40-step base". Ba prompt ở đây chưa đủ để loại trừ điều này.

## Cách lấy các pack

- **4-step:** `qwen-image-2.1-viggle-v0.1-4step-fp16-v4.qipack` từ `netdur/Qwen-Image-2.1-QIPACK@258313345e…`, sha256 `d05edecb…` đã xác minh. Tải bằng `curl -L --fail -C -` (có resume) từ `https://huggingface.co/netdur/Qwen-Image-2.1-QIPACK/resolve/<revision>/<file>`, vì `hf download` (xet) không tải được byte nào.
- **6-step:** **không cần tải pack 14 GB.** Pack chính thức chỉ là transformer base cộng metadata. Clone APFS file base (`cp -c`, không tốn dung lượng) rồi chạy `pack-metadata … kind=distilled steps=6 shift_terminal=none cache=none schedule=viggle-v0.2.1-6 lora=viggle-v0.2.1-r256` sẽ ra sha256 `be2e72ed…`, **trùng chính xác** bản trên HF. Chỉ cần tải LoRA `Qwen-Image-2.1-viggle-turbo-v0.2.1-6step-lora-r256.safetensors` (1,36 GB, sha256 `2a0148f5…` đã xác minh, `verify-viggle-lora` báo hợp lệ 454 tensor).

```bash
# 4-step (nhanh nhất, ~55 s)
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-viggle-v0.1-4step-fp16-v4.qipack models-native \
  output.png "PROMPT" 42 4 none

# 6-step LoRA (sát base hơn, ~100 s) — không truyền STEPS, pack metadata tự chọn 6 bước + LoRA
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-viggle-v0.2.1-lora-fp16-v4.qipack models-native \
  output.png "PROMPT" 42
```

## Những hướng đã thử nhưng không được

1. **Merge LoRA vào trọng số (6-step, resident):** mỗi bước 6-step mất khoảng 15 s, so với khoảng 12 s ở base, vì LoRA được tính riêng ở mọi bước (`lora_merged=false`). Runtime chỉ merge khi tắt weight-ring. Với `QI_DISABLE_WEIGHT_RING=1` thì merge chạy (`lora_merged=true`, 0,6 s), nhưng **bước 1 sinh NaN** ("non-finite value at 0") ở cả 5 lượt, trên cả v0.2.2 lẫn v0.2.3. Không phải do tràn FP16: |W+BA| lớn nhất chỉ 2,53 (`transformer_blocks.2.img_mlp.out`, alpha/r = 1). Đây là bug runtime cần báo upstream.
2. **v0.2.3:** không nhanh hơn, không sửa được lỗi trên.

## Vì sao chậm hơn số upstream (39,4 s cho 4-step)?

Chưa xác định được. Upstream đo trên M1 Max 32 GB chạy **macOS 26.6.2**, wall time mỗi bước là 8,8 / 8,6 / 8,6 / 8,6 s. Máy này chạy macOS 15.7.4, nên driver Metal khác.
- Wall time mỗi bước ở đây: lượt chạy lúc máy còn nguội (`base-face-1`, ngay sau khi máy nghỉ) đã mất **10,5 s ở bước 1**, rồi chỉ tăng nhẹ lên khoảng 11,7 s (+10%). `viggle4-cat-1`: 10,5 / 11,1 / 11,3 / 11,7 s.
- Nghĩa là nhiệt độ (thermal throttling, máy 14" không có High Power Mode) giải thích được **tối đa khoảng 10%**. Phần chênh lớn hơn nằm ở chỗ khác, có thể là OS hoặc driver.
- (`gpu_ms` của bước 1 ghi khoảng 7,2 s nhưng kèm cờ `gpu_timing_fragmented=true`, nên không dùng để so sánh được.)
- Cách xác nhận throttling: chạy một lượt 4-step, đồng thời chạy `sudo powermetrics --samplers gpu_power -i 1000 -n 70` để xem xung GPU.

## Giới hạn

- 1 seed, 3 prompt, chỉ 1024×1024. Đánh giá chất lượng là chủ quan. PSNR không phải metric chất lượng.
- Lượt `viggle6-cat-1` bị loại khỏi thống kê vì máy vào Deep Idle sleep giữa chừng (timer nội bộ đo được 1954 s). Lượt `viggle6-cat-4` là lượt chạy thay.
- `experiment/run_distilled.py` là công cụ tạm cho spike này.
