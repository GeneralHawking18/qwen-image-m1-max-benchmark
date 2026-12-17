# Qwen-Image-2.1 trên Apple M1 Max

[English](README.md) · Tiếng Việt

Đây là phép thử khả thi và đo inference local, không phải ứng dụng production.

Repo này chỉ chứa script, báo cáo và số đo. Binary backend (`build/`, `vendor/`) và trọng số model (`models/`, `models-native/`) không đưa vào; cách lấy lại xem mục *Reproduce* trong [README.md](README.md).


## Kết quả đo

**Chạy được trên máy này: trung vị 17 phút 47 giây/ảnh** ở 1024×1024, 20 steps.

| Lượt | Thời gian sinh ảnh |
|---|---:|
| 1 | 948,81 giây — 15 phút 49 giây |
| 2 | 1.040,92 giây — 17 phút 21 giây |
| 3 | 1.067,15 giây — 17 phút 47 giây |
| 4 | 1.070,76 giây — 17 phút 51 giây |

Không tính thời gian tải model hoặc build. Xem [báo cáo chi tiết](results/REPORT.md), [ảnh mẫu](results/run-1.png) và [số đo JSON](results/summary.json).

## Máy và backend

- MacBook Pro, Apple M1 Max, GPU 32 nhân, unified memory 64 GiB.
- macOS 15.7.4; máy cắm nguồn, các ứng dụng sẵn có vẫn chạy.
- stable-diffusion.cpp commit `2f886889e6e8b78738d6b87f7191f6018557c551`.
- Build Release, Metal (`MTL0`), 8 CPU threads, flash attention, mmap và eager loading.
- Model: Unsloth Qwen-Image-2.1 Q4_K_M; text encoder Qwen3-VL-8B-Instruct UD-Q4_K_XL; VAE riêng cho Qwen-Image-2.1 BF16.

## Sinh một ảnh

Chạy từ thư mục này:

```bash
./build/bin/sd-cli \
  --diffusion-model models/qwen-image-2.1-Q4_K_M.gguf \
  --llm models/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
  --vae models/qwen_image_2.1_vae_bf16.safetensors \
  --backend MTL0 --fa --mmap --eager-load --threads 8 \
  -W 1024 -H 1024 --steps 20 --cfg-scale 6 --sampling-method euler \
  --seed 42 \
  -p 'A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting.' \
  -o output.png
```

Lệnh CLI khởi tạo model mỗi lần. Phép benchmark dùng `sd-server` giữ nguyên model trong RAM cho cả bốn lượt.

## Phương pháp đo

- 1024×1024, 20 steps, Euler, CFG 6, seed 42, batch 1, negative prompt trống.
- Flow schedule tự động của backend. Không bật cache bỏ qua diffusion steps; giữ prefix cache mặc định của model.
- Lượt đầu và ba lượt tiếp theo dùng cùng prompt và seed; các lượt sau có cache conditioning.
- `request_seconds` đo bằng đồng hồ monotonic từ lúc gửi HTTP local đến khi nhận xong JSON ảnh; gồm mã hóa PNG và truyền qua localhost.
- `server.log` ghi riêng thời gian mã hóa prompt, diffusion, VAE và tổng `generate_image`.
- `startup_to_ready_seconds` là thời gian tạo tiến trình đến khi API trả lời, kiểm tra mỗi giây. Với mmap, đây không phải phép đo đọc toàn bộ trọng số từ ổ đĩa lạnh.
- Đã chạy `--list-devices` trước benchmark; thư viện Metal và file tải vừa xong có thể được hệ điều hành cache.
- `child_max_rss_bytes_macos` là peak RSS tiến trình con theo macOS, không phải tổng bộ nhớ unified/GPU. Số bộ nhớ trọng số từ backend cũng không bao gồm mọi buffer trung gian.
- Chữ `RNG: cuda` trong metadata là thuật toán sinh số ngẫu nhiên của sd.cpp; backend tính toán thực tế là Metal, được xác nhận trong log.

## Dữ liệu và phép thử

- `results/benchmark-config.json`: lệnh server và yêu cầu chính xác.
- `results/benchmark.json`: số đo từng lượt; được cập nhật khi mỗi lượt xong.
- `results/run-1.png`: ảnh lượt 1 (bốn lượt cho ảnh có cùng SHA256; log backend `server.log` và ảnh lượt 2–4 không đưa vào repo).
- `results/model-sources.json`: nguồn và revision Hugging Face đã cố định.
- `results/expected-sha256.json`, `results/verified-models.json`: SHA256 do nhà phát hành công bố, và SHA256 cùng kích thước đã xác minh.
- `experiment/benchmark.py`: script thử nghiệm tạm, chạy bốn lượt rồi tự dừng server.

Chạy lại benchmark sẽ ghi đè dữ liệu trong `results/`; hãy sao lưu kết quả cũ trước:

```bash
caffeinate -i python3 experiment/benchmark.py
```

## [Thực nghiệm/experimental] Backend native qwen-image-cplus (FP16)

Script và lệnh dưới đây là **công cụ đo tạm, thử nghiệm** (không phải ứng dụng); xem đầy đủ tại [`results-native/REPORT.md`](results-native/REPORT.md) và [`results-native/comparison.csv`](results-native/comparison.csv).

**Kết quả:** cùng prompt/seed/40 forward pass, native FP16 nhanh hơn đường GGUF Q4_K_M hiện có ~2,1× (484,75 s vs 1039,15 s fresh-process); bật `cache-dit-0.16` (xấp xỉ) nhanh thêm ~3,03× nữa (160,08 s), ảnh gần như không đổi ở phép thử 1 mẫu — phần lớn mức tăng đến từ chính cache (đo riêng 1 mẫu cho thấy hiệu ứng của việc cache-dit bắt buộc chạy "resident" chỉ nhỏ, ~3%, nhưng chưa đủ mẫu để chốt số chính xác), tốn thêm bộ nhớ ~18 GB peak footprint so với ~7,4 GB khi streaming; chi tiết ở `results-native/REPORT.md`.

- Backend: [`qwen-image-cplus`](https://github.com/netdur/qwen-image-cplus) release `v0.2.2`, commit `9e46edc50adb08c6fbd6273e10530baafe090064` — binary tại `vendor/qwen-image-cplus-release/bin/qwen-image-cplus`.
- Model: [`netdur/Qwen-Image-2.1-QIPACK`](https://huggingface.co/netdur/Qwen-Image-2.1-QIPACK) revision `258313345ede30f53f46d94d82a018cfbb6f6846`, file `qwen-image-2.1-fp16-v4.qipack` (base FP16, `pack-metadata` xác nhận `kind=base`, không phải distilled/LoRA) — đặt tại `models-native/`.

```bash
# Baseline chính xác: cache tắt tường minh
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-fp16-v4.qipack models-native \
  output.png \
  'A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting.' \
  42 40 none

# Xấp xỉ nhanh hơn, có thể đổi ảnh chút ít — chỉ dùng khi đã chấp nhận đánh đổi
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-fp16-v4.qipack models-native \
  output.png "PROMPT" 42 40 cache-dit-0.16
```

**Thử thêm: quantize Q4 trong chính native backend (2026-09-30) — không giúp tốc độ.** `qwen-image-cplus` có Q4 "storage-only" (`quantize-transformer-q4` + `benchmark-q4-inference-1024`): file nhỏ hơn ~4× (3,56 GB vs 14,2 GB) nhưng **chậm hơn FP16 ~18%** (572,37 s vs 484,75 s) vì phải dequant Q4→FP16 lúc suy luận, không có kernel GEMM low-bit hợp nhất (khác Nunchaku/SVDQuant vốn là kernel CUDA riêng). Chi tiết + số liệu upstream tự đo (cùng hướng): `results-native/REPORT.md`.

Giới hạn: mới đo 1 prompt/1 độ phân giải (1024×1024)/1 seed; chưa thử MLX/mflux (distilled đã thử, xem mục Viggle bên dưới).

## [Thực nghiệm] Model distilled Viggle — nhanh nhất hiện tại (2026-10-03)

Cùng backend native, 1024×1024, seed 42, fresh process (chi tiết: [`results-native/DISTILLED-REPORT.md`](results-native/DISTILLED-REPORT.md), ảnh so sánh: [`results-native/distilled-comparison.png`](results-native/distilled-comparison.png)):

| Model | Bước | Trung vị | So với base 485 s |
|---|---:|---:|---:|
| Viggle v0.1 4-step | 4 | **55,5 s** | 8,7× |
| Viggle v0.2.1 6-step LoRA | 6 | **99,6 s** | 4,9× |

Cả hai đều viết đúng chữ ở 3 prompt thử (mèo, chân dung, poster). Bản 6-step bám sát ảnh base hơn. Đây là model distilled, không còn là model gốc.

```bash
vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
  models-native/qwen-image-2.1-viggle-v0.1-4step-fp16-v4.qipack models-native \
  output.png "PROMPT" 42 4 none
```

## Biên dịch lại

```bash
cmake -S vendor/stable-diffusion.cpp -B build \
  -DCMAKE_BUILD_TYPE=Release -DSD_METAL=ON \
  -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_SERVER_BUILD_FRONTEND=OFF
cmake --build build --config Release -j 8
```

Chỉ cần submodule `ggml` cho cấu hình build này. Không cần giao diện web, libwebp hay libwebm.

Nguồn: [Unsloth](https://unsloth.ai/docs/models/qwen-image-2.1), [model card GGUF](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF), [backend Qwen-Image-2.1](https://github.com/leejet/stable-diffusion.cpp/blob/2f886889e6e8b78738d6b87f7191f6018557c551/docs/qwen_image_2.1.md).
