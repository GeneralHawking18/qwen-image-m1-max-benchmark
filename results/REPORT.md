# Kết quả benchmark Qwen-Image-2.1 local

Ngày đo: 27/09/2026, múi giờ Asia/Ho_Chi_Minh.

Chạy thành công trên MacBook Pro M1 Max, GPU 32 nhân, RAM unified 64 GiB, macOS 15.7.4, backend stable-diffusion.cpp Metal.

Cấu hình: denoiser GGUF Q4_K_M, Qwen3-VL-8B-Instruct UD-Q4_K_XL, VAE BF16, 1024×1024, 20 bước Euler, CFG 6, seed 42, batch 1. Flash attention bật. Cả bốn yêu cầu tuần tự dùng chung một tiến trình và cùng prompt; conditioning được cache ở các lượt sau.

| Lượt | HTTP local, giây | Tổng backend, giây | Prompt, giây | Diffusion, giây | VAE, giây |
|---|---:|---:|---:|---:|---:|
| 1 | 948.81 | 948.63 | 0.51 | 930.27 | 17.82 |
| 2 | 1040.92 | 1040.69 | 0.00 | 1022.57 | 18.10 |
| 3 | 1067.15 | 1066.95 | 0.00 | 1048.69 | 18.25 |
| 4 | 1070.76 | 1070.57 | 0.00 | 1052.50 | 18.06 |

**Trung vị lượt 2–4: 1.067,15 giây, khoảng 17 phút 47 giây/ảnh.** Lượt đầu: 948,81 giây, khoảng 15 phút 49 giây. Các lượt sau không nhanh hơn lượt đầu trong phiên đo này; chưa đo nhiệt độ/xung GPU nên không quy kết nguyên nhân.

Khởi động đến API sẵn sàng: 3,05 giây, gồm thiết lập model với mmap/eager-load. File model và thư viện Metal đã được hệ điều hành cache trước đó; đây không phải thời gian cold start từ ổ đĩa chưa cache. Thời gian tải file và build không tính vào inference.

## Bộ nhớ

- Backend báo trọng số 9.067,02 MiB (~8,85 GiB) trên Metal; không gồm toàn bộ buffer trung gian.
- Peak RSS tiến trình con theo macOS: 2.713.944.064 byte (~2,53 GiB). Do dùng mmap và unified memory, RSS không phản ánh tổng bộ nhớ trọng số/GPU và không được dùng làm yêu cầu RAM tối thiểu.
- Snapshot bộ nhớ chụp lúc đo (`memory-snapshot.txt`, không đưa vào repo này) chỉ là một thời điểm trong lượt đầu; không phải peak của toàn bộ pipeline.

## Kiểm chứng

- SHA256 cả ba file model khớp thông tin của nhà phát hành.
- Log nhận dạng đúng Qwen Image 2.1; DiT, conditioner và VAE đều phân cho MTL0, Apple M1 Max.
- Cả bốn PNG vượt qua kiểm tra CRC, giải nén dữ liệu ảnh, kích thước 1024×1024 và metadata 20 steps/Euler/CFG 6/seed 42.
- Cả bốn file ảnh có cùng SHA256 trong lần chạy này. Đã xem trực tiếp ảnh lượt 1 và 4, ảnh hiển thị đúng chủ thể và chữ trong prompt.
- Thời gian backend và HTTP lệch dưới 0,25 giây mỗi lượt; HTTP bao gồm mã hóa/truyền PNG qua localhost.
- Server đã được dừng sau lượt 4.

## Nhận định

Cấu hình này chạy được hoàn toàn local và phù hợp cho tạo ảnh khi chấp nhận chờ khoảng 18 phút/ảnh. Nó chậm cho thao tác thử prompt liên tục. Giảm độ phân giải hoặc số steps là hướng thử tiếp theo; chưa benchmark các cấu hình đó nên chưa có số tốc độ hay kết luận chất lượng tương ứng.

Xem `../README.md` để chạy lại; dữ liệu gốc nằm ở `benchmark.json`, `benchmark-config.json`, `verified-models.json`, `summary.json` và `timings.csv`. Log backend (`server.log`) và ảnh `run-2.png`…`run-4.png` không đưa vào repo này; bốn ảnh có cùng SHA256 nên `run-1.png` đại diện cho cả bốn. Các script trong `experiment/` là công cụ của phép thử, không phải ứng dụng production.
