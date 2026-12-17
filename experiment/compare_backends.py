"""Build results-native/comparison.csv from run metrics; does not assume same-seed images match across backends."""
import csv
import json
from pathlib import Path

RUNS_DIR = Path('../results-native/runs') if Path('../results-native').exists() else Path('results-native/runs')
BASE = RUNS_DIR.parent.parent
RUNS_DIR = BASE / 'results-native' / 'runs'
HIST_SUMMARY = BASE / 'results' / 'summary.json'
OUT_CSV = BASE / 'results-native' / 'comparison.csv'


def load_metrics(case):
    return json.loads((RUNS_DIR / case / 'metrics.json').read_text())


def peak_footprint_mb(case):
    import re
    text = (RUNS_DIR / case / 'resource.log').read_text()
    m = re.search(r'(\d+)\s+peak memory footprint', text)
    return round(int(m[1]) / 1e6, 1) if m else None


def median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


rows = []

# --- Historical GGUF warm baseline (model-resident HTTP server), from results/summary.json ---
hist = json.loads(HIST_SUMMARY.read_text())
warm_rows = [r for r in hist['rows'] if r['run'] in (2, 3, 4)]  # run 1 excluded: first measured request, different warm-up state
warm_request_seconds = [r['request_seconds'] for r in warm_rows]
median_request = median(warm_request_seconds)
median_row = min(warm_rows, key=lambda r: abs(r['request_seconds'] - median_request))
rows.append({
    'case': 'gguf-historical-warm',
    'backend': 'stable-diffusion.cpp sd-server (Q4_K_M)',
    'weights_precision': 'Q4_K_M',
    'resolution': '1024x1024',
    'steps': 20,
    'cfg': 6.0,
    'forward_passes': 40,
    'cache': 'off',
    'timer_scope': 'HTTP request on already-loaded model (model-resident warm; excludes process start and model load)',
    'sample_count': len(warm_rows),
    'wall_seconds_all': ';'.join(f'{v:.2f}' for v in warm_request_seconds),
    'median_wall_seconds': round(median_request, 2),
    'diffusion_or_transformer_seconds': median_row['diffusion_seconds'],
    'vae_seconds': median_row['vae_seconds'],
    'peak_rss_mb': round(hist['child_max_rss_bytes_macos'] / 1e6, 1),
    'peak_footprint_mb': None,
    'image_sha256': median_row['sha256'],
    'seed': 42,
    'notes': 'Đường lịch sử results/summary.json, warm request run 2-4 (run 1 loại vì là request đầu tiên, warm-up khác). Median chọn theo request_seconds gần median nhất; diffusion/vae lấy cùng hàng đó.',
})

# --- Native base FP16, cache=none, 3 samples ---
base_cases = ['base-1', 'base-2', 'base-3']
base_metrics = [load_metrics(c) for c in base_cases]
base_walls = [m['process_wall_seconds'] for m in base_metrics]
median_wall = median(base_walls)
median_idx = min(range(len(base_metrics)), key=lambda i: abs(base_walls[i] - median_wall))
rows.append({
    'case': 'native-base-fp16',
    'backend': 'qwen-image-cplus (native/Metal)',
    'weights_precision': 'FP16 transformer (BF16 vectors/global)',
    'resolution': '1024x1024',
    'steps': 40,
    'cfg': 'none (guidance-free, 1 forward/step)',
    'forward_passes': 40,
    'cache': 'none (tường minh)',
    'timer_scope': 'fresh process: khởi động tiến trình + load model + suy luận + ghi PNG',
    'sample_count': len(base_metrics),
    'wall_seconds_all': ';'.join(f'{w:.2f}' for w in base_walls),
    'median_wall_seconds': round(median_wall, 2),
    'diffusion_or_transformer_seconds': base_metrics[median_idx]['phase_seconds']['transformer'],
    'vae_seconds': base_metrics[median_idx]['phase_seconds']['vae'],
    'peak_rss_mb': round(base_metrics[median_idx]['peak_rss_bytes'] / 1e6, 1),
    'peak_footprint_mb': peak_footprint_mb(base_cases[median_idx]),
    'image_sha256': base_metrics[median_idx]['image_sha256'],
    'seed': 42,
    'notes': ('3 lượt cho ảnh byte-giống hệt nhau (sha256 giống nhau cả 3) — RNG tái lập đúng qua tiến trình mới. '
              'Weight loading mode = weight-ring streaming, bật mặc định vì target_rows=(1024/16)*(1024/16)=4096>=4096 '
              '(resident_pack_bytes~272MB tại một thời điểm, không phải toàn bộ 14.2GB); '
              'các cột transformer/vae/rss/footprint lấy từ lượt median (' + base_cases[median_idx] + ').'),
})

# --- Native base FP16, resident (QI_DISABLE_WEIGHT_RING=1), tách riêng hiệu ứng residency ---
resident_case = 'base-resident-1'
if (RUNS_DIR / resident_case / 'metrics.json').exists():
    resident = load_metrics(resident_case)
    rows.append({
        'case': 'native-base-fp16-resident',
        'backend': 'qwen-image-cplus (native/Metal)',
        'weights_precision': 'FP16 transformer (BF16 vectors/global)',
        'resolution': '1024x1024',
        'steps': 40,
        'cfg': 'none (guidance-free, 1 forward/step)',
        'forward_passes': 40,
        'cache': 'none (tường minh)',
        'timer_scope': 'fresh process: khởi động tiến trình + load model + suy luận + ghi PNG',
        'sample_count': 1,
        'wall_seconds_all': f"{resident['process_wall_seconds']:.2f}",
        'median_wall_seconds': round(resident['process_wall_seconds'], 2),
        'diffusion_or_transformer_seconds': resident['phase_seconds']['transformer'],
        'vae_seconds': resident['phase_seconds']['vae'],
        'peak_rss_mb': round(resident['peak_rss_bytes'] / 1e6, 1),
        'peak_footprint_mb': peak_footprint_mb(resident_case),
        'image_sha256': resident['image_sha256'],
        'seed': 42,
        'notes': ('1 mẫu, cùng cấu hình native-base-fp16 nhưng ép QI_DISABLE_WEIGHT_RING=1 (biến môi trường có thật, '
                  'đọc trực tiếp từ mã nguồn transformer_block.cplus) để tắt weight-ring, buộc resident toàn bộ pack. '
                  'Đo trực tiếp (không phải ước tính) hiệu ứng thuần của chế độ bộ nhớ, tách khỏi hiệu ứng cache-dit.'),
    })

# --- GGUF control, single sample ---
control = load_metrics('gguf-control-1')
rows.append({
    'case': 'gguf-control-fresh',
    'backend': 'stable-diffusion.cpp sd-cli (Q4_K_M)',
    'weights_precision': 'Q4_K_M',
    'resolution': '1024x1024',
    'steps': 40,
    'cfg': 1.0,
    'forward_passes': 40,
    'cache': 'off',
    'timer_scope': 'fresh process: khởi động tiến trình + load model + suy luận + ghi PNG (cùng phạm vi native-base-fp16)',
    'sample_count': 1,
    'wall_seconds_all': f"{control['process_wall_seconds']:.2f}",
    'median_wall_seconds': round(control['process_wall_seconds'], 2),
    'diffusion_or_transformer_seconds': control['phase_seconds']['diffusion'],
    'vae_seconds': control['phase_seconds']['vae'],
    'peak_rss_mb': round(control['peak_rss_bytes'] / 1e6, 1),
    'peak_footprint_mb': peak_footprint_mb('gguf-control-1'),
    'image_sha256': control['image_sha256'],
    'seed': 42,
    'notes': ('Một mẫu duy nhất (đối chứng, không phải baseline lịch sử). CFG=1 => guidance-free, cùng 40 forward pass với '
              'native để so công bằng. RNG=cuda (mặc định --rng của sd.cpp, tên thuật toán, không phải phần cứng), '
              'scheduler=Flux (get_sigmas with Flux scheduler), flow-shift=auto (mặc định, không truyền --flow-shift).'),
})

# --- Native cache-dit-0.16, single sample ---
cache = load_metrics('cache-1')
rows.append({
    'case': 'native-cache-dit-0.16',
    'backend': 'qwen-image-cplus (native/Metal)',
    'weights_precision': 'FP16 transformer (BF16 vectors/global)',
    'resolution': '1024x1024',
    'steps': 40,
    'cfg': 'none (guidance-free)',
    'forward_passes': '40 (12 full ~10.82s/step trung bình + 27 dbcache ~0.35s/step trung bình + 1 extract)',
    'cache': 'cache-dit-0.16',
    'timer_scope': 'fresh process: khởi động tiến trình + load model + suy luận + ghi PNG',
    'sample_count': 1,
    'wall_seconds_all': f"{cache['process_wall_seconds']:.2f}",
    'median_wall_seconds': round(cache['process_wall_seconds'], 2),
    'diffusion_or_transformer_seconds': cache['phase_seconds']['transformer'],
    'vae_seconds': cache['phase_seconds']['vae'],
    'peak_rss_mb': round(cache['peak_rss_bytes'] / 1e6, 1),
    'peak_footprint_mb': peak_footprint_mb('cache-1'),
    'image_sha256': cache['image_sha256'],
    'seed': 42,
    'notes': ('Xấp xỉ có thể đổi ảnh (không phải baseline chính xác); 1 mẫu duy nhất. '
              'Theo mã nguồn (transformer_block.cplus): weight-ring bị tắt bắt buộc khi cache_dit_enabled=true '
              '(không liên quan độ phân giải) — vì vậy cache-dit LUÔN chạy resident trong bản backend này, không '
              'thể tách rời khỏi hiệu ứng bộ nhớ bằng cấu hình CLI thường. Xem hàng native-base-fp16-resident để '
              'có phép đo trực tiếp (không phải ước tính) hiệu ứng thuần của residency.'),
})

# --- Native Q4 (storage-only rotated-Q4, benchmark-q4-inference-1024), single sample ---
# Manual run (not through run_case()/metrics.json): quantize-transformer-q4 then benchmark-q4-inference-1024.
rows.append({
    'case': 'native-q4-inference',
    'backend': 'qwen-image-cplus (native/Metal) — benchmark-q4-inference-1024 (destination-tile dequant)',
    'weights_precision': 'rotated-Q4 (H256) transformer, dequant to FP16 tile at inference; text_encoder/VAE unchanged',
    'resolution': '1024x1024',
    'steps': 40,
    'cfg': 'none (guidance-free, 1 forward/step, same as native-base-fp16)',
    'forward_passes': 40,
    'cache': 'off (cache-dit not used by this benchmark path)',
    'timer_scope': 'fresh process: khởi động tiến trình + load model + suy luận + ghi PNG',
    'sample_count': 1,
    'wall_seconds_all': '572.37',
    'median_wall_seconds': 572.37,
    'diffusion_or_transformer_seconds': 567.301,
    'vae_seconds': 2.558,
    'peak_rss_mb': round(3695050752 / 1e6, 1),
    'peak_footprint_mb': round(9215381888 / 1e6, 1),
    'image_sha256': '91a743939dcb8dcea0a3ead1dc78643fb2014cb721ba0a4ec8c036cfa085285b',
    'seed': 42,
    'notes': ('CHẬM HƠN base FP16 (572.37s vs 484.75s, +18%), dù transformer-q4.qipack chỉ 3.56GB so với 14.2GB FP16 '
              '(nhỏ hơn ~4x trên đĩa). Nguyên nhân: theo README của upstream, Q4 trong bản backend này là '
              '"storage-only" — không có kernel GEMM low-bit hợp nhất; phải dequant Q4→FP16 theo từng tile ngay '
              'trong lúc suy luận (benchmark-q4-inference-1024) hoặc dequant toàn bộ lên FP16 lúc khởi động '
              '(benchmark-q4-eager-1024), và chi phí dequant đó tốn hơn phần băng thông tiết kiệm được. '
              'Upstream tự đo (prompt/seed khác, không so trực tiếp được với số của chúng ta) cũng thấy đúng '
              'hướng: FP16=418.59s, eager-Q4=539.55s (+29%), destination-tile-Q4=709.73s (+70%) — cả hai đường Q4 '
              'đều chậm hơn FP16 trên M1 Max. Lệnh generate-1024 sản xuất không chấp nhận Q4_PACKED; Q4 chỉ dùng '
              'được qua các lệnh benchmark-q4-* này, không phải đường dẫn production.'),
})

with OUT_CSV.open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f'Wrote {OUT_CSV} with {len(rows)} rows')
