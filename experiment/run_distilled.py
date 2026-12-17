"""Throwaway (spike): chạy base vs Viggle distilled, fresh process, qua native_benchmark.run_case.

Usage: python3 run_distilled.py CASE [CASE ...]
CASE = <pack>:<prompt>:<rep>, vd viggle4:cat:1, viggle6:face:1, base:poster:1
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from native_benchmark import run_case

ROOT = Path(__file__).resolve().parent.parent
# QI_CPLUS_BIN/CASE_PREFIX: thử binary khác (vd v0.2.3) mà không ghi đè run cũ.
BIN = os.environ.get('QI_CPLUS_BIN', str(ROOT / 'vendor/qwen-image-cplus-release/bin/qwen-image-cplus'))
CASE_PREFIX = os.environ.get('CASE_PREFIX', '')
MODEL_DIR = str(ROOT / 'models-native')
PACKS = {
    'base': (MODEL_DIR + '/qwen-image-2.1-fp16-v4.qipack', ['40', 'none']),
    'viggle4': (MODEL_DIR + '/qwen-image-2.1-viggle-v0.1-4step-fp16-v4.qipack', ['4', 'none']),
    # 6 không có trong danh sách STEPS của CLI; để pack metadata tự chọn (steps=6, LoRA).
    'viggle6': (MODEL_DIR + '/qwen-image-2.1-viggle-v0.2.1-lora-fp16-v4.qipack', []),
}
PROMPTS = {
    'cat': 'A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting.',
    'face': 'Close-up portrait photograph of an elderly Vietnamese fisherman with deep wrinkles and a gentle smile, wearing a conical hat, soft golden hour light, shallow depth of field, 85mm lens, highly detailed skin texture.',
    'poster': 'A vintage travel poster for Hanoi with the large title "HA NOI" at the top and the subtitle "OLD QUARTER NIGHT MARKET - OPEN 6PM TO MIDNIGHT" at the bottom, lanterns, motorbikes, street food stalls, flat illustration style.',
}

for spec in sys.argv[1:]:
    pack, prompt, rep = spec.split(':')
    # Hậu tố 'r' = resident (tắt weight-ring); với 6-step thì LoRA được merge 1 lần vào trọng số.
    resident = pack.endswith('r')
    os.environ.pop('QI_DISABLE_WEIGHT_RING', None)
    if resident:
        os.environ['QI_DISABLE_WEIGHT_RING'] = '1'
    path, extra = PACKS[pack.rstrip('r') if resident else pack]
    case = f'{CASE_PREFIX}{pack}-{prompt}-{rep}'
    out_dir = ROOT / 'results-native/runs' / case
    if os.environ.get('QI_CLI') == 'generate':  # CLI v0.2.3+: generate ... W H SEED [STEPS], không có tham số cache
        argv = [BIN, 'generate', path, MODEL_DIR, str(out_dir / 'output.png'), PROMPTS[prompt], '1024', '1024', '42', *extra[:1]]
    else:
        argv = [BIN, 'generate-1024', path, MODEL_DIR, str(out_dir / 'output.png'), PROMPTS[prompt], '42', *extra]
    print(f'=== starting {case} ===', flush=True)
    r = run_case(case, argv, out_dir, timeout_s=1800)
    print(f'=== finished {case}: status={r["status"]} exit={r["exit_code"]} wall={r["process_wall_seconds"]:.2f} phases={json.dumps(r["phase_seconds"])} ===', flush=True)
