import sys, json
sys.path.insert(0, '.')
from pathlib import Path
from native_benchmark import run_case

BIN = str(Path('../vendor/qwen-image-cplus-release/bin/qwen-image-cplus').resolve())
PACK = str(Path('../models-native/qwen-image-2.1-fp16-v4.qipack').resolve())
MODEL_DIR = str(Path('../models-native').resolve())
PROMPT = 'A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting.'

for case in ('base-2', 'base-3'):
    OUT = str(Path(f'../results-native/runs/{case}/output.png').resolve())
    argv = [BIN, 'generate-1024', PACK, MODEL_DIR, OUT, PROMPT, '42', '40', 'none']
    print(f'=== starting {case} ===', flush=True)
    r = run_case(case, argv, Path(f'../results-native/runs/{case}'), timeout_s=1800)
    print(f'=== finished {case}: status={r["status"]} exit={r["exit_code"]} total={r["phase_seconds"].get("total")} ===', flush=True)
    print(json.dumps(r, indent=2), flush=True)
