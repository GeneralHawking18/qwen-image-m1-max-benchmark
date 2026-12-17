import os, sys, json
sys.path.insert(0, '.')
from pathlib import Path
from native_benchmark import run_case

BIN = str(Path('../vendor/qwen-image-cplus-release/bin/qwen-image-cplus').resolve())
PACK = str(Path('../models-native/qwen-image-2.1-fp16-v4.qipack').resolve())
MODEL_DIR = str(Path('../models-native').resolve())
OUT = str(Path('../results-native/runs/base-resident-1/output.png').resolve())
PROMPT = 'A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting.'

os.environ['QI_DISABLE_WEIGHT_RING'] = '1'
argv = [BIN, 'generate-1024', PACK, MODEL_DIR, OUT, PROMPT, '42', '40', 'none']
r = run_case('base-resident-1', argv, Path('../results-native/runs/base-resident-1'), timeout_s=1800)
print(json.dumps(r, indent=2))
