import sys, json
sys.path.insert(0, '.')
from pathlib import Path
from native_benchmark import run_case

BIN = str(Path('../build/bin/sd-cli').resolve())
DIFFUSION = str(Path('../models/qwen-image-2.1-Q4_K_M.gguf').resolve())
VAE = str(Path('../models/qwen_image_2.1_vae_bf16.safetensors').resolve())
LLM = str(Path('../models/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf').resolve())
OUT = str(Path('../results-native/runs/gguf-control-1/output.png').resolve())
PROMPT = 'A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting.'

argv = [BIN,
        '--diffusion-model', DIFFUSION,
        '--vae', VAE,
        '--llm', LLM,
        '--backend', 'MTL0',
        '--fa', '--mmap', '--eager-load',
        '--threads', '8',
        '-p', PROMPT,
        '-W', '1024', '-H', '1024',
        '--steps', '40',
        '--cfg-scale', '1',
        '--sampling-method', 'euler',
        '--seed', '42',
        '-o', OUT,
        '--log-level', 'info']

r = run_case('gguf-control-1', argv, Path('../results-native/runs/gguf-control-1'), timeout_s=1800)
print(json.dumps(r, indent=2))
