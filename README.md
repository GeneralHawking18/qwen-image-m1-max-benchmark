# Qwen-Image-2.1 on a 64 GB M1 Max: local inference benchmark

English · [Tiếng Việt](README.vi.md)

**Question:** can [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) generate a 1024×1024 image locally on a 64 GB Apple M1 Max, and how fast can it get?

**Answer:** yes. The first working setup (a Q4 GGUF through stable-diffusion.cpp) took about **18 minutes per image**. A native FP16 Metal backend brought that to about **8 minutes**, and a 4-step distilled model brought it to about **55 seconds**.

This is a feasibility study and benchmark write-up, not an application. The repository holds the measurement scripts, the reports and the raw numbers. Model weights and backend binaries are not included; [Reproduce](#reproduce) says where to get them.

## Results

1024×1024, seed 42, one image per run. The cat prompt is used throughout: *"A lovely orange cat sitting on a wooden table in a sunlit cafe, holding a small white sign that reads "QWEN IMAGE", detailed fur, realistic photography, warm natural lighting."*

| Setup | Backend | Weights | Steps | Forward passes | Time per image | Runs |
|---|---|---|---:|---:|---:|---:|
| GGUF, model kept loaded (first setup) | stable-diffusion.cpp `sd-server`, Metal | Q4_K_M | 20, CFG 6 | 40 | **1067 s** (17 min 47 s), median of runs 2–4 | 4 |
| GGUF control, fresh process | stable-diffusion.cpp `sd-cli`, Metal | Q4_K_M | 40, CFG 1 | 40 | 1039 s | 1 |
| Native base, fresh process | qwen-image-cplus v0.2.2, Metal | FP16 | 40 | 40 | **485 s** (8 min 5 s), median | 3 |
| Native base + `cache-dit-0.16` (approximate) | qwen-image-cplus v0.2.2 | FP16 | 40 | 40 (27 cached) | 160 s | 1 |
| Native Q4 (storage-only quantization) | qwen-image-cplus v0.2.2 | rotated Q4 | 40 | 40 | 572 s (slower than FP16) | 1 |
| Viggle v0.2.1 6-step LoRA (distilled) | qwen-image-cplus v0.2.2 | FP16 + LoRA | 6 | 6 | 99.6 s, median | 3 |
| **Viggle v0.1 4-step (distilled)** | qwen-image-cplus v0.2.2 | FP16 | 4 | 4 | **55.5 s**, median | 3 |

The speed-up is a chain of three separate changes. They should not be read as one ratio:

1. **Backend and precision: about 2.1×.** GGUF Q4_K_M takes 1039 s and native FP16 takes 485 s, both as a fresh process with the same 40 transformer forward passes (CFG 6 × 20 steps = CFG 1 × 40 steps = 40 passes). Per pass, that is about 25.3 s against about 12.0 s. The native backend's hand-written Metal kernels are faster than ggml's Q4_K_M path on this machine. That is a statement about these two implementations, not about FP16 versus quantization in general.
2. **Distilled model: about 8.7×.** The 4-step Viggle model takes 55.5 s against 485 s for the 40-step base on the same backend. It is a different model (a fine-tune of the base), not the original.
3. **What did not help.** Quantizing to Q4 inside the native backend shrinks the file about 4× (3.56 GB against 14.2 GB) but runs about 18% *slower*, because the backend dequantizes Q4 to FP16 for every matmul and has no fused low-bit kernel. Keeping all weights resident instead of streaming them saved about 3% on one sample, within run-to-run noise, at a cost of about 10 GB more memory.

The 1067 s first-setup figure is a warm request on a model that was already loaded. Every native and distilled figure includes process start and model load, so those comparisons favour the first setup, if anything.

**Memory** (macOS peak memory footprint per process):

| Setup | Peak footprint |
|---|---:|
| Native base FP16, weight streaming (default at 1024²) | 7.4 GB |
| Native base FP16, all weights resident (forced, or required by `cache-dit`) | 17.9–18.1 GB |
| Viggle 4-step | 7.4 GB |
| Viggle 6-step LoRA | 9.1 GB |

For the GGUF path, the backend reported 9.07 GiB of weights on Metal. Peak RSS (2.5 GiB) understates real use under mmap and unified memory.

**Images.** Every output that was inspected (GGUF, native base, cache-dit and both distilled models) shows the cat and the sign text "QWEN IMAGE" correctly. Repeated runs of one configuration produced byte-identical PNGs.

| GGUF Q4_K_M, 20 steps (first setup) | Base 40 steps vs. 6-step vs. 4-step distilled (three prompts) |
|---|---|
| <img src="results/run-1.png" width="320" alt="Orange cat on a cafe table holding a QWEN IMAGE sign, GGUF Q4_K_M run"> | <img src="results-native/distilled-comparison.png" width="480" alt="Grid of a cat, a portrait and a Hanoi poster from the base, 6-step and 4-step models"> |

The distilled models wrote all three test strings correctly ("QWEN IMAGE", "HA NOI", "OLD QUARTER NIGHT MARKET - OPEN 6PM TO MIDNIGHT"). The 6-step LoRA stays closer to the base image for the same seed; the 4-step model composes differently but shows no visible defects. All images are model outputs from generic prompts. The portrait is a generated person, not a photo of a real one.

Full write-ups (in Vietnamese):

- [`results/REPORT.md`](results/REPORT.md): the first GGUF setup, four runs.
- [`results-native/REPORT.md`](results-native/REPORT.md): native FP16 vs. GGUF, cache-dit, residency, and native Q4.
- [`results-native/DISTILLED-REPORT.md`](results-native/DISTILLED-REPORT.md): Viggle 4-step and 6-step, quality notes, and a LoRA-merge NaN bug found in the runtime.

Raw numbers: [`results/summary.json`](results/summary.json), [`results/timings.csv`](results/timings.csv), [`results/benchmark.json`](results/benchmark.json) and [`results-native/comparison.csv`](results-native/comparison.csv).

## Machine

- MacBook Pro 14" (`MacBookPro18,4`), Apple M1 Max, 32-core GPU, 64 GB unified memory.
- macOS 15.7.4, on AC power, with everyday applications left running.
- Measured 27 September to 3 October 2026.

## Method

- **GGUF first setup** ([`experiment/benchmark.py`](experiment/benchmark.py)): starts `sd-server` once with the command in [`results/benchmark-config.json`](results/benchmark-config.json) (Metal, flash attention, mmap, eager load, 8 threads). It then sends four identical requests over local HTTP: 20 steps, Euler, CFG 6, empty negative prompt. `request_seconds` runs on a monotonic clock from sending the request to receiving the image JSON. Phase times (prompt encoding, diffusion, VAE) come from the server log.
- **Fresh-process runs** ([`experiment/native_benchmark.py`](experiment/native_benchmark.py)): each case runs as a new process under `/usr/bin/time -l`, with a 30-minute timeout and process-group cleanup. The timer covers process start, model load, inference and writing the PNG. Peak RSS and peak memory footprint come from `time -l`.
- **Same work across backends:** CFG 6 at 20 steps and CFG 1 at 40 steps both make 40 transformer forward passes. The native base model is guidance-free, so it does one pass per step.
- **Checks:** model files were verified against the publishers' SHA-256 ([`results/expected-sha256.json`](results/expected-sha256.json), [`results/verified-models.json`](results/verified-models.json)). Logs confirm that the DiT, text encoder and VAE ran on the Metal device. The PNGs were checked for CRC, dimensions and generation metadata.
- **Repeatability:** three native base runs took 484.7, 484.8 and 518.9 s (the third was about 7% slower, likely thermal or background load), so medians are reported. The distilled cases used three runs of the cat prompt, plus single runs of a portrait and a poster prompt.

## Reproduce

You need macOS on Apple Silicon and Python 3.11 or newer (`verify_models.py` uses `hashlib.file_digest`); the scripts use only the standard library. They expect this layout in the repository root. Everything except `experiment/` and `results*/` is created by you and is git-ignored:

```
build/                          stable-diffusion.cpp build (bin/sd-server, bin/sd-cli)
vendor/stable-diffusion.cpp/    source checkout
vendor/qwen-image-cplus-release/  bin/qwen-image-cplus (release v0.2.2)
models/                         GGUF setup weights
models-native/                  QIPACK packs + processor/, text_encoder/, vae/
```

### GGUF setup (stable-diffusion.cpp)

1. Build [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) at commit [`2f886889e6e8b78738d6b87f7191f6018557c551`](https://github.com/leejet/stable-diffusion.cpp/tree/2f886889e6e8b78738d6b87f7191f6018557c551) with Metal. Only the `ggml` submodule is needed:

   ```bash
   git clone https://github.com/leejet/stable-diffusion.cpp vendor/stable-diffusion.cpp
   git -C vendor/stable-diffusion.cpp checkout 2f886889e6e8b78738d6b87f7191f6018557c551
   git -C vendor/stable-diffusion.cpp submodule update --init ggml
   cmake -S vendor/stable-diffusion.cpp -B build \
     -DCMAKE_BUILD_TYPE=Release -DSD_METAL=ON \
     -DSD_WEBP=OFF -DSD_WEBM=OFF -DSD_SERVER_BUILD_FRONTEND=OFF
   cmake --build build --config Release -j 8
   ```

   Upstream's notes for this model: [`docs/qwen_image_2.1.md`](https://github.com/leejet/stable-diffusion.cpp/blob/2f886889e6e8b78738d6b87f7191f6018557c551/docs/qwen_image_2.1.md).

2. Download the three files listed in [`results/model-sources.json`](results/model-sources.json) into `models/`, flat (no subfolders). URLs are pinned to the revisions used:

   | File | Source |
   |---|---|
   | `qwen-image-2.1-Q4_K_M.gguf` (4.2 GB) | [unsloth/Qwen-Image-2.1-GGUF @ `2c31ccd`](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF/resolve/2c31ccd392b367a6637841a143813320a02dff55/qwen-image-2.1-Q4_K_M.gguf) |
   | `qwen_image_2.1_vae_bf16.safetensors` (0.7 GB) | [unsloth/Qwen-Image-2.1-FP8 @ `d67caeb`, `vae/`](https://huggingface.co/unsloth/Qwen-Image-2.1-FP8/resolve/d67caebb412f98c968f9be41b3a8cea80b3e039a/vae/qwen_image_2.1_vae_bf16.safetensors) |
   | `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` (5.1 GB) | [unsloth/Qwen3-VL-8B-Instruct-GGUF @ `b93a7ee`](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/b93a7ee713758252c555be4210c00540df954dc2/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf) |

3. Verify, run, summarize. `benchmark.py` overwrites `results/benchmark.json` and `results/run-*.png`, so copy them somewhere first if you want to keep them:

   ```bash
   python3 experiment/verify_models.py           # checks SHA-256, writes results/verified-models.json
   caffeinate -i python3 experiment/benchmark.py # four requests to one sd-server; about 70 minutes
   python3 experiment/summarize.py               # validates the run, writes results/summary.json
   ```

   One image without the server:

   ```bash
   ./build/bin/sd-cli \
     --diffusion-model models/qwen-image-2.1-Q4_K_M.gguf \
     --llm models/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
     --vae models/qwen_image_2.1_vae_bf16.safetensors \
     --backend MTL0 --fa --mmap --eager-load --threads 8 \
     -W 1024 -H 1024 --steps 20 --cfg-scale 6 --sampling-method euler \
     --seed 42 -p "PROMPT" -o output.png
   ```

### Native and distilled setups (qwen-image-cplus)

1. Get the [netdur/qwen-image-cplus](https://github.com/netdur/qwen-image-cplus) release [v0.2.2](https://github.com/netdur/qwen-image-cplus/releases/tag/v0.2.2) (commit `9e46edc50adb08c6fbd6273e10530baafe090064`), Apple Silicon build:

   ```bash
   mkdir -p vendor/qwen-image-cplus-release
   curl -L https://github.com/netdur/qwen-image-cplus/releases/download/v0.2.2/qwen-image-cplus-aarch64-apple-darwin.tar.gz \
     | tar -xz -C vendor/qwen-image-cplus-release
   ```

2. Download [netdur/Qwen-Image-2.1-QIPACK](https://huggingface.co/netdur/Qwen-Image-2.1-QIPACK) at revision `258313345ede30f53f46d94d82a018cfbb6f6846` into `models-native/`, as its model card describes (accept the license first). You need the base pack `qwen-image-2.1-fp16-v4.qipack`, the shared `processor/`, `text_encoder/` and `vae/` files, and, for the distilled runs, `qwen-image-2.1-viggle-v0.1-4step-fp16-v4.qipack` and the 6-step pack plus its LoRA. If the Xet transfer of `hf download` stalls, fetch single files with `curl -L --fail -C - -o <file> https://huggingface.co/netdur/Qwen-Image-2.1-QIPACK/resolve/<revision>/<file>`. That route was needed here.

3. Run the cases from `experiment/`. Each writes `results-native/runs/<case>/` with `metrics.json`, logs and `output.png`, and refuses to start if that folder already exists:

   ```bash
   cd experiment
   python3 run_base1.py && python3 run_base23.py   # native base, 3 runs
   python3 run_cache1.py                            # cache-dit-0.16
   python3 run_base_resident.py                     # base with QI_DISABLE_WEIGHT_RING=1
   python3 run_gguf_control.py                      # GGUF control, 40 steps CFG 1 (needs the GGUF setup)
   python3 compare_backends.py                      # rebuilds results-native/comparison.csv from runs/
   python3 run_distilled.py viggle4:cat:1 viggle6:cat:1 base:poster:1   # <pack>:<prompt>:<rep>
   ```

   Or one image directly:

   ```bash
   vendor/qwen-image-cplus-release/bin/qwen-image-cplus generate-1024 \
     models-native/qwen-image-2.1-viggle-v0.1-4step-fp16-v4.qipack models-native \
     output.png "PROMPT" 42 4 none
   ```

`summarize.py` and `compare_backends.py` read the server log and the `runs/` folders of a fresh run. Those are not shipped here, so they only work after you have run the benchmarks yourself.

[`experiment/viggle_ui.py`](experiment/viggle_ui.py) is a small standard-library web UI (http://127.0.0.1:7860) for trying prompts with the native backend. It was written for exploration, not measurement. It expects a `qwen-image-cplus` v0.2.3 build in `vendor/qwen-image-cplus-v0.2.3/` and saves images to `outputs/`.

## Limitations

- One machine, one resolution (1024×1024) and seed 42. The headline numbers come from one prompt; the distilled spike added two more prompts with one run each.
- Quality is judged by eye, with no metric. The PSNR figures in the distilled report measure closeness to the base image, not quality.
- `cache-dit-0.16`, base-resident and native Q4 have one sample each.
- Runs were not isolated from thermal state or background load. The 14" machine has no High Power Mode, and one base run was about 7% slower than the other two.
- The upstream author reports about 39 s for the 4-step model on an M1 Max with 32 GB under macOS 26. This machine (macOS 15.7.4) measured 55.5 s. Thermal throttling explains at most about 10% of that gap; the rest is unexplained, possibly the OS or Metal driver.
- No negative prompts (the native base is guidance-free), no batches above 1, and no MLX/mflux comparison.
- The scripts are throwaway measurement tools. Paths are relative to the repository layout above, and they are macOS-specific (`/usr/bin/time -l`, `caffeinate`).

## Credits and licenses

This work only measures other people's projects:

- [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp): GGUF inference backend.
- [netdur/qwen-image-cplus](https://github.com/netdur/qwen-image-cplus): native Metal runtime for Qwen-Image-2.1. Also [netdur/Qwen-Image-2.1-QIPACK](https://huggingface.co/netdur/Qwen-Image-2.1-QIPACK), which converts the model to its pack format.
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1): the base model. The QIPACK model card lists it under the Qwen Research License, which allows non-commercial research and evaluation only.
- [Viggle/Qwen-Image-2.1-viggle-turbo](https://huggingface.co/Viggle/Qwen-Image-2.1-viggle-turbo): the 4-step and 6-step distilled models.
- [Unsloth](https://huggingface.co/unsloth): GGUF quantizations of Qwen-Image-2.1 and Qwen3-VL-8B-Instruct.

Each project and model is under its own license; check its repository or model card before use. No weights, binaries or license files from these projects are redistributed here.

The scripts and documentation in this repository are released under the [MIT License](LICENSE). The sample images in `results/` and `results-native/` are outputs of the models above.
