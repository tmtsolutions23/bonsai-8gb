# A 27B agentic model at 54–106 tok/s and 128K context on an 8 GB GPU

Measured, end-to-end integration and optimization of **[Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)** (`PTQ1_0`, 1.76-bit ternary Qwen 3.8-27B hybrid) with **[BasinKV](https://github.com/zellige-ai/basinkv)** sparse GPU hot-slab / pinned-RAM KV offload ported onto **[PrismML's `llama.cpp` fork](https://github.com/PrismML-Eng/llama.cpp)** (`prism-b12232`), running on a mid-range desktop:

**RTX 5060 Ti 8 GB (Blackwell, `sm_120a`, 422 GB/s measured) · Ryzen 7 5800X3D · 32 GB DDR4-3600 · Windows 10**

| Metric | Stock `prism-b12232` (16K, `q8_0` KV) | `prism-b12232` + MTP (8K, `draft-mtp`) | **Patched `prism-b12232` + BasinKV (`best-config`, 128K)** |
| :--- | ---: | ---: | ---: |
| **Short-context decode** | 58.2 tok/s *(spilled at 2K)* | **106.25 tok/s** *(peak 139.3, 57.9% acc)* | **57.61 tok/s** *(81% of 71.2 tok/s GDDR7 ceiling)* |
| **32K-context decode** | OOM / WDDM spill | OOM / WDDM spill | **54.21 tok/s** |
| **64K-context decode** | OOM / WDDM spill | OOM / WDDM spill | **53.49 tok/s** *(flat at 65.5K tokens)* |
| **Cold prefill (2K prompt)** | 158 tok/s *(WDDM spilled)* | 198 tok/s *(VRAM-tight)* | **825 tok/s** *(999 tok/s at 32K Quest)* |
| **Prefill (32K / 65K prompt)** | — | — | **741 tok/s (~44 s) / 626 tok/s (~1.7 min)** |
| **TTFT (short)** | 94.2 ms | 115.8 ms | **99.0 ms** |
| **Needle retrieval (32K / 64K)** | — | — | **3/3 (32K), 3/3 (64K) PASS** |
| **Total GPU VRAM allocation** | ~6.15 GiB *(16K)* | ~6.12 GiB *(8K)* | **5.80 GiB (`5,940 MiB`) at 128K ctx** |

*Companion project to [tmtsolutions23/inkling-8gb](https://github.com/tmtsolutions23/inkling-8gb) (which hit 21.1 tok/s hybrid DDR4+GDDR7 on Inkling 2 Mini 26.4B). Moving to an all-GPU 5.8 GiB ternary 27B model + BasinKV delivers **2.75× faster long-context decode**, **2.65× faster 32K prefill**, **2× context (128K vs 64K)**, and **>1 GiB lower VRAM usage** on the exact same 8 GB GPU.*

Full write-up: **[docs/REPORT.md](docs/REPORT.md)** · Hardware ceilings: **[docs/THEORY.md](docs/THEORY.md)** · Raw run log: **[data/ledger.jsonl](data/ledger.jsonl)**

---

## Why This Works on an 8 GB GPU

1. **All-GPU 27B weights (`5,440 MiB`):** Ternary Bonsai 2.5 27B (`PTQ1_0`, 1.76 bpw) fits 100% inside 8 GB GDDR7 VRAM, eliminating the DDR4 bandwidth bottleneck of CPU-offloaded MoE models. Plain decode hits **57.6 tok/s (81% of the measured 71.2 tok/s GDDR7 bandwidth ceiling)**; with PrismML's MTP draft head (`-Mtp` mode), short-context decode reaches **106.25 tok/s median (139.3 tok/s peak)**.
2. **Solving the 8 GB KV-cache wall with BasinKV:** On Windows with desktop apps holding ~1.0–1.5 GiB VRAM, standard KV caches push Bonsai 2.5 over the 8,151 MiB cliff by 16K context, causing Windows WDDM to silently spill CUDA buffers to shared RAM (collapsing decode from 82 tok/s → 4 tok/s).
3. **Porting BasinKV onto PrismML's `llama.cpp` fork (`patches/0001-prism-b12232-basinkv.patch`):**
   * BasinKV's upstream wiring targets newer `ggml-org/llama.cpp` (`ca123ba76`), while `PTQ1_0` ternary kernels currently live on `PrismML-Eng/llama.cpp` (`prism-b12232`).
   * Ported the CUDA OasisKV/BasinKV core (`SphereIndex INT4` + `WHT-INT4` host offload) onto `prism-b12232` and compiled natively for Blackwell (`sm_120a-real`, CUDA 13.5 + MSVC 2022).
   * At **128K context**, total GPU allocation is only **5,940 MiB (5.80 GiB)**: `5,440 MiB` weights + `128 MiB` hot KV slab (`W = 2048`) + `68 MiB` `SphereIndex INT4` + `150 MiB` GDN recurrent state + `152 MiB` compute buffer. Cold `WHT-INT4` KV (`2,112 MiB`) lives in pinned host RAM (`cudaHostAllocMapped`).
   * Passed **3/3 needle retrieval at both 32,668 and 65,476 tokens** with flat **53.5–54.2 tok/s** decode.

---

## Repository Layout

```text
run-bonsai.ps1                        one-click launcher: 128K BasinKV (default) / -MaxCtx (256K) / -Mtp (~106 tok/s 8K)
best-config.json                      verified champion config (K2-basinkv-128k-sphere)
configs/                              experiment configs (B0–B3 baselines, K0–K2 BasinKV sweeps)
patches/0001-prism-b12232-basinkv.patch  BasinKV CUDA wiring ported to PrismML llama.cpp prism-b12232
scripts/                              bench_bonsai.py (harness + WDDM monitor + needles), get_cuda.py, build_basinkv.cmd
data/ledger.jsonl                     machine-readable log of every benchmark run
docs/REPORT.md                        final benchmark comparison & summary
docs/THEORY.md                        measured hardware bandwidths & theoretical ceilings
```

---

## Reproduce

1. **Download the model (`5.80 GiB`):**
   Download `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` from [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) into `models\`.
2. **Download the prebuilt PrismML runtime (for `-Mtp` mode & base DLLs):**
   Unpack `llama-prism-b12232-f702476-bin-win-cuda-13.3-x64.zip` and `cudart-llama-bin-win-cuda-13.3-x64.zip` from [PrismML-Eng/llama.cpp releases](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12232-f702476) into `llama.cpp\prism-b12232\`.
3. **Build PrismML + BasinKV for your GPU architecture:**
   * Clone `PrismML-Eng/llama.cpp` at tag `prism-b12232-f702476` into `llama.cpp\src`.
   * Clone `zellige-ai/basinkv` into `basinkv` and copy `basinkv\integrations\llamacpp\{oasiskv_gpu_compat.cuh,oasiskv_ggml.h,oasiskv_ggml_cuda.cu}` into `llama.cpp\src\ggml\src\ggml-cuda\`.
   * Apply `patches\0001-prism-b12232-basinkv.patch` inside `llama.cpp\src`.
   * Run `python scripts\get_cuda.py` (portable CUDA 13.5, no admin required), then `scripts\build_basinkv.cmd` (adjust `-DCMAKE_CUDA_ARCHITECTURES` for your GPU; default `120a-real` is Blackwell).
4. **Launch:**
   * `.\run-bonsai.ps1 -NoKey` → **128K context**, BasinKV (`~57.6 tok/s`, `5.80 GiB` VRAM)
   * `.\run-bonsai.ps1 -MaxCtx -NoKey` → **256K context**, BasinKV
   * `.\run-bonsai.ps1 -Mtp -NoKey` → **~106 tok/s MTP** (`8K` context)

---

## Credits

* **[PrismML](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)** — Ternary Bonsai 2.5 27B (Apache-2.0) and `PrismML-Eng/llama.cpp` ternary/MTP kernels.
* **[Zellige AI / BasinKV](https://github.com/zellige-ai/basinkv)** — OasisKV/BasinKV CUDA core (Apache-2.0).
* **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) and **[inference-optimisation-skill](https://github.com/sybil-solutions/inference-optimisation-skill)** for the ceilings-first A/B hill-climbing methodology.
* License: [MIT](LICENSE).
