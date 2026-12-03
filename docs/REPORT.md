# Ternary Bonsai 2.5 27B (`PTQ1_0`) + BasinKV on RTX 5060 Ti 8 GB — Final Report

*2026-12-02 · Hardware: RTX 5060 Ti 8 GB (Blackwell `sm_120a`, 422 GB/s measured) · Ryzen 7 5800X3D · 32 GB DDR4-3600 · Windows 10*
*Launch: `.\run-bonsai.ps1` (128K default), `.\run-bonsai.ps1 -MaxCtx` (256K), `.\run-bonsai.ps1 -Mtp` (~106 tok/s 8K)*

## Head-to-Head Results

| Metric | Inkling 2 Mini `AD-Q4_K` (BEST3, patched) | Bonsai 2.5 `PTQ1_0` (stock `prism-b12232`, 16K) | Bonsai 2.5 `PTQ1_0-mtp` (`-Mtp`, 8K) | **Bonsai 2.5 `PTQ1_0` + BasinKV (`best-config`, 128K)** |
| :--- | ---: | ---: | ---: | ---: |
| **Short-context decode** | 21.1 tok/s | 58.2 tok/s *(spilled at 2K)* | **106.25 tok/s** *(peak 139.3, acc 57.9%)* | **57.61 tok/s** *(81% of 71.2 tok/s GDDR7 ceiling)* |
| **32K-context decode** | 19.71 tok/s | OOM / WDDM spill | OOM / WDDM spill | **54.21 tok/s** (**2.75× Inkling**) |
| **64K-context decode** | ~20.0 tok/s *(5 GPU layers)* | OOM / WDDM spill | OOM / WDDM spill | **53.49 tok/s** *(flat at 65.5K!)* |
| **Cold prefill (2K prompt)** | 319 tok/s | 158 tok/s *(spilled)* | 198 tok/s *(desktop VRAM tight)* | **825 tok/s** *(999 tok/s at 32K Quest)* |
| **Prefill (32K prompt)** | 279 tok/s (~1.8 min) | — | — | **741 tok/s (~44 s)** (**2.65× Inkling**) |
| **Prefill (65K prompt)** | — | — | — | **626 tok/s (~1.7 min)** |
| **TTFT (short)** | 817–1,459 ms | 94.2 ms | 115.8 ms | **99.0 ms** |
| **Needles 32K / 64K** | 3/3 (31K) | — | — | **3/3 (32K), 3/3 (64K) PASS** |
| **GPU VRAM allocation** | ~6.8–7.3 GiB | ~6.15 GiB *(16K)* | ~6.12 GiB *(8K)* | **5.80 GiB (`5,940 MiB`) at 128K ctx** |

## What Made It Work
1. **All-GPU Ternary Weights (`5,440 MiB`):** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` fits 100% inside 8 GB GDDR7 — eliminating the DDR4 bottleneck that capped Inkling 2 Mini at ~21 tok/s.
2. **Ported BasinKV (`zellige-ai/basinkv`) onto PrismML's `prism-b12232` fork:**
   * Fixed GPU hot KV slab (`W = 2048`) = **128.0 MiB** + `SphereIndex INT4` = **68.0 MiB** + GDN recurrent state = **149.6 MiB** + compute = **152.0 MiB** → **5,940 MiB total GPU allocation at 128K context**.
   * Cold `WHT-INT4` KV (`2,112 MiB` at 128K) lives in pinned system RAM (`cudaHostAllocMapped`), leaving >2 GiB VRAM headroom even with desktop apps open.
   * Patch saved at `patches/0001-prism-b12232-basinkv.patch`; compiled natively for Blackwell (`sm_120a-real`) in `llama.cpp/bin-basinkv/`.
3. **Two Complementary Modes in `run-bonsai.ps1`:**
   * **Default (`BASINKV-AGENT`, 128K / `-MaxCtx` 256K):** ~57.6 tok/s short / **53.5 tok/s at 64K**, 3/3 needles at 32K & 64K, 626–825 tok/s prefill, zero VRAM spill.
   * **`-Mtp` (8K, `prism-b12232`):** **~106 tok/s median** (peak 139 tok/s) using PrismML's MTP draft head (note: BasinKV currently rejects `--spec-type draft-mtp`, so MTP runs on the stock `prism-b12232` binary).

## Notes & Cleanup Options
* The temporary CUDA 13.5 toolchain (`toolchain/cuda-13.5`) and `llama.cpp/build-basinkv` object files can be deleted anytime to reclaim ~5–6 GB of disk space (`bin-basinkv` and `prism-b12232` are fully self-contained).
* Pair with [tmtsolutions23/inkling-8gb](https://github.com/tmtsolutions23/inkling-8gb) if you also want an uncensored (0% refusal) secondary model.
