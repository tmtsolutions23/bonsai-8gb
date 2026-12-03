# THEORY.md — Ternary Bonsai 2.5 27B (`PTQ1_0` + MTP) on RTX 5060 Ti 8 GB + 5800X3D + 32 GB DDR4-3600

## Measured Hardware (reused from verified probes on this exact PC)
| Component | Measured | Spec |
| :--- | ---: | ---: |
| **RTX 5060 Ti 8 GB** (`sm_120`, driver 621.14) | **422 GB/s** D2D read, **375 GB/s** D2D copy, **~52 TFLOPS** FP16 GEMM | 448 GB/s GDDR7, 8151 MiB |
| **PCIe** | **14.1 / 14.3 GB/s** H2D/D2H pinned | Gen4 x8 |
| **DDR4-3600 (XMP on)** | **~41 GB/s** copy (~45–48 GB/s read) | 57.6 GB/s |
| **CPU** | Ryzen 7 5800X3D (8C/16T, AVX2, 96 MB V-Cache) | |

## Model Anatomy (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf`)
- Base architecture: **Qwen 3.8-27B** hybrid attention (64 layers: **48 Gated DeltaNet linear + 16 full attention**, `H_q=24, H_kv=4, D=256`, 64 RoPE + 192 NoPE).
- File size: **5.80 GiB** (`6,232,818,944` bytes; includes 0.22 GiB MTP draft head; plain `PTQ1_0` is 5.58 GiB).
- Full-attention KV cache (`f16`): `16 layers × 2 (K,V) × 4 heads × 256 dim × 2 B` = **64 KiB/token** (1.0 GiB @ 16K, 2.0 GiB @ 32K, 8.0 GiB @ 128K).
- Full-attention KV cache (`q8_0`): **~32 KiB/token** (0.5 GiB @ 16K, 1.0 GiB @ 32K, 4.0 GiB @ 128K).
- **BasinKV GPU Hot Slab (`W = 2048`, `f16`):** `2048 × 64 KiB` = **128 MiB** fixed on GPU regardless of context (16K, 64K, 128K, or 256K), with cold `INT8`/`WHT-INT4` KV in 32 GB system RAM!

## Theoretical Ceilings (All-GPU in 8 GB VRAM)
- **Plain `PTQ1_0` decode (bandwidth ceiling):** `422 GB/s ÷ 5.93 GB` ≈ **71.2 tok/s** (practical ~65–80% → **46–57 tok/s**).
- **With MTP speculative decoding (`draft-mtp`, ~1.6–1.8× on Blackwell):** **~74–100 tok/s** (only when 100% resident in VRAM with zero WDDM spill!).
- **Prefill (all-GPU Blackwell):** RTX 4090 gets ~2,800–3,450 tok/s (`pp2048`); 5060 Ti (~52 TFLOPS) practical target **~900–1,400 tok/s**.
- **VRAM Cap Reality (8151 MiB total):**
  - Desktop idle uses ~1.0–1.5 GiB → **~6.5–7.1 GiB free**.
  - Weights (`PTQ1_0-mtp`) = **5.80 GiB** → leaves only **~0.7–1.3 GiB** for KV + GDN recurrent state + compute buffers!
  - **Without BasinKV:** Standard KV caps us around **4K–16K** (maybe 32K with `q8_0` KV if desktop apps are closed) before WDDM spills to shared RAM.
  - **With BasinKV (`W = 2048`):** Hot KV is only **128 MiB**, unlocking **64K–256K context** inside 8 GB VRAM! *(Note: BasinKV currently rejects `--spec-type draft-mtp` in `llama.cpp`, so we get two complementary modes: **Fast MTP** at 8K–16K/32K and **BasinKV Long-Context** at 64K–256K — or we investigate MTP compatibility after verifying both!)*
