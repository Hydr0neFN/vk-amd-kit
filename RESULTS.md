# Results

All numbers are measured.

## Setup

- GPU: AMD Radeon RX 9070 XT (RDNA4, gfx1201, 16 GB), Windows 11, AMD Adrenalin driver 32.0.32031.5009, Vulkan backend.
- llama.cpp commit: `4fd791031` ("Enable Gate/Up/Swiglu fusion (#34973)").
- Model: Qwen4-35B-A3B, unsloth UD-IQ2_XXS GGUF (MoE, 40 layers, 8 of 256 routed experts per token).
- Bench args: `llama-bench -dev Vulkan0 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 128`.
- Env for every Vulkan bench: `GGML_VK_SUBALLOCATION_BLOCK_SIZE=268435456`. Without it the model did not fit in VRAM and tg128 fell from about 152 to about 86 t/s.
- A/B method: 7 interleaved rounds (order flips each round), round 1 dropped as warm-up, `-r 5` per run, Normal CPU priority, no perf logger.
- Second platform: Framework 13 laptop, Ryzen 5 7640U with Radeon 760M iGPU (gfx1103, RDNA3, RADV PHOENIX), Linux, Mesa RADV. Correctness and a C1 speed check (see "gfx1103 RADV speed").

## Patches

| patch | what | kernel/op effect | tg128 A/B (master -> patch) |
|---|---|---|---|
| 0001 C1 | K = 256 K-quant mat-vec uses 4 rows per workgroup on RDNA3/4 with 64-wide subgroups (was 1 row: 75 % idle lanes) | q4_K m=8192 n=1 k=256: 7.90 -> 5.86 us/call (-26 %) | 151.84 -> 152.82 t/s (+0.65 %, per round -0.12..+1.64, 5 of 6 rounds faster, sd 0.59) |
| 0002 C2 | RDNA4: larger workgroups for small-m q6_K, f16, bf16 and q8_0 (k >= 4096) dequant mat-vec | in situ -10..-16 % per op (q8_0 260x8192, q6_K shapes) | 151.61 -> 152.31 t/s (+0.46 %, all 6 rounds faster, sd 0.23) |
| 0003+0004 M1c | RDNA4 IQ MUL_MAT_ID mat-vec: 2 rows per workgroup for K >= 2048 (+ env knobs and cold-weight perf cases in 0003) | kernel +14..26 % at k=2048 in microbench; in situ iq2_xxs 512x2048 with 8 experts only 1.003x | +0.5 % (10 interleaved rounds, 90 % CI +0.2..+1.1 %); KLD vs master 0 |
| Combined effect of 0001-0004 | all four patches on one branch | | 151.87 -> 154.93 t/s (+2.02 %, per round +1.68..+2.34, all 6 rounds faster, sd 0.22) |

## Correctness

`test-backend-ops` against the CPU backend.

| device | build | MUL_MAT | MUL_MAT_ID |
|---|---|---|---|
| RX 9070 XT | C1 | 433/433 (q2_K..q6_K) | 1692/1692 |
| RX 9070 XT | C2 | 521/521 and 837/837 (q6_K, q8_0, f16, bf16) | 1692/1692 |
| gfx1103 RADV | master, C1, C2 | 3013/3013 | 1692/1692 |
| RX 9070 XT | 0001-0004 combined | 3013/3013 | 1820/1820 |

## gfx1103 RADV speed

0001 C1 is also active on RDNA3 with 64-wide subgroups, so it was checked on the Radeon 760M.

- Model: Qwen3.5-4B Q4_K_M (dense). Bench: `llama-bench -ngl 99 -fa 1 -p 0 -n 128 -r 3`.
- A/B method: 4 interleaved rounds (order flips each round), round 1 dropped. Op timing: `test-backend-ops perf -o MUL_MAT -p "type_a=q[2-6]_K"`, mean of rounds 2-4.

| test | master | C1 | C1 vs master |
|---|---|---|---|
| tg128 t/s | 24.45 | 24.21 | -0.96 % (per round -1.69, -1.06, -0.14; all 3 rounds slower) |
| K-quant mat-vec ops, n = 1 (q2_K..q6_K, 9 shapes) | | | time ratio 0.989..1.005 |
| K-quant mat-mul ops, n > 1 (65 shapes) | | | time ratio 0.984..1.021 per type |

- In this run C1 did not make the timed mat-vec shapes faster, and tg128 came out about 1 % lower. The follow-up below replaces both conclusions.

Follow-up, 2026-12-19, same 760M, upstream PR commit `4c26dc766` against base `3e3b48794`:

- K = 256 mat-vec ops (M = 8192, n = 1, 6 interleaved rounds): q2_K -52 %, q3_K -54 %, q4_K -30 %, q5_K -31 %, q6_K -52 % time.
- tg128 on Qwen3.5-4B Q4_K_M, which has no K = 256 tensor (11 interleaved rounds): 24.99 vs 24.99 t/s. The 1 % above was noise.
- C2 and M1c are RDNA4 only and were not timed on gfx1103.

## HIP vs Vulkan

Same commit, same model, RX 9070 XT, ROCm 7.2 HIP SDK on Windows.

| test | HIP | Vulkan | Vulkan / HIP |
|---|---|---|---|
| pp512 t/s | 2502 | 2717 | 1.09 |
| tg128 t/s | 92.7 | 143.9 | 1.55 |
| batched decode, 1 slot (S_TG t/s) | 97.1 | 145.4 | 1.50 |
| 2 slots | 189.0 | 233.5 | 1.24 |
| 4 slots | 275.3 | 354.6 | 1.29 |

- HIP correctness: MUL_MAT_ID 1684/1684, MUL_MAT iq2_xxs 88/88. rocWMMA flash attention was not tried.
- On Windows the HIP device list puts the Ryzen iGPU first: ROCm0 is the iGPU, ROCm1 is the RX 9070 XT. Pass `-dev ROCm1`.

## Where decode time goes

Vulkan perf logger, 1 token, sum of per-op GPU times.

| part | share |
|---|---|
| MoE expert ops | 19.5 % |
| dense mat-vec | 48.8 % |
| attention | 2.1 % |
| linear attention | 3.4 % |
| other | 26.2 % |

- Dense mat-vecs run near peak bandwidth (q4_K 12288x2048 at 92 %, q6_K at 81 % of 604 GB/s).
- IQ MUL_MAT_ID mat-vecs run at 26-52 % (latency or dequant bound, not bandwidth bound).
- So kernel retunes on this model give about 0.5 % each end to end.

## Patches 0005–0007 (2026-12-30, `llama.cpp` local `kit13` build `92cfb2d23`; the patches also apply to `b13605`, Prefill & Speculative / Multi-Slot MoE)

![RX 9070 XT 5-Minute Sustained Soak Stability](docs/img/vulkan-soak-stability.svg)

![Patch 0005 Triple-Generation RDNA Speedup vs Baseline](docs/img/rdna-mmvid-3gen.svg)

![Standalone HIP Grouped-MoE IQ2_XXS Progression](docs/img/hip-moe-progression.svg)

Hardware ceilings (`RX 9070 XT`, `gfx1201`): GDDR6 `640 GB/s`, FP16 WMMA `194.8 TFLOPS` (`151.35 TFLOPS` measured in standalone HIP micro-kernel), FP8 WMMA `389 TFLOPS` (`294.55 TFLOPS` measured in standalone HIP micro-kernel). `Qwen4-35B-A3B` `pp512` rough compute ceiling: `~32K t/s` paper FP16 (`~26.4K t/s` weight-BW floor).

| patch | what | gate | notes |
|---|---|---|---|
| `0005` | `GGML_VK_MMVID_MAX_N` env knob (default `8`, strict `strtol > 0`) at `ggml-vulkan.cpp:11144` (`b13605` `:10828`) | RDNA4 `1780/1780`, RDNA3 `57/57` | Fixes `ids->ne[1] <= 8` cliff for sparse MoE `n=9..32` across RDNA2/3/4; opt-in because low-sparsity shapes / `q8_0` can regress |
| `0006` | Branchless IEEE-754 sign-XOR for `IQ2_XXS`, `IQ2_XS`, `IQ2_S` in `mul_mm_funcs.glsl` (matches existing `IQ3_XXS`) | RDNA4 `115/115`, RDNA3 `115/115` | `pp512` `+1.56..+1.95 %`, `pp4096` `+0.79 %`; RDNA3 `iq2_xs 128x8 n=32`: `2146.4 -> 2099.3 us` (`+2.2 %`) |
| `0007` | Opt-in `AMD_RDNA4` `GGML_VK_MMID_L_MODE=2` (`128x64x32, WN=32`) tile for sparse MoE `MUL_MAT_ID` | RDNA4 `1780/1780` | Doubles `BM` (`64 -> 128`) for B-activation reuse while keeping `WN=32` skip |
| `0010` | Fuse `DSV4_HC_POST(nocomb) + RMS_NORM + MUL` (`dsv4_hc_post_rms_norm_mul.comp`, `n_tokens <= 512`) | RDNA4 `30/30` (`3/3` backends, `test-backend-ops` only; greedy parity not confirmed, see below) | `80` fusion sites/pass, kills `160` launches/barriers/tok: `tg128` **`149.87 -> 152.76 t/s` (`+1.93%`, `14σ`, `5/5`, max `153.00`)**, `pp512` `+0.67%`, `pp4096` `-0.02%` (flat). Note: removing `GGML_VK_DISABLE_CODEGEN=1` alone recovered **`+8.9%` `tg128`** on `Qwen4` and **`+1.97%`** on `Glimmer15` (`EXACT_MATCH`!) |

### RX 9070 XT (RDNA4, `gfx1201`) — 5-Round Interleaved A/B + Parity

Env: `GGML_VK_SUBALLOCATION_BLOCK_SIZE=268435456`, Power Plan `Gaming (Valorant)`, `Ryzen 7 7700` (`GGML_NATIVE=ON`, `/arch:AVX512`). Raw data: `results/publication_soak.jsonl`.

| test (`Qwen4-35B-A3B-UD-IQ2_XXS`) | baseline (`r2–r6` med ± sd) | tuned (`0005+0006+0007`, `-ub 1024`, `mn=20`, `lmode=2`) | delta / % paper FP16 max |
|---|---:|---:|---|
| `pp512` t/s | `4412.5` (`4407.3 ± 13.1`, w/ `0006`) | **`4616.8` (`4617.0 ± 8.1`)** | **`+4.63 %` vs `0006`** |
| `pp4096` t/s | `4351.1` (`4350.7 ± 1.3`, w/ `0006`) | **`4832.6` (`4830.4 ± 9.6`)** | **`+11.06 %` vs `0006`** |
| `tg128` t/s | `151.69` (`151.66 ± 0.11`) | `151.53` (`151.44 ± 0.19`) | `-0.11 %` (flat) |
| Greedy parity (`temp=0, seed=42, n=200`) | `ggml-vulkan.orig.dll` | patched | **`772/772` chars exact match** (`sha256 c7633f39f5f0f0eb`) |

**Correction (2026-12-30):** this table used to give `+32.0 %` `pp4096` and `+6.7 %` `pp512` against stock. The `pp4096` stock value `3659.8` came from the first `llama-bench` run of a session (`sd` `105`; the run log marked only its `pp512` cell as cold) and did not reproduce, also not in a later cold test. Re-measurement: 6 interleaved rounds, first dropped, `-r 3`, build `92cfb2d23`, raw data `results/rebench.jsonl` and `results/rebench_stock.jsonl`. Unpatched at `-ub 512` gave the same result with `MMVID_MAX_N` `8`, `24` and unset.

| config | `-ub` | `pp512` | `pp4096` | `tg128` |
|---|---:|---:|---:|---:|
| unpatched (`S512`) | 512 | 4329.2 | 4208.8 | 151.1 |
| unpatched (`S1024`) | 1024 | 4331.0 | 4499.2 | 151.0 |
| `0005`–`0007` (`T7`) | 1024 | 4634.6 | 4718.4 | 150.9 |
| `0005`+`0007`+`0010` (`T10`) | 1024 | 4660.4 | 4717.2 | 153.9 |
| `T10` with `GGML_VK_DISABLE_CODEGEN=1` | 1024 | 4549.6 | 4608.2 | 142.9 |

Separate session, same day, medians of 3 rounds after warmup: official b13023 gave `pp512` 3952.5, `pp4096` 4015.9, `tg128` 136.3; `T10` gave 4663.4, 4723.1, 154.1 (`+18.0 %`, `+17.6 %`, `+13.1 %`). The `-ub` value of the official run was not recorded, and `kit13` also carries local non-upstream commits.

### RX 9070 XT — 5-Minute Sustained Soaks & Apples-to-Apples 4-Slot Control

`Qwen4-35B-A3B-UD-IQ2_XXS` + `DFlash2-Agent-Q4_K_M-tap`, 6 mixed code/prose prompts × 512 tokens. Dedicated VRAM polled live via Windows performance counter (Windows ROCm 7.2 Adrenalin SDK lacks `rocm-smi`/`amd-smi`, so temp/power/clocks are not reported).

- **1-slot `d=3` (`mn=20, ub=1024, lmode=2`, 69 batches, 5+ min)**: median **`188.7 t/s`** (`+24.4 %` vs `151.7` nospec); per-minute avg `178.83 -> 190.64 -> 184.25 -> 185.38 -> 190.53 -> 218.55`; steady code `218.6–230.9 t/s` (`sd 1.6 %`), prose `143.8–146.9 t/s` (`sd 2.3 %`); VRAM flat `13.41–13.42 GB`.
- **4-slot `d=2` apples-to-apples (`512t` vs `512t`, same binary w/ `0006`, same 6 prompts)**:
  - Baseline (`mn=8, ub=512, l=0`, 13 batches / 153 s): median **`195.98 t/s`** (`201.92 ± 15.77`, `acc 0.657`, VRAM `13.05–13.06 GB`).
  - Tuned (`mn=20, ub=1024, l=2`, 30 batches / 303 s): median **`240.00 t/s`** (`243.79 ± 18.67`, `acc 0.682`, min1 `229.6 ->` min5 `243.1 ->` min6 `270.4`, max `279.8`, VRAM `13.65–13.67 GB`).
  - Gain: **`+22.46 %` median (`+20.74 %` mean, `+0.025` acc)**.
- **Load & switch latency** (`results/phase2_latency.jsonl`): one run each: `Qwen4` loaded in `9.18 s` with `--load-mode none` and `10.28 s` with `mmap`; switch `Qwen4 -> Glimmer15` `23.16 s`, `Glimmer15 -> Qwen4` `15.71 s` (`10.6 s` warm); cold `8K` TTFT `Qwen4 2.09 s` vs `Glimmer15 6.73 s` (`3.22x`), cache-hit `8K` TTFT `72.0 ms` (`Qwen4`) / `101.3 ms` (`Glimmer15`).
- **`Glimmer15-30B-IQ3_XXS` + `DFlash d=3` (`mn=24`)**: `80.50 t/s` with drafting against `47.35` without (`93.4 %` of the 50.7 t/s bandwidth ceiling refers to the `47.35` run); `0005` itself adds `+1.1 %` (`79.63 -> 80.50`).

An earlier greedy parity run during `0010` development diverged at token 4, and there is no parity run for the final patch, so treat `0010` as experimental (`30/30` covers `test-backend-ops` only).

### Triple-Generation RDNA `0005` (`GGML_VK_MMVID_MAX_N`) Results

- **RDNA4 `RX 9070 XT` (`gfx1201`)**: `iq2_xs 128x8 n=32` **`2.38x`** (`0.3931 -> 0.1654 ms`, `2.05 -> 4.87 TF`), `iq4_xs` **`1.93x`**.
- **RDNA3 `Radeon 760M` (`gfx1103`, Linux RADV, `b13605`, 5-round interleaved A/B, `results/rdna3-pub-ab3.jsonl`)**:
  - `n_mats=128, n_used=8, m=768, n=32, k=2048` (`mn=8 -> 32` median us): `iq2_xs` `4770.75 -> 2146.37` (**`2.223x`**), `iq4_xs` `4088.80 -> 2711.07` (**`1.508x`**), `q4_K` `4105.69 -> 2909.09` (**`1.411x`**), `q6_K` `5197.61 -> 4247.96` (**`1.224x`**), `q8_0` `3146.58 -> 5111.44` (**`0.616x` regression**).
  - `n_mats=32, n_used=4, m=1792, n=32, k=2048`: `iq2_xs` `3125.00 -> 2451.28` (**`1.275x`**); `iq4_xs` `0.862x`, `q4_K` `0.779x`, `q6_K` `0.689x`, `q8_0` `0.355x` (all regress).
- **RDNA2 iGPU (`gfx1036`, PoC, single-pass microbench)**: `iq2_xs 32x4 n=32` **`1.83x`** (`16.54 -> 9.05 ms`, `56.8 -> 103.8 GF`).

Because `q8_0` and low-sparsity `n_mats=32` shapes regress on RDNA3, `0005` keeps the default at `8` as an opt-in knob pending a shape/type-gated heuristic.
