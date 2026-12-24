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
