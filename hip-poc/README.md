# Standalone HIP Grouped-MoE PoC (`IQ2_XXS`, RDNA4 `gfx1201` + RDNA2 `gfx1036`)

Apache-2.0 standalone microbenchmark for the #1 op of `Qwen4-35B-A3B-UD-IQ2_XXS` `pp512` (`M=512, K=2048, E=256, N_USED=8`, `W=69.2 MB`). **Not yet wired into `llama.cpp`.**

Verified on `RX 9070 XT` (`gfx1201`, ROCm 7.2, clang 21). Raw data: [`../results/round13_hip_moe_results.jsonl`](../results/round13_hip_moe_results.jsonl) (223 records).

## Measured Results (`+Δ% vs Vulkan 404.1 us / max Y% real peak`)

![Standalone HIP Grouped-MoE IQ2_XXS Progression on RX 9070 XT](../docs/img/hip-moe-progression.svg)

Real measured `gfx1201` ceilings: FP16 WMMA `151.35 TFLOPS`, FP8 `E4M3-FN` WMMA `294.55 TFLOPS` (bias=7, max=`448.0f`, **not** MI300 FNUZ `240.0f`).

| Workload | Best Kernel | Time (`us`) | TFLOPS | vs Vulkan `404.1 us` / % real peak | Correctness |
|---|---|---:|---:|---|---|
| **`b=512` FP8 kernel (`100r`)** | **`v8_tok_w4m2n2_bk2_c2_p0`** | **`180.87`** | **`47.49`** | **`+123.4%` (`2.23×`) / max `16.1%`** | `cos 0.999681` |
| **`b=512` FP8 kernel (`soak5`)** | **`v9_w2m2n4_ng`** (`BM=64, 8.4 KB`) | **`189.14`** (`±4.62`) | **`45.42`** | **`+113.6%` (`2.14×`) / max `15.4%`** | `cos 0.999681` |
| **`b=512` FP8 e2e (`soak5`)** | **`v8_fp8_n2_bk2_c2_e2e`** | **`204.20`** (`±4.73`) | **`42.07`** | **`+97.9%` (`1.98×`) / max `14.3%`** | `cos 0.999681` |
| **`b=512` FP8 `k32` (`soak5`)** | **`v8_k32_w4m2n2_bk2_c2_p0`** | **`226.90`** (`±0.76`) | **`37.86`** | **`+78.1%` (`1.78×`) / max `12.9%`** | `cos 0.999707` |
| **`b=512` FP16 kernel (`soak5`)** | **`v8_f16_n3_bk2_c2_ng`** | **`361.43`** (`±3.75`) | **`23.77`** | **`+11.8%` (`1.12×`) / max `15.7%`** | `cos 0.99999994` |
| **`b=4096` FP8 kernel (`100r`)** | **`v8_w4m2n4_ng`** | **`715.48`** | **`96.05`** | **`7.03× vs v0` / max `32.6%`** | `cos 0.999675` |
| **`b=4096` FP8 kernel (`soak5`)** | **`v9_w2m2n4_ng`** (`BM=64, 8.4 KB`) | **`735.16`** (`±1.98`) | **`93.48`** | **`6.84× vs v0` / max `31.7%`** | `cos 0.999675` |
| **`b=4096` FP16 kernel (`soak5`)** | **`v8_f16_n3_bk2_c2_ng`** | **`1493.87`** | **`46.00`** | **`3.69× vs v0` / max `30.4%`** | `cos 0.99999994` |
| `gfx1036` FMA PoC (`b=64`) | `v3_fma_fallback` | `50797.57` | `0.02` | functional PoC | `cos 1.00000000` |

*`v9` final check (`../results/round15_v9_results.jsonl`, `0` VGPR spills) gained `+3.1%` (`b=512`) (`5.8 us`, about `1.2` times the run-to-run sd of `4.6`–`4.8 us`) and `+1.6%` (`b=4096`) over `v8`. The `84.9%` of the measured `wmma_only` ceiling (`113.14 TF`, a `b=512` probe) is the `v8` 100-round `b=4096` run (`96.05 TF`); the `v9` run above is `82.6%` — stopped cleanly at `< 5%` margin. `NT=6/8` spill `8`/`76` VGPRs.*

*Key `v8` wins (raw [`../results/round14_hip_v7_results.jsonl`](../results/round14_hip_v7_results.jsonl), `0` VGPR spills, `10×` outlier stress PASS): transposed `Y = X * W^T` (zero `__shfl(db)`, coalesced 64 B writes), full-rate `__umul24`, and split branchless `uint4` copy (`COPY_MODE=2`, `ROW_STRIDE=132`, `IB_STAGE=2`). Prior `v5`/`v6` results kept in `round13_hip_moe_results.jsonl`.*

## Roofline Probes & Key Findings

- Coalesced `W` BW (`69.2 MB`): `64.97 us` (`1065 GB/s`, Infinity Cache hit).
- Compute-only (`b=512`, skips global `W` reload after `ib=0`): **`181.51 us` (`47.33 TF`)** — 66 % of runtime is still the `K=32` VALU/shuffle/dequant loop.
- Dead ends: direct `__ldg W` without `s_wb` LDS (`2–4×` slower), LDS-staged `X8` (`1.6×` slower), `IB_STAGE > 1` (hurts occupancy).

## Build & Run

```sh
hipcc -O3 --offload-arch=gfx1201 moe_iq2xxs_grouped_v5.cpp -o moe_v5 && ./moe_v5
hipcc -O3 --offload-arch=gfx1201 moe_iq2xxs_grouped_v6.cpp -o moe_v6 && ./moe_v6
# v8 and v9 sources are in this folder; their exact build flags are not recorded here
```

Verified `gfx1201` builtins used (clang 21 / ROCm 7.2):
- `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(i32x2, i32x2, f32x8)`
- `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f16x8, f16x8, f32x8)`
