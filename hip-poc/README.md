# Standalone HIP Grouped-MoE PoC (`IQ2_XXS`, RDNA4 `gfx1201` + RDNA2 `gfx1036`)

Apache-2.0 standalone microbenchmark for the #1 op of `Qwen4-35B-A3B-UD-IQ2_XXS` `pp512` (`M=512, K=2048, E=256, N_USED=8`, `W=69.2 MB`). **Not yet wired into `llama.cpp`.**

Verified on `RX 9070 XT` (`gfx1201`, ROCm 7.2, clang 21). Raw data: [`../results/round13_hip_moe_results.jsonl`](../results/round13_hip_moe_results.jsonl) (223 records).

## Measured Results (`+Δ% vs Vulkan 404.1 us / max Y% real peak`)

Real measured `gfx1201` ceilings: FP16 WMMA `151.35 TFLOPS`, FP8 `E4M3-FN` WMMA `294.55 TFLOPS` (bias=7, max=`448.0f`, **not** MI300 FNUZ `240.0f`).

| Workload | Best Kernel | Time (`us`) | TFLOPS | vs Vulkan `404.1 us` / % real peak | Correctness |
|---|---|---:|---:|---|---|
| `b=512` FP8 kernel (`100r`) | `v5_fp8_w4_mt2_nt2_nglds_shfl_3d` | **`275.92`** | **`31.13`** | **`+46.5%` (`1.46×`) / max `10.6%`** | `cos 0.999707` |
| `b=512` FP8 kernel (`soak5`) | `v5_fp8_w4_mt2_nt2_nglds_db_3d` | `293.38` (`±1.19`) | `29.28` | `+37.7%` (`1.38×`) / max `9.9%` | `cos 0.999707` |
| `b=512` FP8 e2e (`soak5`) | `v5_fp8_w4_mt2_nt2_nglds_db_3d_e2e` | **`309.07`** (`±1.36`) | **`27.79`** | **`+30.7%` (`1.31×`) / max `9.4%`** | `cos 0.999707` |
| `b=512` FP16 kernel (`100r`) | `v2_f16_w4_mt2_nt2` | `396.99` | `21.64` | `+1.8%` (`1.02×`) / max `14.3%` | `cos 0.99999996` |
| `b=4096` FP8 kernel (`100r`) | `v6_fp8_w4_mt2_nt3_slut_mp` | **`1222.17`** | **`56.23`** | `4.11× vs v0` / **max `19.1%`** | `cos 0.999704` |
| `b=4096` FP16 kernel (`soak5`) | `v6_f16_w4_mt2_nt3_glds` | `1701.13` (`±2.06`) | `40.40` | `3.24× vs v0` / **max `26.7%`** | `cos 0.99999994` |
| `gfx1036` FMA PoC (`b=64`) | `v3_fma_fallback` | `50797.57` | `0.02` | functional PoC | `cos 1.00000000` |

## Roofline Probes & Key Findings

- Coalesced `W` BW (`69.2 MB`): `64.97 us` (`1065 GB/s`, Infinity Cache hit).
- Compute-only (`b=512`, skips global `W` reload after `ib=0`): **`181.51 us` (`47.33 TF`)** — 66 % of runtime is still the `K=32` VALU/shuffle/dequant loop.
- Dead ends: direct `__ldg W` without `s_wb` LDS (`2–4×` slower), LDS-staged `X8` (`1.6×` slower), `IB_STAGE > 1` (hurts occupancy).

## Build & Run

```sh
hipcc -O3 --offload-arch=gfx1201 moe_iq2xxs_grouped_v5.cpp -o moe_v5 && ./moe_v5
hipcc -O3 --offload-arch=gfx1201 moe_iq2xxs_grouped_v6.cpp -o moe_v6 && ./moe_v6
```

Verified `gfx1201` builtins used (clang 21 / ROCm 7.2):
- `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(i32x2, i32x2, f32x8)`
- `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(f16x8, f16x8, f32x8)`
