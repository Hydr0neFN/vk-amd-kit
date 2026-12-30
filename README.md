# vk-amd-kit

I went looking for free decode speed in llama.cpp's Vulkan shaders on an RX 9070 XT. There is some, but not much: four patches add up to **+2 %**. This repo holds those patches, the A/B harness that measured them, and the dead ends, so nobody has to walk into them twice.

**Later patches (2026-12-30).** `0005` (`GGML_VK_MMVID_MAX_N` knob), `0006` (branchless IQ2 sign XOR), `0007` (opt-in `128x64x32` tile) and `0010` (fused `HC_POST` + `RMS_NORM` + `MUL`, experimental: greedy parity not confirmed) target `b13605`. With `0005`, `0007`, `0010` and `-ub 1024`, `Qwen4-35B-A3B` on the RX 9070 XT measured `pp512` `+7.6 %`, `pp4096` `+12.3 %` and `tg128` `+1.8 %` over the unpatched build at `-ub 512` (`-ub 1024` alone gives `+7.1 %` of the `pp4096` gain). Details in [RESULTS.md](RESULTS.md). The text below is about `0001`–`0004`.

The patches are for AMD RDNA4 and are pinned to llama.cpp commit `4fd791031`. Patch 0001 also switches on for RDNA3 with 64-wide subgroups. On a Radeon 760M, measured later on the upstream PR commit `4c26dc766` against its base `3e3b48794`, the K = 256 mat-vec ops take 30 to 54 % less time, while tg128 on a 4B model with no such tensors does not change (24.99 vs 24.99 t/s).

## What the patches give

Measured with `llama-bench` tg128 (generate 128 tokens) on an RX 9070 XT (16 GB), model Qwen4-35B-A3B (unsloth UD-IQ2_XXS, mixture of experts). Each change is worth about half a percent.

| patch | what it changes | tg128, master -> patched |
|---|---|---|
| 0001 (C1) | 4 rows per workgroup in the K = 256 K-quant mat-vec, instead of 1 row that left 75 % of the lanes idle | 151.84 -> 152.82 t/s (+0.65 %) |
| 0002 (C2) | larger workgroups for small-m q6_K, f16, bf16 and q8_0 mat-vecs | 151.61 -> 152.31 t/s (+0.46 %) |
| 0003 + 0004 (M1c) | 2 rows per workgroup in the IQ expert mat-vec (`MUL_MAT_ID`) for K >= 2048 | +0.5 % (90 % CI +0.2..+1.1 %), KLD vs master 0 |
| all four | | 151.87 -> 154.93 t/s (+2.02 %, all 6 interleaved rounds faster) |

The 0002 figure holds at `4fd791031`. On a newer master 0002 is mixed: some shapes get up to 23 % slower.

Kernel numbers, method and correctness runs are in [RESULTS.md](RESULTS.md).

![End-to-end tg128 gain per patch and combined](docs/img/patch-gains.png)

*Figure: tg128 gain per patch, RX 9070 XT, Windows 11, Vulkan, results as of 2026-12-18.*

## Vulkan or HIP on this card?

Vulkan. Same card, same commit, same model: it decodes 1.55x faster than HIP (ROCm 7.2 HIP SDK, Windows).

| test | HIP | Vulkan | Vulkan / HIP |
|---|---|---|---|
| pp512 t/s | 2502 | 2717 | 1.09 |
| tg128 t/s | 92.7 | 143.9 | 1.55 |

![Vulkan vs HIP on the same card: pp512 and tg128 in tokens per second](docs/img/hip-vs-vulkan.png)

*Figure: Vulkan vs HIP, RX 9070 XT, Windows 11, results as of 2026-12-18.*

## Why the gains are so small

The Vulkan perf logger shows where one decoded token spends its GPU time. Almost half is dense matrix-vector work, and that already runs close to what the memory can deliver (q4_K at 92 %, q6_K at 81 % of 604 GB/s). The IQ expert mat-vecs have slack, at 26 to 52 %, but they are only part of the 19.5 % that the expert ops take. A kernel retune cannot move much end to end. [DEAD-ENDS.md](DEAD-ENDS.md) lists what I tried beyond retunes.

![Decode time share per op group and memory-bandwidth use of the mat-vecs](docs/img/decode-breakdown.png)

*Figure: where decode time goes, RX 9070 XT, Qwen4-35B-A3B UD-IQ2_XXS, results as of 2026-12-18.*

## What is in this repo

- `patches/0001-0004`: `git format-patch` output against llama.cpp `4fd791031`.
  - 0001: K = 256 K-quant mat-vec uses 4 rows per workgroup on RDNA3/RDNA4 (64-wide subgroups).
  - 0002: RDNA4, larger workgroups for small-m q6_K, f16, bf16 and q8_0 mat-vec.
  - 0003, 0004: RDNA4 IQ MUL_MAT_ID mat-vec, 2 rows per workgroup for K >= 2048 (0003 also adds env knobs and cold-weight perf cases).
- `harness/ab.sh`: interleaved A/B bench of two builds with `llama-bench`.
- `harness/summarize.py`: reads the results of `ab.sh`.

## Apply the patches

```
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout 4fd791031
git am ../vk-amd-kit/patches/000[1-4]-*.patch   # with this repo cloned next to llama.cpp
```

Then build with Vulkan as in the llama.cpp build guide: [docs/build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). Build an unpatched copy of the same commit too. You need both for the A/B.

Patches `0005`–`0010` are for llama.cpp `b13605`, not for `4fd791031`. They are plain diffs, so use `git apply`:

```
git checkout b13605
git apply ../vk-amd-kit/patches/0005-*.patch ../vk-amd-kit/patches/0006-*.patch ../vk-amd-kit/patches/0007-*.patch
```

`0010` already contains `0005` and `0007`. To use it, start from a clean `b13605`, apply `0010` and then `0006`.

## A/B on your GPU

Build two copies of llama.cpp: master at `4fd791031` (base) and the patched tree (test). Then:

```
BASE_BIN=/path/to/base/bin TEST_BIN=/path/to/test/bin \
MODEL=/path/to/model.gguf OUT=/path/to/out \
bash harness/ab.sh

python3 harness/summarize.py /path/to/out
```

- `ab.sh` runs 7 rounds by default (`ROUNDS`). Each round runs both builds once, and the order flips every round.
- The default `BENCH_ARGS` are `-dev Vulkan0 -ngl 99 -fa 1 -ot per_layer_token_embd=CPU -p 0 -n 128 -r 5`. Change them for your model and GPU. The `-ot` part is for the model used here.
- `ab.sh` sets `GGML_VK_SUBALLOCATION_BLOCK_SIZE=268435456` if it is not set. Without it, a 16 GB card with this model spills to shared memory (152 -> 86 t/s).
- `GAME_STATE_FILE` is optional. If you set it, `ab.sh` waits before each run while the file holds `ON`.
- `summarize.py` drops round 1 (warm-up). It prints the mean t/s per build, the delta in percent, the delta of each round, and the sd of the per-round deltas.
- Run with Normal CPU priority and without `GGML_VK_PERF_LOGGER`. See [DEAD-ENDS.md](DEAD-ENDS.md).

## More

- [RESULTS.md](RESULTS.md): all tables.
- [DEAD-ENDS.md](DEAD-ENDS.md): dead ends and measurement traps.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to add results for a new AMD GPU.

## License

The harness and docs are under Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Patches in `patches/` are derived from llama.cpp / ggml and are under the MIT license of that project.
