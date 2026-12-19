# vk-amd-kit

A small patch queue and an A/B bench harness for llama.cpp Vulkan decode on AMD RDNA3 and RDNA4 GPUs. The patches are pinned to llama.cpp commit `4fd791031`.

## Result first

The gains are small. On an RX 9070 XT (RDNA4, 16 GB) with Qwen4-35B-A3B (unsloth UD-IQ2_XXS, MoE), each patch gives about +0.5 % on tg128 end to end.

| patch | tg128 A/B (master -> patch) |
|---|---|
| 0001 C1 | 151.84 -> 152.82 t/s (+0.65 %) |
| 0002 C2 | 151.61 -> 152.31 t/s (+0.46 %) |
| 0003+0004 M1c | +0.5 % (90 % CI +0.2..+1.1 %), KLD vs master 0 |

All four patches together give +2.02 % tg128 (151.87 -> 154.93 t/s, all 6 interleaved rounds faster). See [RESULTS.md](RESULTS.md) for the kernel numbers, the method and the correctness runs.

![End-to-end tg128 gain per patch and combined](docs/img/patch-gains.png)

*Figure: tg128 gain per patch, RX 9070 XT, Windows 11, Vulkan, results as of 2026-12-18.*

On the same card, same commit and same model, Vulkan is 1.55x faster than HIP (ROCm 7.2 HIP SDK, Windows) on decode:

| test | HIP | Vulkan | Vulkan / HIP |
|---|---|---|---|
| pp512 t/s | 2502 | 2717 | 1.09 |
| tg128 t/s | 92.7 | 143.9 | 1.55 |

![Vulkan vs HIP on the same card: pp512 and tg128 in tokens per second](docs/img/hip-vs-vulkan.png)

*Figure: Vulkan vs HIP, RX 9070 XT, Windows 11, results as of 2026-12-18.*

### Why the gains are small

Decode time on this model, from the Vulkan perf logger (1 token, sum of per-op GPU times):

| part | share |
|---|---|
| MoE expert ops | 19.5 % |
| dense mat-vec | 48.8 % |
| attention | 2.1 % |
| linear attention | 3.4 % |
| other | 26.2 % |

Dense mat-vecs already run near peak bandwidth (q4_K 12288x2048 at 92 %, q6_K at 81 % of 604 GB/s). The IQ MUL_MAT_ID mat-vecs run at 26-52 %, but they are only a part of the 19.5 %. So a kernel retune on this model gives about 0.5 % end to end. See [DEAD-ENDS.md](DEAD-ENDS.md) for what we tried beyond kernel retunes.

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
git am ../vk-amd-kit/patches/*.patch
```

Then build with Vulkan as in the llama.cpp build guide: [docs/build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). Build an unpatched copy of the same commit too. You need both for the A/B.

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
