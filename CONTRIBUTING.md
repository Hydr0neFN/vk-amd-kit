# Contributing

We want results from other AMD GPUs. Use these steps to bring up a new GPU.

## 1. Build master and patched

1. Clone llama.cpp and check out `4fd791031`.
2. Build it with Vulkan (see [docs/build.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)). This is the base build.
3. Make a second tree at the same commit. Apply the patches: `git am /path/to/vk-amd-kit/patches/000[1-4]-*.patch` (patches `0005` and later target `b13605`, see the README). Build it the same way. This is the test build.

## 2. Check correctness

Run `test-backend-ops` from the test build. It checks the results against the CPU:

```
test-backend-ops -o MUL_MAT
test-backend-ops -o MUL_MAT_ID
```

All cases must pass. Report the pass counts (for example 1692/1692). Do the same with the base build, to see which failures, if any, are not from the patches.

Trap: on Windows, a long MUL_MAT case on a small iGPU can hit the GPU timeout of about 2 s (TDR). On such a GPU, run only small shapes.

## 3. Run the harness

```
BASE_BIN=/path/to/base/bin TEST_BIN=/path/to/test/bin \
MODEL=/path/to/model.gguf OUT=/path/to/out \
bash harness/ab.sh

python3 harness/summarize.py /path/to/out
```

Change `BENCH_ARGS` if your model or GPU needs other flags. Read [DEAD-ENDS.md](DEAD-ENDS.md) first. It lists the measurement traps (block size variable, perf logger, CPU priority, cold first round).

## 4. Report

Open an issue or a pull request with:

- GPU, architecture (for example gfx1201), OS, driver or Mesa version.
- llama.cpp commit and model, with quant.
- The full `BENCH_ARGS` and the number of rounds.
- The `summarize.py` output (mean t/s per build, delta, per-round deltas, sd).
- The `test-backend-ops` pass counts.

Do not edit the existing patches in `patches/`. They are `git format-patch` output against `4fd791031`.
