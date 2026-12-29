# Dead ends and measurement traps

We keep these here. They can save the next person time.

## Dead ends

**1. Multi-token MUL_MAT_ID for parallel slots.** The routed experts of 2-4 independent sequences overlap only 3-8 % (diverse prompts) to 12-25 % (same-task prompts). The gain ceiling is +1-4 %. Stopped.

**2. Multi-token MUL_MAT_ID for the speculative verify step.** 4 consecutive tokens of one sequence share 38-40 % of expert loads. A microbench shows that today's kernel costs the same for 0 %, 40 % and 100 % overlap (23.8 us at n=4). But grouping by expert gives only +1.9..6.9 % on the step (central 3.4 %). Stopped below a 5 % gate.

**3. IQ2 types on the fused MoE gate+up kernel of upstream PR #33745, on RDNA4.** tg128 is -3.75 %. The unfused path is faster on RDNA4.

**4. Upstream PR #33745 (fused MoE kernels) on this model.** Neutral (+-1 %).

**5. 2-stage LDS ping-pong in `mul_mm.comp` on `128x64x32` (RDNA4, `2026-12-30`).** Passed `1780/1780` `MUL_MAT_ID` correctness first try, but regressed `pp512` **`-16.8 %`** (`4635 -> 3856 t/s`) and `pp4096` **`-12.5 %`** (`4840 -> 4237 t/s`); `tg128` flat (`151.6`). Doubling `buf_a`/`buf_b` to `38.7 KB` LDS (with `iq_grid`) cut CU occupancy on RDNA4 and raised VGPR pressure. Reverted.

**6. Shrinking `BN` to `32` for sparse MoE `MUL_MAT_ID` (`pp512`).** Passing `eff_n = 16` (`S-32x32x32`) regressed `pp512 -9.24 %` / `pp4096 -10.98 %`; `64x32x32` (`-6.7 %/-8.6 %`) and `128x32x32` (`-0.8 %/-3.1 %`) also lost. Doubling `BM` instead (`128x64x32, WN=32`, patch `0007`) won decisively. `128x96x32` failed correctness (`n=129`).

**7. `MMVID_MAX_N=32` with `DFlash2` on RDNA4.** Caused intermittent acceptance-rate dips (`0.705 / 0.594`); `mn=20` (or `16`) stays rock-solid.

**8. `GGML_VK_REPACK_IQ3=1` and `GGML_VK_FORCE_MMVQ=1` on RDNA4.** `REPACK_IQ3=1` regressed `Glimmer15` `pp512 -39.7 %` / `tg128 -20.9 %`; `FORCE_MMVQ=1` regressed `Qwen4 -2.7 %` / `Glimmer15 -5.4 %`.

## Measurement traps

Each of these gave us a wrong number once.

**Missing `GGML_VK_SUBALLOCATION_BLOCK_SIZE`.** On the 16 GB card with this model, the model spills to shared memory (152 -> 86 t/s). This is not a VRAM leak. Set the variable for every Vulkan bench.

**Perf logger and low CPU priority.** `GGML_VK_PERF_LOGGER=1` and Idle or BelowNormal CPU priority cut tg128 to 61-73 t/s. Never time with the logger on or at low priority.

**Cold first row in `llama-batched-bench`.** With `-npl 1,2,4,8` in one process, the first row of each new batch size is cold (79 vs 145 t/s at npl 1). Repeat each npl and drop the first row.

**Cold first round of an A/B.** Round 1 of an interleaved A/B is often a cold-GPU outlier. Drop it.

**Microbench at n=1 expert.** It can show +26 % where the real op (8 experts per token) gains 0.3 %. Microbench the real shapes.

**GPU timeout on Windows.** A long `test-backend-ops` MUL_MAT case on a small iGPU can hit the GPU timeout of about 2 s (TDR). Run only small shapes there.
