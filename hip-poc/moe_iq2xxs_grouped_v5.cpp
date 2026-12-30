// SPDX-License-Identifier: Apache-2.0
// Directive 033 v5: High-Occupancy IB_STAGE=1 + Roofline Ablation (gfx1201)
// Built on v4 findings:
//   - v4 proved occupancy dominates: st1 (12KB, 9w)=281us > st2 (20KB, 6w)=324us > st4 (36KB, 3w)=544us
//   - v4 achieved 281.04 us (30.56 TF, 1.44x vs Vulkan 404.1 us) @ b=512
//   - v4 achieved 1334.90 us (51.48 TF, 17.5% of 294.55 TF) @ b=4096
// v5 tests:
//   1) Roofline split: W-load-only GB/s vs Compute-only TFLOPS (zero guessing!)
//   2) Occupancy push: ROW_STRIDE=68 + shfl-on-the-fly (119 VGPRs -> 12+ w/SIMD!)
//   3) Drop s_grid LDS (use __ldg(&g_grid[idx])) to free 2KB FP8 / 4KB FP16 LDS per block!
//   4) Test v5_f16_st1 (v4 skipped IB_STAGE=1 for FP16!) with half2 XOR+hmul2 + no s_grid!
//   5) Sweep WAVES_M={2,4,8}, MT={1,2}, NT={1,2,3}, 3D L2-local grid, uint2 vs uint32 s_wb load!
//   6) Test persistent 2D vs 3D + 5 interleaved rounds (drop r1) for publication-grade stats!

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using i32x2 = int __attribute__((ext_vector_type(2)));
using f32x8 = float __attribute__((ext_vector_type(8)));

#pragma pack(push, 1)
struct block_iq2_xxs { uint16_t d; uint8_t qs[64]; };
#pragma pack(pop)
static_assert(sizeof(block_iq2_xxs) == 66, "66 bytes");

__host__ __device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
    uint32_t s = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax == 0.0f) return (uint8_t)s;
    if (ax >= 448.0f) return (uint8_t)(s | 0x7Eu);
    int e; float m = frexpf(ax, &e); int exp = e - 1 + 7;
    if (exp <= 0) { int q = (int)lrintf(ax * 512.0f); return (uint8_t)(s | (uint32_t)(q > 7 ? 7 : q)); }
    int mant = (int)lrintf((m * 2.0f - 1.0f) * 8.0f);
    if (mant == 8) { mant = 0; exp += 1; }
    if (exp > 15 || (exp == 15 && mant == 7)) return (uint8_t)(s | 0x7Eu);
    return (uint8_t)(s | ((uint32_t)exp << 3) | (uint32_t)mant);
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_fast(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < (1.0f / 512.0f)) return (uint8_t)sign;
    uint32_t abits = bits & 0x7FFFFFFFu;
    int exp = (int)(abits >> 23) - 120;
    if (exp <= 0) { uint32_t q = (uint32_t)(ax * 512.0f + 0.5f); return (uint8_t)(sign | (q > 7u ? 7u : q)); }
    uint32_t mant = ((abits >> 20) & 7u) + ((abits >> 19) & 1u);
    if (mant == 8u) { mant = 0u; exp += 1; }
    if (exp > 15 || (exp == 15 && mant == 7u)) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | mant);
}

__host__ __device__ __forceinline__ float fp16_to_f32_bits(uint16_t h) {
    __half hh; memcpy(&hh, &h, 2); return (float)hh;
}

__device__ __forceinline__ i32x2 iq2xxs_fp8_frag(uint32_t s8, uint2 g) {
    uint32_t m_lo = ((s8 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t m_hi = (((s8 >> 4) & 0xFu) * 0x00204081u) & 0x01010101u;
    i32x2 out;
    out[0] = (int)(g.x ^ (m_lo << 7));
    out[1] = (int)(g.y ^ (m_hi << 7));
    return out;
}

__device__ __forceinline__ f16x8 iq2xxs_f16_frag(uint32_t s8, uint4 g16, __half2 db_h2) {
    uint32_t sm0 = ((s8 & 1u) ? 0x00008000u : 0u) | ((s8 & 2u) ? 0x80000000u : 0u);
    uint32_t sm1 = ((s8 & 4u) ? 0x00008000u : 0u) | ((s8 & 8u) ? 0x80000000u : 0u);
    uint32_t sm2 = ((s8 & 16u) ? 0x00008000u : 0u) | ((s8 & 32u) ? 0x80000000u : 0u);
    uint32_t sm3 = ((s8 & 64u) ? 0x00008000u : 0u) | ((s8 & 128u) ? 0x80000000u : 0u);
    uint32_t r0 = g16.x ^ sm0, r1 = g16.y ^ sm1, r2 = g16.z ^ sm2, r3 = g16.w ^ sm3;
    __half2 h0, h1, h2, h3;
    memcpy(&h0, &r0, 4); memcpy(&h1, &r1, 4); memcpy(&h2, &r2, 4); memcpy(&h3, &r3, 4);
    h0 = __hmul2(h0, db_h2); h1 = __hmul2(h1, db_h2);
    h2 = __hmul2(h2, db_h2); h3 = __hmul2(h3, db_h2);
    f16x8 out; uint32_t p[4];
    memcpy(&p[0], &h0, 4); memcpy(&p[1], &h1, 4); memcpy(&p[2], &h2, 4); memcpy(&p[3], &h3, 4);
    memcpy(&out, p, 16);
    return out;
}

__global__ void moe_count_kernel(const int* __restrict__ topk_ids, int* __restrict__ exp_cnt, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) atomicAdd(&exp_cnt[topk_ids[i]], 1);
}

__global__ void moe_scan_fast(const int* __restrict__ exp_cnt, int* __restrict__ exp_off, int* __restrict__ exp_cur, int E) {
    __shared__ int warp_sum[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int val = (tid < E) ? exp_cnt[tid] : 0;
    int inc = val;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) { int n = __shfl_up(inc, off, 32); if (lane >= off) inc += n; }
    if (lane == 31) warp_sum[wid] = inc;
    __syncthreads();
    if (wid == 0) {
        int ws = (lane < 8) ? warp_sum[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) { int n = __shfl_up(ws, off, 32); if (lane >= off) ws += n; }
        if (lane < 8) warp_sum[lane] = ws;
    }
    __syncthreads();
    int excl = inc - val + (wid > 0 ? warp_sum[wid - 1] : 0);
    if (tid < E) { exp_off[tid] = excl; exp_cur[tid] = excl; }
    if (tid == E - 1) exp_off[E] = excl + val;
}

__global__ void moe_scatter_kernel(const int* __restrict__ topk_ids, int* __restrict__ exp_cur,
                                   int* __restrict__ tok_idx, int* __restrict__ dst_slot, int total, int n_used) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        int e = topk_ids[i];
        int p = atomicAdd(&exp_cur[e], 1);
        tok_idx[p] = i / n_used;
        dst_slot[p] = i;
    }
}

__global__ void quant_x_f8_vec4(const float* __restrict__ X, uint8_t* __restrict__ X8, float* __restrict__ Xsc, int B, int K) {
    int lane = threadIdx.x, sub = lane & 7, grp = lane >> 3;
    int k32 = (blockIdx.x * blockDim.y + threadIdx.y) * 4 + grp, row = blockIdx.y;
    if (row >= B || k32 >= (K >> 5)) return;
    int idx4 = ((row * K) >> 2) + (k32 << 3) + sub;
    float4 v = __ldg(reinterpret_cast<const float4*>(X) + idx4);
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
    float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
    if (sub == 0) Xsc[row * (K >> 5) + k32] = sc;
    uint32_t pk = (uint32_t)f32_to_e4m3fn_fast(v.x * inv)
                | ((uint32_t)f32_to_e4m3fn_fast(v.y * inv) << 8)
                | ((uint32_t)f32_to_e4m3fn_fast(v.z * inv) << 16)
                | ((uint32_t)f32_to_e4m3fn_fast(v.w * inv) << 24);
    reinterpret_cast<uint32_t*>(X8)[idx4] = pk;
}

__global__ void quant_x_f16_fast(const float* __restrict__ X, _Float16* __restrict__ X16, int B, int K) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= ((B * K) >> 2)) return;
    float4 v = __ldg(reinterpret_cast<const float4*>(X) + i4);
    _Float16 h[4] = { (_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w };
    uint2 out; memcpy(&out, h, 8);
    reinterpret_cast<uint2*>(X16)[i4] = out;
}

// ============================================================
// Roofline Probe 1: W-only BW (coalesced uint4 over full 69 MB active tensor)
// ============================================================
__global__ void probe_w_bw(const uint4* __restrict__ W, float* __restrict__ out, size_t n_u4) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (; i < n_u4; i += stride) {
        uint4 v = __ldg(&W[i]);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) out[0] = (float)acc;
}

// ============================================================
// v5 FP8 st1: High-occupancy! ROW_STRIDE=68, optional LDS s_grid, optional on-the-fly shfl,
//             optional skip global W reload inside ib (compute-only probe!)
// ============================================================
template <int WAVES_M, int MT, int NT, bool GRID_IN_LDS, bool SHFL_ONFLY, bool COMPUTE_ONLY, bool USE_U2_LOAD, bool USE_GRID_Z>
__global__ void __launch_bounds__(WAVES_M * 32)
moe_iq2xxs_v5_fp8(
    const uint8_t* __restrict__ W_bytes,
    const uint2* __restrict__ g_grid_fp8,
    const uint8_t* __restrict__ X8,
    const float* __restrict__ Xsc,
    const uint8_t* __restrict__ zero_x8,
    const float* __restrict__ zero_xsc,
    const int* __restrict__ exp_off,
    const int* __restrict__ tok_idx,
    const int* __restrict__ dst_slot,
    float* __restrict__ Y,
    int M, int K, int E)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int BM = WAVES_M * MT * 16;
    __shared__ uint8_t s_wb[BM * 68];
    __shared__ uint2   s_grid[GRID_IN_LDS ? 256 : 1];

    const int lane = threadIdx.x;
    const int wy = threadIdx.y;
    const int tid = wy * 32 + lane;
    constexpr int nthreads = WAVES_M * 32;

    const int e = USE_GRID_Z ? blockIdx.z : blockIdx.y;
    const int start = __ldg(&exp_off[e]);
    const int end = __ldg(&exp_off[e + 1]);
    const int count = end - start;
    if (count <= 0) return;
    const int chunk_start = USE_GRID_Z ? (blockIdx.x * (NT * 16)) : 0;
    if (USE_GRID_Z && chunk_start >= count) return;

    if constexpr (GRID_IN_LDS) {
        for (int i = tid; i < 256; i += nthreads) s_grid[i] = __ldg(&g_grid_fp8[i]);
    }

    const int m_blk0 = (USE_GRID_Z ? blockIdx.y : blockIdx.x) * BM;
    const int K_BLK = K >> 8;
    const int K32 = K >> 5;
    const int row_bytes = K_BLK * 66;
    const uint8_t* W_exp = W_bytes + ((size_t)e * M + m_blk0) * row_bytes;

    const int a_row = lane & 15;
    const int a_kh = (lane >> 4) * 8;
    const int bx_col = lane & 15;
    const int rbase = (lane >> 4) * 8;
    const int half_id = lane >> 4;

    const int t0_end = USE_GRID_Z ? (chunk_start + 1) : count;
    for (int t0 = chunk_start; t0 < t0_end; t0 += NT * 16) {
        const int n_act = min(NT * 16, count - t0);
        const int nt_act = (n_act + 15) >> 4;

        const uint8_t* xp_t[NT];
        const float* xsp_t[NT];
        int ds_t[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ti = t * 16 + bx_col;
            if (ti < n_act) {
                int tk = __ldg(&tok_idx[start + t0 + ti]);
                ds_t[t] = __ldg(&dst_slot[start + t0 + ti]);
                xp_t[t] = X8 + (size_t)tk * K;
                xsp_t[t] = Xsc + (size_t)tk * K32;
            } else {
                ds_t[t] = -1;
                xp_t[t] = zero_x8;
                xsp_t[t] = zero_xsc;
            }
        }

        f32x8 acc[MT][NT];
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[m][t] = {0,0,0,0,0,0,0,0};

        for (int ib = 0; ib < K_BLK; ++ib) {
            if (!COMPUTE_ONLY || ib == 0) {
                if constexpr (USE_U2_LOAD) {
                    // 4 rows/wave/iter using uint2 (8 lanes * 8B = 64B)!
                    const int r_in_w = lane >> 3;
                    const int c8 = lane & 7;
                    for (int r0 = 0; r0 < BM; r0 += WAVES_M * 4) {
                        int r = r0 + wy * 4 + r_in_w;
                        if (r < BM) {
                            const uint8_t* src = W_exp + (size_t)r * row_bytes + ib * 66;
                            uint8_t* dst = s_wb + r * 68;
                            uint2 v; memcpy(&v, src + c8 * 8, 8);
                            *reinterpret_cast<uint2*>(dst + c8 * 8) = v;
                            if (c8 == 0) {
                                uint16_t tail; memcpy(&tail, src + 64, 2);
                                *reinterpret_cast<uint16_t*>(dst + 64) = tail;
                            }
                        }
                    }
                } else {
                    for (int r0 = 0; r0 < BM; r0 += WAVES_M * 2) {
                        int r = r0 + wy * 2 + half_id;
                        if (r < BM) {
                            const uint8_t* src = W_exp + (size_t)r * row_bytes + ib * 66;
                            uint8_t* dst = s_wb + r * 68;
                            uint32_t v; memcpy(&v, src + a_row * 4, 4);
                            *reinterpret_cast<uint32_t*>(dst + a_row * 4) = v;
                            if (a_row == 0) {
                                uint16_t tail; memcpy(&tail, src + 64, 2);
                                *reinterpret_cast<uint16_t*>(dst + 64) = tail;
                            }
                        }
                    }
                }
                __syncthreads();
            }

            const uint8_t* sb_m[MT];
            float d_m[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                sb_m[m] = s_wb + ((wy * MT + m) * 16 + a_row) * 68;
                uint16_t dh; memcpy(&dh, sb_m[m], 2);
                d_m[m] = fp16_to_f32_bits(dh) * 0.25f;
            }

            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int k32 = ib * 8 + ib32;
                const int xoff0 = k32 * 32 + a_kh;
                const int xoff1 = xoff0 + 16;

                i32x2 af0[MT], af1[MT];
                float db_m[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint8_t* qsub = sb_m[m] + 2 + 8 * ib32;
                    uint32_t ss; memcpy(&ss, qsub + 4, 4);
                    db_m[m] = d_m[m] * (0.5f + (float)(ss >> 28));
                    const uint32_t s7_0 = (ss >> (7 * half_id)) & 0x7Fu;
                    const uint32_t s8_0 = s7_0 | ((uint32_t)__popc(s7_0) << 7);
                    uint2 g0 = GRID_IN_LDS ? s_grid[qsub[half_id]] : __ldg(&g_grid_fp8[qsub[half_id]]);
                    af0[m] = iq2xxs_fp8_frag(s8_0, g0);

                    const int ib8_1 = 2 + half_id;
                    const uint32_t s7_1 = (ss >> (7 * ib8_1)) & 0x7Fu;
                    const uint32_t s8_1 = s7_1 | ((uint32_t)__popc(s7_1) << 7);
                    uint2 g1 = GRID_IN_LDS ? s_grid[qsub[ib8_1]] : __ldg(&g_grid_fp8[qsub[ib8_1]]);
                    af1[m] = iq2xxs_fp8_frag(s8_1, g1);
                }

                if constexpr (SHFL_ONFLY) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (t < nt_act) {
                            uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff0));
                            uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff1));
                            i32x2 bf0, bf1; memcpy(&bf0, &xv0, 8); memcpy(&bf1, &xv1, 8);
                            const float xs = __ldg(&xsp_t[t][k32]);
                            #pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                f32x8 ak = {0,0,0,0,0,0,0,0};
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0[m], bf0, ak);
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1[m], bf1, ak);
                                #pragma unroll
                                for (int i = 0; i < 8; ++i)
                                    acc[m][t][i] = fmaf(ak[i], __shfl(db_m[m], rbase + i, 32) * xs, acc[m][t][i]);
                            }
                        }
                    }
                } else {
                    float db_out[MT][8];
                    #pragma unroll
                    for (int m = 0; m < MT; ++m)
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) db_out[m][i] = __shfl(db_m[m], rbase + i, 32);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (t < nt_act) {
                            uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff0));
                            uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff1));
                            i32x2 bf0, bf1; memcpy(&bf0, &xv0, 8); memcpy(&bf1, &xv1, 8);
                            const float xs = __ldg(&xsp_t[t][k32]);
                            #pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                f32x8 ak = {0,0,0,0,0,0,0,0};
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0[m], bf0, ak);
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1[m], bf1, ak);
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) acc[m][t][i] = fmaf(ak[i], db_out[m][i] * xs, acc[m][t][i]);
                            }
                        }
                    }
                }
            }
            if (!COMPUTE_ONLY) __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ds = ds_t[t];
            if (ds >= 0) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    float* yp = Y + (size_t)ds * M + m_blk0 + (wy * MT + m) * 16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) yp[rbase + i] = acc[m][t][i];
                }
            }
        }
    }
#else
    (void)W_bytes; (void)g_grid_fp8; (void)X8; (void)Xsc; (void)zero_x8; (void)zero_xsc;
    (void)exp_off; (void)tok_idx; (void)dst_slot; (void)Y; (void)M; (void)K; (void)E;
#endif
}

// ============================================================
// v5 FP16 st1: High-occupancy ROW_STRIDE=68 + fast half2 LUT (LDS vs __ldg)
// ============================================================
template <int WAVES_M, int MT, int NT, bool GRID_IN_LDS, bool USE_GRID_Z>
__global__ void __launch_bounds__(WAVES_M * 32)
moe_iq2xxs_v5_f16(
    const uint8_t* __restrict__ W_bytes,
    const uint4* __restrict__ g_grid_f16,
    const _Float16* __restrict__ X16,
    const _Float16* __restrict__ zero_x16,
    const int* __restrict__ exp_off,
    const int* __restrict__ tok_idx,
    const int* __restrict__ dst_slot,
    float* __restrict__ Y,
    int M, int K, int E)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int BM = WAVES_M * MT * 16;
    __shared__ uint8_t s_wb[BM * 68];
    __shared__ uint4   s_grid[GRID_IN_LDS ? 256 : 1];

    const int lane = threadIdx.x, wy = threadIdx.y, tid = wy * 32 + lane;
    constexpr int nthreads = WAVES_M * 32;

    const int e = USE_GRID_Z ? blockIdx.z : blockIdx.y;
    const int start = __ldg(&exp_off[e]);
    const int end = __ldg(&exp_off[e + 1]);
    const int count = end - start;
    if (count <= 0) return;
    const int chunk_start = USE_GRID_Z ? (blockIdx.x * (NT * 16)) : 0;
    if (USE_GRID_Z && chunk_start >= count) return;

    if constexpr (GRID_IN_LDS) {
        for (int i = tid; i < 256; i += nthreads) s_grid[i] = __ldg(&g_grid_f16[i]);
    }

    const int m_blk0 = (USE_GRID_Z ? blockIdx.y : blockIdx.x) * BM;
    const int K_BLK = K >> 8;
    const int row_bytes = K_BLK * 66;
    const uint8_t* W_exp = W_bytes + ((size_t)e * M + m_blk0) * row_bytes;

    const int a_row = lane & 15, a_kh = (lane >> 4) * 8, bx_col = lane & 15, rbase = (lane >> 4) * 8, half_id = lane >> 4;
    const int t0_end = USE_GRID_Z ? (chunk_start + 1) : count;

    for (int t0 = chunk_start; t0 < t0_end; t0 += NT * 16) {
        const int n_act = min(NT * 16, count - t0);
        const int nt_act = (n_act + 15) >> 4;

        const _Float16* xp_t[NT]; int ds_t[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ti = t * 16 + bx_col;
            if (ti < n_act) {
                int tk = __ldg(&tok_idx[start + t0 + ti]);
                ds_t[t] = __ldg(&dst_slot[start + t0 + ti]);
                xp_t[t] = X16 + (size_t)tk * K;
            } else { ds_t[t] = -1; xp_t[t] = zero_x16; }
        }

        f32x8 acc[MT][NT];
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[m][t] = {0,0,0,0,0,0,0,0};

        for (int ib = 0; ib < K_BLK; ++ib) {
            for (int r0 = 0; r0 < BM; r0 += WAVES_M * 2) {
                int r = r0 + wy * 2 + half_id;
                if (r < BM) {
                    const uint8_t* src = W_exp + (size_t)r * row_bytes + ib * 66;
                    uint8_t* dst = s_wb + r * 68;
                    uint32_t v; memcpy(&v, src + a_row * 4, 4);
                    *reinterpret_cast<uint32_t*>(dst + a_row * 4) = v;
                    if (a_row == 0) {
                        uint16_t tail; memcpy(&tail, src + 64, 2);
                        *reinterpret_cast<uint16_t*>(dst + 64) = tail;
                    }
                }
            }
            __syncthreads();

            const uint8_t* sb_m[MT]; float d_m[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                sb_m[m] = s_wb + ((wy * MT + m) * 16 + a_row) * 68;
                uint16_t dh; memcpy(&dh, sb_m[m], 2);
                d_m[m] = fp16_to_f32_bits(dh) * 0.25f;
            }

            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int kbase = ib * 256 + ib32 * 32;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int ib8 = h * 2 + half_id;
                    f16x8 af[MT];
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const uint8_t* qsub = sb_m[m] + 2 + 8 * ib32;
                        uint32_t ss; memcpy(&ss, qsub + 4, 4);
                        const float db = d_m[m] * (0.5f + (float)(ss >> 28));
                        __half2 db_h2 = __float2half2_rn(db);
                        const uint32_t s7 = (ss >> (7 * ib8)) & 0x7Fu;
                        const uint32_t s8 = s7 | ((uint32_t)__popc(s7) << 7);
                        uint4 g = GRID_IN_LDS ? s_grid[qsub[ib8]] : __ldg(&g_grid_f16[qsub[ib8]]);
                        af[m] = iq2xxs_f16_frag(s8, g, db_h2);
                    }
                    const int xoff = kbase + h * 16 + a_kh;
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        if (t < nt_act) {
                            uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp_t[t] + xoff));
                            f16x8 bf; memcpy(&bf, &xv, 16);
                            #pragma unroll
                            for (int m = 0; m < MT; ++m)
                                acc[m][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af[m], bf, acc[m][t]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            int ds = ds_t[t];
            if (ds >= 0) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    float* yp = Y + (size_t)ds * M + m_blk0 + (wy * MT + m) * 16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) yp[rbase + i] = acc[m][t][i];
                }
            }
        }
    }
#else
    (void)W_bytes; (void)g_grid_f16; (void)X16; (void)zero_x16;
    (void)exp_off; (void)tok_idx; (void)dst_slot; (void)Y; (void)M; (void)K; (void)E;
#endif
}

static void init_grid_lut(std::vector<uint64_t>& grid_i8, std::vector<uint2>& grid_fp8,
                          std::vector<uint4>& grid_f16, std::mt19937& rng) {
    grid_i8.resize(256); grid_fp8.resize(256); grid_f16.resize(256);
    static const uint8_t mags[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    for (int i = 0; i < 256; ++i) {
        uint8_t b[8], f[8]; _Float16 h[8];
        for (int j = 0; j < 8; ++j) {
            uint8_t v = mags[(i + j * 3 + (rng() & 7)) & 7];
            b[j] = v; f[j] = f32_to_e4m3fn((float)v); h[j] = (_Float16)(float)v;
        }
        memcpy(&grid_i8[i], b, 8); memcpy(&grid_fp8[i], f, 8); memcpy(&grid_f16[i], h, 16);
    }
}

static void check_vs_ref(const std::vector<float>& y, const std::vector<float>& ref, double cos_min,
                         double& out_mad, double& out_rel, double& out_cos, bool& out_ok) {
    double dot = 0, ny = 0, nr = 0, mad = 0, maxr = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = y[i], b = ref[i], d = std::abs(a - b);
        if (d > mad) mad = d; if (std::abs(b) > maxr) maxr = std::abs(b);
        dot += a * b; ny += a * a; nr += b * b;
    }
    out_mad = mad; out_rel = maxr > 0 ? mad / maxr : 0.0;
    out_cos = (ny > 0 && nr > 0) ? dot / (std::sqrt(ny) * std::sqrt(nr)) : 0.0;
    out_ok = (out_cos >= cos_min && std::isfinite(out_cos));
}

static void stats_vec(std::vector<double> v, double& med, double& mean, double& sd) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    med = (n & 1) ? v[n/2] : 0.5 * (v[n/2 - 1] + v[n/2]);
    mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double s2 = 0.0; for (double x : v) s2 += (x - mean) * (x - mean);
    sd = (n > 1) ? std::sqrt(s2 / (n - 1)) : 0.0;
}

static void run_case(int B, int M, int K, int E, int N_USED, int seed) {
    const int total = B * N_USED, K_BLK = K >> 8, K32 = K >> 5;
    std::mt19937 rng(seed);
    std::vector<uint64_t> grid_i8; std::vector<uint2> grid_fp8; std::vector<uint4> grid_f16;
    init_grid_lut(grid_i8, grid_fp8, grid_f16, rng);

    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<block_iq2_xxs> hW((size_t)E * M * K_BLK);
    for (auto& b : hW) {
        __half dh = (__half)(0.01f + 0.02f * std::abs(ud(rng)));
        memcpy(&b.d, &dh, 2);
        for (int i = 0; i < 64; ++i) b.qs[i] = (uint8_t)(rng() & 255);
    }
    std::vector<float> hX((size_t)B * K); for (auto& v : hX) v = ud(rng);
    std::vector<int> hIds(total), hCnt(E, 0);
    std::uniform_int_distribution<int> ed(0, E - 1);
    for (int t = 0; t < B; ++t) {
        int used[16];
        for (int u = 0; u < N_USED; ++u) {
            int cand; bool dup;
            do { cand = ed(rng); dup = false; for (int j = 0; j < u; ++j) if (used[j] == cand) dup = true; } while (dup);
            used[u] = cand; hIds[t * N_USED + u] = cand; hCnt[cand]++;
        }
    }
    int max_cnt = *std::max_element(hCnt.begin(), hCnt.end());

    uint8_t *dW, *dX8, *dZeroX8; uint2 *dGf; uint4 *dG16;
    float *dX, *dXsc, *dZeroXsc, *dY; _Float16 *dX16, *dZeroX16;
    int *dIds, *dCnt, *dOff, *dCur, *dTok, *dDst;
    size_t w_bytes = hW.size() * sizeof(block_iq2_xxs);
    HIP_CHECK(hipMalloc(&dW, w_bytes));
    HIP_CHECK(hipMalloc(&dGf, 256 * sizeof(uint2)));
    HIP_CHECK(hipMalloc(&dG16, 256 * sizeof(uint4)));
    HIP_CHECK(hipMalloc(&dX, hX.size() * sizeof(float)));
    HIP_CHECK(hipMalloc(&dX16, hX.size() * sizeof(_Float16)));
    HIP_CHECK(hipMalloc(&dZeroX16, K * sizeof(_Float16)));
    HIP_CHECK(hipMalloc(&dX8, hX.size() * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&dZeroX8, K * sizeof(uint8_t)));
    HIP_CHECK(hipMalloc(&dXsc, (size_t)B * K32 * sizeof(float)));
    HIP_CHECK(hipMalloc(&dZeroXsc, K32 * sizeof(float)));
    HIP_CHECK(hipMalloc(&dY, (size_t)total * M * sizeof(float)));
    HIP_CHECK(hipMalloc(&dIds, total * sizeof(int)));
    HIP_CHECK(hipMalloc(&dCnt, E * sizeof(int)));
    HIP_CHECK(hipMalloc(&dOff, (E + 1) * sizeof(int)));
    HIP_CHECK(hipMalloc(&dCur, E * sizeof(int)));
    HIP_CHECK(hipMalloc(&dTok, total * sizeof(int)));
    HIP_CHECK(hipMalloc(&dDst, total * sizeof(int)));
    HIP_CHECK(hipMemset(dZeroX8, 0, K * sizeof(uint8_t)));
    HIP_CHECK(hipMemset(dZeroXsc, 0, K32 * sizeof(float)));
    HIP_CHECK(hipMemset(dZeroX16, 0, K * sizeof(_Float16)));
    HIP_CHECK(hipMemcpy(dW, hW.data(), w_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGf, grid_fp8.data(), 256 * sizeof(uint2), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dG16, grid_f16.data(), 256 * sizeof(uint4), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds.data(), total * sizeof(int), hipMemcpyHostToDevice));

    auto do_prep_f8 = [&]() {
        HIP_CHECK(hipMemsetAsync(dCnt, 0, E * sizeof(int)));
        moe_count_kernel<<<(total + 255) / 256, 256>>>(dIds, dCnt, total);
        moe_scan_fast<<<1, 256>>>(dCnt, dOff, dCur, E);
        moe_scatter_kernel<<<(total + 255) / 256, 256>>>(dIds, dCur, dTok, dDst, total, N_USED);
        quant_x_f8_vec4<<<dim3((K32 + 31) / 32, B), dim3(32, 8)>>>(dX, dX8, dXsc, B, K);
    };
    auto do_prep_f16 = [&]() {
        HIP_CHECK(hipMemsetAsync(dCnt, 0, E * sizeof(int)));
        moe_count_kernel<<<(total + 255) / 256, 256>>>(dIds, dCnt, total);
        moe_scan_fast<<<1, 256>>>(dCnt, dOff, dCur, E);
        moe_scatter_kernel<<<(total + 255) / 256, 256>>>(dIds, dCur, dTok, dDst, total, N_USED);
        quant_x_f16_fast<<<(((B * K) >> 2) + 255) / 256, 256>>>(dX, dX16, B, K);
    };
    do_prep_f8(); do_prep_f16(); HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1; HIP_CHECK(hipEventCreate(&ev0)); HIP_CHECK(hipEventCreate(&ev1));
    auto time_fn = [&](auto fn, int warm, int reps) -> double {
        for (int i = 0; i < warm; ++i) fn();
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipEventRecord(ev0));
        for (int i = 0; i < reps; ++i) fn();
        HIP_CHECK(hipEventRecord(ev1)); HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f; HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        return (ms * 1000.0) / reps;
    };

    if (B == 512) {
        double t_wbw = time_fn([&]() { probe_w_bw<<<256, 256>>>(reinterpret_cast<const uint4*>(dW), dY, w_bytes / 16); }, 20, 100);
        printf("{\"type\":\"probe_w_bw\",\"bytes\":%zu,\"us\":%.2f,\"gbps\":%.2f}\n",
               w_bytes, t_wbw, (double)w_bytes / (t_wbw * 1e-6) / 1e9);
        double t_cmp = time_fn([&]() { moe_iq2xxs_v5_fp8<4,2,2,false,true,true,false,true><<<dim3((max_cnt+31)/32,M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 20, 100);
        double flops = 2.0 * (double)total * (double)M * (double)K;
        printf("{\"type\":\"probe_compute_only\",\"batch\":512,\"us\":%.2f,\"tflops\":%.2f}\n", t_cmp, (flops/(t_cmp*1e-6))/1e12);
        fflush(stdout);
    }

    const int n_chk = std::min(64, total);
    std::vector<float> hRef((size_t)n_chk * M, 0.0f);
    for (int ds = 0; ds < n_chk; ++ds) {
        int e = hIds[ds], tk = ds / N_USED;
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            const block_iq2_xxs* wr = &hW[((size_t)e * M + m) * K_BLK];
            for (int k32 = 0; k32 < K32; ++k32) {
                const block_iq2_xxs& blk = wr[k32 >> 3];
                double d = fp16_to_f32_bits(blk.d);
                const uint8_t* qs = blk.qs + 8 * (k32 & 7);
                uint32_t ss; memcpy(&ss, qs + 4, 4);
                double db = d * 0.25 * (0.5 + (double)(ss >> 28));
                for (int ib8 = 0; ib8 < 4; ++ib8) {
                    uint32_t s7 = (ss >> (7 * ib8)) & 0x7Fu;
                    uint32_t s8 = s7 | ((uint32_t)__builtin_popcount(s7) << 7);
                    const uint8_t* gp = reinterpret_cast<const uint8_t*>(&grid_i8[qs[ib8]]);
                    for (int j = 0; j < 8; ++j) {
                        double wv = ((s8 >> j) & 1u) ? -(double)gp[j] : (double)gp[j];
                        acc += (db * wv) * (double)hX[(size_t)tk * K + (k32 << 5) + ib8 * 8 + j];
                    }
                }
            }
            hRef[(size_t)ds * M + m] = (float)acc;
        }
    }

    const double flops = 2.0 * (double)total * (double)M * (double)K;
    std::vector<float> hY((size_t)n_chk * M);

    auto bench = [&](const char* name, double cos_min, double peak_tf, auto fn, int e2e_mode) {
        HIP_CHECK(hipMemset(dY, 0, (size_t)total * M * sizeof(float)));
        if (e2e_mode == 1) do_prep_f8(); else if (e2e_mode == 2) do_prep_f16();
        fn(); HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hY.data(), dY, (size_t)n_chk * M * sizeof(float), hipMemcpyDeviceToHost));
        double mad, rel, cos; bool ok;
        check_vs_ref(hY, hRef, cos_min, mad, rel, cos, ok);
        double us = time_fn([&]() {
            if (e2e_mode == 1) do_prep_f8(); else if (e2e_mode == 2) do_prep_f16();
            fn();
        }, 20, 100);
        double tf = (flops / (us * 1e-6)) / 1e12;
        double pct = 100.0 * tf / peak_tf;
        double vs_vk = (B == 512) ? (404.1 / us) : 0.0;
        printf("{\"device\":\"rx9070xt-gfx1201\",\"engine\":\"hip\",\"kernel\":\"%s\",\"batch\":%d,\"e2e\":%s,\"passed\":%s,\"max_abs_diff\":%.6g,\"rel_err\":%.6g,\"cos_sim\":%.8f,\"us\":%.2f,\"tflops\":%.2f,\"peak_pct\":%.1f,\"speedup_vs_vk404\":%.2f}\n",
               name, B, e2e_mode ? "true" : "false", ok ? "true" : "false", mad, rel, cos, us, tf, pct, vs_vk);
        fflush(stdout);
    };

    auto gz = [&](int nt) { return (max_cnt + nt * 16 - 1) / (nt * 16); };

    // FP8 st1 occupancy & ablation matrix (68B stride!)
    bench("v5_fp8_w4_mt2_nt2_glds_shfl_3d",   0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,true,true,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt2_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,false,true,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt2_glds_db_3d",     0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,true,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt2_nglds_db_3d",    0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,false,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt2_nglds_shfl_u2",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,false,true,false,true,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt2_nglds_db_2d",    0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,false,false,false,false,false><<<dim3(M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt3_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,3,false,true,false,false,true><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt1_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,1,false,true,false,false,true><<<dim3(gz(1),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w2_mt2_nt2_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<2,2,2,false,true,false,false,true><<<dim3(gz(2),M/64,E),dim3(32,2)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt1_nt2_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,1,2,false,true,false,false,true><<<dim3(gz(2),M/64,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w8_mt1_nt2_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<8,1,2,false,true,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,8)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w8_mt2_nt2_nglds_shfl_3d",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<8,2,2,false,true,false,false,true><<<dim3(gz(2),M/256,E),dim3(32,8)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_fp8_w4_mt2_nt2_nglds_db_3d_e2e", 0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,false,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 1);
    bench("v5_fp8_w4_mt2_nt2_glds_db_3d_e2e",  0.999, 294.55, [&]() { moe_iq2xxs_v5_fp8<4,2,2,true,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 1);

    // FP16 st1 (68B stride + half2 XOR/hmul2 + LDS vs __ldg!)
    bench("v5_f16_w4_mt2_nt2_glds_3d",   0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<4,2,2,true,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_f16_w4_mt2_nt2_nglds_3d",  0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<4,2,2,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_f16_w4_mt2_nt2_nglds_2d",  0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<4,2,2,false,false><<<dim3(M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_f16_w4_mt2_nt3_nglds_3d",  0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<4,2,3,false,true><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_f16_w4_mt1_nt2_nglds_3d",  0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<4,1,2,false,true><<<dim3(gz(2),M/64,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_f16_w8_mt1_nt2_nglds_3d",  0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<8,1,2,false,true><<<dim3(gz(2),M/128,E),dim3(32,8)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v5_f16_w4_mt2_nt2_nglds_3d_e2e", 0.9999, 151.35, [&]() { moe_iq2xxs_v5_f16<4,2,2,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 2);

    // 5 measured interleaved rounds (6 total, drop r1 -> 027/028 rigor!)
    std::vector<double> s_fp8_g, s_fp8_ng, s_fp8_e2e, s_f16_ng, s_f16_e2e;
    for (int r = 0; r < 6; ++r) {
        double a, b, c, d, f;
        auto run_a = [&]() { return time_fn([&]() { moe_iq2xxs_v5_fp8<4,2,2,true,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto run_b = [&]() { return time_fn([&]() { moe_iq2xxs_v5_fp8<4,2,2,false,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto run_c = [&]() { return time_fn([&]() { do_prep_f8(); moe_iq2xxs_v5_fp8<4,2,2,false,false,false,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dXsc,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto run_d = [&]() { return time_fn([&]() { moe_iq2xxs_v5_f16<4,2,2,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto run_f = [&]() { return time_fn([&]() { do_prep_f16(); moe_iq2xxs_v5_f16<4,2,2,false,true><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dG16,dX16,dZeroX16,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        if ((r & 1) == 0) { a=run_a(); b=run_b(); c=run_c(); d=run_d(); f=run_f(); }
        else              { f=run_f(); d=run_d(); c=run_c(); b=run_b(); a=run_a(); }
        if (r > 0) { s_fp8_g.push_back(a); s_fp8_ng.push_back(b); s_fp8_e2e.push_back(c); s_f16_ng.push_back(d); s_f16_e2e.push_back(f); }
    }
    auto psoak = [&](const char* nm, const std::vector<double>& vs, double pk) {
        double med, mean, sd; stats_vec(vs, med, mean, sd);
        double tf = (flops / (med * 1e-6)) / 1e12;
        printf("{\"type\":\"soak5\",\"batch\":%d,\"kernel\":\"%s\",\"med_us\":%.2f,\"mean_us\":%.2f,\"sd_us\":%.2f,\"med_tflops\":%.2f,\"peak_pct\":%.1f,\"vs_vk404\":%.2f}\n",
               B, nm, med, mean, sd, tf, 100.0 * tf / pk, (B == 512) ? (404.1 / med) : 0.0);
    };
    psoak("v5_fp8_w4_mt2_nt2_glds_db_3d", s_fp8_g, 294.55);
    psoak("v5_fp8_w4_mt2_nt2_nglds_db_3d", s_fp8_ng, 294.55);
    psoak("v5_fp8_w4_mt2_nt2_nglds_db_3d_e2e", s_fp8_e2e, 294.55);
    psoak("v5_f16_w4_mt2_nt2_nglds_3d", s_f16_ng, 151.35);
    psoak("v5_f16_w4_mt2_nt2_nglds_3d_e2e", s_f16_e2e, 151.35);
    fflush(stdout);

    HIP_CHECK(hipEventDestroy(ev0)); HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dGf)); HIP_CHECK(hipFree(dG16));
    HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dX16)); HIP_CHECK(hipFree(dZeroX16));
    HIP_CHECK(hipFree(dX8)); HIP_CHECK(hipFree(dZeroX8));
    HIP_CHECK(hipFree(dXsc)); HIP_CHECK(hipFree(dZeroXsc));
    HIP_CHECK(hipFree(dY)); HIP_CHECK(hipFree(dIds)); HIP_CHECK(hipFree(dCnt));
    HIP_CHECK(hipFree(dOff)); HIP_CHECK(hipFree(dCur)); HIP_CHECK(hipFree(dTok)); HIP_CHECK(hipFree(dDst));
}

int main() {
    HIP_CHECK(hipSetDevice(1));
    hipDeviceProp_t prop; HIP_CHECK(hipGetDeviceProperties(&prop, 1));
    printf("{\"type\":\"device\",\"dev\":1,\"name\":\"%s\",\"arch\":\"%s\"}\n", prop.name, prop.gcnArchName);
    run_case(512,  512, 2048, 256, 8, 42);
    run_case(4096, 512, 2048, 256, 8, 43);
    return 0;
}
