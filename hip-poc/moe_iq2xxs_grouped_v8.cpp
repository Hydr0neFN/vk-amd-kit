// SPDX-License-Identifier: Apache-2.0
// Directive 034 v8: Push X*W^T + BK=64 past <200 us (2.0x vs Vulkan @ b=512) & <900 us (>76 TF @ b=4096)!
// Built directly on v7 breakthroughs:
//   - v7 proved __shfl(db) was -43.4 us (-28.5%) of compute_only (152.6 -> 109.1 us)!
//   - v7 X*W^T + per-token xs hit 222.39 us (1.82x @ b=512, bk2!) & 961.30 us (71.49 TF @ b=4096, nt3!)
//   - v7 10x outlier stress test PASSED all 3 modes (pertok cos=0.999687, k256 0.999777, k32 0.999805)!
// v8 combines ALL winners & tightens LDS/occupancy:
//   1) Combine bk2 + nt3 (v7 never tested both together!) and test bk2 + nt4, bk4 + nt2/nt3!
//   2) Tight ROW_STRIDE = 132 (vs 144 -> saves 1.5KB LDS/block for BM=128!) & BM=64 (8.4KB LDS!)
//   3) Check IB_STAGE=2 fast unaligned-free copy (132 B = 33 uint32, 0 branch!) vs uint4 copy!
//   4) Test bk2 on k256 & k32 as well (fastest kernel for ALL 3 quantization granularities!)
//   5) 5 measured interleaved rounds (drop r1 -> 027/028 rigor) on top b=512 & b=4096 winners (kernel + e2e)!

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

__device__ __forceinline__ i32x2 iq2xxs_fp8_frag_u24(uint32_t s8, uint2 g) {
    uint32_t m_lo = __umul24(s8 & 0xFu, 0x00204081u) & 0x01010101u;
    uint32_t m_hi = __umul24((s8 >> 4) & 0xFu, 0x00204081u) & 0x01010101u;
    i32x2 out;
    out[0] = (int)(g.x ^ (m_lo << 7));
    out[1] = (int)(g.y ^ (m_hi << 7));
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

__global__ void quant_x_f8_pertok(const float* __restrict__ X, uint8_t* __restrict__ X8, float* __restrict__ Xsc, int B, int K) {
    int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (row >= B) return;
    __shared__ float s_am[8];
    int k4 = K >> 2;
    const float4* xr = reinterpret_cast<const float4*>(X) + (size_t)row * k4;
    float am = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        float4 v = __ldg(&xr[i]);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    if (lane == 0) s_am[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_am[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off, 32));
        if (lane == 0) s_am[0] = m;
    }
    __syncthreads();
    float gmax = s_am[0];
    float sc = (gmax > 0.0f) ? (gmax * (1.0f / 448.0f)) : 1.0f;
    float inv = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
    if (tid == 0) Xsc[row] = sc;
    uint32_t* x8r = reinterpret_cast<uint32_t*>(X8) + (size_t)row * k4;
    for (int i = tid; i < k4; i += 256) {
        float4 v = __ldg(&xr[i]);
        x8r[i] = (uint32_t)f32_to_e4m3fn_fast(v.x * inv) | ((uint32_t)f32_to_e4m3fn_fast(v.y * inv) << 8)
               | ((uint32_t)f32_to_e4m3fn_fast(v.z * inv) << 16) | ((uint32_t)f32_to_e4m3fn_fast(v.w * inv) << 24);
    }
}

__global__ void quant_x_f8_k256(const float* __restrict__ X, uint8_t* __restrict__ X8, float* __restrict__ Xsc, int B, int K) {
    int k256 = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
    if (row >= B || k256 >= (K >> 8)) return;
    int base4 = ((row * K) >> 2) + (k256 << 6);
    float4 v0 = __ldg(reinterpret_cast<const float4*>(X) + base4 + lane);
    float4 v1 = __ldg(reinterpret_cast<const float4*>(X) + base4 + 32 + lane);
    float am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
    float inv = (am > 0.0f) ? (448.0f / am) : 0.0f;
    if (lane == 0) Xsc[row * (K >> 8) + k256] = sc;
    reinterpret_cast<uint32_t*>(X8)[base4 + lane] =
        (uint32_t)f32_to_e4m3fn_fast(v0.x * inv) | ((uint32_t)f32_to_e4m3fn_fast(v0.y * inv) << 8)
      | ((uint32_t)f32_to_e4m3fn_fast(v0.z * inv) << 16) | ((uint32_t)f32_to_e4m3fn_fast(v0.w * inv) << 24);
    reinterpret_cast<uint32_t*>(X8)[base4 + 32 + lane] =
        (uint32_t)f32_to_e4m3fn_fast(v1.x * inv) | ((uint32_t)f32_to_e4m3fn_fast(v1.y * inv) << 8)
      | ((uint32_t)f32_to_e4m3fn_fast(v1.z * inv) << 16) | ((uint32_t)f32_to_e4m3fn_fast(v1.w * inv) << 24);
}

__global__ void quant_x_f8_k32(const float* __restrict__ X, uint8_t* __restrict__ X8, float* __restrict__ Xsc, int B, int K) {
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
    reinterpret_cast<uint32_t*>(X8)[idx4] =
        (uint32_t)f32_to_e4m3fn_fast(v.x * inv) | ((uint32_t)f32_to_e4m3fn_fast(v.y * inv) << 8)
      | ((uint32_t)f32_to_e4m3fn_fast(v.z * inv) << 16) | ((uint32_t)f32_to_e4m3fn_fast(v.w * inv) << 24);
}

// ============================================================
// v8 X*W^T FP8: Combined BK=64/128 (IB_STAGE=2/4) + tight ROW_STRIDE + zero-branch U32/U4 load!
// COPY_MODE: 0 = branchless uint32 (132B = 33 dwords!), 1 = uint4 + tail (v7)
//            2 = EXACT 16B-aligned uint4 (for IB_STAGE=2 pad 132->136, IB_STAGE=4 264->272)
// Note: row_bytes = 528 = 33 * 16 B -> ib0 * 66 is ALWAYS 4B aligned when IB_STAGE is EVEN (2,4,8)!
// ============================================================
template <int WAVES_M, int MT, int NT, int XS_MODE, int IB_STAGE, int COPY_MODE, int ROW_PAD>
__global__ void __launch_bounds__(WAVES_M * 32)
moe_iq2xxs_v8_xw_fp8(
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
    constexpr int ROW_BYTES_COPY = IB_STAGE * 66;
    constexpr int ROW_STRIDE = ROW_BYTES_COPY + ROW_PAD; // e.g., 132+0=132 (exact 4B aligned!), 264+0=264!
    __shared__ uint8_t s_wb[BM * ROW_STRIDE];

    const int lane = threadIdx.x, wy = threadIdx.y, tid = wy * 32 + lane;
    constexpr int nthreads = WAVES_M * 32;
    const int e = blockIdx.z;
    const int start = __ldg(&exp_off[e]), end = __ldg(&exp_off[e + 1]);
    const int count = end - start, chunk_start = blockIdx.x * (NT * 16);
    if (count <= 0 || chunk_start >= count) return;

    const int m_blk0 = blockIdx.y * BM;
    const int K_BLK = K >> 8;
    const int K32 = K >> 5;
    const int row_bytes = K_BLK * 66;
    const uint8_t* W_exp = W_bytes + ((size_t)e * M + m_blk0) * row_bytes;

    const int w_col = lane & 15, a_kh = (lane >> 4) * 8, half_id = lane >> 4, rbase = (lane >> 4) * 8;
    const int n_act = min(NT * 16, count - chunk_start), nt_act = (n_act + 15) >> 4;

    const uint8_t* xp_t[NT]; const float* xsp_t[NT]; int ds_t[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int ti = t * 16 + w_col;
        if (ti < n_act) {
            int tk = __ldg(&tok_idx[start + chunk_start + ti]);
            ds_t[t] = __ldg(&dst_slot[start + chunk_start + ti]);
            xp_t[t] = X8 + (size_t)tk * K;
            if constexpr (XS_MODE == 0) xsp_t[t] = Xsc + tk;
            else if constexpr (XS_MODE == 1) xsp_t[t] = Xsc + (size_t)tk * K_BLK;
            else xsp_t[t] = Xsc + (size_t)tk * K32;
        } else { ds_t[t] = -1; xp_t[t] = zero_x8; xsp_t[t] = zero_xsc; }
    }

    f32x8 acc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[m][t] = {0,0,0,0,0,0,0,0};

    for (int ib0 = 0; ib0 < K_BLK; ib0 += IB_STAGE) {
        if constexpr (COPY_MODE == 0) {
            // Branchless aligned uint32 load! For IB_STAGE=2: 132B = 33 uint32 (32+1), zero branches!
            constexpr int ROW_U32 = ROW_BYTES_COPY / 4; // 33 for IB_STAGE=2, 66 for IB_STAGE=4
            for (int r0 = 0; r0 < BM; r0 += nthreads / 32) {
                int r = r0 + wy;
                if (r < BM) {
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(W_exp + (size_t)r * row_bytes + ib0 * 66);
                    uint32_t* dst = reinterpret_cast<uint32_t*>(s_wb + r * ROW_STRIDE);
                    #pragma unroll
                    for (int c = lane; c < ROW_U32; c += 32) dst[c] = __ldg(&src[c]);
                }
            }
        } else if constexpr (COPY_MODE == 1) {
            // uint4 + tail (from v7)
            constexpr int ROW_U4_COPY = (ROW_BYTES_COPY + 15) / 16;
            for (int i = tid; i < BM * ROW_U4_COPY; i += nthreads) {
                int r = i / ROW_U4_COPY;
                int c = i - r * ROW_U4_COPY;
                const uint8_t* src = W_exp + (size_t)r * row_bytes + ib0 * 66 + c * 16;
                uint8_t* dst = s_wb + r * ROW_STRIDE + c * 16;
                if ((c + 1) * 16 <= ROW_BYTES_COPY) {
                    uint4 v; memcpy(&v, src, 16); *reinterpret_cast<uint4*>(dst) = v;
                } else {
                    for (int b = 0; b < ROW_BYTES_COPY - c * 16; b += 2) {
                        uint16_t h; memcpy(&h, src + b, 2); *reinterpret_cast<uint16_t*>(dst + b) = h;
                    }
                }
            }
        } else {
            // Split loop: ALL full uint4s first (0 branch!), then single tail uint32!
            constexpr int FULL_U4 = ROW_BYTES_COPY / 16; // 8 for IB_STAGE=2 (128B), 16 for IB_STAGE=4 (256B)
            for (int i = tid; i < BM * FULL_U4; i += nthreads) {
                int r = i / FULL_U4;
                int c = i - r * FULL_U4;
                const uint8_t* src = W_exp + (size_t)r * row_bytes + ib0 * 66 + c * 16;
                uint4 v; memcpy(&v, src, 16);
                *reinterpret_cast<uint4*>(s_wb + r * ROW_STRIDE + c * 16) = v;
            }
            for (int r = tid; r < BM; r += nthreads) {
                const uint8_t* src = W_exp + (size_t)r * row_bytes + ib0 * 66 + FULL_U4 * 16;
                uint8_t* dst = s_wb + r * ROW_STRIDE + FULL_U4 * 16;
                #pragma unroll
                for (int b = 0; b < ROW_BYTES_COPY - FULL_U4 * 16; b += 4) {
                    uint32_t v; memcpy(&v, src + b, 4); *reinterpret_cast<uint32_t*>(dst + b) = v;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int is = 0; is < IB_STAGE; ++is) {
            int ib = ib0 + is;
            const uint8_t* sb_m[MT]; float d_m[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                sb_m[m] = s_wb + ((wy * MT + m) * 16 + w_col) * ROW_STRIDE + is * 66;
                uint16_t dh; memcpy(&dh, sb_m[m], 2); d_m[m] = fp16_to_f32_bits(dh) * 0.25f;
            }

            f32x8 acc_ib[MT][NT];
            if constexpr (XS_MODE == 1) {
                #pragma unroll
                for (int m = 0; m < MT; ++m)
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) acc_ib[m][t] = {0,0,0,0,0,0,0,0};
            }

            #pragma unroll
            for (int ib32 = 0; ib32 < 8; ++ib32) {
                const int k32 = ib * 8 + ib32, xoff0 = k32 * 32 + a_kh, xoff1 = xoff0 + 16;
                i32x2 wf0[MT], wf1[MT]; float db_m[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint8_t* qsub = sb_m[m] + 2 + 8 * ib32;
                    uint32_t ss; memcpy(&ss, qsub + 4, 4);
                    db_m[m] = d_m[m] * (0.5f + (float)(ss >> 28));
                    uint32_t s7_0 = (ss >> (7 * half_id)) & 0x7Fu;
                    uint32_t s8_0 = s7_0 | ((uint32_t)__popc(s7_0) << 7);
                    wf0[m] = iq2xxs_fp8_frag_u24(s8_0, __ldg(&g_grid_fp8[qsub[half_id]]));
                    int ib8_1 = 2 + half_id;
                    uint32_t s7_1 = (ss >> (7 * ib8_1)) & 0x7Fu;
                    uint32_t s8_1 = s7_1 | ((uint32_t)__popc(s7_1) << 7);
                    wf1[m] = iq2xxs_fp8_frag_u24(s8_1, __ldg(&g_grid_fp8[qsub[ib8_1]]));
                }
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < nt_act) {
                        uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff0));
                        uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff1));
                        i32x2 af0, af1; memcpy(&af0, &xv0, 8); memcpy(&af1, &xv1, 8);
                        if constexpr (XS_MODE == 0) {
                            #pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                f32x8 ak = {0,0,0,0,0,0,0,0};
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, wf0[m], ak);
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, wf1[m], ak);
                                const float db = db_m[m];
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) acc[m][t][i] = fmaf(ak[i], db, acc[m][t][i]);
                            }
                        } else if constexpr (XS_MODE == 1) {
                            #pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                f32x8 ak = {0,0,0,0,0,0,0,0};
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, wf0[m], ak);
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, wf1[m], ak);
                                const float db = db_m[m];
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) acc_ib[m][t][i] = fmaf(ak[i], db, acc_ib[m][t][i]);
                            }
                        } else {
                            const float xs_l = __ldg(&xsp_t[t][k32]);
                            float xs_out[8];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) xs_out[i] = __shfl(xs_l, rbase + i, 32);
                            #pragma unroll
                            for (int m = 0; m < MT; ++m) {
                                f32x8 ak = {0,0,0,0,0,0,0,0};
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, wf0[m], ak);
                                ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, wf1[m], ak);
                                const float db = db_m[m];
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) acc[m][t][i] = fmaf(ak[i], db * xs_out[i], acc[m][t][i]);
                            }
                        }
                    }
                }
            }
            if constexpr (XS_MODE == 1) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < nt_act) {
                        const float xs_l = __ldg(&xsp_t[t][ib]);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float xs_i = __shfl(xs_l, rbase + i, 32);
                            #pragma unroll
                            for (int m = 0; m < MT; ++m) acc[m][t][i] = fmaf(acc_ib[m][t][i], xs_i, acc[m][t][i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < nt_act) {
            const float xs_tok = (XS_MODE == 0) ? __ldg(&xsp_t[t][0]) : 1.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ds = __shfl(ds_t[t], rbase + i, 32);
                const float xs_i = (XS_MODE == 0) ? __shfl(xs_tok, rbase + i, 32) : 1.0f;
                if (ds >= 0) {
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const int col_m = m_blk0 + (wy * MT + m) * 16 + w_col;
                        Y[(size_t)ds * M + col_m] = acc[m][t][i] * xs_i;
                    }
                }
            }
        }
    }
#endif
}

static void init_grid_lut(std::vector<uint64_t>& grid_i8, std::vector<uint2>& grid_fp8, std::mt19937& rng) {
    grid_i8.resize(256); grid_fp8.resize(256);
    static const uint8_t mags[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    for (int i = 0; i < 256; ++i) {
        uint8_t b[8], f[8];
        for (int j = 0; j < 8; ++j) {
            uint8_t v = mags[(i + j * 3 + (rng() & 7)) & 7];
            b[j] = v; f[j] = f32_to_e4m3fn((float)v);
        }
        memcpy(&grid_i8[i], b, 8); memcpy(&grid_fp8[i], f, 8);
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
    std::vector<uint64_t> grid_i8; std::vector<uint2> grid_fp8;
    init_grid_lut(grid_i8, grid_fp8, rng);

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

    uint8_t *dW, *dX8_32, *dX8_256, *dX8_tok, *dZeroX8; uint2 *dGf;
    float *dX, *dSc_32, *dSc_256, *dSc_tok, *dZeroXsc, *dY;
    int *dIds, *dCnt, *dOff, *dCur, *dTok, *dDst;
    size_t w_bytes = hW.size() * sizeof(block_iq2_xxs);
    HIP_CHECK(hipMalloc(&dW, w_bytes)); HIP_CHECK(hipMalloc(&dGf, 256 * sizeof(uint2)));
    HIP_CHECK(hipMalloc(&dX, hX.size() * 4));
    HIP_CHECK(hipMalloc(&dX8_32, hX.size())); HIP_CHECK(hipMalloc(&dX8_256, hX.size())); HIP_CHECK(hipMalloc(&dX8_tok, hX.size()));
    HIP_CHECK(hipMalloc(&dZeroX8, K));
    HIP_CHECK(hipMalloc(&dSc_32, (size_t)B * K32 * 4));
    HIP_CHECK(hipMalloc(&dSc_256, (size_t)B * K_BLK * 4));
    HIP_CHECK(hipMalloc(&dSc_tok, (size_t)B * 4));
    HIP_CHECK(hipMalloc(&dZeroXsc, K32 * 4));
    HIP_CHECK(hipMalloc(&dY, (size_t)total * M * 4));
    HIP_CHECK(hipMalloc(&dIds, total * 4)); HIP_CHECK(hipMalloc(&dCnt, E * 4));
    HIP_CHECK(hipMalloc(&dOff, (E + 1) * 4)); HIP_CHECK(hipMalloc(&dCur, E * 4));
    HIP_CHECK(hipMalloc(&dTok, total * 4)); HIP_CHECK(hipMalloc(&dDst, total * 4));
    HIP_CHECK(hipMemset(dZeroX8, 0, K)); HIP_CHECK(hipMemset(dZeroXsc, 0, K32 * 4));
    HIP_CHECK(hipMemcpy(dW, hW.data(), w_bytes, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGf, grid_fp8.data(), 256 * sizeof(uint2), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size() * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds.data(), total * 4, hipMemcpyHostToDevice));

    auto do_route = [&]() {
        HIP_CHECK(hipMemsetAsync(dCnt, 0, E * 4));
        moe_count_kernel<<<(total + 255) / 256, 256>>>(dIds, dCnt, total);
        moe_scan_fast<<<1, 256>>>(dCnt, dOff, dCur, E);
        moe_scatter_kernel<<<(total + 255) / 256, 256>>>(dIds, dCur, dTok, dDst, total, N_USED);
    };
    auto do_qtok = [&]() { quant_x_f8_pertok<<<B, 256>>>(dX, dX8_tok, dSc_tok, B, K); };
    auto do_q256 = [&]() { quant_x_f8_k256<<<dim3(K_BLK, B), 32>>>(dX, dX8_256, dSc_256, B, K); };
    auto do_q32  = [&]() { quant_x_f8_k32<<<dim3((K32 + 31) / 32, B), dim3(32, 8)>>>(dX, dX8_32, dSc_32, B, K); };
    do_route(); do_qtok(); do_q256(); do_q32(); HIP_CHECK(hipDeviceSynchronize());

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
    const double flops = 2.0 * (double)total * (double)M * (double)K;
    auto gz = [&](int nt) { return (max_cnt + nt * 16 - 1) / (nt * 16); };

    std::vector<float> hY((size_t)n_chk * M);
    auto bench = [&](const char* name, auto fn, int pm) {
        HIP_CHECK(hipMemset(dY, 0, (size_t)total * M * 4));
        if (pm == 1) { do_route(); do_qtok(); } else if (pm == 2) { do_route(); do_q256(); } else if (pm == 3) { do_route(); do_q32(); }
        fn(); HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hY.data(), dY, (size_t)n_chk * M * 4, hipMemcpyDeviceToHost));
        double mad, rel, cos; bool ok;
        check_vs_ref(hY, hRef, 0.999, mad, rel, cos, ok);
        double us = time_fn([&]() {
            if (pm == 1) { do_route(); do_qtok(); } else if (pm == 2) { do_route(); do_q256(); } else if (pm == 3) { do_route(); do_q32(); }
            fn();
        }, 20, 100);
        double tf = (flops / (us * 1e-6)) / 1e12;
        double vs_vk = (B == 512) ? (404.1 / us) : 0.0;
        printf("{\"device\":\"rx9070xt-gfx1201\",\"kernel\":\"%s\",\"batch\":%d,\"e2e\":%s,\"passed\":%s,\"max_abs_diff\":%.6g,\"rel_err\":%.6g,\"cos_sim\":%.8f,\"us\":%.2f,\"tflops\":%.2f,\"peak_pct\":%.1f,\"speedup_vs_vk404\":%.2f}\n",
               name, B, pm ? "true" : "false", ok ? "true" : "false", mad, rel, cos, us, tf, 100.0 * tf / 294.55, vs_vk);
        fflush(stdout);
    };

    // v8 sweep: pertok + bk2/bk4 + copy modes + BM=64 vs BM=128 + nt2/nt3/nt4!
    bench("v8_tok_w4m2n2_bk2_c1_p12", [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,1,12><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n2_bk2_c0_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,0,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n2_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n2_bk2_c2_p4",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,2,4><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n3_bk2_c0_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,0,2,0,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n3_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,0,2,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n4_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,4,0,2,2,0><<<dim3(gz(4),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w2m2n2_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<2,2,2,0,2,2,0><<<dim3(gz(2),M/64,E),dim3(32,2)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w2m2n3_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<2,2,3,0,2,2,0><<<dim3(gz(3),M/64,E),dim3(32,2)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m1n2_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,1,2,0,2,2,0><<<dim3(gz(2),M/64,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w2m2n2_bk4_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<2,2,2,0,4,2,0><<<dim3(gz(2),M/64,E),dim3(32,2)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n2_bk4_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,4,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w4m2n3_bk4_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,0,4,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_tok_w2m2n3_bk4_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<2,2,3,0,4,2,0><<<dim3(gz(3),M/64,E),dim3(32,2)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    // All-3 quant granularities with bk2!
    bench("v8_k256_w4m2n2_bk2_c2_p0", [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,1,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_256,dSc_256,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_k256_w4m2n3_bk2_c2_p0", [&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,1,2,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_256,dSc_256,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_k32_w4m2n2_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,2,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_32,dSc_32,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    bench("v8_k32_w4m2n3_bk2_c2_p0",  [&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,2,2,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_32,dSc_32,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 0);
    // e2e checks
    bench("v8_tok_w4m2n2_bk2_c2_e2e", [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 1);
    bench("v8_tok_w4m2n3_bk2_c2_e2e", [&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,0,2,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 1);
    bench("v8_k256_w4m2n2_bk2_c2_e2e",[&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,1,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_256,dSc_256,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 2);
    bench("v8_k32_w4m2n2_bk2_c2_e2e", [&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,2,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_32,dSc_32,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 3);

    // 5 measured interleaved rounds (6 total, drop r1 -> publication-grade!)
    std::vector<double> r_c2_n2, r_c2_n2e, r_c2_n3, r_c2_n3e, r_k256, r_k32, r_bm64;
    for (int r = 0; r < 6; ++r) {
        auto f0 = [&]() { return time_fn([&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f1 = [&]() { return time_fn([&]() { do_route(); do_qtok(); moe_iq2xxs_v8_xw_fp8<4,2,2,0,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f2 = [&]() { return time_fn([&]() { moe_iq2xxs_v8_xw_fp8<4,2,3,0,2,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f3 = [&]() { return time_fn([&]() { do_route(); do_qtok(); moe_iq2xxs_v8_xw_fp8<4,2,3,0,2,2,0><<<dim3(gz(3),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f4 = [&]() { return time_fn([&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,1,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_256,dSc_256,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f5 = [&]() { return time_fn([&]() { moe_iq2xxs_v8_xw_fp8<4,2,2,2,2,2,0><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8_32,dSc_32,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f6 = [&]() { return time_fn([&]() { moe_iq2xxs_v8_xw_fp8<2,2,2,0,2,2,0><<<dim3(gz(2),M/64,E),dim3(32,2)>>>(dW,dGf,dX8_tok,dSc_tok,dZeroX8,dZeroXsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        double a,b,c,d,e_,f,g;
        if ((r & 1) == 0) { a=f0(); b=f1(); c=f2(); d=f3(); e_=f4(); f=f5(); g=f6(); }
        else              { g=f6(); f=f5(); e_=f4(); d=f3(); c=f2(); b=f1(); a=f0(); }
        if (r > 0) { r_c2_n2.push_back(a); r_c2_n2e.push_back(b); r_c2_n3.push_back(c); r_c2_n3e.push_back(d); r_k256.push_back(e_); r_k32.push_back(f); r_bm64.push_back(g); }
    }
    auto psoak = [&](const char* nm, const std::vector<double>& vs) {
        double med, mean, sd; stats_vec(vs, med, mean, sd);
        double tf = (flops / (med * 1e-6)) / 1e12;
        printf("{\"type\":\"soak5\",\"batch\":%d,\"kernel\":\"%s\",\"med_us\":%.2f,\"mean_us\":%.2f,\"sd_us\":%.2f,\"med_tflops\":%.2f,\"peak_pct\":%.1f,\"vs_vk404\":%.2f}\n",
               B, nm, med, mean, sd, tf, 100.0 * tf / 294.55, (B == 512) ? (404.1 / med) : 0.0);
    };
    psoak("v8_tok_w4m2n2_bk2_c2_p0",  r_c2_n2);
    psoak("v8_tok_w4m2n2_bk2_c2_e2e", r_c2_n2e);
    psoak("v8_tok_w4m2n3_bk2_c2_p0",  r_c2_n3);
    psoak("v8_tok_w4m2n3_bk2_c2_e2e", r_c2_n3e);
    psoak("v8_k256_w4m2n2_bk2_c2_p0", r_k256);
    psoak("v8_k32_w4m2n2_bk2_c2_p0",  r_k32);
    psoak("v8_tok_w2m2n2_bk2_c2_p0",  r_bm64);
    fflush(stdout);

    HIP_CHECK(hipEventDestroy(ev0)); HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dGf)); HIP_CHECK(hipFree(dX));
    HIP_CHECK(hipFree(dX8_32)); HIP_CHECK(hipFree(dX8_256)); HIP_CHECK(hipFree(dX8_tok)); HIP_CHECK(hipFree(dZeroX8));
    HIP_CHECK(hipFree(dSc_32)); HIP_CHECK(hipFree(dSc_256)); HIP_CHECK(hipFree(dSc_tok)); HIP_CHECK(hipFree(dZeroXsc));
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
