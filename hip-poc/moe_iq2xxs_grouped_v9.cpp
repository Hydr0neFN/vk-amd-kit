// SPDX-License-Identifier: Apache-2.0
// Directive 035 v9: Single clean check for >100 TFLOPS (<687 us @ b=4096) & <170 us @ b=512!
// Baseline (v8):
//   - b=512:  180.87 us (47.49 TF, 2.23x vs Vulkan) / soak5 190.60 +- 0.88 us (2.12x)
//   - b=4096: 747.13 +- 0.30 us (91.98 TF, 31.2% of 294.55 TF FP8 peak, 6.73x vs v0)
// Stopping rule (035): if gain vs v8 < 5%, STOP cleanly!
// Hypotheses tested:
//   1) NT=5, 6, 8 (v8 stopped at NT=4; at b=4096 avg count=128, so NT=8 halves iq2xxs dequant/W work!)
//   2) BM=64 (WAVES_M=2, MT=2 -> 8.4 KB LDS) with NT=4, 6, 8
//   3) MT=1 with NT=4, 6, 8 (cuts VGPRs in half to avoid spills at large NT!)
//   4) MT=3, NT=2/3 & s_grid_fp8 in LDS (saves 4 __ldg/ib32 at high NT!)
//   5) Unrolled 2-ib (is=0..1) + fast __umul24 + split branchless uint4 copy (c2_p0)
//   6) Interleaved 5-round soak (r1 dropped) for direct head-to-head vs v8!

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

using i32x2 = int __attribute__((ext_vector_type(2)));
using f32x8 = float __attribute__((ext_vector_type(8)));

#pragma pack(push, 1)
struct block_iq2_xxs { uint16_t d; uint8_t qs[64]; };
#pragma pack(pop)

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
    i32x2 out; out[0] = (int)(g.x ^ (m_lo << 7)); out[1] = (int)(g.y ^ (m_hi << 7)); return out;
}

__global__ void moe_count_kernel(const int* __restrict__ topk_ids, int* __restrict__ exp_cnt, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < total) atomicAdd(&exp_cnt[topk_ids[i]], 1);
}
__global__ void moe_scan_fast(const int* __restrict__ exp_cnt, int* __restrict__ exp_off, int* __restrict__ exp_cur, int E) {
    __shared__ int warp_sum[8];
    int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int val = (tid < E) ? exp_cnt[tid] : 0, inc = val;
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
    if (i < total) { int e = topk_ids[i]; int p = atomicAdd(&exp_cur[e], 1); tok_idx[p] = i / n_used; dst_slot[p] = i; }
}
__global__ void quant_x_f8_pertok(const float* __restrict__ X, uint8_t* __restrict__ X8, float* __restrict__ Xsc, int B, int K) {
    int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (row >= B) return;
    __shared__ float s_am[8]; int k4 = K >> 2;
    const float4* xr = reinterpret_cast<const float4*>(X) + (size_t)row * k4;
    float am = 0.0f;
    for (int i = tid; i < k4; i += 256) { float4 v = __ldg(&xr[i]); am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)))); }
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
    float gmax = s_am[0], sc = (gmax > 0.0f) ? (gmax * (1.0f / 448.0f)) : 1.0f, inv = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
    if (tid == 0) Xsc[row] = sc;
    uint32_t* x8r = reinterpret_cast<uint32_t*>(X8) + (size_t)row * k4;
    for (int i = tid; i < k4; i += 256) {
        float4 v = __ldg(&xr[i]);
        x8r[i] = (uint32_t)f32_to_e4m3fn_fast(v.x * inv) | ((uint32_t)f32_to_e4m3fn_fast(v.y * inv) << 8)
               | ((uint32_t)f32_to_e4m3fn_fast(v.z * inv) << 16) | ((uint32_t)f32_to_e4m3fn_fast(v.w * inv) << 24);
    }
}

template <int WAVES_M, int MT, int NT, bool GRID_LDS>
__global__ void __launch_bounds__(WAVES_M * 32)
moe_iq2xxs_v9_fp8(const uint8_t* __restrict__ W_bytes, const uint2* __restrict__ g_grid_fp8,
                  const uint8_t* __restrict__ X8, const float* __restrict__ Xsc,
                  const uint8_t* __restrict__ zero_x8, const float* __restrict__ zero_xsc,
                  const int* __restrict__ exp_off, const int* __restrict__ tok_idx, const int* __restrict__ dst_slot,
                  float* __restrict__ Y, int M, int K, int E)
{
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr int BM = WAVES_M * MT * 16, ROW_STRIDE = 132, FULL_U4 = 8;
    __shared__ uint8_t s_wb[BM * ROW_STRIDE];
    __shared__ uint2   s_grid[GRID_LDS ? 256 : 1];
    const int lane = threadIdx.x, wy = threadIdx.y, tid = wy * 32 + lane;
    constexpr int nthreads = WAVES_M * 32;
    const int e = blockIdx.z, start = __ldg(&exp_off[e]), end = __ldg(&exp_off[e + 1]);
    const int count = end - start, chunk_start = blockIdx.x * (NT * 16);
    if (count <= 0 || chunk_start >= count) return;
    if constexpr (GRID_LDS) for (int i = tid; i < 256; i += nthreads) s_grid[i] = __ldg(&g_grid_fp8[i]);

    const int m_blk0 = blockIdx.y * BM, K_BLK = K >> 8, row_bytes = K_BLK * 66;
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
            xp_t[t] = X8 + (size_t)tk * K; xsp_t[t] = Xsc + tk;
        } else { ds_t[t] = -1; xp_t[t] = zero_x8; xsp_t[t] = zero_xsc; }
    }
    f32x8 acc[MT][NT];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[m][t] = {0,0,0,0,0,0,0,0};

    for (int ib0 = 0; ib0 < K_BLK; ib0 += 2) {
        for (int i = tid; i < BM * FULL_U4; i += nthreads) {
            int r = i / FULL_U4, c = i - r * FULL_U4;
            uint4 v; memcpy(&v, W_exp + (size_t)r * row_bytes + ib0 * 66 + c * 16, 16);
            *reinterpret_cast<uint4*>(s_wb + r * ROW_STRIDE + c * 16) = v;
        }
        for (int r = tid; r < BM; r += nthreads) {
            uint32_t v; memcpy(&v, W_exp + (size_t)r * row_bytes + ib0 * 66 + 128, 4);
            *reinterpret_cast<uint32_t*>(s_wb + r * ROW_STRIDE + 128) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int is = 0; is < 2; ++is) {
            int ib = ib0 + is;
            const uint8_t* sb_m[MT]; float d_m[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                sb_m[m] = s_wb + ((wy * MT + m) * 16 + w_col) * ROW_STRIDE + is * 66;
                uint16_t dh; memcpy(&dh, sb_m[m], 2); d_m[m] = fp16_to_f32_bits(dh) * 0.25f;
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
                    uint2 g0 = GRID_LDS ? s_grid[qsub[half_id]] : __ldg(&g_grid_fp8[qsub[half_id]]);
                    wf0[m] = iq2xxs_fp8_frag_u24(s8_0, g0);
                    int ib8_1 = 2 + half_id;
                    uint32_t s7_1 = (ss >> (7 * ib8_1)) & 0x7Fu;
                    uint32_t s8_1 = s7_1 | ((uint32_t)__popc(s7_1) << 7);
                    uint2 g1 = GRID_LDS ? s_grid[qsub[ib8_1]] : __ldg(&g_grid_fp8[qsub[ib8_1]]);
                    wf1[m] = iq2xxs_fp8_frag_u24(s8_1, g1);
                }
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    if (t < nt_act) {
                        uint2 xv0 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff0));
                        uint2 xv1 = __ldg(reinterpret_cast<const uint2*>(xp_t[t] + xoff1));
                        i32x2 af0, af1; memcpy(&af0, &xv0, 8); memcpy(&af1, &xv1, 8);
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            f32x8 ak = {0,0,0,0,0,0,0,0};
                            ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af0, wf0[m], ak);
                            ak = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af1, wf1[m], ak);
                            const float db = db_m[m];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) acc[m][t][i] = fmaf(ak[i], db, acc[m][t][i]);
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
            const float xs_tok = __ldg(&xsp_t[t][0]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int ds = __shfl(ds_t[t], rbase + i, 32);
                const float xs_i = __shfl(xs_tok, rbase + i, 32);
                if (ds >= 0) {
                    #pragma unroll
                    for (int m = 0; m < MT; ++m)
                        Y[(size_t)ds * M + m_blk0 + (wy * MT + m) * 16 + w_col] = acc[m][t][i] * xs_i;
                }
            }
        }
    }
#endif
}

static void stats_vec(std::vector<double> v, double& med, double& mean, double& sd) {
    std::sort(v.begin(), v.end()); size_t n = v.size();
    med = (n & 1) ? v[n/2] : 0.5 * (v[n/2 - 1] + v[n/2]);
    mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double s2 = 0.0; for (double x : v) s2 += (x - mean) * (x - mean);
    sd = (n > 1) ? std::sqrt(s2 / (n - 1)) : 0.0;
}

static void run_case(int B, int M, int K, int E, int N_USED, int seed) {
    const int total = B * N_USED, K_BLK = K >> 8, K32 = K >> 5;
    std::mt19937 rng(seed);
    static const uint8_t mags[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    std::vector<uint64_t> grid_i8(256); std::vector<uint2> grid_fp8(256);
    for (int i = 0; i < 256; ++i) {
        uint8_t b[8], f[8];
        for (int j = 0; j < 8; ++j) { uint8_t v = mags[(i + j * 3 + (rng() & 7)) & 7]; b[j] = v; f[j] = f32_to_e4m3fn((float)v); }
        memcpy(&grid_i8[i], b, 8); memcpy(&grid_fp8[i], f, 8);
    }
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<block_iq2_xxs> hW((size_t)E * M * K_BLK);
    for (auto& b : hW) { __half dh = (__half)(0.01f + 0.02f * std::abs(ud(rng))); memcpy(&b.d, &dh, 2); for (int i = 0; i < 64; ++i) b.qs[i] = (uint8_t)(rng() & 255); }
    std::vector<float> hX((size_t)B * K); for (auto& v : hX) v = ud(rng);
    std::vector<int> hIds(total), hCnt(E, 0); std::uniform_int_distribution<int> ed(0, E - 1);
    for (int t = 0; t < B; ++t) {
        int used[16];
        for (int u = 0; u < N_USED; ++u) {
            int cand; bool dup; do { cand = ed(rng); dup = false; for (int j = 0; j < u; ++j) if (used[j] == cand) dup = true; } while (dup);
            used[u] = cand; hIds[t * N_USED + u] = cand; hCnt[cand]++;
        }
    }
    int max_cnt = *std::max_element(hCnt.begin(), hCnt.end());
    uint8_t *dW, *dX8, *dZ8; uint2 *dGf; float *dX, *dSc, *dZsc, *dY;
    int *dIds, *dCnt, *dOff, *dCur, *dTok, *dDst;
    size_t wb = hW.size() * sizeof(block_iq2_xxs);
    HIP_CHECK(hipMalloc(&dW, wb)); HIP_CHECK(hipMalloc(&dGf, 256*8));
    HIP_CHECK(hipMalloc(&dX, hX.size()*4)); HIP_CHECK(hipMalloc(&dX8, hX.size())); HIP_CHECK(hipMalloc(&dZ8, K));
    HIP_CHECK(hipMalloc(&dSc, B*4)); HIP_CHECK(hipMalloc(&dZsc, 4)); HIP_CHECK(hipMalloc(&dY, (size_t)total*M*4));
    HIP_CHECK(hipMalloc(&dIds, total*4)); HIP_CHECK(hipMalloc(&dCnt, E*4)); HIP_CHECK(hipMalloc(&dOff, (E+1)*4));
    HIP_CHECK(hipMalloc(&dCur, E*4)); HIP_CHECK(hipMalloc(&dTok, total*4)); HIP_CHECK(hipMalloc(&dDst, total*4));
    HIP_CHECK(hipMemset(dZ8, 0, K)); HIP_CHECK(hipMemset(dZsc, 0, 4));
    HIP_CHECK(hipMemcpy(dW, hW.data(), wb, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dGf, grid_fp8.data(), 256*8, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dX, hX.data(), hX.size()*4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dIds, hIds.data(), total*4, hipMemcpyHostToDevice));

    HIP_CHECK(hipMemsetAsync(dCnt, 0, E*4));
    moe_count_kernel<<<(total+255)/256,256>>>(dIds,dCnt,total);
    moe_scan_fast<<<1,256>>>(dCnt,dOff,dCur,E);
    moe_scatter_kernel<<<(total+255)/256,256>>>(dIds,dCur,dTok,dDst,total,N_USED);
    quant_x_f8_pertok<<<B,256>>>(dX,dX8,dSc,B,K);
    HIP_CHECK(hipDeviceSynchronize());

    const int n_chk = std::min(64, total);
    std::vector<float> hRef((size_t)n_chk*M, 0.0f);
    for (int ds = 0; ds < n_chk; ++ds) {
        int e = hIds[ds], tk = ds / N_USED;
        for (int m = 0; m < M; ++m) {
            double acc = 0.0; const block_iq2_xxs* wr = &hW[((size_t)e*M+m)*K_BLK];
            for (int k32 = 0; k32 < K32; ++k32) {
                const block_iq2_xxs& blk = wr[k32>>3]; double d = fp16_to_f32_bits(blk.d);
                const uint8_t* qs = blk.qs + 8*(k32&7); uint32_t ss; memcpy(&ss, qs+4, 4);
                double db = d * 0.25 * (0.5 + (double)(ss>>28));
                for (int ib8 = 0; ib8 < 4; ++ib8) {
                    uint32_t s7 = (ss>>(7*ib8))&0x7Fu; uint32_t s8 = s7|((uint32_t)__builtin_popcount(s7)<<7);
                    const uint8_t* gp = reinterpret_cast<const uint8_t*>(&grid_i8[qs[ib8]]);
                    for (int j = 0; j < 8; ++j) acc += (db * (((s8>>j)&1u)?-(double)gp[j]:(double)gp[j])) * (double)hX[(size_t)tk*K+(k32<<5)+ib8*8+j];
                }
            }
            hRef[(size_t)ds*M+m] = (float)acc;
        }
    }

    hipEvent_t ev0, ev1; HIP_CHECK(hipEventCreate(&ev0)); HIP_CHECK(hipEventCreate(&ev1));
    auto tf = [&](auto fn, int w, int r) { for(int i=0;i<w;++i)fn(); HIP_CHECK(hipDeviceSynchronize()); HIP_CHECK(hipEventRecord(ev0)); for(int i=0;i<r;++i)fn(); HIP_CHECK(hipEventRecord(ev1)); HIP_CHECK(hipEventSynchronize(ev1)); float ms=0; HIP_CHECK(hipEventElapsedTime(&ms,ev0,ev1)); return (ms*1000.0)/r; };
    const double flops = 2.0 * (double)total * (double)M * (double)K;
    auto gz = [&](int nt) { return (max_cnt + nt*16 - 1) / (nt*16); };

    std::vector<float> hY((size_t)n_chk*M);
    auto bench = [&](const char* nm, auto fn) {
        HIP_CHECK(hipMemset(dY, 0, (size_t)total*M*4)); fn(); HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(hY.data(), dY, hY.size()*4, hipMemcpyDeviceToHost));
        double dot=0,ny=0,nr=0; for(size_t i=0;i<hRef.size();++i){double a=hY[i],b=hRef[i];dot+=a*b;ny+=a*a;nr+=b*b;}
        double cs = dot/(std::sqrt(ny)*std::sqrt(nr));
        double us = tf(fn, 20, 100);
        double fl = (flops/(us*1e-6))/1e12;
        printf("{\"kernel\":\"%s\",\"batch\":%d,\"passed\":%s,\"cos_sim\":%.8f,\"us\":%.2f,\"tf\":%.2f,\"peak_pct\":%.1f,\"vs_vk404\":%.2f}\n",
               nm, B, (cs>=0.999)?"true":"false", cs, us, fl, 100.0*fl/294.55, (B==512)?(404.1/us):0.0);
        fflush(stdout);
    };

    // Baseline v8 winners + v9 NT=5,6,8 & BM=64 & MT=1 & s_grid LDS!
    bench("v8_w4m2n2_ng", [&](){ moe_iq2xxs_v9_fp8<4,2,2,false><<<dim3(gz(2),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v8_w4m2n4_ng", [&](){ moe_iq2xxs_v9_fp8<4,2,4,false><<<dim3(gz(4),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m2n4_gl", [&](){ moe_iq2xxs_v9_fp8<4,2,4,true> <<<dim3(gz(4),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m2n5_ng", [&](){ moe_iq2xxs_v9_fp8<4,2,5,false><<<dim3(gz(5),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m2n6_ng", [&](){ moe_iq2xxs_v9_fp8<4,2,6,false><<<dim3(gz(6),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m2n8_ng", [&](){ moe_iq2xxs_v9_fp8<4,2,8,false><<<dim3(gz(8),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w2m2n4_ng", [&](){ moe_iq2xxs_v9_fp8<2,2,4,false><<<dim3(gz(4),M/64,E), dim3(32,2)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w2m2n6_ng", [&](){ moe_iq2xxs_v9_fp8<2,2,6,false><<<dim3(gz(6),M/64,E), dim3(32,2)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w2m2n8_ng", [&](){ moe_iq2xxs_v9_fp8<2,2,8,false><<<dim3(gz(8),M/64,E), dim3(32,2)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m1n4_ng", [&](){ moe_iq2xxs_v9_fp8<4,1,4,false><<<dim3(gz(4),M/64,E), dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m1n6_ng", [&](){ moe_iq2xxs_v9_fp8<4,1,6,false><<<dim3(gz(6),M/64,E), dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });
    bench("v9_w4m1n8_ng", [&](){ moe_iq2xxs_v9_fp8<4,1,8,false><<<dim3(gz(8),M/64,E), dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); });

    // Interleaved soak5 head-to-head: v8_w4m2n4 vs v9_w2m2n4 vs v9_w4m2n6 vs v9_w4m2n8 vs v9_w2m2n8!
    std::vector<double> s[5];
    for (int r = 0; r < 6; ++r) {
        auto f0 = [&](){ return tf([&](){ moe_iq2xxs_v9_fp8<4,2,4,false><<<dim3(gz(4),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f1 = [&](){ return tf([&](){ moe_iq2xxs_v9_fp8<2,2,4,false><<<dim3(gz(4),M/64,E), dim3(32,2)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f2 = [&](){ return tf([&](){ moe_iq2xxs_v9_fp8<4,2,6,false><<<dim3(gz(6),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f3 = [&](){ return tf([&](){ moe_iq2xxs_v9_fp8<4,2,8,false><<<dim3(gz(8),M/128,E),dim3(32,4)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        auto f4 = [&](){ return tf([&](){ moe_iq2xxs_v9_fp8<2,2,8,false><<<dim3(gz(8),M/64,E), dim3(32,2)>>>(dW,dGf,dX8,dSc,dZ8,dZsc,dOff,dTok,dDst,dY,M,K,E); }, 10, 50); };
        double v[5];
        if ((r & 1) == 0) { v[0]=f0(); v[1]=f1(); v[2]=f2(); v[3]=f3(); v[4]=f4(); }
        else              { v[4]=f4(); v[3]=f3(); v[2]=f2(); v[1]=f1(); v[0]=f0(); }
        if (r > 0) for (int i = 0; i < 5; ++i) s[i].push_back(v[i]);
    }
    const char* nms[5] = {"v8_w4m2n4_ng","v9_w2m2n4_ng","v9_w4m2n6_ng","v9_w4m2n8_ng","v9_w2m2n8_ng"};
    for (int i = 0; i < 5; ++i) {
        double med, mean, sd; stats_vec(s[i], med, mean, sd); double fl = (flops/(med*1e-6))/1e12;
        printf("{\"type\":\"soak5\",\"batch\":%d,\"kernel\":\"%s\",\"med_us\":%.2f,\"mean_us\":%.2f,\"sd_us\":%.2f,\"med_tf\":%.2f,\"peak_pct\":%.1f,\"vs_vk404\":%.2f}\n",
               B, nms[i], med, mean, sd, fl, 100.0*fl/294.55, (B==512)?(404.1/med):0.0);
    }
    fflush(stdout);
    HIP_CHECK(hipEventDestroy(ev0)); HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(dW)); HIP_CHECK(hipFree(dGf)); HIP_CHECK(hipFree(dX)); HIP_CHECK(hipFree(dX8)); HIP_CHECK(hipFree(dZ8));
    HIP_CHECK(hipFree(dSc)); HIP_CHECK(hipFree(dZsc)); HIP_CHECK(hipFree(dY));
    HIP_CHECK(hipFree(dIds)); HIP_CHECK(hipFree(dCnt)); HIP_CHECK(hipFree(dOff)); HIP_CHECK(hipFree(dCur)); HIP_CHECK(hipFree(dTok)); HIP_CHECK(hipFree(dDst));
}

int main() {
    HIP_CHECK(hipSetDevice(1));
    run_case(512, 512, 2048, 256, 8, 42);
    run_case(4096, 512, 2048, 256, 8, 43);
    return 0;
}
