// Fused CUDA Forward + Exact Analytical Backward kernels for NeuroSleep
// Closed-Loop NTM Shift-Attention with Single Bookmark (v4, N_BM=1) and Dual Bookmark (v5, N_BM=2).
// Pure C ABI (extern "C") taking raw device pointers + cudaStream_t -> zero PyTorch C++ ABI coupling!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static constexpr int BLOCK_THREADS = 128;
static constexpr int NUM_WARPS = BLOCK_THREADS / 32;
static constexpr int MAX_T = 512;

__device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_fast(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem_warp) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem_warp[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) total += smem_warp[w];
        smem_warp[0] = total;
    }
    __syncthreads();
    return smem_warp[0];
}

template <int N_BM>
__global__ void shift_bookmark_fwd_kernel(
    const float* __restrict__ beta,         // (B, H, T, T)
    const float* __restrict__ ctrl_h,       // (B, T, H, N_CTRL)
    const float* __restrict__ v_ctrl,       // (B, H, T, READ_DIM)
    const float* __restrict__ allowed,      // (B, H, T, T)
    const int64_t* __restrict__ prefix_lens,// (B,)
    float* __restrict__ alphas,             // (B, H, T, T)
    float* __restrict__ m1_all,             // (B, H, T, T)
    float* __restrict__ m2_all,             // (B, H, T, T) or nullptr when N_BM==1
    float* __restrict__ g_all,              // (B, H, T, N_OPS)
    float* __restrict__ ctrl_all,           // (B, H, T, READ_DIM)
    float* __restrict__ sum_all,            // (B, H, T)
    int B, int H, int T
) {
    constexpr int N_OPS = 5 + N_BM;
    constexpr int READ_DIM = N_OPS + 1;
    constexpr int N_CTRL = N_OPS + 2 + N_BM;

    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int pfx = (int)prefix_lens[b];

    const float* beta_bh = beta + ((size_t)bh * T * T);
    const float* allow_bh = allowed + ((size_t)bh * T * T);
    const float* vctrl_bh = v_ctrl + ((size_t)bh * T * READ_DIM);
    float* alpha_bh = alphas + ((size_t)bh * T * T);
    float* m1_bh = m1_all + ((size_t)bh * T * T);
    float* m2_bh = (N_BM == 2) ? (m2_all + ((size_t)bh * T * T)) : nullptr;
    float* g_bh = g_all + ((size_t)bh * T * N_OPS);
    float* ct_bh = ctrl_all + ((size_t)bh * T * READ_DIM);
    float* sum_bh = sum_all + ((size_t)bh * T);

    __shared__ float s_alpha[MAX_T];
    __shared__ float s_m1[MAX_T];
    __shared__ float s_m2[(N_BM == 2) ? MAX_T : 1];
    __shared__ float s_alpha_new[MAX_T];
    __shared__ float s_warp[NUM_WARPS];
    __shared__ float s_red[READ_DIM][NUM_WARPS];
    __shared__ float s_g[N_OPS];
    __shared__ float s_gamma;
    __shared__ float s_w1;
    __shared__ float s_w2;

    // Copy prompt rows [0, min(pfx, T)) directly: alpha_t = m1_t = m2_t = beta_t
    int pfx_clamped = (pfx < T) ? pfx : T;
    for (int t = 0; t < pfx_clamped; ++t) {
        const float* brow = beta_bh + t * T;
        float* arow = alpha_bh + t * T;
        float* m1row = m1_bh + t * T;
        float* m2row = (N_BM == 2) ? (m2_bh + t * T) : nullptr;
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float v = brow[j];
            arow[j] = v;
            m1row[j] = v;
            if constexpr (N_BM == 2) m2row[j] = v;
        }
    }
    if (pfx >= T) return;

    // Initialize state before t = pfx: beta[pfx - 1] (or beta[0] if pfx == 0)
    int init_t = (pfx > 0) ? (pfx - 1) : 0;
    const float* init_row = beta_bh + init_t * T;
    for (int j = tid; j < T; j += BLOCK_THREADS) {
        float v = init_row[j];
        s_alpha[j] = v;
        s_m1[j] = v;
        if constexpr (N_BM == 2) s_m2[j] = v;
    }
    __syncthreads();

    int lane = tid & 31;
    int wid = tid >> 5;

    for (int t = pfx; t < T; ++t) {
        // 1. Closed-loop tape read: ctrl_read[c] = sum_j s_alpha[j] * v_ctrl[j, c]
        float acc[READ_DIM];
        #pragma unroll
        for (int c = 0; c < READ_DIM; ++c) acc[c] = 0.0f;
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float a = s_alpha[j];
            const float* vc = vctrl_bh + j * READ_DIM;
            #pragma unroll
            for (int c = 0; c < READ_DIM; ++c) {
                acc[c] += a * vc[c];
            }
        }
        #pragma unroll
        for (int c = 0; c < READ_DIM; ++c) {
            float v = warp_reduce_sum(acc[c]);
            if (lane == 0) s_red[c][wid] = v;
        }
        __syncthreads();

        // 2. Thread 0 computes gates, sharpening, save gates
        if (tid == 0) {
            const float* ch = ctrl_h + (((size_t)b * T + t) * H + h) * N_CTRL;
            float r_gate = sigmoidf_fast(ch[READ_DIM]);
            float ct[READ_DIM];
            #pragma unroll
            for (int c = 0; c < READ_DIM; ++c) {
                float cr = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) cr += s_red[c][w];
                ct[c] = ch[c] + r_gate * cr;
                ct_bh[t * READ_DIM + c] = ct[c];
            }
            float max_l = ct[0] * 2.0f;
            #pragma unroll
            for (int k = 1; k < N_OPS; ++k) {
                float lk = ct[k] * 2.0f;
                if (lk > max_l) max_l = lk;
            }
            float sum_e = 0.0f;
            float exps[N_OPS];
            #pragma unroll
            for (int k = 0; k < N_OPS; ++k) {
                exps[k] = expf(ct[k] * 2.0f - max_l);
                sum_e += exps[k];
            }
            float inv_e = 1.0f / sum_e;
            #pragma unroll
            for (int k = 0; k < N_OPS; ++k) {
                s_g[k] = exps[k] * inv_e;
                g_bh[t * N_OPS + k] = s_g[k];
            }
            float gam = 2.0f + softplusf_fast(ct[N_OPS]);
            s_gamma = (gam > 10.0f) ? 10.0f : gam;
            s_w1 = sigmoidf_fast(ch[READ_DIM + 1]);
            if constexpr (N_BM == 2) {
                s_w2 = sigmoidf_fast(ch[READ_DIM + 2]);
            }
        }
        __syncthreads();

        // 3. Blend + sharpen + mask + normalize
        float g0 = s_g[0], g1 = s_g[1], g2 = s_g[2], g3 = s_g[3], g4 = s_g[4], g5 = s_g[5];
        float g6 = (N_BM == 2) ? s_g[6] : 0.0f;
        float gam = s_gamma;
        int prev_idx = (t > 0) ? (t - 1) : 0;
        const float* brow = beta_bh + t * T;
        const float* alrow = allow_bh + t * T;

        float local_sum = 0.0f;
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float ap = s_alpha[j];
            float a_left;
            float a_right;
            if (T > 1) {
                a_left = (j == 0) ? (s_alpha[0] + s_alpha[1]) : ((j + 1 < T) ? s_alpha[j + 1] : 0.0f);
                a_right = (j == 0) ? 0.0f : s_alpha[j - 1];
            } else {
                a_left = ap;
                a_right = ap;
            }
            float b_val = g0 * brow[j] + g1 * a_left + g2 * ap + g3 * a_right
                        + ((j == prev_idx) ? g4 : 0.0f) + g5 * s_m1[j];
            if constexpr (N_BM == 2) {
                b_val += g6 * s_m2[j];
            }
            float bc = (b_val > 1e-7f) ? b_val : 1e-7f;
            float p = powf(bc, gam) * alrow[j];
            s_alpha_new[j] = p;
            local_sum += p;
        }
        float S = block_reduce_sum(local_sum, s_warp);
        if (tid == 0) sum_bh[t] = S;
        float inv_S = 1.0f / ((S > 1e-7f) ? S : 1e-7f);
        float w1 = s_w1;
        float w2 = (N_BM == 2) ? s_w2 : 0.0f;

        float* arow = alpha_bh + t * T;
        float* m1row = m1_bh + t * T;
        float* m2row = (N_BM == 2) ? (m2_bh + t * T) : nullptr;
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float a_new = s_alpha_new[j] * inv_S;
            float m1_new = w1 * a_new + (1.0f - w1) * s_m1[j];
            s_alpha[j] = a_new;
            s_m1[j] = m1_new;
            arow[j] = a_new;
            m1row[j] = m1_new;
            if constexpr (N_BM == 2) {
                float m2_new = w2 * a_new + (1.0f - w2) * s_m2[j];
                s_m2[j] = m2_new;
                m2row[j] = m2_new;
            }
        }
        __syncthreads();
    }
}

template <int N_BM>
__global__ void shift_bookmark_bwd_kernel(
    const float* __restrict__ d_alphas_in,  // (B, H, T, T)
    const float* __restrict__ beta,         // (B, H, T, T)
    const float* __restrict__ ctrl_h,       // (B, T, H, N_CTRL)
    const float* __restrict__ v_ctrl,       // (B, H, T, READ_DIM)
    const float* __restrict__ allowed,      // (B, H, T, T)
    const int64_t* __restrict__ prefix_lens,// (B,)
    const float* __restrict__ alphas,       // (B, H, T, T)
    const float* __restrict__ m1_all,       // (B, H, T, T)
    const float* __restrict__ m2_all,       // (B, H, T, T) or nullptr
    const float* __restrict__ g_all,        // (B, H, T, N_OPS)
    const float* __restrict__ ctrl_all,     // (B, H, T, READ_DIM)
    const float* __restrict__ sum_all,      // (B, H, T)
    float* __restrict__ d_beta,             // (B, H, T, T)
    float* __restrict__ d_ctrl_h,           // (B, T, H, N_CTRL)
    float* __restrict__ d_v_ctrl,           // (B, H, T, READ_DIM)
    int B, int H, int T
) {
    constexpr int N_OPS = 5 + N_BM;
    constexpr int READ_DIM = N_OPS + 1;
    constexpr int N_CTRL = N_OPS + 2 + N_BM;

    int bh = blockIdx.x;
    int b = bh / H;
    int h = bh % H;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int pfx = (int)prefix_lens[b];

    const float* da_in_bh = d_alphas_in + ((size_t)bh * T * T);
    const float* beta_bh = beta + ((size_t)bh * T * T);
    const float* allow_bh = allowed + ((size_t)bh * T * T);
    const float* vctrl_bh = v_ctrl + ((size_t)bh * T * READ_DIM);
    const float* alpha_bh = alphas + ((size_t)bh * T * T);
    const float* m1_bh = m1_all + ((size_t)bh * T * T);
    const float* m2_bh = (N_BM == 2) ? (m2_all + ((size_t)bh * T * T)) : nullptr;
    const float* g_bh = g_all + ((size_t)bh * T * N_OPS);
    const float* ct_bh = ctrl_all + ((size_t)bh * T * READ_DIM);
    const float* sum_bh = sum_all + ((size_t)bh * T);

    float* dbeta_bh = d_beta + ((size_t)bh * T * T);
    float* dvctrl_bh = d_v_ctrl + ((size_t)bh * T * READ_DIM);

    // Zero d_v_ctrl slice for this (b, h)
    for (int idx = tid; idx < T * READ_DIM; idx += BLOCK_THREADS) {
        dvctrl_bh[idx] = 0.0f;
    }

    __shared__ float s_da_next[MAX_T];
    __shared__ float s_dm1_next[MAX_T];
    __shared__ float s_dm2_next[(N_BM == 2) ? MAX_T : 1];
    __shared__ float s_db[MAX_T];
    __shared__ float s_warp[NUM_WARPS];
    // Reduction buffer for scalar sums: N_OPS (d_g) + 1 (d_gamma) + READ_DIM (ctrl_read) + N_BM (d_w)
    constexpr int N_SCAL = N_OPS + 1 + READ_DIM;
    __shared__ float s_scal[N_SCAL][NUM_WARPS];
    __shared__ float s_dread[READ_DIM];
    __shared__ float s_dot_da_a;
    __shared__ float s_dw1;
    __shared__ float s_dw2;

    for (int j = tid; j < T; j += BLOCK_THREADS) {
        s_da_next[j] = 0.0f;
        s_dm1_next[j] = 0.0f;
        if constexpr (N_BM == 2) s_dm2_next[j] = 0.0f;
    }
    __syncthreads();

    for (int t = T - 1; t >= 0; --t) {
        float* dch = d_ctrl_h + (((size_t)b * T + t) * H + h) * N_CTRL;
        if (t < pfx) {
            const float* darow = da_in_bh + t * T;
            float* dbrow = dbeta_bh + t * T;
            for (int j = tid; j < T; j += BLOCK_THREADS) {
                float grad = darow[j] + s_da_next[j] + s_dm1_next[j];
                if constexpr (N_BM == 2) grad += s_dm2_next[j];
                dbrow[j] = grad;
                s_da_next[j] = 0.0f;
                s_dm1_next[j] = 0.0f;
                if constexpr (N_BM == 2) s_dm2_next[j] = 0.0f;
            }
            if (tid < N_CTRL) dch[tid] = 0.0f;
            __syncthreads();
            continue;
        }

        // Answer token t >= pfx
        const float* ch = ctrl_h + (((size_t)b * T + t) * H + h) * N_CTRL;
        const float* a_cur = alpha_bh + t * T;
        const float* a_prev = (t > 0) ? (alpha_bh + (t - 1) * T) : beta_bh;
        const float* m1_prev = (t > 0) ? (m1_bh + (t - 1) * T) : beta_bh;
        const float* m2_prev = (N_BM == 2) ? ((t > 0) ? (m2_bh + (t - 1) * T) : beta_bh) : nullptr;
        const float* brow = beta_bh + t * T;
        const float* alrow = allow_bh + t * T;
        const float* darow = da_in_bh + t * T;
        const float* gt = g_bh + t * N_OPS;
        const float* ct = ct_bh + t * READ_DIM;
        float S = sum_bh[t];
        float inv_S = 1.0f / ((S > 1e-7f) ? S : 1e-7f);
        float w1 = sigmoidf_fast(ch[READ_DIM + 1]);
        float w2 = (N_BM == 2) ? sigmoidf_fast(ch[READ_DIM + 2]) : 0.0f;
        float raw_gam = 2.0f + softplusf_fast(ct[N_OPS]);
        float gam = (raw_gam > 10.0f) ? 10.0f : raw_gam;

        // Pass 1: compute d_w1, (d_w2), and dot(d_a, alpha_t)
        float loc_dw1 = 0.0f, loc_dw2 = 0.0f, loc_dot = 0.0f;
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float at = a_cur[j];
            float dm1 = s_dm1_next[j];
            loc_dw1 += dm1 * (at - m1_prev[j]);
            float da = darow[j] + s_da_next[j] + w1 * dm1;
            if constexpr (N_BM == 2) {
                float dm2 = s_dm2_next[j];
                loc_dw2 += dm2 * (at - m2_prev[j]);
                da += w2 * dm2;
            }
            loc_dot += da * at;
        }
        float dw1 = block_reduce_sum(loc_dw1, s_warp);
        if (tid == 0) s_dw1 = dw1;
        if constexpr (N_BM == 2) {
            float dw2 = block_reduce_sum(loc_dw2, s_warp);
            if (tid == 0) s_dw2 = dw2;
        }
        float dot_da_a = block_reduce_sum(loc_dot, s_warp);
        if (tid == 0) s_dot_da_a = dot_da_a;
        __syncthreads();

        // Pass 2: compute d_b[j], d_beta[t, j], accumulate d_g, d_gamma, ctrl_read
        float g0 = gt[0], g1 = gt[1], g2 = gt[2], g3 = gt[3], g4 = gt[4], g5 = gt[5];
        float g6 = (N_BM == 2) ? gt[6] : 0.0f;
        int prev_idx = (t > 0) ? (t - 1) : 0;
        float* dbrow = dbeta_bh + t * T;
        float scal_acc[N_SCAL];
        #pragma unroll
        for (int s = 0; s < N_SCAL; ++s) scal_acc[s] = 0.0f;
        bool s_active = (S > 1e-7f);

        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float dm1 = s_dm1_next[j];
            float da = darow[j] + s_da_next[j] + w1 * dm1;
            if constexpr (N_BM == 2) da += w2 * s_dm2_next[j];
            float dp = s_active ? ((da - s_dot_da_a) * inv_S) : (da * inv_S);

            float ap = a_prev[j];
            float a_left, a_right;
            if (T > 1) {
                a_left = (j == 0) ? (a_prev[0] + a_prev[1]) : ((j + 1 < T) ? a_prev[j + 1] : 0.0f);
                a_right = (j == 0) ? 0.0f : a_prev[j - 1];
            } else {
                a_left = ap;
                a_right = ap;
            }
            float m1p = m1_prev[j];
            float m2p = (N_BM == 2) ? m2_prev[j] : 0.0f;
            float bv = brow[j];
            float b_val = g0 * bv + g1 * a_left + g2 * ap + g3 * a_right
                        + ((j == prev_idx) ? g4 : 0.0f) + g5 * m1p;
            if constexpr (N_BM == 2) b_val += g6 * m2p;

            float bc = (b_val > 1e-7f) ? b_val : 1e-7f;
            float al = alrow[j];
            float p_pow_m1 = powf(bc, gam - 1.0f);
            float p_val = p_pow_m1 * bc * al;
            float d_bc = dp * al * gam * p_pow_m1;
            float dbj = (b_val > 1e-7f) ? d_bc : 0.0f;

            s_db[j] = dbj;
            dbrow[j] = dbj * g0;
            // d_g[0..N_OPS-1]
            scal_acc[0] += dbj * bv;
            scal_acc[1] += dbj * a_left;
            scal_acc[2] += dbj * ap;
            scal_acc[3] += dbj * a_right;
            if (j == prev_idx) scal_acc[4] += dbj;
            scal_acc[5] += dbj * m1p;
            if constexpr (N_BM == 2) scal_acc[6] += dbj * m2p;
            // d_gamma
            scal_acc[N_OPS] += dp * p_val * logf(bc);
            // ctrl_read[c] = sum_j a_prev[j] * v_ctrl[j, c]
            const float* vc = vctrl_bh + j * READ_DIM;
            #pragma unroll
            for (int c = 0; c < READ_DIM; ++c) {
                scal_acc[N_OPS + 1 + c] += ap * vc[c];
            }
        }
        #pragma unroll
        for (int s = 0; s < N_SCAL; ++s) {
            float v = warp_reduce_sum(scal_acc[s]);
            if (lane == 0) s_scal[s][wid] = v;
        }
        __syncthreads();

        // Thread 0 computes d_ctrl_h[t, :] and s_dread[0..READ_DIM-1]
        if (tid == 0) {
            float dg[N_OPS];
            float dot_dg = 0.0f;
            #pragma unroll
            for (int k = 0; k < N_OPS; ++k) {
                float v = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) v += s_scal[k][w];
                dg[k] = v;
                dot_dg += v * gt[k];
            }
            float dgam = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) dgam += s_scal[N_OPS][w];

            float dct[READ_DIM];
            #pragma unroll
            for (int k = 0; k < N_OPS; ++k) {
                dct[k] = 2.0f * gt[k] * (dg[k] - dot_dg);
            }
            dct[N_OPS] = (raw_gam < 10.0f) ? (dgam * sigmoidf_fast(ct[N_OPS])) : 0.0f;

            float r_gate = sigmoidf_fast(ch[READ_DIM]);
            float d_rg = 0.0f;
            #pragma unroll
            for (int c = 0; c < READ_DIM; ++c) {
                float cr = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) cr += s_scal[N_OPS + 1 + c][w];
                dch[c] = dct[c];
                d_rg += dct[c] * cr;
                s_dread[c] = r_gate * dct[c];
            }
            dch[READ_DIM] = d_rg * r_gate * (1.0f - r_gate);
            dch[READ_DIM + 1] = s_dw1 * w1 * (1.0f - w1);
            if constexpr (N_BM == 2) {
                dch[READ_DIM + 2] = s_dw2 * w2 * (1.0f - w2);
            }
        }
        __syncthreads();

        // Pass 3: update s_da_next, s_dm1_next, (s_dm2_next), and accumulate d_v_ctrl
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float dbj = s_db[j];
            float d_left_adj = (T > 1) ? ((j == 0) ? s_db[0] : s_db[j - 1]) : s_db[0];
            float d_right_adj = (T > 1) ? ((j + 1 < T) ? s_db[j + 1] : 0.0f) : s_db[0];
            float da_prev = g2 * dbj + g1 * d_left_adj + g3 * d_right_adj;

            float ap = a_prev[j];
            const float* vc = vctrl_bh + j * READ_DIM;
            float* dvc = dvctrl_bh + j * READ_DIM;
            #pragma unroll
            for (int c = 0; c < READ_DIM; ++c) {
                float dr = s_dread[c];
                da_prev += dr * vc[c];
                dvc[c] += ap * dr;
            }
            s_da_next[j] = da_prev;
            s_dm1_next[j] = (1.0f - w1) * s_dm1_next[j] + g5 * dbj;
            if constexpr (N_BM == 2) {
                s_dm2_next[j] = (1.0f - w2) * s_dm2_next[j] + g6 * dbj;
            }
        }
        __syncthreads();
    }

    // Edge case pfx == 0: initial state alpha_prev = m1_prev = m2_prev = beta[0]
    if (pfx == 0) {
        float* dbrow0 = dbeta_bh;
        for (int j = tid; j < T; j += BLOCK_THREADS) {
            float extra = s_da_next[j] + s_dm1_next[j];
            if constexpr (N_BM == 2) extra += s_dm2_next[j];
            dbrow0[j] += extra;
        }
    }
}

extern "C" {

__declspec(dllexport) int shift_bookmark_fwd_cuda(
    const float* beta, const float* ctrl_h, const float* v_ctrl,
    const float* allowed, const int64_t* prefix_lens,
    float* alphas, float* m1_all, float* m2_all,
    float* g_all, float* ctrl_all, float* sum_all,
    int B, int H, int T, int n_bm, void* stream_ptr
) {
    if (T > MAX_T || (n_bm != 1 && n_bm != 2)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(B * H);
    dim3 block(BLOCK_THREADS);
    if (n_bm == 1) {
        shift_bookmark_fwd_kernel<1><<<grid, block, 0, stream>>>(
            beta, ctrl_h, v_ctrl, allowed, prefix_lens,
            alphas, m1_all, nullptr, g_all, ctrl_all, sum_all, B, H, T
        );
    } else {
        shift_bookmark_fwd_kernel<2><<<grid, block, 0, stream>>>(
            beta, ctrl_h, v_ctrl, allowed, prefix_lens,
            alphas, m1_all, m2_all, g_all, ctrl_all, sum_all, B, H, T
        );
    }
    return (int)cudaGetLastError();
}

__declspec(dllexport) int shift_bookmark_bwd_cuda(
    const float* d_alphas_in, const float* beta, const float* ctrl_h,
    const float* v_ctrl, const float* allowed, const int64_t* prefix_lens,
    const float* alphas, const float* m1_all, const float* m2_all,
    const float* g_all, const float* ctrl_all, const float* sum_all,
    float* d_beta, float* d_ctrl_h, float* d_v_ctrl,
    int B, int H, int T, int n_bm, void* stream_ptr
) {
    if (T > MAX_T || (n_bm != 1 && n_bm != 2)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(B * H);
    dim3 block(BLOCK_THREADS);
    if (n_bm == 1) {
        shift_bookmark_bwd_kernel<1><<<grid, block, 0, stream>>>(
            d_alphas_in, beta, ctrl_h, v_ctrl, allowed, prefix_lens,
            alphas, m1_all, nullptr, g_all, ctrl_all, sum_all,
            d_beta, d_ctrl_h, d_v_ctrl, B, H, T
        );
    } else {
        shift_bookmark_bwd_kernel<2><<<grid, block, 0, stream>>>(
            d_alphas_in, beta, ctrl_h, v_ctrl, allowed, prefix_lens,
            alphas, m1_all, m2_all, g_all, ctrl_all, sum_all,
            d_beta, d_ctrl_h, d_v_ctrl, B, H, T
        );
    }
    return (int)cudaGetLastError();
}

}  // extern "C"
