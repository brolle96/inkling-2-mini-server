#include "common.cuh"
#include "dsv4-hc.cuh"
#include "ggml-impl.h"

#include <cstdlib>


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}

// ---------------------------------------------------------------------------------------------------------------------
// GGML_CUDA_QWEN4_HC_FUSE=1 - the hyper-connection mix of qwen4exp for one-token calls with fewer launches. A small step
// costs a launch whatever it computes, so the matvecs here also do the steps around them, on float activations (no
// q8_1 copy of the input is needed):
//   1. MUL_MAT(down, q8_0) -> SCALE -> SILU                      : one kernel, one block per row
//   2. MUL_MAT(up, q8_0) -> [reshapes] -> DSV4_HC_PRE (gated)    : one kernel, one thread per output element
//   3. MUL_MAT(inject, f32) -> SCALE -> SIGMOID -> SCALE [-> DSV4_HC_POST without comb] : one block for all of it
// Off when unset; every pattern is checked node by node and falls back to the separate ops when it does not match.

static bool ggml_cuda_qwen4_hc_fuse_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_QWEN4_HC_FUSE");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

#define Q4HC_DOWN_THREADS 256

// dst[row] = silu(scale * dot(W[row, :], x)); W is q8_0 with k_blocks blocks per row, x is float
static __global__ void q4hc_down_silu_q8_0(const block_q8_0 * w, const float * x, float * dst, int k_blocks, float scale) {
    const int row = blockIdx.x;
    const block_q8_0 * wr = w + (size_t) row * k_blocks;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < k_blocks; b += Q4HC_DOWN_THREADS) {
        const block_q8_0 * blk = wr + b;
        const float      * xb  = x + (size_t) b * QK8_0;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < QK8_0; ++i) {
            s += (float) blk->qs[i] * xb[i];
        }
        const float d = blk->d;
        sum += s * d;
    }

    __shared__ float sh[Q4HC_DOWN_THREADS];
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int n = Q4HC_DOWN_THREADS / 2; n > 0; n >>= 1) {
        if (threadIdx.x < n) {
            sh[threadIdx.x] += sh[threadIdx.x + n];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float v = scale * sh[0];
        dst[row] = v / (1.0f + expf(-v));
    }
}

// dst[j] = scale * sum_c xn[c*n_embd + j] * sigmoid(dot(W[c*n_embd + j, :], lo)); W is q8_0 with k_blocks blocks per row
static __global__ void q4hc_gate_pre_q8_0(const block_q8_0 * w, const float * lo, const float * xn, float * dst,
        int k_blocks, int n_embd, int hc, float scale) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) {
        return;
    }
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const block_q8_0 * wr = w + (size_t) (c * n_embd + j) * k_blocks;
        float g = 0.0f;
        for (int b = 0; b < k_blocks; ++b) {
            const float * lb = lo + b * QK8_0;
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < QK8_0; ++i) {
                s += (float) wr[b].qs[i] * lb[i];
            }
            const float d = wr[b].d;
            g += s * d;
        }
        acc += xn[c * n_embd + j] / (1.0f + expf(-g));
    }
    dst[j] = scale * acc;
}

#define Q4HC_POST_THREADS 1024

// one block: p[c] = dot(W[c, :], xn) for the hc rows of the float inject matrix, w[c] = gout * sigmoid(gin * p[c]);
// then either w_out[c] = w[c] (do_post false) or dst[c*n_embd + i] = x[i] * w[c] + residual[c*n_embd + i]
static __global__ void q4hc_inject_post_f32(const float * winj, const float * xn, const float * x, const float * residual,
        float * dst, float * w_out, int hc_dim, int n_embd, float gin, float gout, bool do_post) {
    __shared__ float sh[DSV4_HC][Q4HC_POST_THREADS];

    float p[DSV4_HC] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = threadIdx.x; k < hc_dim; k += Q4HC_POST_THREADS) {
        const float xv = xn[k];
#pragma unroll
        for (int c = 0; c < DSV4_HC; ++c) {
            p[c] += winj[(size_t) c * hc_dim + k] * xv;
        }
    }
#pragma unroll
    for (int c = 0; c < DSV4_HC; ++c) {
        sh[c][threadIdx.x] = p[c];
    }
    __syncthreads();
    for (int n = Q4HC_POST_THREADS / 2; n > 0; n >>= 1) {
        if (threadIdx.x < n) {
#pragma unroll
            for (int c = 0; c < DSV4_HC; ++c) {
                sh[c][threadIdx.x] += sh[c][threadIdx.x + n];
            }
        }
        __syncthreads();
    }

    float wgt[DSV4_HC];
#pragma unroll
    for (int c = 0; c < DSV4_HC; ++c) {
        wgt[c] = gout * (1.0f / (1.0f + expf(-(gin * sh[c][0]))));
    }

    if (!do_post) {
        if (threadIdx.x < DSV4_HC) {
            w_out[threadIdx.x] = wgt[threadIdx.x];
        }
        return;
    }
    for (int k = threadIdx.x; k < n_embd * DSV4_HC; k += Q4HC_POST_THREADS) {
        const int i0 = k % n_embd;
        const int c  = k / n_embd;
        dst[k] = x[i0] * wgt[c] + residual[k];
    }
}

static bool q4hc_is_f32_vec(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

// one column: ne[1..3] == 1
static bool q4hc_one_col(const ggml_tensor * t) {
    return t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
}

int ggml_cuda_try_qwen4_hc(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_qwen4_hc_fuse_on()) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * W = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (W == nullptr || x == nullptr || !q4hc_is_f32_vec(x) || !q4hc_one_col(x) || !q4hc_one_col(mm) ||
            W->ne[2] != 1 || W->ne[3] != 1 || !ggml_is_contiguous(W) || !ggml_is_contiguous(mm) || W->ne[0] != x->ne[0]) {
        return 0;
    }
    const int64_t K = W->ne[0];
    const int64_t R = W->ne[1];
    const cudaStream_t stream = ctx.stream();

    if (W->type == GGML_TYPE_Q8_0 && K % QK8_0 == 0) {
        // 1. down -> SCALE -> SILU
        static const enum ggml_op ops_down[3] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
        if (i + 2 < cgraph->n_nodes && K >= 1024 && R <= 4096 && ggml_can_fuse(cgraph, i, ops_down, 3)) {
            const ggml_tensor * sc   = cgraph->nodes[i + 1];
            ggml_tensor       * silu = cgraph->nodes[i + 2];
            if (ggml_get_unary_op(silu) == GGML_UNARY_OP_SILU && sc->src[0] == mm && silu->src[0] == sc &&
                    ggml_get_op_params_f32(sc, 1) == 0.0f && q4hc_is_f32_vec(silu) && q4hc_one_col(silu) && silu->ne[0] == R) {
                const dim3 block_dims(Q4HC_DOWN_THREADS, 1, 1);
                const dim3 grid_dims((unsigned int) R, 1, 1);
                const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
                ggml_cuda_kernel_launch(q4hc_down_silu_q8_0, lp,
                        (const block_q8_0 *) W->data, (const float *) x->data, (float *) silu->data,
                        (int) (K / QK8_0), ggml_get_op_params_f32(sc, 0));
                return 2;
            }
        }

        // 2. up -> [RESHAPE / VIEW] -> DSV4_HC_PRE (gated)
        if (K <= 1024) {
            int j = i + 1;
            const ggml_tensor * gate_view = nullptr;
            while (j < cgraph->n_nodes && j <= i + 4 && (cgraph->nodes[j]->op == GGML_OP_RESHAPE || cgraph->nodes[j]->op == GGML_OP_VIEW)) {
                if (cgraph->nodes[j]->src[0] == mm || cgraph->nodes[j]->view_src == mm) {
                    gate_view = cgraph->nodes[j];
                }
                j++;
            }
            if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE) {
                ggml_tensor       * pre = cgraph->nodes[j];
                const ggml_tensor * xn3 = pre->src[0];
                const ggml_tensor * g3  = pre->src[1];
                const bool gate_ok = g3 == mm || (gate_view != nullptr && g3 == gate_view);
                // the gate is read by the pre op only: one use of the matvec (its view, or the pre op itself)
                const int mm_uses = ggml_node_get_use_count(cgraph, i);
                if (gate_ok && mm_uses == 1 && ggml_get_op_params_i32(pre, 1) != 0 && q4hc_is_f32_vec(xn3) && q4hc_is_f32_vec(pre) &&
                        xn3->ne[1] == DSV4_HC && xn3->ne[2] == 1 && xn3->ne[3] == 1 && xn3->ne[0] * DSV4_HC == R &&
                        pre->ne[0] == xn3->ne[0] && q4hc_one_col(pre) && (g3 == mm || ggml_node_get_use_count(cgraph, (int) (j - 1)) >= 0)) {
                    const int n_embd = (int) xn3->ne[0];
                    const int block_size = 256;
                    const dim3 block_dims(block_size, 1, 1);
                    const dim3 grid_dims((n_embd + block_size - 1) / block_size, 1, 1);
                    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
                    ggml_cuda_kernel_launch(q4hc_gate_pre_q8_0, lp,
                            (const block_q8_0 *) W->data, (const float *) x->data, (const float *) xn3->data, (float *) pre->data,
                            (int) (K / QK8_0), n_embd, DSV4_HC, ggml_get_op_params_f32(pre, 0));
                    return j - i;
                }
            }
        }
        return 0;
    }

    // 3. inject (float, hc rows) -> SCALE -> SIGMOID -> SCALE [-> DSV4_HC_POST]
    if (W->type == GGML_TYPE_F32 && R == DSV4_HC && K <= 65536 && i + 3 < cgraph->n_nodes) {
        static const enum ggml_op ops_w[4] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };
        const ggml_tensor * s_in  = cgraph->nodes[i + 1];
        const ggml_tensor * sig   = cgraph->nodes[i + 2];
        ggml_tensor       * s_out = cgraph->nodes[i + 3];
        if (s_in->op != GGML_OP_SCALE || sig->op != GGML_OP_UNARY || s_out->op != GGML_OP_SCALE ||
                s_in->src[0] != mm || sig->src[0] != s_in || s_out->src[0] != sig ||
                ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
                ggml_get_op_params_f32(s_in, 1) != 0.0f || ggml_get_op_params_f32(s_out, 1) != 0.0f ||
                !q4hc_is_f32_vec(s_out) || s_out->ne[0] != DSV4_HC || !q4hc_one_col(s_out)) {
            return 0;
        }
        const float gin  = ggml_get_op_params_f32(s_in, 0);
        const float gout = ggml_get_op_params_f32(s_out, 0);
        const dim3 block_dims(Q4HC_POST_THREADS, 1, 1);
        const dim3 grid_dims(1, 1, 1);
        const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

        // with the combine: the whole chain has one reader each and the post op has no comb
        static const enum ggml_op ops_post[5] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
        if (i + 4 < cgraph->n_nodes && ggml_can_fuse(cgraph, i, ops_post, 5)) {
            ggml_tensor       * post = cgraph->nodes[i + 4];
            const ggml_tensor * bx   = post->src[0];
            const ggml_tensor * res  = post->src[1];
            if (post->src[2] == s_out && post->src[3] == nullptr && q4hc_is_f32_vec(bx) && q4hc_is_f32_vec(res) && q4hc_is_f32_vec(post) &&
                    q4hc_one_col(bx) && res->ne[1] == DSV4_HC && res->ne[2] == 1 && res->ne[3] == 1 && res->ne[0] == bx->ne[0] &&
                    post->ne[0] == bx->ne[0] && post->ne[1] == DSV4_HC && post->ne[2] == 1 && post->ne[3] == 1) {
                ggml_cuda_kernel_launch(q4hc_inject_post_f32, lp,
                        (const float *) W->data, (const float *) x->data, (const float *) bx->data, (const float *) res->data,
                        (float *) post->data, (float *) nullptr, (int) K, (int) bx->ne[0], gin, gout, true);
                return 4;
            }
        }
        // the weights only (they have more than one reader): the matvec, the scales and the sigmoid as one launch
        if (ggml_node_get_use_count(cgraph, i) == 1 && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
                ggml_node_get_use_count(cgraph, i + 2) == 1) {
            (void) ops_w;
            ggml_cuda_kernel_launch(q4hc_inject_post_f32, lp,
                    (const float *) W->data, (const float *) x->data, (const float *) nullptr, (const float *) nullptr,
                    (float *) nullptr, (float *) s_out->data, (int) K, 0, gin, gout, false);
            return 3;
        }
    }
    return 0;
}
