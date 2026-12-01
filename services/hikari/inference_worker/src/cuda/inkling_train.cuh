#pragma once

// Pure CUDA C++20 training kernels for Inkling 2 Mini (zero PyTorch/LibTorch):
//   - Dense non-expert LoRA backward (`dB`, `dA`, `dx`, accumulating `+=` across
//     3x loop passes on blk.6..17 and propagating `dx` through frozen cognitive LoRA)
//   - GPU-resident Shared Residual FFN ("129th Expert") backward with exact SiLU
//     gating derivative (`dW_down`, `dW_gate`, `dW_up`, `dx`, accumulating `+=`)
//   - Masked assistant-only advantage-weighted cross-entropy + optional `scale=0`
//     reference KL anchor loss & `d_logits`
//   - Fused FP32 decoupled AdamW update and 3x loop gradient scaling/clipping

namespace inkling_train_cuda {

// dB[o, r] += eff_scale * sum_row dy[row, o] * mid[row, r]
// Grid: dim3(out_dim, (rank + 31) / 32), Block: 32 threads (1 thread per (o, r)).
__global__ void inkling_train_lora_bwd_b_kernel(
    const float* __restrict__ dy,   // [rows, out_dim]
    const float* __restrict__ mid,  // [rows, rank]
    float* __restrict__ grad_b,     // [out_dim, rank]
    unsigned rows,
    unsigned out_dim,
    unsigned rank,
    float eff_scale
) {
    const unsigned o = blockIdx.x;
    const unsigned r = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= out_dim || r >= rank)
        return;
    float acc = 0.0f;
    for (unsigned row = 0; row < rows; ++row)
        acc = fmaf(
            dy[std::size_t(row) * out_dim + o], mid[std::size_t(row) * rank + r], acc
        );
    grad_b[std::size_t(o) * rank + r] += eff_scale * acc;
}

// Stage 1: dmid[row, r] = eff_scale * sum_o B[o, r] * dy[row, o]
// Grid: dim3((rank + 3) / 4, rows), Block: 128 threads (4 warps = 4 rank indices).
__global__ void inkling_train_lora_dmid_kernel(
    const float* __restrict__ b_w,  // [out_dim, rank]
    const float* __restrict__ dy,   // [rows, out_dim]
    float* __restrict__ dmid,       // [rows, rank]
    unsigned rows,
    unsigned out_dim,
    unsigned rank,
    float eff_scale
) {
    const unsigned row = blockIdx.y;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned r = blockIdx.x * 4u + warp;
    if (row >= rows || r >= rank)
        return;
    const float* dyrow = dy + std::size_t(row) * out_dim;
    float acc = 0.0f;
    for (unsigned o = lane; o < out_dim; o += 32u)
        acc = fmaf(b_w[std::size_t(o) * rank + r], dyrow[o], acc);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0u)
        dmid[std::size_t(row) * rank + r] = eff_scale * acc;
}

// Stage 2: dA[r, i] += sum_row dmid[row, r] * x[row, i]
// Grid: dim3((in_dim + 127) / 128, rank), Block: 128 threads.
__global__ void inkling_train_lora_bwd_a_kernel(
    const float* __restrict__ dmid,  // [rows, rank]
    const float* __restrict__ x,     // [rows, in_dim]
    float* __restrict__ grad_a,      // [rank, in_dim]
    unsigned rows,
    unsigned in_dim,
    unsigned rank
) {
    const unsigned r = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rank || i >= in_dim)
        return;
    float acc = 0.0f;
    for (unsigned row = 0; row < rows; ++row)
        acc = fmaf(
            dmid[std::size_t(row) * rank + r], x[std::size_t(row) * in_dim + i], acc
        );
    grad_a[std::size_t(r) * in_dim + i] += acc;
}

// Stage 3: dx[row, i] += sum_r A[r, i] * dmid[row, r]
// Grid: dim3((in_dim + 127) / 128, rows), Block: 128 threads.
__global__ void inkling_train_lora_bwd_x_kernel(
    const float* __restrict__ a_w,   // [rank, in_dim]
    const float* __restrict__ dmid,  // [rows, rank]
    float* __restrict__ dx,          // [rows, in_dim]
    unsigned rows,
    unsigned in_dim,
    unsigned rank
) {
    const unsigned row = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || i >= in_dim)
        return;
    const float* mrow = dmid + std::size_t(row) * rank;
    float acc = 0.0f;
    for (unsigned r = 0; r < rank; ++r)
        acc = fmaf(a_w[std::size_t(r) * in_dim + i], mrow[r], acc);
    dx[std::size_t(row) * in_dim + i] += acc;
}

// Shared Residual FFN backward stage 1:
//   dW_down[o, h] += ffn_scale * sum_row dy[row, o] * act_mid[row, h]
// Grid: dim3(embd_dim, (hidden_dim + 31) / 32), Block: 32 threads.
__global__ void inkling_train_res_ffn_bwd_down_kernel(
    const float* __restrict__ dy,       // [rows, embd_dim]
    const float* __restrict__ act_mid,  // [rows, hidden_dim]
    float* __restrict__ grad_w_down,    // [embd_dim, hidden_dim]
    unsigned rows,
    unsigned embd_dim,
    unsigned hidden_dim,
    float ffn_scale
) {
    const unsigned o = blockIdx.x;
    const unsigned h = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= embd_dim || h >= hidden_dim)
        return;
    float acc = 0.0f;
    for (unsigned row = 0; row < rows; ++row)
        acc = fmaf(
            dy[std::size_t(row) * embd_dim + o],
            act_mid[std::size_t(row) * hidden_dim + h],
            acc
        );
    grad_w_down[std::size_t(o) * hidden_dim + h] += ffn_scale * acc;
}

// Shared Residual FFN backward stage 2: compute exact (dg, du) per (row, h)
//   dact = ffn_scale * sum_o W_down[o, h] * dy[row, o]
//   dg = dact * u * sig(g) * (1 + g * (1 - sig(g)))
//   du = dact * (g * sig(g))
// Grid: dim3((hidden_dim + 3) / 4, rows), Block: 128 threads (4 warps).
__global__ void inkling_train_res_ffn_dgate_dup_kernel(
    const float* __restrict__ w_down,    // [embd_dim, hidden_dim]
    const float* __restrict__ dy,        // [rows, embd_dim]
    const float* __restrict__ gate_pre,  // [rows, hidden_dim]
    const float* __restrict__ up_pre,    // [rows, hidden_dim]
    float* __restrict__ d_gate,          // [rows, hidden_dim]
    float* __restrict__ d_up,            // [rows, hidden_dim]
    unsigned rows,
    unsigned embd_dim,
    unsigned hidden_dim,
    float ffn_scale
) {
    const unsigned row = blockIdx.y;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned h = blockIdx.x * 4u + warp;
    if (row >= rows || h >= hidden_dim)
        return;
    const float* dyrow = dy + std::size_t(row) * embd_dim;
    float dact = 0.0f;
    for (unsigned o = lane; o < embd_dim; o += 32u)
        dact = fmaf(w_down[std::size_t(o) * hidden_dim + h], dyrow[o], dact);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        dact += __shfl_down_sync(0xffffffffu, dact, off);
    if (lane == 0u) {
        dact *= ffn_scale;
        const std::size_t idx = std::size_t(row) * hidden_dim + h;
        const float g = gate_pre[idx];
        const float u = up_pre[idx];
        const float sig = 1.0f / (1.0f + expf(-g));
        const float silu = g * sig;
        const float dsilu = sig * (1.0f + g * (1.0f - sig));
        d_gate[idx] = dact * u * dsilu;
        d_up[idx] = dact * silu;
    }
}

// Shared Residual FFN backward stage 3:
//   dW_gate[h, i] += sum_row d_gate[row, h] * x[row, i]
//   dW_up[h, i]   += sum_row d_up[row, h] * x[row, i]
// Grid: dim3((embd_dim + 127) / 128, hidden_dim), Block: 128 threads.
__global__ void inkling_train_res_ffn_bwd_gate_up_kernel(
    const float* __restrict__ d_gate,  // [rows, hidden_dim]
    const float* __restrict__ d_up,    // [rows, hidden_dim]
    const float* __restrict__ x,       // [rows, embd_dim]
    float* __restrict__ grad_w_gate,   // [hidden_dim, embd_dim]
    float* __restrict__ grad_w_up,     // [hidden_dim, embd_dim]
    unsigned rows,
    unsigned embd_dim,
    unsigned hidden_dim
) {
    const unsigned h = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hidden_dim || i >= embd_dim)
        return;
    float ag = 0.0f;
    float au = 0.0f;
    for (unsigned row = 0; row < rows; ++row) {
        const float xv = x[std::size_t(row) * embd_dim + i];
        ag = fmaf(d_gate[std::size_t(row) * hidden_dim + h], xv, ag);
        au = fmaf(d_up[std::size_t(row) * hidden_dim + h], xv, au);
    }
    grad_w_gate[std::size_t(h) * embd_dim + i] += ag;
    grad_w_up[std::size_t(h) * embd_dim + i] += au;
}

// Shared Residual FFN backward stage 4:
//   dx[row, i] += sum_h (W_gate[h, i] * d_gate[row, h] + W_up[h, i] * d_up[row, h])
// Grid: dim3((embd_dim + 127) / 128, rows), Block: 128 threads.
__global__ void inkling_train_res_ffn_bwd_x_kernel(
    const float* __restrict__ w_gate,  // [hidden_dim, embd_dim]
    const float* __restrict__ w_up,    // [hidden_dim, embd_dim]
    const float* __restrict__ d_gate,  // [rows, hidden_dim]
    const float* __restrict__ d_up,    // [rows, hidden_dim]
    float* __restrict__ dx,            // [rows, embd_dim]
    unsigned rows,
    unsigned embd_dim,
    unsigned hidden_dim
) {
    const unsigned row = blockIdx.y;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || i >= embd_dim)
        return;
    const float* dgr = d_gate + std::size_t(row) * hidden_dim;
    const float* dur = d_up + std::size_t(row) * hidden_dim;
    float acc = 0.0f;
    for (unsigned h = 0; h < hidden_dim; ++h) {
        const std::size_t off = std::size_t(h) * embd_dim + i;
        acc = fmaf(w_gate[off], dgr[h], acc);
        acc = fmaf(w_up[off], dur[h], acc);
    }
    dx[std::size_t(row) * embd_dim + i] += acc;
}

// Masked assistant-only advantage-weighted cross-entropy + optional KL anchor
// against `scale=0` reference log-probs. One block (256 threads) per token row.
__global__ void inkling_train_weighted_ce_kernel(
    const float* __restrict__ logits,         // [seq_len, vocab]
    const unsigned* __restrict__ targets,     // [seq_len]
    const unsigned char* __restrict__ mask,   // [seq_len]
    const float* __restrict__ ref_log_probs,  // optional [seq_len]
    float* __restrict__ d_logits,             // [seq_len, vocab]
    float* __restrict__ row_losses,           // [seq_len]
    unsigned vocab_size,
    float w_ce,  // advantage_weight / active_assistant_tokens
    float w_kl   // kl_beta / active_assistant_tokens (0 if unused)
) {
    __shared__ float s_red[8];
    const unsigned row = blockIdx.x;
    const unsigned t = threadIdx.x;
    const unsigned warp = t >> 5;
    const unsigned lane = t & 31u;

    const float* lrow = logits + std::size_t(row) * vocab_size;
    float* drow = d_logits + std::size_t(row) * vocab_size;
    if (mask[row] == 0u) {
        for (unsigned v = t; v < vocab_size; v += blockDim.x)
            drow[v] = 0.0f;
        if (t == 0u)
            row_losses[row] = 0.0f;
        return;
    }

    float local_max = -3.402823466e+38f;
    for (unsigned v = t; v < vocab_size; v += blockDim.x)
        local_max = fmaxf(local_max, lrow[v]);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    if (lane == 0u)
        s_red[warp] = local_max;
    __syncthreads();
    if (t == 0u) {
        float m = s_red[0];
        for (unsigned w = 1; w < 8u; ++w)
            m = fmaxf(m, s_red[w]);
        s_red[0] = m;
    }
    __syncthreads();
    const float max_v = s_red[0];

    float local_sum = 0.0f;
    for (unsigned v = t; v < vocab_size; v += blockDim.x)
        local_sum += expf(lrow[v] - max_v);
#pragma unroll
    for (unsigned off = 16; off; off >>= 1)
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    if (lane == 0u)
        s_red[warp] = local_sum;
    __syncthreads();
    if (t == 0u) {
        float s = 0.0f;
        for (unsigned w = 0; w < 8u; ++w)
            s += s_red[w];
        s_red[0] = s;
    }
    __syncthreads();
    const float sum_exp = s_red[0];
    const float inv_sum = 1.0f / sum_exp;
    const unsigned tgt = targets[row];
    const float log_p_y = lrow[tgt] - (max_v + logf(sum_exp));
    float grad_coeff = w_ce;
    float loss = -w_ce * log_p_y;
    if (ref_log_probs && w_kl > 0.0f) {
        const float diff = log_p_y - ref_log_probs[row];
        loss += 0.5f * w_kl * diff * diff;
        grad_coeff -= w_kl * diff;
    }
    if (t == 0u)
        row_losses[row] = loss;
    for (unsigned v = t; v < vocab_size; v += blockDim.x) {
        const float p = expf(lrow[v] - max_v) * inv_sum;
        const float ind = (v == tgt) ? 1.0f : 0.0f;
        drow[v] = grad_coeff * (p - ind);
    }
}

// Scales gradients in-place for 3x loop residual stabilization / L2 clipping.
__global__ void
inkling_train_scale_grad_kernel(float* __restrict__ grad, unsigned n, float factor) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        grad[i] *= factor;
}

// Fused decoupled FP32 AdamW optimizer step.
__global__ void inkling_train_adamw_kernel(
    float* __restrict__ weight,
    const float* __restrict__ grad,
    float* __restrict__ m,
    float* __restrict__ v,
    unsigned n,
    float lr,
    float weight_decay,
    float beta1,
    float beta2,
    float eps,
    float inv_bc1,
    float inv_bc2
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float g = grad[i];
    const float mi = fmaf(beta1, m[i], (1.0f - beta1) * g);
    const float vi = fmaf(beta2, v[i], (1.0f - beta2) * g * g);
    m[i] = mi;
    v[i] = vi;
    const float m_hat = mi * inv_bc1;
    const float v_hat = vi * inv_bc2;
    weight[i] =
        weight[i] * (1.0f - lr * weight_decay) - lr * m_hat / (sqrtf(v_hat) + eps);
}

}  // namespace inkling_train_cuda
