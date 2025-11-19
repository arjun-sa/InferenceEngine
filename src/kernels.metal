#include <metal_stdlib>
using namespace metal;

struct Uniforms {
    uint M;
    uint N;
    uint K;
};

struct EmbedUniforms {
    uint vocab_size;
    uint embedding_dim;
    uint n_tokens;
};

// Embedding lookup kernel
// Given token IDs, look up their embeddings from the embedding table
kernel void embed_tokens(
    device const uint* token_ids [[ buffer(0) ]],      // Input: [n_tokens]
    device const float* embedding_table [[ buffer(1) ]], // Embedding weights: [vocab_size, embedding_dim]
    device float* output [[ buffer(2) ]],               // Output: [n_tokens, embedding_dim]
    constant EmbedUniforms& uniforms [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]]             // (token_idx, dim_idx)
) {
    uint token_idx = gid.x;
    uint dim_idx = gid.y;

    if (token_idx >= uniforms.n_tokens || dim_idx >= uniforms.embedding_dim) {
        return;
    }

    uint token_id = token_ids[token_idx];

    // Bounds check
    if (token_id >= uniforms.vocab_size) {
        output[token_idx * uniforms.embedding_dim + dim_idx] = 0.0f;
        return;
    }

    // Copy embedding
    output[token_idx * uniforms.embedding_dim + dim_idx] =
        embedding_table[token_id * uniforms.embedding_dim + dim_idx];
}

// Simple naive MatMul kernel
// C = A * B
kernel void matmul(
    device const float* A [[ buffer(0) ]],
    device const float* B [[ buffer(1) ]],
    device float* C [[ buffer(2) ]],
    constant Uniforms& uniforms [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint M = uniforms.M;
    uint N = uniforms.N;
    uint K = uniforms.K;
    
    if (gid.x >= N || gid.y >= M) {
        return;
    }
    
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        // A is MxK, B is KxN
        // A[y, k] * B[k, x]
        sum += A[gid.y * K + k] * B[k * N + gid.x];
    }
    
    C[gid.y * N + gid.x] = sum;
}

// Simple copy kernel (if not using Blit)
kernel void copy_buffer(
    device const float* src [[ buffer(0) ]],
    device float* dst [[ buffer(1) ]],
    uint id [[ thread_position_in_grid ]]
) {
    dst[id] = src[id];
}

// RMSNorm Kernel
// x = x * rsqrt(mean(x^2) + eps) * weight
kernel void rms_norm(
    device const float* x [[ buffer(0) ]],
    device const float* weight [[ buffer(1) ]],
    device float* dst [[ buffer(2) ]],
    constant float& eps [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]],
    uint2 tgid [[ threadgroup_position_in_grid ]],
    uint2 threadsPerThreadgroup [[ threads_per_threadgroup ]]
) {
    // Assuming 1D grid for simplicity: each thread handles one element? 
    // No, usually one threadgroup per row.
    // Let's implement a simple row-wise kernel.
    // Grid: (N_ROWS, 1, 1)
    // Threads: (ROW_SIZE, 1, 1) - Might exceed max threads.
    
    // For simplicity in this PoC, let's do one thread per element, 
    // but we need reduction for mean(x^2).
    // That's slow without threadgroup memory.
    
    // Alternative: Naive implementation where each thread computes the norm for its row.
    // Very slow but correct.
    // Better: One threadgroup per row.
    
    // Let's assume ROW_SIZE <= 1024 for now (Llama 3 is 4096, so this won't work directly).
    // We need a loop.
    
    uint row = tgid.x;
    uint tid = gid.x % 4096; // Hacky, need proper dimensions.
    
    // Let's pass dimensions.
}

struct RMSUniforms {
    uint row_size;
    float eps;
};

// Improved RMSNorm
kernel void rms_norm_naive(
    device const float* x [[ buffer(0) ]],
    device const float* weight [[ buffer(1) ]],
    device float* dst [[ buffer(2) ]],
    constant RMSUniforms& uniforms [[ buffer(3) ]],
    uint gid [[ thread_position_in_grid ]]
) {
    uint row_size = uniforms.row_size;
    float eps = uniforms.eps;

    // Grid size = N_ROWS
    // Each thread handles one full row.
    // VERY SLOW but easy to implement for correctness check.
    
    uint offset = gid * row_size;
    
    float sum_sq = 0.0f;
    for (uint i = 0; i < row_size; ++i) {
        float val = x[offset + i];
        sum_sq += val * val;
    }
    
    float rms = rsqrt(sum_sq / row_size + eps);
    
    for (uint i = 0; i < row_size; ++i) {
        dst[offset + i] = x[offset + i] * rms * weight[i];
    }
}

struct RoPEUniforms {
    uint head_dim;
    uint pos;
    float theta_scale;
};

// RoPE Kernel
// Rotates pairs of elements
kernel void rope(
    device const float* x [[ buffer(0) ]],
    device float* dst [[ buffer(1) ]],
    constant RoPEUniforms& uniforms [[ buffer(2) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint head_dim = uniforms.head_dim;
    uint pos = uniforms.pos;
    float theta_scale = uniforms.theta_scale;

    // Grid: (n_heads * n_tokens, head_dim / 2)
    // gid.y = head_index (flattened)
    // gid.x = pair_index (0 to head_dim/2 - 1)
    
    uint i = gid.x; // pair index
    uint head_idx = gid.y;
    
    uint offset = head_idx * head_dim;
    
    float theta = 1.0f / pow(theta_scale, (float)(2*i) / head_dim);
    float alpha = pos * theta;
    float cos_alpha = cos(alpha);
    float sin_alpha = sin(alpha);
    
    float x0 = x[offset + 2*i];
    float x1 = x[offset + 2*i + 1];
    
    dst[offset + 2*i]     = x0 * cos_alpha - x1 * sin_alpha;
    dst[offset + 2*i + 1] = x0 * sin_alpha + x1 * cos_alpha;
}

// SiLU Activation
// x = x * sigmoid(x) = x / (1 + exp(-x))
kernel void silu(
    device const float* x [[ buffer(0) ]],
    device float* dst [[ buffer(1) ]],
    uint id [[ thread_position_in_grid ]]
) {
    float val = x[id];
    dst[id] = val / (1.0f + exp(-val));
}

// Softmax Kernel (Naive Row-wise)
// exp(x - max) / sum
kernel void softmax(
    device const float* x [[ buffer(0) ]],
    device float* dst [[ buffer(1) ]],
    constant uint& row_size [[ buffer(2) ]],
    uint gid [[ thread_position_in_grid ]]
) {
    // Grid: N_ROWS
    // Each thread handles one row.
    uint offset = gid * row_size;
    
    // 1. Find Max
    float max_val = -1e9f; // -infinity
    for (uint i = 0; i < row_size; ++i) {
        max_val = max(max_val, x[offset + i]);
    }
    
    // 2. Sum Exp
    float sum_exp = 0.0f;
    for (uint i = 0; i < row_size; ++i) {
        sum_exp += exp(x[offset + i] - max_val);
    }
    
    // 3. Normalize
    for (uint i = 0; i < row_size; ++i) {
        dst[offset + i] = exp(x[offset + i] - max_val) / sum_exp;
    }
}

// MatMul with B Transposed (C = A * B^T)
// A: MxK, B: NxK (stored as NxK, effectively B^T is KxN)
// Result C: MxN
kernel void matmul_transpose_b(
    device const float* A [[ buffer(0) ]],
    device const float* B [[ buffer(1) ]],
    device float* C [[ buffer(2) ]],
    constant Uniforms& uniforms [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint M = uniforms.M;
    uint N = uniforms.N;
    uint K = uniforms.K;
    
    if (gid.x >= N || gid.y >= M) {
        return;
    }
    
    float sum = 0.0f;
    for (uint k = 0; k < K; ++k) {
        // A[y, k] * B[x, k] (since B is NxK and we treat it as B^T)
        sum += A[gid.y * K + k] * B[gid.x * K + k];
    }
    
    C[gid.y * N + gid.x] = sum;
}

// Element-wise Add (Residual)
kernel void add(
    device const float* a [[ buffer(0) ]],
    device const float* b [[ buffer(1) ]],
    device float* dst [[ buffer(2) ]],
    uint id [[ thread_position_in_grid ]]
) {
    dst[id] = a[id] + b[id];
}

// Element-wise Multiply (SwiGLU)
kernel void mul(
    device const float* a [[ buffer(0) ]],
    device const float* b [[ buffer(1) ]],
    device float* dst [[ buffer(2) ]],
    uint id [[ thread_position_in_grid ]]
) {
    dst[id] = a[id] * b[id];
}

struct AttnUniforms {
    uint head_dim;
    uint seq_len;
    uint n_heads;
    uint n_kv_heads;
};

// Attention Score Kernel: Scores = Q * K^T / sqrt(head_dim)
kernel void attn_score(
    device const float* Q [[ buffer(0) ]],
    device const float* K [[ buffer(1) ]],
    device float* Scores [[ buffer(2) ]],
    constant AttnUniforms& uniforms [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint head_dim = uniforms.head_dim;
    uint seq_len = uniforms.seq_len;
    uint n_heads = uniforms.n_heads;
    uint n_kv_heads = uniforms.n_kv_heads;
    
    // Grid: (seq_len, n_heads)
    uint t = gid.x; // token index in sequence
    uint h = gid.y; // query head index
    
    if (t >= seq_len) return;
    
    // GQA: Map query head to KV head
    uint n_rep = n_heads / n_kv_heads;
    uint kv_head = h / n_rep;
    
    // Q is [n_heads, head_dim]
    device const float* q_head = Q + h * head_dim;
    
    // K is Token-major: [max_seq, n_kv_heads, head_dim]
    // Stride between tokens is (n_kv_heads * head_dim)
    uint kv_dim = n_kv_heads * head_dim;
    device const float* k_head_t = K + t * kv_dim + kv_head * head_dim;
    
    float dot = 0.0f;
    for (uint i = 0; i < head_dim; ++i) {
        dot += q_head[i] * k_head_t[i];
    }
    
    // Scores is [n_heads, seq_len]
    Scores[h * seq_len + t] = dot / sqrt((float)head_dim);
}

// Attention Softmax Kernel
kernel void attn_softmax(
    device float* Scores [[ buffer(0) ]],
    constant AttnUniforms& uniforms [[ buffer(1) ]],
    uint gid [[ thread_position_in_grid ]]
) {
    uint seq_len = uniforms.seq_len;
    
    // Grid: (n_heads, 1, 1)
    uint h = gid;
    device float* s = Scores + h * seq_len;
    
    float max_val = -1e9f;
    for (uint i = 0; i < seq_len; ++i) {
        max_val = max(max_val, s[i]);
    }
    
    float sum_exp = 0.0f;
    for (uint i = 0; i < seq_len; ++i) {
        s[i] = exp(s[i] - max_val);
        sum_exp += s[i];
    }
    
    for (uint i = 0; i < seq_len; ++i) {
        s[i] /= sum_exp;
    }
}

// Attention Output Kernel: Output = Scores * V
kernel void attn_out(
    device const float* Scores [[ buffer(0) ]],
    device const float* V [[ buffer(1) ]],
    device float* Output [[ buffer(2) ]],
    constant AttnUniforms& uniforms [[ buffer(3) ]],
    uint2 gid [[ thread_position_in_grid ]]
) {
    uint head_dim = uniforms.head_dim;
    uint seq_len = uniforms.seq_len;
    uint n_heads = uniforms.n_heads;
    uint n_kv_heads = uniforms.n_kv_heads;

    // Grid: (head_dim, n_heads)
    uint d = gid.x; // dimension index
    uint h = gid.y; // query head index
    
    if (d >= head_dim) return;
    
    // GQA mapping
    uint n_rep = n_heads / n_kv_heads;
    uint kv_head = h / n_rep;
    
    device const float* s_head = Scores + h * seq_len;
    
    // V is Token-major: [max_seq, n_kv_heads, head_dim]
    uint kv_dim = n_kv_heads * head_dim;
    
    float sum = 0.0f;
    for (uint t = 0; t < seq_len; ++t) {
        // V[t, kv_head, d]
        float v_val = V[t * kv_dim + kv_head * head_dim + d];
        sum += s_head[t] * v_val;
    }
    
    Output[h * head_dim + d] = sum;
}
