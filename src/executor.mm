#include "executor.hpp"
#include <iostream>

LlamaExecutor::LlamaExecutor(LlamaModel *model, NanoScheduler *scheduler)
    : model(model), scheduler(scheduler) {
  compileKernels();
}

void LlamaExecutor::compileKernels() {
  // TODO: Load from library properly. For now assuming default library has
  // them. In a real app, we should pass the MTLLibrary or compile once.
  // Re-compiling here is inefficient but fine for PoC.
  id<MTLDevice> device =
      MTLCreateSystemDefaultDevice(); // Should use same device
  NSError *error = nil;
  NSString *src = [NSString stringWithContentsOfFile:@"src/kernels.metal"
                                            encoding:NSUTF8StringEncoding
                                               error:&error];
  std::cout << "Compiling kernels..." << std::endl;
  id<MTLLibrary> lib = [device newLibraryWithSource:src
                                            options:nil
                                              error:&error];
  if (!lib) {
    std::cout << "Error compiling library: " <<
        [error.localizedDescription UTF8String] << std::endl;
    return;
  }

  embed_pso = [device newComputePipelineStateWithFunction:
                          [lib newFunctionWithName:@"embed_tokens"]
                                                     error:&error];
  rms_norm_pso = [device newComputePipelineStateWithFunction:
                             [lib newFunctionWithName:@"rms_norm_naive"]
                                                       error:&error];
  rope_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rope"]
                                    error:&error];
  silu_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"silu"]
                                    error:&error];
  softmax_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"softmax"]
                                    error:&error];
  matmul_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"matmul"]
                                    error:&error];
  matmul_t_pso = [device newComputePipelineStateWithFunction:
                             [lib newFunctionWithName:@"matmul_transpose_b"]
                                                       error:&error];
  add_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add"]
                                    error:&error];
  mul_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mul"]
                                    error:&error];
  copy_pso = [device newComputePipelineStateWithFunction:
                         [lib newFunctionWithName:@"copy_buffer"]
                                                   error:&error];

  attn_score_pso = [device
      newComputePipelineStateWithFunction:[lib
                                              newFunctionWithName:@"attn_score"]
                                    error:&error];
  attn_softmax_pso = [device newComputePipelineStateWithFunction:
                                 [lib newFunctionWithName:@"attn_softmax"]
                                                           error:&error];
  attn_out_pso = [device
      newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attn_out"]
                                    error:&error];
}

void LlamaExecutor::initContext(uint32_t batch_size, uint32_t seq_len) {
  const auto &config = model->getConfig();
  uint32_t n_layers = config.n_layers;
  uint32_t head_dim = config.dim / config.n_heads;
  uint32_t kv_dim = config.n_kv_heads * head_dim;

  // Allocate KV Cache: [n_layers, batch_size, seq_len, kv_dim]
  ctx.k_cache.resize(n_layers);
  ctx.v_cache.resize(n_layers);

  NSUInteger cache_size =
       batch_size * seq_len * kv_dim * sizeof(float); // FP32 for now

  id<MTLDevice> device = model->getDevice();

  for (int i = 0; i < n_layers; ++i) {
    ctx.k_cache[i] = [device newBufferWithLength:cache_size
                                         options:MTLResourceStorageModePrivate];
        ctx.v_cache[i] = [device newBufferWithLength:cache_size
                                         options:MTLResourceStorageModePrivate];
  }

  // Allocate Intermediate Buffers
  // hidden_states: [batch, dim]
  NSUInteger hidden_size = batch_size * config.dim * sizeof(float);
  hidden_states = [device newBufferWithLength:hidden_size
                                      options:MTLResourceStorageModePrivate];
  rms_out = [device newBufferWithLength:hidden_size
                                options:MTLResourceStorageModePrivate];

  // Attention intermediates
  // q: [batch, dim]
  q = [device newBufferWithLength:hidden_size
                          options:MTLResourceStorageModePrivate];
  // k, v: [batch, kv_dim]
  NSUInteger kv_inter_size = batch_size * kv_dim * sizeof(float);
  k = [device newBufferWithLength:kv_inter_size
                          options:MTLResourceStorageModePrivate];
  v = [device newBufferWithLength:kv_inter_size
                          options:MTLResourceStorageModePrivate];

  NSUInteger scores_size =
      batch_size * config.n_heads * seq_len * sizeof(float);
  scores = [device newBufferWithLength:scores_size
                               options:MTLResourceStorageModePrivate];

  attn_out = [device newBufferWithLength:hidden_size
                                 options:MTLResourceStorageModePrivate];

  // FFN intermediates
  NSUInteger ffn_size = batch_size * config.hidden_dim * sizeof(float);
  ffn_gate = [device newBufferWithLength:ffn_size
                                 options:MTLResourceStorageModePrivate];
  ffn_up = [device newBufferWithLength:ffn_size
                               options:MTLResourceStorageModePrivate];
  ffn_down = [device
      newBufferWithLength:hidden_size
                  options:MTLResourceStorageModePrivate]; // Wait, down output
                                                          // is dim
  // ffn_down is actually the output of the FFN block, so it is [batch, dim]
  // But wait, `w2` (down proj) maps hidden_dim -> dim.
  // So the output of w2 is [batch, dim].
  // I reused `ffn_down` name for the buffer.
  // Let's verify size.
  // w2: [dim, hidden_dim]. Input: [batch, hidden_dim]. Output: [batch, dim].
  // So ffn_down buffer should be hidden_size (batch * dim).
  ffn_down = [device newBufferWithLength:hidden_size
                                 options:MTLResourceStorageModePrivate];

  // Logits: [batch, vocab_size]
  NSUInteger logits_size = batch_size * config.vocab_size * sizeof(float);
  logits = [device newBufferWithLength:logits_size
                               options:MTLResourceStorageModeShared];
}

id<MTLBuffer> LlamaExecutor::forward(id<MTLBuffer> input_ids, uint32_t pos) {
  // 1. Embedding Lookup
  const auto &config = model->getConfig();
  id<MTLBuffer> token_embd = model->getBuffer("token_embd.weight");

  id<MTLBuffer> current_hidden;

  if (token_embd) {
    // Use embedding layer
    struct EmbedUniforms {
      uint32_t vocab_size;
      uint32_t embedding_dim;
      uint32_t n_tokens;
    } embed_uniforms = {config.vocab_size, config.dim, 1}; // 1 token for now

    NanoScheduler::ComputeTask task;
    task.pso = embed_pso;
    task.buffers = {input_ids, token_embd, hidden_states};
    task.bufferOffsets = {0, 0, 0};
    task.uniforms = &embed_uniforms;
    task.uniformSize = sizeof(EmbedUniforms);
    task.grid = MTLSizeMake(1, config.dim, 1); // (n_tokens, embedding_dim)
    task.threads = MTLSizeMake(1, 1, 1);
    scheduler->submitGenericTask(task, {}, false);

    current_hidden = hidden_states;
  } else {
    // Fallback: assume input_ids is already embeddings
    current_hidden = input_ids;
  }

  // 2. Loop over layers
  const auto &layers = model->getLayers();
  for (int i = 0; i < layers.size(); ++i) {
    @autoreleasepool {
      encodeLayer(i, current_hidden, hidden_states, pos);
      // Swap buffers
    }
  }

  // 3. Final Norm
  // rms_norm(current_hidden, output_norm, rms_out)
  uint32_t dim = config.dim;
  uint32_t M = 1; // Batch size (tokens) - TODO: Pass batch size to forward

  // Helper for generic task submission (Compute Only) - Re-defined here or
  // capture? The helper is inside encodeLayer. I should move it to a member
  // function or lambda in forward. For now, I'll just copy the lambda or
  // manually submit. Let's manually submit to avoid code duplication issues or
  // scope issues.

  // RMSNorm
  {
    NanoScheduler::ComputeTask task;
    task.pso = rms_norm_pso;
    task.buffers = {current_hidden, model->getOutputNorm(), rms_out};
    task.bufferOffsets = {0, 0, 0};
    struct RMSUniforms {
      uint32_t row_size;
      float eps;
    } rms_uniforms = {dim, 1e-5f};
    task.uniforms = &rms_uniforms;
    task.uniformSize = sizeof(RMSUniforms);
    task.grid = MTLSizeMake(M, 1, 1);
    task.threads = MTLSizeMake(1, 1, 1);
    scheduler->submitGenericTask(task, {}, false);
  }

  // 4. Output Projection (Logits = rms_out * output^T)
  // rms_out: [M, dim]
  // output: [vocab_size, dim]
  // logits: [M, vocab_size]
  {
    NanoScheduler::ComputeTask task;
    task.pso = matmul_t_pso; // Transpose B
    task.buffers = {rms_out, model->getOutput(), logits};
    task.bufferOffsets = {0, 0, 0};

    struct Uniforms {
      uint32_t M;
      uint32_t N;
      uint32_t K;
    } uniforms = {M, config.vocab_size, dim};

    task.uniforms = &uniforms;
    task.uniformSize = sizeof(Uniforms);
    task.grid = MTLSizeMake(config.vocab_size, M, 1); // Grid for result [M, N]
    task.threads = MTLSizeMake(32, 1, 1);             // Tuning needed
    scheduler->submitGenericTask(task, {}, false);
  }

  return logits;
}

void LlamaExecutor::encodeLayer(int layer_idx, id<MTLBuffer> input,
                                id<MTLBuffer> output, uint32_t pos) {
  const auto &layer = model->getLayers()[layer_idx];
  const auto &config = model->getConfig();

  // Dimensions
  uint32_t M = 1; // Batch size (tokens)
  uint32_t dim = config.dim;
  uint32_t hidden_dim = config.hidden_dim;

  // Debug prints (commented out for cleaner chat output)
  // std::cout << "Encoding layer " << layer_idx << " pos " << pos << std::endl;
  // std::cout << "Buffers: input=" << input << " output=" << output
  //           << " rms_out=" << rms_out << std::endl;
  // std::cout << "Layer weights: attn_norm=" << layer.attn_norm
  //           << " wq=" << layer.wq << std::endl;

  // Helper for generic task submission (Compute Only)
  auto submit = [&](id<MTLComputePipelineState> pso,
                    std::vector<id<MTLBuffer>> bufs,
                    std::vector<NSUInteger> offsets, void *uniforms,
                    size_t uSize, MTLSize grid, MTLSize threads) {
    NanoScheduler::ComputeTask task;
    task.pso = pso;
    task.buffers = bufs;
    task.bufferOffsets = offsets;
    task.uniforms = uniforms;
    task.uniformSize = uSize;
    task.grid = grid;
    task.threads = threads;
    scheduler->submitGenericTask(task, {}, false);
  };

  // 1. RMSNorm (Input -> rms_out)
  // rms_norm_naive(x, weight, dst, uniforms)
  struct RMSUniforms {
    uint32_t row_size;
    float eps;
  } rms_uniforms = {dim, 1e-5f}; // TODO: Load eps from config

  submit(rms_norm_pso, {input, layer.attn_norm, rms_out}, {0, 0, 0},
         &rms_uniforms, sizeof(RMSUniforms), MTLSizeMake(M, 1, 1),
         MTLSizeMake(1, 1, 1));

  // 2. Attention Q, K, V Projections
  // Q Projection
  submit(matmul_pso, {rms_out, layer.wq, q}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(dim, M, 1), MTLSizeMake(32, 32, 1));

  // K Projection
  submit(matmul_pso, {rms_out, layer.wk, k}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(config.n_kv_heads * (dim / config.n_heads), M, 1),
         MTLSizeMake(32, 32, 1));

  // V Projection
  submit(matmul_pso, {rms_out, layer.wv, v}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(config.n_kv_heads * (dim / config.n_heads), M, 1),
         MTLSizeMake(32, 32, 1));

  // 3. RoPE (In-place on Q and K)
  // rope(x, dst, uniforms)
  uint32_t head_dim = dim / config.n_heads;
  float theta = 10000.0f;
  struct RoPEUniforms {
    uint32_t head_dim;
    uint32_t pos;
    float theta_scale;
  } rope_uniforms = {head_dim, pos, theta};

  submit(rope_pso, {q, q}, {0, 0}, &rope_uniforms, sizeof(RoPEUniforms),
         MTLSizeMake(head_dim / 2, config.n_heads * M, 1),
         MTLSizeMake(1, 1, 1));
  submit(rope_pso, {k, k}, {0, 0}, &rope_uniforms, sizeof(RoPEUniforms),
         MTLSizeMake(head_dim / 2, config.n_kv_heads * M, 1),
         MTLSizeMake(1, 1, 1));

  // 3.5 Update KV Cache
  uint32_t kv_dim = config.n_kv_heads * (dim / config.n_heads);
  NSUInteger offset = pos * kv_dim * sizeof(float);

  // K Update
  submit(copy_pso, {k, ctx.k_cache[layer_idx]}, {0, offset}, nullptr, 0,
         MTLSizeMake(kv_dim, 1, 1), MTLSizeMake(32, 1, 1));

  // V Update
  submit(copy_pso, {v, ctx.v_cache[layer_idx]}, {0, offset}, nullptr, 0,
         MTLSizeMake(kv_dim, 1, 1), MTLSizeMake(32, 1, 1));

  // 4. Attention Scores (Q * K^T)
  uint32_t current_seq_len = pos + 1;
  struct AttnUniforms {
    uint32_t head_dim;
    uint32_t seq_len;
    uint32_t n_heads;
    uint32_t n_kv_heads;
  } attn_uniforms = {head_dim, current_seq_len, model->getConfig().n_heads,
                     model->getConfig().n_kv_heads};

  submit(attn_score_pso, {q, ctx.k_cache[layer_idx], scores}, {0, 0, 0},
         &attn_uniforms, sizeof(AttnUniforms),
         MTLSizeMake(current_seq_len, model->getConfig().n_heads, 1),
         MTLSizeMake(1, 1, 1));

  // 4.5 Softmax
  submit(attn_softmax_pso, {scores}, {0}, &attn_uniforms, sizeof(AttnUniforms),
         MTLSizeMake(model->getConfig().n_heads, 1, 1), MTLSizeMake(1, 1, 1));

  // 4.6 Attention Output (Scores * V)
  submit(attn_out_pso, {scores, ctx.v_cache[layer_idx], attn_out}, {0, 0, 0},
         &attn_uniforms, sizeof(AttnUniforms),
         MTLSizeMake(head_dim, model->getConfig().n_heads, 1),
         MTLSizeMake(32, 1, 1));

  // 5. Output Projection (WO)
  // Output = attn_out * Wo
  // attn_out is [1, dim]. Wo is [dim, dim]. Result is [1, dim].
  // We reuse rms_out as temp buffer for the result of projection.
  submit(matmul_pso, {attn_out, layer.wo, rms_out}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(dim, M, 1), MTLSizeMake(32, 32, 1));

  // 6. Residual (Input + Attention Output)
  // add(input, rms_out, input) -> Input is updated in-place
  submit(add_pso, {input, rms_out, input}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(M * dim, 1, 1), MTLSizeMake(1, 1, 1));

  // 7. FFN Norm (Input -> rms_out)
  submit(rms_norm_pso, {input, layer.ffn_norm, rms_out}, {0, 0, 0},
         &rms_uniforms, sizeof(RMSUniforms), MTLSizeMake(M, 1, 1),
         MTLSizeMake(1, 1, 1));

  // 8. FFN SwiGLU
  // Gate = rms_out * W1
  submit(matmul_pso, {rms_out, layer.w1, ffn_gate}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(hidden_dim, M, 1), MTLSizeMake(32, 32, 1));

  // Up = rms_out * W3
  submit(matmul_pso, {rms_out, layer.w3, ffn_up}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(hidden_dim, M, 1), MTLSizeMake(32, 32, 1));

  // SiLU(Gate)
  submit(silu_pso, {ffn_gate, ffn_gate}, {0, 0}, nullptr, 0,
         MTLSizeMake(M * hidden_dim, 1, 1), MTLSizeMake(1, 1, 1));

  // Gate * Up
  submit(mul_pso, {ffn_gate, ffn_up, ffn_gate}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(M * hidden_dim, 1, 1), MTLSizeMake(1, 1, 1));

  // Down = Gate * W2
  submit(matmul_pso, {ffn_gate, layer.w2, ffn_down}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(dim, M, 1), MTLSizeMake(32, 32, 1));

  // 9. Residual (Input + FFN Output)
  submit(add_pso, {input, ffn_down, output}, {0, 0, 0}, nullptr, 0,
         MTLSizeMake(M * dim, 1, 1), MTLSizeMake(1, 1, 1));
}
