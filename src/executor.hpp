#pragma once

#include "llama.hpp"
#include "scheduler.hpp"
#import <Metal/Metal.h>

class LlamaExecutor {
public:
  LlamaExecutor(LlamaModel *model, NanoScheduler *scheduler);

  // Initialize Context (KV Cache, etc.)
  void initContext(uint32_t batch_size, uint32_t seq_len);

  // Execute one forward pass for a batch of tokens
  // Returns logits buffer
  id<MTLBuffer> forward(id<MTLBuffer> input_ids, uint32_t pos);

private:
  LlamaModel *model;
  NanoScheduler *scheduler;
  LlamaContext ctx;

  // Intermediate buffers
  id<MTLBuffer> hidden_states;              // [batch, dim]
  id<MTLBuffer> rms_out;                    // [batch, dim]
  id<MTLBuffer> q, k, v;                    // Attention projections
  id<MTLBuffer> scores;                     // [n_heads, seq_len]
  id<MTLBuffer> attn_out;                   // Attention output
  id<MTLBuffer> ffn_gate, ffn_up, ffn_down; // FFN intermediate
  id<MTLBuffer> logits;                     // [batch, vocab_size]

  // Pipelines
  id<MTLComputePipelineState> embed_pso;
  id<MTLComputePipelineState> rms_norm_pso;
  id<MTLComputePipelineState> rope_pso;
  id<MTLComputePipelineState> silu_pso;
  id<MTLComputePipelineState> softmax_pso;
  id<MTLComputePipelineState> matmul_pso;
  id<MTLComputePipelineState> matmul_t_pso; // Transpose B
  id<MTLComputePipelineState> add_pso;
  id<MTLComputePipelineState> mul_pso;
  id<MTLComputePipelineState> copy_pso;
  id<MTLComputePipelineState> attn_score_pso;
  id<MTLComputePipelineState> attn_softmax_pso;
  id<MTLComputePipelineState> attn_out_pso;

  void compileKernels();
  void encodeLayer(int layer_idx, id<MTLBuffer> input, id<MTLBuffer> output,
                   uint32_t pos);
};
