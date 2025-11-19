#pragma once

#include "gguf.hpp"
#import <Metal/Metal.h>
#include <map>
#include <string>

struct LlamaConfig {
  uint32_t dim;        // Embedding dimension
  uint32_t hidden_dim; // FFN dimension
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t vocab_size;
  float norm_eps;
};

struct LlamaLayer {
  id<MTLBuffer> attn_norm; // rms_norm
  id<MTLBuffer> wq;        // attention.wq
  id<MTLBuffer> wk;        // attention.wk
  id<MTLBuffer> wv;        // attention.wv
  id<MTLBuffer> wo;        // attention.wo
  id<MTLBuffer> ffn_norm;  // ffn_norm
  id<MTLBuffer> w1;        // feed_forward.w1 (gate)
  id<MTLBuffer> w2;        // feed_forward.w2 (down)
  id<MTLBuffer> w3;        // feed_forward.w3 (up)
};

struct LlamaContext {
  std::vector<id<MTLBuffer>>
      k_cache; // [n_layers] -> [n_seq, n_kv_heads, head_dim]
  std::vector<id<MTLBuffer>>
      v_cache; // [n_layers] -> [n_seq, n_kv_heads, head_dim]
               // Add other state like current logits, etc.
};

class LlamaModel {
public:
  LlamaModel(id<MTLDevice> device);
  ~LlamaModel();

  bool load(const std::string &path);

  id<MTLBuffer> getBuffer(const std::string &name);
  const LlamaConfig &getConfig() const { return config; }
  const GGUFLoader &getLoader() const { return *loader; }
  const std::vector<LlamaLayer> &getLayers() const { return layers; }
  id<MTLBuffer> getOutputNorm() const { return output_norm; }
  id<MTLBuffer> getOutput() const { return output; }
  id<MTLDevice> getDevice() const { return device; }

private:
  id<MTLDevice> device;
  GGUFLoader *loader;
  LlamaConfig config;

  std::map<std::string, id<MTLBuffer>> buffers;
  std::vector<LlamaLayer> layers;

  id<MTLBuffer> output_norm;
  id<MTLBuffer> output; // lm_head

  void parseConfig();
  void loadLayers(); // Helper to populate layers vector
};
