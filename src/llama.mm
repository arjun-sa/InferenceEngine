#include "llama.hpp"
#include <iostream>

LlamaModel::LlamaModel(id<MTLDevice> device)
    : device(device), loader(nullptr) {}

LlamaModel::~LlamaModel() {
  if (loader)
    delete loader;
}

bool LlamaModel::load(const std::string &path) {
  loader = new GGUFLoader(path);
  if (!loader->load()) {
    return false;
  }

  // 1. Parse Config (TODO: Read actual KV pairs from GGUF)
  // For now, hardcode Llama 3 8B values or read if available
  // We need to extend GGUFLoader to expose KV pairs publicly or add a getter.
  // For this PoC, I'll assume standard Llama 3 8B config if not found.
  config.dim = 4096;
  config.hidden_dim = 14336;
  config.n_layers = 1; // Set to 1 for testing with dummy model
  config.n_heads = 32;
  config.n_kv_heads = 8;
  config.vocab_size = 128256;
  config.norm_eps = 1e-5;

  // 2. Load Tensors
  const auto &tensors = loader->getTensors();
  for (const auto &t : tensors) {
    // Calculate size in bytes
    // GGUF type size... assuming F32 for now for simplicity in this step,
    // but real GGUF has quantized types.
    // We need to handle types.

    // For this PoC, we will just allocate a buffer of the same size as the data
    // on disk. If it's quantized, we load it as raw bytes. The kernel will need
    // to handle dequantization.

    // Size calculation:
    // We don't have the exact byte size in GGUFTensorInfo, but we can infer it
    // or we should have stored it in the loader.
    // Let's assume the loader's 'data' pointer is valid and we can just copy.
    // Wait, we need the size.

    // Let's update GGUFLoader to store size or calculate it here.
    // Quick hack: use n_elements * type_size
    uint64_t n_elements = 1;
    for (auto d : t.dimensions)
      n_elements *= d;

    size_t type_size = 0;
    switch (t.type) {
    case GGML_TYPE_F32:
      type_size = 4;
      break;
    case GGML_TYPE_F16:
      type_size = 2;
      break;
    case GGML_TYPE_Q4_0:
      type_size = 0;
      break; // Special handling needed for blocks
    // Add quantized types later
    default:
      type_size = 1; // Fallback
    }

    size_t size_bytes = n_elements * type_size;

    // For Q4_0, size is n_elements / 32 (blocks) * 18 bytes per block.
    // Actually, we should probably rely on a helper to get type size.
    // For this PoC with dummy data, let's assume F32.
    if (t.type == GGML_TYPE_Q4_0) {
      // Block size 32, 18 bytes per block?
      // n_blocks = n_elements / 32
      // size = n_blocks * 18
      size_bytes = (n_elements / 32) * 18;
    }

    // Create Metal Buffer
    // Use Shared storage for easy CPU->GPU copy, or Managed for Mac.
    // Shared is fine for M-series.
    id<MTLBuffer> buffer =
        [device newBufferWithBytes:t.data
                            length:size_bytes
                           options:MTLResourceStorageModeShared];

    buffers[t.name] = buffer;
    // std::cout << "Loaded tensor: " << t.name << " (" << size_bytes << "
    // bytes)" << std::endl;
  }

  loadLayers();

  // Load global weights
  if (buffers.count("output_norm.weight")) {
    output_norm = buffers["output_norm.weight"];
  } else {
    std::cerr << "Warning: output_norm.weight not found" << std::endl;
  }

  if (buffers.count("output.weight")) {
    output = buffers["output.weight"];
  } else {
    std::cerr << "Warning: output.weight not found" << std::endl;
  }

  std::cout << "Model loaded. Tensors: " << buffers.size() << std::endl;
  return true;
}

void LlamaModel::loadLayers() {
  layers.resize(config.n_layers);

  for (uint32_t i = 0; i < config.n_layers; ++i) {
    std::string prefix = "blk." + std::to_string(i) + ".";

    // Helper to get buffer by suffix
    auto get = [&](const std::string &suffix) -> id<MTLBuffer> {
      std::string name = prefix + suffix;
      // GGUF names might be slightly different, e.g. "blk.0.attn_norm.weight"
      // Let's assume standard GGUF naming for Llama 3
      // blk.0.attn_norm.weight
      // blk.0.attn_q.weight

      // Actually, let's try to find the exact name in the map.
      // The GGUF loader stores full names.

      // Common mappings:
      // attn_norm -> attn_norm.weight
      // wq -> attn_q.weight
      // wk -> attn_k.weight
      // wv -> attn_v.weight
      // wo -> attn_output.weight
      // ffn_norm -> ffn_norm.weight
      // w1 -> ffn_gate.weight
      // w2 -> ffn_down.weight
      // w3 -> ffn_up.weight

      std::string fullName = prefix + suffix + ".weight";
      if (buffers.find(fullName) != buffers.end())
        return buffers[fullName];

      // Try without .weight?
      if (buffers.find(prefix + suffix) != buffers.end())
        return buffers[prefix + suffix];

      std::cerr << "Warning: Tensor not found: " << fullName << std::endl;
      return nil;
    };

    layers[i].attn_norm = get("attn_norm");
    layers[i].wq = get("attn_q");
    layers[i].wk = get("attn_k");
    layers[i].wv = get("attn_v");
    layers[i].wo = get("attn_output");
    layers[i].ffn_norm = get("ffn_norm");
    layers[i].w1 = get("ffn_gate");
    layers[i].w2 = get("ffn_down");
    layers[i].w3 = get("ffn_up");
  }
}

id<MTLBuffer> LlamaModel::getBuffer(const std::string &name) {
  auto it = buffers.find(name);
  if (it != buffers.end()) {
    return it->second;
  }
  return nil;
}

void LlamaModel::parseConfig() {
  // TODO: Implement KV pair reading from loader
}
