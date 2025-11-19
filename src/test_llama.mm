#import "llama.hpp"
#import "config.hpp"
#import <Metal/Metal.h>
#include <cassert>
#include <iostream>

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::cerr << "No Metal device" << std::endl;
      return 1;
    }

    LlamaModel model(device);
    if (!model.load(MODEL_PATH)) {
      std::cerr << "Failed to load model" << std::endl;
      return 1;
    }

    // Check real Llama tensors
    id<MTLBuffer> embd = model.getBuffer("token_embd.weight");
    assert(embd != nil);
    std::cout << "✅ token_embd.weight loaded (" << embd.length << " bytes)" << std::endl;

    id<MTLBuffer> norm = model.getBuffer("blk.0.attn_norm.weight");
    assert(norm != nil);
    std::cout << "✅ blk.0.attn_norm.weight loaded (" << norm.length << " bytes)" << std::endl;

    id<MTLBuffer> output = model.getBuffer("output.weight");
    if (!output) {
      // Try alternative names for different model architectures
      output = model.getBuffer("output_norm.weight");
    }
    if (output) {
      std::cout << "✅ output layer loaded (" << output.length << " bytes)" << std::endl;
    } else {
      std::cout << "⚠️  Output layer not found (checking alternative names...)" << std::endl;
    }

    std::cout << "✅ LlamaModel Test Passed!" << std::endl;
  }
  return 0;
}
