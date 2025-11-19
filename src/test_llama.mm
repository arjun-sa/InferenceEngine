#import "llama.hpp"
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
    if (!model.load("test.gguf")) {
      std::cerr << "Failed to load model" << std::endl;
      return 1;
    }

    // Check Tensor A
    id<MTLBuffer> bufA = model.getBuffer("tensor_a");
    assert(bufA != nil);
    assert(bufA.length == 4 * 4); // 4 floats * 4 bytes

    float *ptrA = (float *)bufA.contents;
    std::cout << "Buffer A[0]: " << ptrA[0] << std::endl;
    assert(ptrA[0] == 1.0f);

    std::cout << "LlamaModel Test Passed!" << std::endl;
  }
  return 0;
}
