#include "executor.hpp"
#include "config.hpp"
#include <iostream>

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NanoScheduler scheduler(device);
    LlamaModel model(device);

    if (!model.load(MODEL_PATH)) {
      std::cerr << "Failed to load model" << std::endl;
      return 1;
    }

    LlamaExecutor executor(&model, &scheduler);
    executor.initContext(1, 128);
    std::cout << "Executor initialized." << std::endl;

    // Dummy Input
    std::vector<float> inputData(32, 0.5f);
    id<MTLBuffer> inputBuf =
        [device newBufferWithBytes:inputData.data()
                            length:inputData.size() * 4
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> outputBuf =
        [device newBufferWithLength:32 * 4
                            options:MTLResourceStorageModeShared];

    std::cout << "Running forward pass..." << std::endl;
    id<MTLBuffer> result = executor.forward(inputBuf, 0);

    // Wait for GPU (hacky, but scheduler doesn't expose wait yet)
    [NSThread sleepForTimeInterval:1.0];

    std::cout << "Forward pass completed." << std::endl;
  }
  return 0;
}
