#pragma once

#import <Metal/Metal.h>
#include <iostream>
#include <vector>

class NanoScheduler {
public:
  NanoScheduler(id<MTLDevice> device);

  struct ComputeTask {
    id<MTLComputePipelineState> pso;
    std::vector<id<MTLBuffer>> buffers;
    std::vector<NSUInteger> bufferOffsets;
    void *uniforms;
    size_t uniformSize;
    MTLSize grid;
    MTLSize threads;
  };

  struct TransferTask {
    id<MTLBuffer> src;
    id<MTLBuffer> dst;
    NSUInteger size;
    NSUInteger srcOffset;
    NSUInteger dstOffset;
  };

  // Submit a generic task
  void submitGenericTask(const ComputeTask &compute,
                         const TransferTask &transfer, bool overlap);

  // Wait for all tasks to complete
  void synchronize();

private:
  id<MTLDevice> device;
  id<MTLCommandQueue> computeQueue;
  id<MTLCommandQueue> transferQueue;

  // Event for synchronization between queues
  id<MTLEvent> syncEvent;
  uint64_t currentEventValue;
};
