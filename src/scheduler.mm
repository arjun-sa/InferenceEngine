#include "scheduler.hpp"
#include <iostream>

NanoScheduler::NanoScheduler(id<MTLDevice> device)
    : device(device), currentEventValue(0) {
  // Create two separate command queues
  computeQueue = [device newCommandQueue];
  transferQueue = [device newCommandQueue];

  // Create a non-shareable event for synchronization
  syncEvent = [device newEvent];
}

void NanoScheduler::submitGenericTask(const ComputeTask &compute,
                                      const TransferTask &transfer,
                                      bool hasTransfer) {
  @autoreleasepool {
    currentEventValue++;
    uint64_t signalValue = currentEventValue;

    // --- 1. Transfer Queue (Producer) ---
    if (hasTransfer) {
      id<MTLCommandBuffer> transferCmd = [transferQueue commandBuffer];
      transferCmd.label =
          [NSString stringWithFormat:@"Transfer Batch %llu", signalValue];

      id<MTLBlitCommandEncoder> blitEncoder = [transferCmd blitCommandEncoder];
      [blitEncoder copyFromBuffer:transfer.src
                     sourceOffset:transfer.srcOffset
                         toBuffer:transfer.dst
                destinationOffset:transfer.dstOffset
                             size:transfer.size];
      [blitEncoder endEncoding];

      // Signal the event when transfer is done
      [transferCmd encodeSignalEvent:syncEvent value:signalValue];
      [transferCmd commit];
    }

    // --- 2. Compute Queue (Consumer) ---
    id<MTLCommandBuffer> computeCmd = [computeQueue commandBuffer];
    computeCmd.label =
        [NSString stringWithFormat:@"Compute Batch %llu", signalValue];

    // Wait for the transfer to complete if needed
    if (hasTransfer) {
      [computeCmd encodeWaitForEvent:syncEvent value:signalValue];
    }

    id<MTLComputeCommandEncoder> computeEncoder =
        [computeCmd computeCommandEncoder];
    if (!computeEncoder) {
      std::cerr << "Failed to create compute encoder" << std::endl;
      return;
    }
    [computeEncoder setComputePipelineState:compute.pso];

    for (size_t i = 0; i < compute.buffers.size(); ++i) {
      NSUInteger offset =
          (i < compute.bufferOffsets.size()) ? compute.bufferOffsets[i] : 0;
      if (compute.buffers[i] == nil) {
        std::cerr << "Warning: Buffer at index " << i << " is nil" << std::endl;
      }
      [computeEncoder setBuffer:compute.buffers[i] offset:offset atIndex:i];
    }

    if (compute.uniforms && compute.uniformSize > 0) {
      [computeEncoder setBytes:compute.uniforms
                        length:compute.uniformSize
                       atIndex:compute.buffers.size()];
    }

    [computeEncoder dispatchThreads:compute.grid
              threadsPerThreadgroup:compute.threads];
    [computeEncoder endEncoding];

    [computeCmd commit];
  }
}

void NanoScheduler::synchronize() {
  // Simple sync for PoC: create a dummy command buffer and wait for it
  id<MTLCommandBuffer> cmd = [computeQueue commandBuffer];
  [cmd commit];
  [cmd waitUntilCompleted];
}
