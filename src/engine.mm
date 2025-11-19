#include "scheduler.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <chrono>
#include <iostream>
#include <vector>

// Helper to create a buffer with random data
id<MTLBuffer> createRandomBuffer(id<MTLDevice> device, NSUInteger length) {
  id<MTLBuffer> buffer =
      [device newBufferWithLength:length options:MTLResourceStorageModeShared];
  float *ptr = (float *)buffer.contents;
  for (NSUInteger i = 0; i < length / sizeof(float); ++i) {
    ptr[i] = (float)rand() / RAND_MAX;
  }
  return buffer;
}

int main() {
  @autoreleasepool {
    // 1. Init Device
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::cerr << "Error: No Metal device found." << std::endl;
      return -1;
    }
    std::cout << "Using device: " << [device.name UTF8String] << std::endl;

    // 2. Init Scheduler
    NanoScheduler scheduler(device);

    // 3. Load Library & Pipeline
    NSError *error = nil;

    // Read source file
    NSString *kernelPath = @"src/kernels.metal";
    NSString *kernelSource =
        [NSString stringWithContentsOfFile:kernelPath
                                  encoding:NSUTF8StringEncoding
                                     error:&error];
    if (!kernelSource) {
      std::cerr << "Error reading kernel source: " <<
          [[error localizedDescription] UTF8String] << std::endl;
      return -1;
    }

    id<MTLLibrary> library = [device newLibraryWithSource:kernelSource
                                                  options:nil
                                                    error:&error];
    if (!library) {
      std::cerr << "Error compiling library: " <<
          [[error localizedDescription] UTF8String] << std::endl;
      return -1;
    }

    id<MTLFunction> matmulFn = [library newFunctionWithName:@"matmul"];
    id<MTLComputePipelineState> matmulPSO =
        [device newComputePipelineStateWithFunction:matmulFn error:&error];
    if (!matmulPSO) {
      std::cerr << "Error creating PSO: " <<
          [[error localizedDescription] UTF8String] << std::endl;
      return -1;
    }

    // 4. Setup Data
    // Dimensions: M=1024, N=1024, K=1024
    NSUInteger M = 1024, N = 1024, K = 1024;
    NSUInteger sizeA = M * K * sizeof(float);
    NSUInteger sizeB = K * N * sizeof(float);
    NSUInteger sizeC = M * N * sizeof(float);

    id<MTLBuffer> bufA = createRandomBuffer(device, sizeA);
    id<MTLBuffer> bufB = createRandomBuffer(device, sizeB);
    id<MTLBuffer> bufC =
        [device newBufferWithLength:sizeC options:MTLResourceStorageModeShared];

    // Transfer buffers (simulating KV cache load)
    id<MTLBuffer> transSrc = createRandomBuffer(device, sizeB);
    id<MTLBuffer> transDst =
        [device newBufferWithLength:sizeB
                            options:MTLResourceStorageModePrivate];

    // 5. Benchmark Loop
    int iterations = 10;
    std::cout << "Starting NanoFlow Benchmark (" << iterations
              << " iterations)..." << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    // Uniforms for dimensions (M, N, K)
    struct Uniforms {
      uint32_t M;
      uint32_t N;
      uint32_t K;
    } uniforms = {(uint32_t)M, (uint32_t)N, (uint32_t)K};

    // Pre-calculate threadgroup sizes
    NSUInteger w = matmulPSO.threadExecutionWidth;
    NSUInteger h = matmulPSO.maxTotalThreadsPerThreadgroup / w;
    MTLSize threadsPerThreadgroup = MTLSizeMake(w, h, 1);
    MTLSize threadsPerGrid = MTLSizeMake(N, M, 1);

    for (int i = 0; i < iterations; ++i) {
      NanoScheduler::ComputeTask computeTask;
      computeTask.pso = matmulPSO;
      computeTask.buffers = {bufA, bufB, bufC};
      computeTask.bufferOffsets = {0, 0, 0};
      computeTask.uniforms = &uniforms;
      computeTask.uniformSize = sizeof(Uniforms);
      computeTask.grid = threadsPerGrid;
      computeTask.threads = threadsPerThreadgroup;

      NanoScheduler::TransferTask transferTask;
      transferTask.src = transSrc;
      transferTask.dst = transDst;
      transferTask.size = sizeB;
      transferTask.srcOffset = 0;
      transferTask.dstOffset = 0;

      scheduler.submitGenericTask(computeTask, transferTask, true);
    }

    scheduler.waitForCompletion();

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "Total Time: " << diff.count() << " s" << std::endl;
    std::cout << "Avg Time per Batch: " << diff.count() / iterations << " s"
              << std::endl;
    std::cout << "Throughput: " << iterations / diff.count() << " batches/s"
              << std::endl;
  }
  return 0;
}
