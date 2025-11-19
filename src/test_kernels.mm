#import <Metal/Metal.h>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

// Helper to compile kernel at runtime (copied from engine.mm)
id<MTLComputePipelineState> createPSO(id<MTLDevice> device, id<MTLLibrary> lib,
                                      NSString *name) {
  NSError *error = nil;
  id<MTLFunction> fn = [lib newFunctionWithName:name];
  if (!fn)
    return nil;
  return [device newComputePipelineStateWithFunction:fn error:&error];
}

void test_rmsnorm(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing RMSNorm..." << std::endl;
  id<MTLComputePipelineState> pso = createPSO(device, lib, @"rms_norm_naive");
  assert(pso);

  uint row_size = 4;
  uint n_rows = 2;
  float eps = 1e-5;

  // Data: 2 rows of [1, 2, 3, 4]
  std::vector<float> x = {1, 2, 3, 4, 1, 2, 3, 4};
  std::vector<float> w = {1, 1, 1, 1}; // Identity weight
  std::vector<float> dst(8, 0.0f);

  id<MTLBuffer> bufX = [device newBufferWithBytes:x.data()
                                           length:x.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufW = [device newBufferWithBytes:w.data()
                                           length:w.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufDst =
      [device newBufferWithBytes:dst.data()
                          length:dst.size() * 4
                         options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  [enc setComputePipelineState:pso];
  [enc setBuffer:bufX offset:0 atIndex:0];
  [enc setBuffer:bufW offset:0 atIndex:1];
  [enc setBuffer:bufDst offset:0 atIndex:2];
  [enc setBytes:&row_size length:4 atIndex:3];
  [enc setBytes:&eps length:4 atIndex:4];

  [enc dispatchThreads:MTLSizeMake(n_rows, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  // Verify
  // Mean(x^2) = (1+4+9+16)/4 = 30/4 = 7.5
  // RMS = sqrt(7.5) = 2.7386
  // Expected = x / 2.7386
  float expected = 1.0f / sqrt(7.5f);
  float *res = (float *)bufDst.contents;

  std::cout << "Result[0]: " << res[0] << " Expected: " << expected
            << std::endl;
  assert(std::abs(res[0] - expected) < 1e-4);
  std::cout << "RMSNorm Passed!" << std::endl;
}

void test_rope(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing RoPE..." << std::endl;
  id<MTLComputePipelineState> pso = createPSO(device, lib, @"rope");
  assert(pso);

  uint head_dim = 2;
  uint pos = 1;
  float theta_scale = 10000.0f;

  // Data: [1, 0] (vector at angle 0)
  std::vector<float> x = {1.0f, 0.0f};
  std::vector<float> dst(2, 0.0f);

  id<MTLBuffer> bufX = [device newBufferWithBytes:x.data()
                                           length:x.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufDst =
      [device newBufferWithBytes:dst.data()
                          length:dst.size() * 4
                         options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  [enc setComputePipelineState:pso];
  [enc setBuffer:bufX offset:0 atIndex:0];
  [enc setBuffer:bufDst offset:0 atIndex:1];
  [enc setBytes:&head_dim length:4 atIndex:2];
  [enc setBytes:&pos length:4 atIndex:3];
  [enc setBytes:&theta_scale length:4 atIndex:4];

  // Grid: 1 head, 1 pair
  [enc dispatchThreads:MTLSizeMake(1, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  // Verify
  // i=0, theta = 1.0 / 10000^(0) = 1.0
  // alpha = 1 * 1 = 1 radian
  // x0=1, x1=0
  // dst0 = 1*cos(1) - 0 = 0.5403
  // dst1 = 1*sin(1) + 0 = 0.8414

  float *res = (float *)bufDst.contents;
  std::cout << "RoPE[0]: " << res[0] << " Expected: " << cos(1.0f) << std::endl;
  assert(std::abs(res[0] - cos(1.0f)) < 1e-4);
  std::cout << "RoPE Passed!" << std::endl;
}

void test_silu(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing SiLU..." << std::endl;
  id<MTLComputePipelineState> pso = createPSO(device, lib, @"silu");
  assert(pso);

  std::vector<float> x = {0.0f, 10.0f, -10.0f};
  std::vector<float> dst(3, 0.0f);

  id<MTLBuffer> bufX = [device newBufferWithBytes:x.data()
                                           length:x.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufDst =
      [device newBufferWithBytes:dst.data()
                          length:dst.size() * 4
                         options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  [enc setComputePipelineState:pso];
  [enc setBuffer:bufX offset:0 atIndex:0];
  [enc setBuffer:bufDst offset:0 atIndex:1];

  [enc dispatchThreads:MTLSizeMake(3, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  float *res = (float *)bufDst.contents;
  // SiLU(0) = 0 / (1+1) = 0
  assert(std::abs(res[0] - 0.0f) < 1e-4);
  std::cout << "SiLU Passed!" << std::endl;
}

void test_softmax(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing Softmax..." << std::endl;
  id<MTLComputePipelineState> pso = createPSO(device, lib, @"softmax");
  assert(pso);

  uint row_size = 3;
  // Data: [10, 10, 10] -> Softmax -> [0.333, 0.333, 0.333]
  std::vector<float> x = {10.0f, 10.0f, 10.0f};
  std::vector<float> dst(3, 0.0f);

  id<MTLBuffer> bufX = [device newBufferWithBytes:x.data()
                                           length:x.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufDst =
      [device newBufferWithBytes:dst.data()
                          length:dst.size() * 4
                         options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  [enc setComputePipelineState:pso];
  [enc setBuffer:bufX offset:0 atIndex:0];
  [enc setBuffer:bufDst offset:0 atIndex:1];
  [enc setBytes:&row_size length:4 atIndex:2];

  [enc dispatchThreads:MTLSizeMake(1, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  float *res = (float *)bufDst.contents;
  std::cout << "Softmax[0]: " << res[0] << std::endl;
  assert(std::abs(res[0] - 0.33333f) < 1e-4);
  std::cout << "Softmax Passed!" << std::endl;
}

void test_matmul_transposed(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing MatMul Transposed..." << std::endl;
  id<MTLComputePipelineState> pso =
      createPSO(device, lib, @"matmul_transpose_b");
  assert(pso);

  // A: 1x2 [1, 2]
  // B: 2x2 [[1, 0], [0, 1]] (Identity)
  // B is stored as 2x2.
  // C = A * B^T
  // B^T = [[1, 0], [0, 1]]
  // Result = [1, 2]

  // Let's try non-identity.
  // B = [[1, 1], [2, 2]]
  // B^T = [[1, 2], [1, 2]]
  // A * B^T = [1*1 + 2*1, 1*2 + 2*2] = [3, 6]

  std::vector<float> A = {1.0f, 2.0f};
  std::vector<float> B = {1.0f, 1.0f, 2.0f, 2.0f};
  std::vector<float> C(2, 0.0f);

  uint M = 1, N = 2, K = 2;
  struct Uniforms {
    uint M, N, K;
  } uniforms = {M, N, K};

  id<MTLBuffer> bufA = [device newBufferWithBytes:A.data()
                                           length:A.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufB = [device newBufferWithBytes:B.data()
                                           length:B.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufC = [device newBufferWithBytes:C.data()
                                           length:C.size() * 4
                                          options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  [enc setComputePipelineState:pso];
  [enc setBuffer:bufA offset:0 atIndex:0];
  [enc setBuffer:bufB offset:0 atIndex:1];
  [enc setBuffer:bufC offset:0 atIndex:2];
  [enc setBytes:&uniforms length:sizeof(Uniforms) atIndex:3];

  [enc dispatchThreads:MTLSizeMake(N, M, 1)
      threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  float *res = (float *)bufC.contents;
  std::cout << "MatMulT[0]: " << res[0] << " Expected: 3.0" << std::endl;
  std::cout << "MatMulT[1]: " << res[1] << " Expected: 6.0" << std::endl;

  assert(std::abs(res[0] - 3.0f) < 1e-4);
  assert(std::abs(res[1] - 6.0f) < 1e-4);
  std::cout << "MatMul Transposed Passed!" << std::endl;
}

void test_add_mul(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing Add/Mul..." << std::endl;
  id<MTLComputePipelineState> psoAdd = createPSO(device, lib, @"add");
  id<MTLComputePipelineState> psoMul = createPSO(device, lib, @"mul");

  if (!psoAdd)
    std::cerr << "Failed to create PSO for 'add'" << std::endl;
  if (!psoMul)
    std::cerr << "Failed to create PSO for 'mul'" << std::endl;
  assert(psoAdd);
  assert(psoMul);

  std::vector<float> a = {1.0f, 2.0f};
  std::vector<float> b = {3.0f, 4.0f};
  std::vector<float> dst(2, 0.0f);

  id<MTLBuffer> bufA = [device newBufferWithBytes:a.data()
                                           length:a.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufB = [device newBufferWithBytes:b.data()
                                           length:b.size() * 4
                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufDst =
      [device newBufferWithBytes:dst.data()
                          length:dst.size() * 4
                         options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  // Test Add
  [enc setComputePipelineState:psoAdd];
  [enc setBuffer:bufA offset:0 atIndex:0];
  [enc setBuffer:bufB offset:0 atIndex:1];
  [enc setBuffer:bufDst offset:0 atIndex:2];
  [enc dispatchThreads:MTLSizeMake(2, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
  [enc endEncoding]; // Must end to switch PSO? Or just set new one.

  // We need to commit to check result, or use another encoder.
  // Let's just commit.
  [cmd commit];
  [cmd waitUntilCompleted];

  float *res = (float *)bufDst.contents;
  assert(std::abs(res[0] - 4.0f) < 1e-4);
  std::cout << "Add Passed!" << std::endl;

  // Test Mul
  cmd = [queue commandBuffer];
  enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:psoMul];
  [enc setBuffer:bufA offset:0 atIndex:0];
  [enc setBuffer:bufB offset:0 atIndex:1];
  [enc setBuffer:bufDst offset:0 atIndex:2];
  [enc dispatchThreads:MTLSizeMake(2, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(2, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  res = (float *)bufDst.contents;
  assert(std::abs(res[0] - 3.0f) < 1e-4); // 1*3
  std::cout << "Mul Passed!" << std::endl;
}

void test_copy_buffer(id<MTLDevice> device, id<MTLLibrary> lib) {
  std::cout << "Testing Copy Buffer..." << std::endl;
  id<MTLComputePipelineState> pso = createPSO(device, lib, @"copy_buffer");
  assert(pso);

  std::vector<float> src = {1.0f, 2.0f, 3.0f, 4.0f};
  std::vector<float> dst(4, 0.0f);

  id<MTLBuffer> bufSrc =
      [device newBufferWithBytes:src.data()
                          length:src.size() * 4
                         options:MTLResourceStorageModeShared];
  id<MTLBuffer> bufDst =
      [device newBufferWithBytes:dst.data()
                          length:dst.size() * 4
                         options:MTLResourceStorageModeShared];

  id<MTLCommandQueue> queue = [device newCommandQueue];
  id<MTLCommandBuffer> cmd = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

  [enc setComputePipelineState:pso];
  [enc setBuffer:bufSrc offset:0 atIndex:0];
  [enc setBuffer:bufDst offset:0 atIndex:1];
  [enc dispatchThreads:MTLSizeMake(4, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];

  float *res = (float *)bufDst.contents;
  for (int i = 0; i < 4; ++i) {
    assert(std::abs(res[i] - src[i]) < 1e-4);
  }
  std::cout << "Copy Buffer Passed!" << std::endl;
}

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();

    NSError *error = nil;
    NSString *src = [NSString stringWithContentsOfFile:@"src/kernels.metal"
                                              encoding:NSUTF8StringEncoding
                                                 error:&error];
    id<MTLLibrary> lib = [device newLibraryWithSource:src
                                              options:nil
                                                error:&error];
    if (!lib) {
      std::cerr << "Failed to compile kernels: " <<
          [error.localizedDescription UTF8String] << std::endl;
      return 1;
    }

    test_rmsnorm(device, lib);
    test_rope(device, lib);
    test_silu(device, lib);
    test_softmax(device, lib);
    test_matmul_transposed(device, lib);
    test_add_mul(device, lib);
    test_copy_buffer(device, lib);
  }
  return 0;
}
