#include "gguf.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
  GGUFLoader loader("models/tinyllama-1.1b.gguf");
  if (!loader.load()) {
    std::cerr << "Failed to load GGUF" << std::endl;
    return 1;
  }

  const auto *tensorA = loader.getTensor("tensor_a");
  assert(tensorA != nullptr);
  assert(tensorA->dimensions.size() == 2);
  assert(tensorA->dimensions[0] == 2);
  assert(tensorA->dimensions[1] == 2);

  float *dataA = (float *)tensorA->data;
  std::cout << "Tensor A[0]: " << dataA[0] << " (Expected 1.0)" << std::endl;
  assert(std::abs(dataA[0] - 1.0f) < 1e-5);

  const auto *tensorB = loader.getTensor("tensor_b");
  assert(tensorB != nullptr);

  float *dataB = (float *)tensorB->data;
  std::cout << "Tensor B[0]: " << dataB[0] << " (Expected 10.0)" << std::endl;
  assert(std::abs(dataB[0] - 10.0f) < 1e-5);

  std::cout << "GGUF Test Passed!" << std::endl;
  return 0;
}
