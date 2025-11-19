#include "gguf.hpp"
#include <iostream>

int main(int argc, char *argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <gguf_file>" << std::endl;
    return 1;
  }

  GGUFLoader loader(argv[1]);
  if (!loader.load()) {
    std::cerr << "Failed to load GGUF" << std::endl;
    return 1;
  }

  const auto &tensors = loader.getTensors();
  std::cout << "Total tensors: " << tensors.size() << std::endl;
  std::cout << "\nSearching for output-related tensors:" << std::endl;

  for (const auto &t : tensors) {
    if (t.name.find("output") != std::string::npos ||
        t.name.find("lm_head") != std::string::npos ||
        t.name.find("norm") != std::string::npos && t.name.find("blk") == std::string::npos) {
      std::cout << "  " << t.name << " [";
      for (size_t i = 0; i < t.dimensions.size(); ++i) {
        std::cout << t.dimensions[i];
        if (i < t.dimensions.size() - 1) std::cout << ", ";
      }
      std::cout << "] type=" << t.type << std::endl;
    }
  }

  std::cout << "\nFirst 10 tensors:" << std::endl;
  for (size_t i = 0; i < std::min((size_t)10, tensors.size()); ++i) {
    std::cout << "  " << tensors[i].name << std::endl;
  }

  std::cout << "\nLast 10 tensors:" << std::endl;
  size_t start = tensors.size() > 10 ? tensors.size() - 10 : 0;
  for (size_t i = start; i < tensors.size(); ++i) {
    std::cout << "  " << tensors[i].name << std::endl;
  }

  return 0;
}
