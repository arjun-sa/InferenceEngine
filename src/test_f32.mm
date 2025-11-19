#include "executor.hpp"
#include "llama.hpp"
#include "tokenizer.hpp"
#include "config.hpp"
#include <iostream>
#include <vector>

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    LlamaModel model(device);

    // Load model from config
    if (!model.load(MODEL_PATH)) {
      std::cerr << "Failed to load model" << std::endl;
      return -1;
    }

    std::cout << "✅ F32 model loaded successfully" << std::endl;

    NanoScheduler scheduler(device);
    LlamaExecutor executor(&model, &scheduler);

    // Config
    uint32_t batch_size = 1;
    uint32_t seq_len = 128;
    executor.initContext(batch_size, seq_len);

    std::cout << "✅ Executor initialized" << std::endl;

    // Tokenizer
    Tokenizer tokenizer(model.getLoader());
    std::string prompt = "Hello world";
    std::vector<uint32_t> tokens = tokenizer.encode(prompt);

    std::cout << "Encoded '" << prompt << "' to " << tokens.size()
              << " tokens: ";
    for (auto t : tokens)
      std::cout << t << " ";
    std::cout << std::endl;

    if (tokens.empty()) {
      std::cerr << "Error: No tokens generated" << std::endl;
      return -1;
    }

    // Create input buffer with token IDs (uint32)
    id<MTLBuffer> input_buffer =
        [device newBufferWithLength:sizeof(uint32_t)
                            options:MTLResourceStorageModeShared];
    uint32_t *token_ptr = (uint32_t *)input_buffer.contents;
    token_ptr[0] = tokens[0];

    std::cout << "\n🚀 Running forward pass with F32 weights..." << std::endl;

    // Prefill (Pos 0)
    id<MTLBuffer> logits = executor.forward(input_buffer, 0);
    scheduler.synchronize();

    // Read logits
    float *logits_ptr = (float *)logits.contents;
    std::cout << "Logits[0]: " << logits_ptr[0] << std::endl;
    std::cout << "Logits[1]: " << logits_ptr[1] << std::endl;
    std::cout << "Logits[2]: " << logits_ptr[2] << std::endl;

    // Check if logits are valid (not NaN, not all zeros)
    bool has_valid_logits = false;
    for (int i = 0; i < 10; ++i) {
      if (!std::isnan(logits_ptr[i]) && logits_ptr[i] != 0.0f) {
        has_valid_logits = true;
        break;
      }
    }

    if (has_valid_logits) {
      std::cout << "\n✅ SUCCESS! F32 model produces valid logits" << std::endl;
    } else {
      std::cout << "\n⚠️  Warning: Logits are NaN or all zeros" << std::endl;
    }

    // Try 3 more decode steps
    std::cout << "\n🔄 Running 3 decode steps..." << std::endl;
    for (int pos = 1; pos <= 3; ++pos) {
      logits = executor.forward(input_buffer, pos);
      scheduler.synchronize();
      std::cout << "  Step " << pos << " - Logits[0]: " << logits_ptr[0]
                << std::endl;
    }

    std::cout << "\n✅ F32 Test Complete!" << std::endl;
  }
  return 0;
}
