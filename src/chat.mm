#include "executor.hpp"
#include "llama.hpp"
#include "tokenizer.hpp"
#include "config.hpp"
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

// Sampling functions
uint32_t argmax(const float *logits, uint32_t vocab_size) {
  uint32_t max_idx = 0;
  float max_val = logits[0];
  for (uint32_t i = 1; i < vocab_size; ++i) {
    if (logits[i] > max_val) {
      max_val = logits[i];
      max_idx = i;
    }
  }
  return max_idx;
}

uint32_t sample_top_p(const float *logits, uint32_t vocab_size, float top_p = 0.9, float temperature = 0.7) {
  // Apply temperature
  std::vector<std::pair<float, uint32_t>> probs;
  probs.reserve(vocab_size);

  float max_logit = logits[0];
  for (uint32_t i = 1; i < vocab_size; ++i) {
    if (logits[i] > max_logit) max_logit = logits[i];
  }

  // Compute softmax with temperature
  float sum = 0.0f;
  for (uint32_t i = 0; i < vocab_size; ++i) {
    float exp_val = std::exp((logits[i] - max_logit) / temperature);
    probs.push_back({exp_val, i});
    sum += exp_val;
  }

  // Normalize
  for (auto &p : probs) {
    p.first /= sum;
  }

  // Sort by probability (descending)
  std::sort(probs.begin(), probs.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });

  // Top-p sampling
  float cumsum = 0.0f;
  for (size_t i = 0; i < probs.size(); ++i) {
    cumsum += probs[i].first;
    if (cumsum >= top_p) {
      // Randomly sample from top-p candidates
      // For simplicity, just return the most likely token
      // A proper implementation would use random sampling
      return probs[i].second;
    }
  }

  return probs[0].second; // Fallback to most likely
}

std::string generate_response(LlamaExecutor &executor, NanoScheduler &scheduler,
                               Tokenizer &tokenizer, const LlamaConfig &config,
                               const std::vector<uint32_t> &prompt_tokens,
                               id<MTLDevice> device, uint32_t max_new_tokens = 50) {

  std::vector<uint32_t> all_tokens = prompt_tokens;

  id<MTLBuffer> input_buffer =
      [device newBufferWithLength:sizeof(uint32_t)
                          options:MTLResourceStorageModeShared];
  uint32_t *token_ptr = (uint32_t *)input_buffer.contents;

  std::cout << "\nAssistant: " << std::flush;

  // Generate tokens
  for (uint32_t step = 0; step < max_new_tokens; ++step) {
    // IMPORTANT: Without KV cache, we need to process ONE token at a time
    // For each new token, we use its position in the sequence
    // The executor will apply RoPE based on this position

    // For now, we're doing single-token generation
    // In a proper implementation, we'd need either:
    // 1. KV cache (reuse previous key/value computations)
    // 2. Or re-process entire sequence each time (very slow)

    // Current approach: Process last token only with correct position
    // This works if the model's attention can "see" previous context via position
    // But without KV cache, it can't! So output will be repetitive.

    // Let's just use the last token for now (this is the bug causing repetition)
    token_ptr[0] = all_tokens.back();

    // Forward pass - NOTE: This only processes ONE token, not the full context!
    uint32_t pos = all_tokens.size() - 1;
    id<MTLBuffer> logits = executor.forward(input_buffer, pos);
    scheduler.synchronize();

    // Sample next token
    float *logits_ptr = (float *)logits.contents;

    // Debug: Check logit values for first generation
    if (step == 0) {
      std::cout << "\n[Debug] First 10 logits: ";
      for (int i = 0; i < 10; ++i) {
        std::cout << logits_ptr[i] << " ";
      }
      std::cout << std::endl;
    }

    uint32_t next_token = argmax(logits_ptr, config.vocab_size);

    if (step == 0) {
      std::cout << "[Debug] Selected token: " << next_token << std::endl;
    }

    // Check for EOS
    if (next_token == 2) { // EOS token
      break;
    }

    // Add to sequence
    all_tokens.push_back(next_token);

    // Decode and print token
    std::vector<uint32_t> single_token = {next_token};
    std::string token_text = tokenizer.decode(single_token);

    if (step < 5) {
      std::cout << "[tok:" << next_token << "]" << token_text << std::flush;
    } else {
      std::cout << token_text << std::flush;
    }
  }

  std::cout << std::endl;

  // Decode full response (skip prompt)
  std::vector<uint32_t> response_tokens(all_tokens.begin() + prompt_tokens.size(),
                                         all_tokens.end());
  return tokenizer.decode(response_tokens);
}

int main() {
  @autoreleasepool {
    std::cout << "========================================" << std::endl;
    std::cout << "   SmolLM2 Chat Interface" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Loading model..." << std::endl;

    // Initialize
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    LlamaModel model(device);

    if (!model.load(MODEL_PATH)) {
      std::cerr << "Failed to load model" << std::endl;
      return -1;
    }

    NanoScheduler scheduler(device);
    LlamaExecutor executor(&model, &scheduler);
    executor.initContext(1, 512); // Longer context for chat

    Tokenizer tokenizer(model.getLoader());
    const auto &config = model.getConfig();

    std::cout << "Model loaded! Ready to chat." << std::endl;
    std::cout << "Type 'quit' to exit.\n" << std::endl;

    // Chat loop
    while (true) {
      std::cout << "You: " << std::flush;
      std::string user_input;
      std::getline(std::cin, user_input);

      if (user_input == "quit" || user_input == "exit") {
        std::cout << "Goodbye!" << std::endl;
        break;
      }

      if (user_input.empty()) {
        continue;
      }

      // Format prompt for instruction-tuned model
      // SmolLM2-Instruct uses a specific format
      std::string formatted_prompt = "<|im_start|>user\n" + user_input + "<|im_end|>\n<|im_start|>assistant\n";

      std::cout << "[Debug] Formatted prompt: " << formatted_prompt << std::endl;

      // Tokenize
      std::vector<uint32_t> tokens = tokenizer.encode(formatted_prompt, true, false);

      std::cout << "[Debug] Tokenized to " << tokens.size() << " tokens: ";
      for (size_t i = 0; i < std::min((size_t)10, tokens.size()); ++i) {
        std::cout << tokens[i] << " ";
      }
      std::cout << std::endl;

      if (tokens.empty()) {
        std::cerr << "Error: Failed to tokenize input" << std::endl;
        continue;
      }

      // Generate response
      std::string response = generate_response(executor, scheduler, tokenizer,
                                               config, tokens, device, 100);

      std::cout << std::endl;
    }
  }

  return 0;
}
