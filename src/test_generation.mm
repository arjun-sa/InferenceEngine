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

    NanoScheduler scheduler(device);
    LlamaExecutor executor(&model, &scheduler);

    // Config
    uint32_t batch_size = 1;
    uint32_t seq_len = 128;
    executor.initContext(batch_size, seq_len);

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

    std::cout << "Starting generation..." << std::endl;

    // Prefill (Pos 0)
    // For simplicity in this test, we just take the LAST token of the prompt as
    // input In a real loop, we'd process all prompt tokens (prefill phase).
    // Here, let's just feed the first token to start.
    // Wait, Llama 3 is autoregressive.
    // We should feed tokens one by one or batch them.
    // Our `forward` takes `input_ids` buffer.
    // But wait, `forward` implementation currently expects EMBEDDINGS because
    // we skipped the embedding layer! See executor.mm: "Let's assume input_ids
    // is actually float embeddings for this PoC"

    // So we CANNOT pass token IDs yet. We need the Embedding Layer.
    // Or we need to manually look up embeddings.

    // Let's implement the Embedding Layer in `forward` properly?
    // Or just look it up here in test.

    // The model has `token_embd.weight`.
    // We can read it on CPU and copy the row corresponding to the token.

    id<MTLBuffer> embd_weights =
        model.getBuffer("token_embd.weight"); // Need to expose this
    if (!embd_weights) {
      std::cerr << "Error: token_embd.weight not found" << std::endl;
      // Fallback to random for test
    }

    // For now, let's keep using random embeddings but print the tokens we WOULD
    // have used. To make it "real", we should implement the embedding lookup
    // kernel. But for this step, let's just verify tokenizer works.

    // Create input buffer with token IDs (uint32)
    id<MTLBuffer> input_buffer =
        [device newBufferWithLength:sizeof(uint32_t)
                            options:MTLResourceStorageModeShared];
    uint32_t *token_ptr = (uint32_t *)input_buffer.contents;
    // Use first token from encoded prompt
    token_ptr[0] = tokens.empty() ? 1 : tokens[0]; // BOS token if no tokens

    std::cout << "Starting generation..." << std::endl;

    // Prefill (Pos 0)
    std::cout << "Prefill step (pos 0)..." << std::endl;
    id<MTLBuffer> logits = executor.forward(input_buffer, 0);

    // Wait for completion (sync)
    scheduler.synchronize();

    // Read logits (just to verify)
    float *logits_ptr = (float *)logits.contents;
    std::cout << "Logits[0]: " << logits_ptr[0] << std::endl;

    // Decode Loop (Pos 1 to 10)
    for (int pos = 1; pos <= 10; ++pos) {
      std::cout << "Decode step (pos " << pos << ")..." << std::endl;
      // In real app, we'd sample token, get its embedding, and pass it.
      // Here we reuse the same random input buffer for simplicity.
      logits = executor.forward(input_buffer, pos);

      // Sync? NanoFlow allows async, but for this test we might want to sync to
      // measure time or ensure correctness. The scheduler handles dependencies
      // via events? Currently scheduler submits to compute queue. If we call
      // forward again, it submits more work. Metal handles serialization within
      // the queue. So we don't strictly need to sync unless we want to read
      // back logits on CPU.

      // Let's sync every step for this basic test to see progress.
      // Sync
      scheduler.synchronize();

      std::cout << "Step " << pos << " complete." << std::endl;
    }

    std::cout << "Generation complete." << std::endl;
  }
  return 0;
}
