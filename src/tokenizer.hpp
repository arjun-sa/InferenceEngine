#pragma once

#include "gguf.hpp"
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
  Tokenizer(const GGUFLoader &loader);

  // Encode text to token IDs
  std::vector<uint32_t> encode(const std::string &text, bool bos = true,
                               bool eos = false);

  // Decode token IDs to text
  std::string decode(const std::vector<uint32_t> &tokens);

  uint32_t getBosId() const { return bos_id; }
  uint32_t getEosId() const { return eos_id; }

private:
  std::vector<std::string> vocab;
  std::vector<float> scores;
  std::unordered_map<std::string, uint32_t> token_to_id;

  uint32_t bos_id = 1;
  uint32_t eos_id = 2;

  // BPE Merge Ranks (if available, or just use vocab)
  // For simplicity, we might do a naive longest-match or byte-level fallback
  // Llama 3 uses BPE.

  // Helper for BPE
  struct Symbol {
    int prev;
    int next;
    std::string text;
  };
};
