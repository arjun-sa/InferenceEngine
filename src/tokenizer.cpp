#include "tokenizer.hpp"
#include <algorithm>
#include <iostream>

Tokenizer::Tokenizer(const GGUFLoader &loader) {
  // Load Vocab
  if (loader.hasKey("tokenizer.ggml.tokens")) {
    vocab = loader.getStringArray("tokenizer.ggml.tokens");
    scores = loader.getFloatArray("tokenizer.ggml.scores");
  } else {
    std::cerr << "Warning: No vocabulary found in GGUF!" << std::endl;
  }

  // Build reverse map
  for (size_t i = 0; i < vocab.size(); ++i) {
    token_to_id[vocab[i]] = i;
  }

  // Load Special Tokens
  if (loader.hasKey("tokenizer.ggml.bos_token_id")) {
    bos_id = loader.getUInt32("tokenizer.ggml.bos_token_id");
  }
  if (loader.hasKey("tokenizer.ggml.eos_token_id")) {
    eos_id = loader.getUInt32("tokenizer.ggml.eos_token_id");
  }

  std::cout << "Tokenizer loaded. Vocab size: " << vocab.size() << std::endl;
  std::cout << "BOS: " << bos_id << ", EOS: " << eos_id << std::endl;
}

std::vector<uint32_t> Tokenizer::encode(const std::string &text, bool bos,
                                        bool eos) {
  std::vector<uint32_t> tokens;

  if (bos && bos_id != 0xFFFFFFFF) {
    tokens.push_back(bos_id);
  }

  // Very Naive Tokenization for Proof of Concept
  // Real Llama 3 tokenizer is complex (TikToken BPE).
  // Here we will just try to match words or characters.
  // THIS IS A PLACEHOLDER.
  // For "Hello world", we can manually map if needed, or try exact match.

  // 1. Split by space (naive)
  std::string current_word;
  for (char c : text) {
    if (c == ' ') {
      if (!current_word.empty()) {
        // Try to find word
        // Note: Llama tokenizer often prepends space (e.g. " Hello")
        // We need a better heuristic.

        // Try " " + word
        std::string with_space =
            "\u2581" +
            current_word; // Lower One Eighth Block used by SentencePiece/Llama
        if (token_to_id.count(with_space)) {
          tokens.push_back(token_to_id[with_space]);
        } else if (token_to_id.count(current_word)) {
          tokens.push_back(token_to_id[current_word]);
        } else {
          // Char level fallback
          for (char wc : current_word) {
            std::string s(1, wc);
            if (token_to_id.count(s))
              tokens.push_back(token_to_id[s]);
          }
        }
        current_word.clear();
      }
      // Handle space itself? Usually absorbed.
    } else {
      current_word += c;
    }
  }

  // Last word
  if (!current_word.empty()) {
    // For the first word, we usually don't prepend space if it's start of
    // sentence? Actually Llama 3 tokenizer is weird. Let's just try to find the
    // word.
    if (token_to_id.count(current_word)) {
      tokens.push_back(token_to_id[current_word]);
    } else {
      // Try with space
      std::string with_space = "\u2581" + current_word;
      if (token_to_id.count(with_space)) {
        tokens.push_back(token_to_id[with_space]);
      } else {
        // Char fallback
        for (char wc : current_word) {
          std::string s(1, wc);
          if (token_to_id.count(s))
            tokens.push_back(token_to_id[s]);
        }
      }
    }
  }

  if (eos && eos_id != 0xFFFFFFFF) {
    tokens.push_back(eos_id);
  }

  return tokens;
}

std::string Tokenizer::decode(const std::vector<uint32_t> &tokens) {
  std::string text;
  for (uint32_t id : tokens) {
    if (id < vocab.size()) {
      std::string token = vocab[id];
      // Replace \u2581 with space
      // Note: GGUF vocab might store it as bytes or utf8.
      // Llama 3 vocab is raw bytes usually?

      // Simple replacement for display
      size_t pos = token.find("\u2581");
      if (pos != std::string::npos) {
        token.replace(pos, 3, " ");
      }
      // Also <0x0A> style tokens

      text += token;
    }
  }
  return text;
}
