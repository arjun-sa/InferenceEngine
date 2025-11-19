#pragma once

// Model Configuration
// Change this to switch between different models for all tests
#define MODEL_PATH "models/SmolLM2-1.7B-Instruct.F32.gguf"

// Available models (uncomment the one you want to use):
// #define MODEL_PATH "test.gguf"                      // Small F32 test model
// #define MODEL_PATH "models/tinyllama-1.1b.gguf"     // TinyLlama Q4_K_M (requires quantization)
// #define MODEL_PATH "models/llama-f32.gguf"          // Production F32 model

// Test Configuration
#define MAX_SEQ_LEN 128
#define BATCH_SIZE 1
#define NUM_GENERATION_STEPS 10
