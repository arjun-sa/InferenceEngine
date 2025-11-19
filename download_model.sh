#!/bin/bash

echo "=========================================="
echo "  Download Real Llama Model for Testing"
echo "=========================================="
echo ""

# Create models directory
mkdir -p models

echo "To test with a real Llama 3 model, you need to download a GGUF file."
echo ""
echo "Options:"
echo "  1. Small test model (~500MB):"
echo "     https://huggingface.co/QuantFactory/Meta-Llama-3-8B-Instruct-GGUF/resolve/main/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf"
echo ""
echo "  2. Tiny model for quick testing (~100MB):"
echo "     https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
echo ""
echo "Download command example:"
echo "  curl -L -o models/model.gguf <URL>"
echo ""
echo "After downloading, update test_generation.mm to load:"
echo "  model.load(\"models/model.gguf\")"
echo ""

# Optionally download TinyLlama automatically
read -p "Download TinyLlama 1.1B automatically? (y/n): " choice
if [ "$choice" = "y" ] || [ "$choice" = "Y" ]; then
    echo ""
    echo "Downloading TinyLlama 1.1B Q4_K_M (~100MB)..."
    curl -L -o models/tinyllama-1.1b.gguf \
        "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ Model downloaded successfully!"
        echo "File: models/tinyllama-1.1b.gguf"
        echo ""
        echo "To use it, update your test to load this file instead of test.gguf"
    else
        echo "❌ Download failed"
    fi
fi
