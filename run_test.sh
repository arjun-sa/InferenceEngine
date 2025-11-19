#!/bin/bash

echo "=========================================="
echo "   Llama 3 Inference Engine Test Suite"
echo "=========================================="
echo ""

# Regenerate test GGUF file
echo "📝 Generating test GGUF file..."
python3 tests/create_dummy_gguf.py
echo ""

# Run the inference test
echo "🚀 Running inference test..."
echo "=========================================="
./test_generation
EXIT_CODE=$?
echo "=========================================="
echo ""

# Report results
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ SUCCESS! All tests passed."
    echo ""
    echo "Your inference engine is working correctly:"
    echo "  • GGUF loading: ✅"
    echo "  • Model initialization: ✅"
    echo "  • Metal kernel compilation: ✅"
    echo "  • Tokenization: ✅"
    echo "  • Forward pass execution: ✅"
    echo "  • 10 generation steps completed: ✅"
    echo ""
else
    echo "❌ FAILED! Exit code: $EXIT_CODE"
    echo ""
fi

exit $EXIT_CODE
