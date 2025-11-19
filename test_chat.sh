#!/bin/bash
# Quick test of chat interface

echo "Testing chat interface with SmolLM2..."
echo ""

# Send a simple test message and quit
echo -e "Hello!\nquit" | timeout 60 ./chat

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Chat interface test passed!"
else
    echo ""
    echo "❌ Chat interface test failed (exit code $?)"
fi
