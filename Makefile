# Makefile
CXX = clang++
CXXFLAGS = -std=c++17 -O3 -fobjc-arc
LDFLAGS = -framework Metal -framework Foundation -framework QuartzCore

SRC = src/engine.mm src/scheduler.mm src/gguf.cpp src/llama.mm
OBJ = $(SRC:.mm=.o)
OBJ := $(OBJ:.cpp=.o)
TARGET = engine

# Metal Library (Runtime compilation used instead)
# METAL_SRC = src/kernels.metal
# METAL_LIB = default.metallib

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(LDFLAGS) -o $@ $^

%.o: %.mm
	$(CXX) $(CXXFLAGS) -c $< -o $@

test_gguf: src/test_gguf.o src/gguf.o
	$(CXX) $(LDFLAGS) -o $@ $^

test_llama: src/test_llama.o src/llama.o src/gguf.o
	$(CXX) $(LDFLAGS) -o $@ $^

test_kernels: src/test_kernels.o
	$(CXX) $(LDFLAGS) -o $@ $^

test_executor: src/test_executor.o src/executor.o src/llama.o src/gguf.o src/scheduler.o
	$(CXX) $(LDFLAGS) -o $@ $^

test_generation: src/test_generation.o src/executor.o src/llama.o src/gguf.o src/scheduler.o src/tokenizer.o
	$(CXX) $(LDFLAGS) -o test_generation src/test_generation.o src/executor.o src/llama.o src/gguf.o src/scheduler.o src/tokenizer.o

test_f32: src/test_f32.o src/executor.o src/llama.o src/gguf.o src/scheduler.o src/tokenizer.o
	$(CXX) $(LDFLAGS) -o test_f32 src/test_f32.o src/executor.o src/llama.o src/gguf.o src/scheduler.o src/tokenizer.o

chat: src/chat.o src/executor.o src/llama.o src/gguf.o src/scheduler.o src/tokenizer.o
	$(CXX) $(LDFLAGS) -o chat src/chat.o src/executor.o src/llama.o src/gguf.o src/scheduler.o src/tokenizer.o

src/tokenizer.o: src/tokenizer.cpp src/tokenizer.hpp
	$(CXX) $(CXXFLAGS) -c src/tokenizer.cpp -o src/tokenizer.o

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(METAL_LIB): $(METAL_SRC)
	xcrun -sdk macosx metal -c $(METAL_SRC) -o src/kernels.air
	xcrun -sdk macosx metallib src/kernels.air -o $@
	rm src/kernels.air

clean:
	rm -f $(OBJ) $(TARGET) $(METAL_LIB) src/kernels.air
