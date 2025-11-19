#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

// GGUF Value Types
enum GGUFValueType {
  GGUF_TYPE_UINT8 = 0,
  GGUF_TYPE_INT8 = 1,
  GGUF_TYPE_UINT16 = 2,
  GGUF_TYPE_INT16 = 3,
  GGUF_TYPE_UINT32 = 4,
  GGUF_TYPE_INT32 = 5,
  GGUF_TYPE_FLOAT32 = 6,
  GGUF_TYPE_BOOL = 7,
  GGUF_TYPE_STRING = 8,
  GGUF_TYPE_ARRAY = 9,
  GGUF_TYPE_UINT64 = 10,
  GGUF_TYPE_INT64 = 11,
  GGUF_TYPE_FLOAT64 = 12,
};

// GGML Tensor Types (Data types for weights)
enum GGMLType {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q4_1 = 3,
  // ... add others as needed
  GGML_TYPE_Q5_0 = 6,
  GGML_TYPE_Q5_1 = 7,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q8_1 = 9,
  // ...
  GGML_TYPE_I8,
  GGML_TYPE_I16,
  GGML_TYPE_I32,
};

// Tensor Info
struct GGUFTensorInfo {
  std::string name;
  std::vector<uint64_t> dimensions;
  uint32_t type;   // GGUF Type (e.g., Q4_0, F16)
  uint64_t offset; // Offset in the file data section
  void *data;      // Pointer to data in memory (mmap)
};

class GGUFLoader {
public:
  GGUFLoader(const std::string &path);
  ~GGUFLoader();

  bool load();

  const std::vector<GGUFTensorInfo> &getTensors() const { return tensors; }
  const GGUFTensorInfo *getTensor(const std::string &name) const;

private:
  std::string path;
  int fd;
  void *data;
  size_t size;

  uint32_t version;
  std::vector<GGUFTensorInfo> tensors;
  std::map<std::string, size_t> tensorMap; // Name -> Index in tensors vector

  // KV Pairs Storage
  struct GGUFValue {
    uint32_t type;
    // Primitive values
    uint8_t u8;
    int8_t i8;
    uint16_t u16;
    int16_t i16;
    uint32_t u32;
    int32_t i32;
    float f32;
    uint64_t u64;
    int64_t i64;
    double f64;
    bool b;
    // Complex types
    std::string str;
    std::vector<std::string> arr_str; // For vocab
    std::vector<float> arr_f32;       // For scores
                                      // Add other array types if needed
  };
  std::map<std::string, GGUFValue> kvPairs;

  // Helper to read data from current offset
  template <typename T> T read(size_t &offset);
  std::string readString(size_t &offset);

public:
  bool hasKey(const std::string &key) const { return kvPairs.count(key); }
  const GGUFValue *getKey(const std::string &key) const {
    auto it = kvPairs.find(key);
    return (it != kvPairs.end()) ? &it->second : nullptr;
  }

  // Typed getters
  std::string getString(const std::string &key) const {
    auto *val = getKey(key);
    return (val && val->type == GGUF_TYPE_STRING) ? val->str : "";
  }

  const std::vector<std::string> &getStringArray(const std::string &key) const {
    static const std::vector<std::string> empty;
    auto *val = getKey(key);
    return (val && val->type == GGUF_TYPE_ARRAY) ? val->arr_str : empty;
  }

  const std::vector<float> &getFloatArray(const std::string &key) const {
    static const std::vector<float> empty;
    auto *val = getKey(key);
    return (val && val->type == GGUF_TYPE_ARRAY) ? val->arr_f32 : empty;
  }

  uint32_t getUInt32(const std::string &key) const {
    auto *val = getKey(key);
    return (val && val->type == GGUF_TYPE_UINT32) ? val->u32 : 0;
  }

  float getFloat(const std::string &key) const {
    auto *val = getKey(key);
    return (val && val->type == GGUF_TYPE_FLOAT32) ? val->f32 : 0.0f;
  }
};
