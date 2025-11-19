#include "gguf.hpp"
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

GGUFLoader::GGUFLoader(const std::string &path)
    : path(path), fd(-1), data(nullptr), size(0) {}

GGUFLoader::~GGUFLoader() {
  if (data != MAP_FAILED && data != nullptr) {
    munmap(data, size);
  }
  if (fd != -1) {
    close(fd);
  }
}

template <typename T> T GGUFLoader::read(size_t &offset) {
  T val = *reinterpret_cast<T *>((char *)data + offset);
  offset += sizeof(T);
  return val;
}

std::string GGUFLoader::readString(size_t &offset) {
  uint64_t len = read<uint64_t>(offset);
  if (offset + len > size) {
    std::cerr << "String read out of bounds: offset=" << offset << ", len=" << len << ", filesize=" << size << std::endl;
    return "";
  }
  std::string str((char *)data + offset, len);
  offset += len;
  return str;
}

bool GGUFLoader::load() {
  fd = open(path.c_str(), O_RDONLY);
  if (fd == -1) {
    std::cerr << "Failed to open file: " << path << std::endl;
    return false;
  }

  struct stat sb;
  if (fstat(fd, &sb) == -1) {
    std::cerr << "Failed to get file size" << std::endl;
    return false;
  }
  size = sb.st_size;

  data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (data == MAP_FAILED) {
    std::cerr << "Failed to mmap file" << std::endl;
    return false;
  }

  size_t offset = 0;

  // 1. Magic
  uint32_t magic = read<uint32_t>(offset);
  if (magic != 0x46554747) { // "GGUF"
    std::cerr << "Invalid magic number: " << std::hex << magic << std::endl;
    return false;
  }

  // 2. Version
  version = read<uint32_t>(offset);
  std::cout << "GGUF Version: " << version << std::endl;

  // 3. Tensor Count & KV Count
  uint64_t tensorCount = read<uint64_t>(offset);
  uint64_t kvCount = read<uint64_t>(offset);


  // 4. Read KV Pairs
  for (uint64_t i = 0; i < kvCount; ++i) {
    std::string key = readString(offset);
    uint32_t type = read<uint32_t>(offset);

    GGUFValue val;
    val.type = type;

    switch (type) {
    case GGUF_TYPE_UINT8:
      val.u8 = read<uint8_t>(offset);
      break;
    case GGUF_TYPE_INT8:
      val.i8 = read<int8_t>(offset);
      break;
    case GGUF_TYPE_UINT16:
      val.u16 = read<uint16_t>(offset);
      break;
    case GGUF_TYPE_INT16:
      val.i16 = read<int16_t>(offset);
      break;
    case GGUF_TYPE_UINT32:
      val.u32 = read<uint32_t>(offset);
      break;
    case GGUF_TYPE_INT32:
      val.i32 = read<int32_t>(offset);
      break;
    case GGUF_TYPE_FLOAT32:
      val.f32 = read<float>(offset);
      break;
    case GGUF_TYPE_UINT64:
      val.u64 = read<uint64_t>(offset);
      break;
    case GGUF_TYPE_INT64:
      val.i64 = read<int64_t>(offset);
      break;
    case GGUF_TYPE_FLOAT64:
      val.f64 = read<double>(offset);
      break;
    case GGUF_TYPE_BOOL:
      val.b = read<bool>(offset);
      break;
    case GGUF_TYPE_STRING:
      val.str = readString(offset);
      break;
    case GGUF_TYPE_ARRAY: {
      uint32_t itemType = read<uint32_t>(offset);
      uint64_t len = read<uint64_t>(offset);

      if (itemType == GGUF_TYPE_STRING) {
        val.arr_str.reserve(len);
        for (uint64_t j = 0; j < len; ++j) {
          std::string s = readString(offset);
          if (s.empty() && offset >= size) {
            std::cerr << "Failed to read string " << j << " of " << len << std::endl;
            break;
          }
          val.arr_str.push_back(s);
        }
      } else if (itemType == GGUF_TYPE_FLOAT32) {
        val.arr_f32.reserve(len);
        if (offset + len * sizeof(float) > size) {
          std::cerr << "Float array read would exceed file bounds!" << std::endl;
          std::cerr << "  offset=" << offset << ", len=" << len << ", size needed=" << (len * sizeof(float)) << ", filesize=" << size << std::endl;
          break;
        }
        for (uint64_t j = 0; j < len; ++j) {
          val.arr_f32.push_back(read<float>(offset));
        }
      } else {
        // Skip other array types for now
        size_t itemSize = 0;
        switch (itemType) {
        case GGUF_TYPE_UINT32:
          itemSize = 4;
          break;
        case GGUF_TYPE_INT32:
          itemSize = 4;
          break;
        case GGUF_TYPE_UINT64:
          itemSize = 8;
          break;
        case GGUF_TYPE_INT64:
          itemSize = 8;
          break;
        case GGUF_TYPE_BOOL:
          itemSize = 1;
          break;
        default:
          itemSize = 1;
          break; // Warning
        }
        offset += len * itemSize;
      }
      break;
    }
    default:
      std::cerr << "Unknown GGUF type: " << type << std::endl;
      break;
    }

    kvPairs[key] = val;
  }

  // 5. Read Tensor Info
  for (uint64_t i = 0; i < tensorCount; ++i) {
    GGUFTensorInfo info;
    info.name = readString(offset);
    uint32_t n_dims = read<uint32_t>(offset);

    for (uint32_t j = 0; j < n_dims; ++j) {
      info.dimensions.push_back(read<uint64_t>(offset));
    }

    info.type = read<uint32_t>(offset);
    info.offset = read<uint64_t>(offset);

    tensors.push_back(info);
    tensorMap[info.name] = tensors.size() - 1;
  }

  // 6. Align offset to 32 bytes
  size_t alignment = 32; // GGUF default alignment
  size_t padding = alignment - (offset % alignment);
  if (padding != alignment) {
    offset += padding;
  }

  // 7. Set data pointers
  char *baseData = (char *)data + offset;
  for (auto &t : tensors) {
    t.data = baseData + t.offset;
  }

  return true;
}

const GGUFTensorInfo *GGUFLoader::getTensor(const std::string &name) const {
  auto it = tensorMap.find(name);
  if (it != tensorMap.end()) {
    return &tensors[it->second];
  }
  return nullptr;
}
