#include "tango_dataset.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <sys/stat.h>
#include <vector>

namespace {
constexpr uint8_t kMessage = 2;
constexpr uint8_t kBagHeader = 3;
constexpr uint8_t kChunk = 5;
constexpr uint8_t kConnection = 7;
constexpr uint32_t kMaxHeader = 1024 * 1024;
constexpr uint32_t kMaxChunk = 64 * 1024 * 1024;

struct Record {
  std::map<std::string, std::string> header;
  std::streamoff payload;
  uint32_t size;

  const std::string& field(const std::string& name) const {
    auto it = header.find(name);
    if (it == header.end()) {
      throw std::runtime_error("Missing ROS bag header field: " + name);
    }
    return it->second;
  }
};

struct Frame {
  int64_t stamp;
  std::string path;
  std::streamoff pixels;
  uint32_t width;
  uint32_t height;
  uint32_t stride;
};

void Read(std::istream& input, char* data, size_t size) {
  if (!input.read(data, size)) {
    throw std::runtime_error("Incomplete ROS bag");
  }
}

uint64_t LittleEndian(const char* bytes, size_t count) {
  uint64_t value = 0;
  for (size_t i = 0; i < count; ++i) {
    value |= uint64_t(static_cast<uint8_t>(bytes[i])) << (8 * i);
  }
  return value;
}

uint64_t Number(const std::string& field, size_t bytes) {
  if (field.size() != bytes) {
    throw std::runtime_error("Invalid ROS bag integer field");
  }
  return LittleEndian(field.data(), bytes);
}

uint32_t Uint32(std::istream& input) {
  char bytes[4];
  Read(input, bytes, sizeof(bytes));
  return LittleEndian(bytes, sizeof(bytes));
}

std::string String(std::istream& input, uint32_t size) {
  if (size > kMaxHeader) {
    throw std::runtime_error("Oversized ROS bag header");
  }
  std::string value(size, '\0');
  if (size) {
    Read(input, &value[0], size);
  }
  return value;
}

Record ReadRecord(std::istream& input, std::streamoff end) {
  Record record;
  const std::string head = String(input, Uint32(input));
  for (size_t pos = 0; pos < head.size();) {
    if (head.size() - pos < 4) {
      throw std::runtime_error("Incomplete ROS bag field size");
    }
    const size_t size = LittleEndian(head.data() + pos, 4);
    pos += 4;
    if (size > head.size() - pos) {
      throw std::runtime_error("Incomplete ROS bag field");
    }
    const std::string field = head.substr(pos, size);
    const size_t equals = field.find('=');
    if (equals == std::string::npos) {
      throw std::runtime_error("Invalid ROS bag field");
    }
    record.header.emplace(field.substr(0, equals), field.substr(equals + 1));
    pos += size;
  }
  record.size = Uint32(input);
  record.payload = input.tellg();
  if (record.payload < 0 || record.payload > end || record.size > end - record.payload) {
    throw std::runtime_error("Incomplete ROS bag record");
  }
  return record;
}

int64_t ReadImageHeader(std::istream& input) {
  Uint32(input);  // sequence
  const uint32_t seconds = Uint32(input);
  const uint32_t nanoseconds = Uint32(input);
  String(input, Uint32(input));  // frame_id
  if (nanoseconds >= 1000000000) {
    throw std::runtime_error("Invalid Tango image timestamp");
  }
  return int64_t(seconds) * 1000000000 + nanoseconds;
}

Frame ReadFrame(std::istream& input, const std::string& path, std::streamoff end) {
  const int64_t metadata_stamp = ReadImageHeader(input);
  char metadata[16];  // exposure (int64), camera mask and format (uint32)
  Read(input, metadata, sizeof(metadata));
  const int64_t image_stamp = ReadImageHeader(input);
  const uint32_t height = Uint32(input);
  const uint32_t width = Uint32(input);
  std::string encoding = String(input, Uint32(input));
  for (auto& byte : encoding) {
    if (byte >= 'A' && byte <= 'Z') {
      byte += 'a' - 'A';
    }
  }
  char is_bigendian;
  Read(input, &is_bigendian, 1);
  const uint32_t stride = Uint32(input);
  const uint32_t size = Uint32(input);
  const std::streamoff pixels = input.tellg();
  if ((encoding != "mono8" && encoding != "8uc1") || !height || !width ||
      stride < width || uint64_t(height) * stride != size || size > kMaxChunk ||
      pixels < 0 || pixels > end || size > end - pixels) {
    throw std::runtime_error("Unsupported or incomplete Tango fisheye frame");
  }
  return Frame{image_stamp ? image_stamp : metadata_stamp, path, pixels, width, height, stride};
}

bool FisheyeTopic(const std::string& topic) {
  return topic == "feature_tracking_primary/data" || topic == "/feature_tracking_primary/data";
}

void ScanBag(const std::string& path, std::vector<Frame>& frames) {
  std::ifstream input(path, std::ios::binary);
  input.seekg(0, std::ios::end);
  const std::streamoff end = input.tellg();
  input.seekg(0);
  std::string version;
  if (!std::getline(input, version) || version != "#ROSBAG V2.0") {
    throw std::runtime_error("Unsupported Tango dataset version");
  }
  const auto header = ReadRecord(input, end);
  if (Number(header.field("op"), 1) != kBagHeader) {
    throw std::runtime_error("Missing ROS bag file header");
  }
  const std::streamoff first = header.payload + header.size;
  const uint64_t index = Number(header.field("index_pos"), 8);
  std::map<uint32_t, bool> connections;
  const bool has_index = index >= static_cast<uint64_t>(first) &&
                         index < static_cast<uint64_t>(end);
  if (has_index) {
    input.seekg(index);
    const auto count = Number(header.field("conn_count"), 4);
    for (uint64_t i = 0; i < count; ++i) {
      const auto record = ReadRecord(input, end);
      if (Number(record.field("op"), 1) == kConnection) {
        connections[Number(record.field("conn"), 4)] = FisheyeTopic(record.field("topic"));
      }
      input.seekg(record.payload + record.size);
    }
  }

  input.seekg(first);
  const std::streamoff chunks_end = has_index ? static_cast<std::streamoff>(index) : end;
  while (input.tellg() < chunks_end) {
    const auto record = ReadRecord(input, chunks_end);
    const std::streamoff next = record.payload + record.size;
    if (Number(record.field("op"), 1) == kChunk) {
      if (record.field("compression") != "none" || record.size > kMaxChunk) {
        throw std::runtime_error("Unsupported Tango dataset chunk compression");
      }
      while (input.tellg() < next) {
        const auto inner = ReadRecord(input, next);
        const auto op = Number(inner.field("op"), 1);
        if (op == kConnection) {
          connections[Number(inner.field("conn"), 4)] = FisheyeTopic(inner.field("topic"));
        } else if (op == kMessage && connections[Number(inner.field("conn"), 4)]) {
          auto frame = ReadFrame(input, path, inner.payload + inner.size);
          if (frame.stamp > 0) {
            frames.push_back(std::move(frame));
          }
        }
        input.seekg(inner.payload + inner.size);
      }
    }
    input.seekg(next);
  }
}

void FindBags(const std::string& path, std::vector<std::string>& bags) {
  DIR* directory = opendir(path.c_str());
  if (!directory) {
    return;
  }
  while (const dirent* entry = readdir(directory)) {
    const std::string name = entry->d_name;
    if (name == "." || name == "..") {
      continue;
    }
    const std::string child = path + "/" + name;
    struct stat stat_buffer;
    if (lstat(child.c_str(), &stat_buffer) != 0) {
      continue;
    }
    if (S_ISDIR(stat_buffer.st_mode)) {
      FindBags(child, bags);
    } else if (S_ISREG(stat_buffer.st_mode) && name.size() > 4 &&
               name.compare(name.size() - 4, 4, ".bag") == 0) {
      bags.push_back(child);
    }
  }
  closedir(directory);
}

template <typename T>
void Write(std::ofstream& file, const T& value) {
  file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
}  // namespace

unsigned ExportDatasetFisheye(const std::string& session, int64_t period) {
  std::vector<std::string> bags;
  FindBags(session + "/tango", bags);
  std::sort(bags.begin(), bags.end());
  std::vector<Frame> frames;
  for (const auto& path : bags) {
    ScanBag(path, frames);
  }
  if (frames.empty()) {
    throw std::runtime_error("Tango dataset contains no usable fisheye frames");
  }
  std::stable_sort(frames.begin(), frames.end(),
                   [](const Frame& a, const Frame& b) { return a.stamp < b.stamp; });

  const std::string temporary = session + "/fisheye.partial";
  const std::string target = session + "/fisheye.bin";
  try {
    std::ofstream output(temporary, std::ios::binary);
    unsigned written = 0;
    int64_t last = 0;
    std::string open_path;
    std::ifstream source;
    std::array<float, 16> no_pose;
    no_pose.fill(std::numeric_limits<float>::quiet_NaN());
    for (const auto& frame : frames) {
      if (written && frame.stamp - last < period) {
        continue;
      }
      if (open_path != frame.path) {
        source.close();
        source.open(frame.path, std::ios::binary);
        open_path = frame.path;
      }
      source.seekg(frame.pixels);
      std::vector<char> rows(size_t(frame.height) * frame.stride);
      Read(source, rows.data(), rows.size());
      Write(output, frame.stamp);
      Write(output, frame.width);
      Write(output, frame.height);
      Write(output, uint32_t(1));  // mono8
      Write(output, frame.width * frame.height);
      Write(output, no_pose);
      for (uint32_t row = 0; row < frame.height; ++row) {
        output.write(rows.data() + size_t(row) * frame.stride, frame.width);
      }
      if (!output) {
        throw std::runtime_error("Cannot save rate-limited fisheye frames");
      }
      last = frame.stamp;
      ++written;
    }
    output.close();
    if (!output || std::rename(temporary.c_str(), target.c_str()) != 0) {
      throw std::runtime_error("Cannot finalize rate-limited fisheye stream");
    }
    // These bags are scratch files created for this session by Tango Core.
    for (const auto& path : bags) {
      std::remove(path.c_str());
    }
    return written;
  } catch (...) {
    std::remove(temporary.c_str());
    throw;
  }
}
