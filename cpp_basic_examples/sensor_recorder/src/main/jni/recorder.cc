#include <jni.h>
#include <tango_client_api.h>
#include <tango_support.h>

#include "tango_dataset.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

enum Stream { kFisheye, kColor, kDepth, kStreamCount };
constexpr size_t kQueueBytes = 64 * 1024 * 1024;
constexpr int64_t kFisheyePeriod = 66666667;
constexpr int64_t kColorPeriod = 200000000;
constexpr uint32_t kColorWidth = 1280;
constexpr uint32_t kColorHeight = 720;
const char* const kNames[] = {"fisheye", "color", "depth"};

struct Frame {
  Stream stream;
  int64_t stamp;
  uint32_t width;
  uint32_t height;
  uint32_t format;
  std::vector<uint8_t> bytes;
};

std::mutex lock;
std::condition_variable ready;
std::deque<Frame> queue;
size_t queue_bytes = 0;
bool accepting = false;
bool connected = false;
bool dataset = false;
std::string session_path;
int64_t next_fisheye = 0;
int64_t next_color = 0;
jclass encoder_class = nullptr;
std::string error;
std::array<unsigned, kStreamCount> written;
std::array<unsigned, kStreamCount> dropped;
std::array<std::ofstream, kStreamCount> files;
std::thread writer;

template <typename T>
void Write(std::ofstream& file, const T& value) {
  file.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

std::string Status() {
  std::lock_guard<std::mutex> guard(lock);
  std::string status;
  if (dataset && accepting) {
    status += "Tango fisheye capture active. The phone will save up to 15 Hz when you stop.\n";
  } else if (!accepting && !written[kFisheye]) {
    status += "No fisheye frames were recorded.\n";
  }
  if (!error.empty()) {
    status += error;
  }
  return status;
}

struct AxisSample {
  int first;
  int second;
  float fraction;
};

AxisSample Sample(int index, int source_size, int target_size) {
  const float source = std::max(0.0f, (index + 0.5f) * source_size / target_size - 0.5f);
  const int first = std::min(static_cast<int>(source), source_size - 1);
  return {first, std::min(first + 1, source_size - 1), source - first};
}

void ResizePlane(const uint8_t* source, int width, int height, int channels,
                 uint8_t* target, int target_width, int target_height) {
  std::vector<AxisSample> columns;
  columns.reserve(target_width);
  for (int x = 0; x < target_width; ++x) {
    columns.push_back(Sample(x, width, target_width));
  }
  for (int y = 0; y < target_height; ++y) {
    const auto vertical = Sample(y, height, target_height);
    const auto* top = source + vertical.first * width * channels;
    const auto* bottom = source + vertical.second * width * channels;
    for (const auto& horizontal : columns) {
      for (int channel = 0; channel < channels; ++channel) {
        const int left = horizontal.first * channels + channel;
        const int right = horizontal.second * channels + channel;
        const float upper = top[left] + horizontal.fraction * (top[right] - top[left]);
        const float lower = bottom[left] + horizontal.fraction * (bottom[right] - bottom[left]);
        *target++ = static_cast<uint8_t>(upper + vertical.fraction * (lower - upper) + 0.5f);
      }
    }
  }
}

bool EncodeColor(JNIEnv* env, jmethodID encoder, Frame& frame) {
  if (!env) {
    return false;
  }
  const bool rgba = frame.format == 3;
  const size_t output_pixels = kColorWidth * kColorHeight;
  std::vector<uint8_t> resized(rgba ? output_pixels * 4 : output_pixels * 3 / 2);
  ResizePlane(frame.bytes.data(), frame.width, frame.height, rgba ? 4 : 1,
              resized.data(), kColorWidth, kColorHeight);
  if (!rgba) {
    ResizePlane(frame.bytes.data() + frame.width * frame.height,
                frame.width / 2, frame.height / 2, 2, resized.data() + output_pixels,
                kColorWidth / 2, kColorHeight / 2);
  }

  auto input = env->NewByteArray(resized.size());
  jbyteArray jpeg = nullptr;
  if (input) {
    env->SetByteArrayRegion(input, 0, resized.size(),
                            reinterpret_cast<const jbyte*>(resized.data()));
    if (!env->ExceptionCheck()) {
      jpeg = static_cast<jbyteArray>(env->CallStaticObjectMethod(
          encoder_class, encoder, input, static_cast<jboolean>(rgba),
          static_cast<jint>(kColorWidth), static_cast<jint>(kColorHeight)));
    }
    env->DeleteLocalRef(input);
  }
  bool encoded = false;
  if (jpeg) {
    const auto size = env->GetArrayLength(jpeg);
    if (size > 0) {
      frame.bytes.resize(size);
      env->GetByteArrayRegion(jpeg, 0, size, reinterpret_cast<jbyte*>(frame.bytes.data()));
      encoded = !env->ExceptionCheck();
    }
    env->DeleteLocalRef(jpeg);
  }
  if (env->ExceptionCheck()) {
    env->ExceptionDescribe();
    env->ExceptionClear();
  }
  if (encoded) {
    frame.width = kColorWidth;
    frame.height = kColorHeight;
    frame.format = 5;  // JPEG
  }
  return encoded;
}

void Writer(JavaVM* vm, jmethodID encoder) {
  JNIEnv* env = nullptr;
  const bool attached = vm->AttachCurrentThread(&env, nullptr) == JNI_OK;
  for (;;) {
    Frame frame;
    {
      std::unique_lock<std::mutex> guard(lock);
      ready.wait(guard, [] { return !accepting || !queue.empty(); });
      if (queue.empty()) {
        break;
      }
      frame = std::move(queue.front());
      queue_bytes -= frame.bytes.size();
      queue.pop_front();
    }

    auto& file = files[frame.stream];
    std::array<float, 16> pose;
    pose.fill(std::numeric_limits<float>::quiet_NaN());
    if (frame.stream != kFisheye) {
      TangoSupport_MatrixTransformData transform;
      auto camera = frame.stream == kColor ? TANGO_COORDINATE_FRAME_CAMERA_COLOR
                                           : TANGO_COORDINATE_FRAME_CAMERA_DEPTH;
      if (TangoSupport_getMatrixTransformAtTime(
              frame.stamp / 1e9, TANGO_COORDINATE_FRAME_START_OF_SERVICE, camera,
              TANGO_SUPPORT_ENGINE_TANGO, TANGO_SUPPORT_ENGINE_TANGO,
              TANGO_SUPPORT_ROTATION_0, &transform) == TANGO_SUCCESS &&
          transform.status_code == TANGO_POSE_VALID) {
        std::copy_n(transform.matrix, pose.size(), pose.begin());
      }
    }
    if (frame.stream == kColor && !EncodeColor(attached ? env : nullptr, encoder, frame)) {
      std::lock_guard<std::mutex> guard(lock);
      ++dropped[kColor];
      if (error.empty()) {
        error = "A color frame could not be encoded as JPEG.";
      }
      continue;
    }

    Write(file, frame.stamp);
    Write(file, frame.width);
    Write(file, frame.height);
    Write(file, frame.format);
    Write(file, static_cast<uint32_t>(frame.bytes.size()));
    Write(file, pose);
    file.write(reinterpret_cast<const char*>(frame.bytes.data()), frame.bytes.size());

    std::lock_guard<std::mutex> guard(lock);
    if (!file) {
      error = std::string("Write failed: ") + kNames[frame.stream];
      accepting = false;
      queue.clear();
      queue_bytes = 0;
      break;
    }
    ++written[frame.stream];
  }
  if (attached) {
    vm->DetachCurrentThread();
  }
}

// The callback buffer belongs to Tango. Copy it before returning.
void Camera(void*, TangoCameraId id, const TangoImageBuffer* image) {
  if (!image || !image->data || !std::isfinite(image->timestamp) ||
      image->timestamp <= 0) {
    return;
  }
  const Stream stream = id == TANGO_CAMERA_FISHEYE ? kFisheye : kColor;
  const int64_t stamp = std::llround(image->timestamp * 1e9);
  const size_t width = image->width;
  const size_t height = image->height;
  const size_t stride = image->stride;
  std::lock_guard<std::mutex> guard(lock);
  const int64_t next_frame = stream == kFisheye ? next_fisheye : next_color;
  if (!accepting || stamp < next_frame) {
    return;
  }
  const bool rgba = image->format == TANGO_HAL_PIXEL_FORMAT_RGBA_8888;
  const bool nv21 = image->format == TANGO_HAL_PIXEL_FORMAT_YCrCb_420_SP;
  const bool yv12 = image->format == TANGO_HAL_PIXEL_FORMAT_YV12;
  const size_t row_bytes = width * (rgba ? 4 : 1);
  if (!width || !height || width > 8192 || height > 8192 ||
      stride < row_bytes || (!rgba && !nv21 && !yv12) ||
      (stream == kColor && !rgba && ((width | height) & 1))) {
    ++dropped[stream];
    return;
  }

  const size_t chroma_bytes = stream == kColor && !rgba ? width * height / 2 : 0;
  const size_t size = row_bytes * height + chroma_bytes;
  if (queue_bytes + size > kQueueBytes) {
    ++dropped[stream];
    return;
  }

  // 1 = mono8, 2 = packed NV21, 3 = packed RGBA, 4 = float32 XYZC.
  const uint32_t format = rgba ? 3 : stream == kColor ? 2 : 1;
  Frame frame{stream, stamp, image->width, image->height, format,
              std::vector<uint8_t>(size)};
  for (size_t row = 0; row < height; ++row) {
    std::memcpy(frame.bytes.data() + row * row_bytes, image->data + row * stride, row_bytes);
  }
  if (chroma_bytes) {
    const uint8_t* chroma = image->data + height * stride;
    uint8_t* output = frame.bytes.data() + width * height;
    if (nv21) {
      for (size_t row = 0; row < height / 2; ++row) {
        std::memcpy(output + row * width, chroma + row * stride, width);
      }
    } else {
      const size_t chroma_stride = (stride / 2 + 15) & ~size_t(15);
      const uint8_t* u = chroma + chroma_stride * height / 2;
      for (size_t row = 0; row < height / 2; ++row) {
        for (size_t col = 0; col < width / 2; ++col) {
          output[row * width + 2 * col] = chroma[row * chroma_stride + col];
          output[row * width + 2 * col + 1] = u[row * chroma_stride + col];
        }
      }
    }
  }
  if (stream == kFisheye) {
    next_fisheye = stamp + kFisheyePeriod;
  } else {
    next_color = stamp + kColorPeriod;
  }
  queue_bytes += size;
  queue.push_back(std::move(frame));
  ready.notify_one();
}

void Depth(void*, const TangoPointCloud* cloud) {
  if (!cloud || !cloud->points || !cloud->num_points ||
      !std::isfinite(cloud->timestamp) || cloud->timestamp <= 0) {
    return;
  }
  const size_t size = cloud->num_points * sizeof(cloud->points[0]);
  std::lock_guard<std::mutex> guard(lock);
  if (!accepting) {
    return;
  }
  if (queue_bytes + size > kQueueBytes) {
    ++dropped[kDepth];
    return;
  }
  Frame frame{kDepth, std::llround(cloud->timestamp * 1e9), cloud->num_points,
              1, 4, std::vector<uint8_t>(size)};
  std::memcpy(frame.bytes.data(), cloud->points, size);
  queue_bytes += size;
  queue.push_back(std::move(frame));
  ready.notify_one();
}

void Stop(JNIEnv* env) {
  {
    std::lock_guard<std::mutex> guard(lock);
    accepting = false;
  }
  ready.notify_one();
  if (writer.joinable()) {
    writer.join();
  }
  if (encoder_class) {
    env->DeleteGlobalRef(encoder_class);
    encoder_class = nullptr;
  }
  if (connected) {
    TangoService_disconnect();
    connected = false;
  }
  for (auto& file : files) {
    if (file.is_open()) {
      file.close();
      if (!file) {
        error = "Recording file could not be finalized";
      }
    }
  }
}

bool SaveCalibration(const std::string& path) {
  std::ofstream calibration(path + "/color_calibration.txt");
  TangoCameraIntrinsics camera;
  if (!calibration || TangoService_getCameraIntrinsics(TANGO_CAMERA_COLOR, &camera)
      != TANGO_SUCCESS || !camera.width || !camera.height) {
    return false;
  }
  const double scale_x = double(kColorWidth) / camera.width;
  const double scale_y = double(kColorHeight) / camera.height;
  calibration << std::setprecision(17) << kColorWidth << ' ' << kColorHeight << ' '
      << camera.calibration_type << ' ' << camera.fx * scale_x << ' ' << camera.fy * scale_y << ' '
      << (camera.cx + 0.5) * scale_x - 0.5 << ' ' << (camera.cy + 0.5) * scale_y - 0.5;
  for (double coefficient : camera.distortion) {
    calibration << ' ' << coefficient;
  }
  calibration << '\n';
  calibration.close();
  return bool(calibration);
}

void WriteCameraMetadata(std::ostream& out, TangoCameraId id, const char* name) {
  TangoCameraIntrinsics camera{};
  const auto status = TangoService_getCameraIntrinsics(id, &camera);
  out << "\"" << name << "\":{\"api_status\":" << status;
  if (status == TANGO_SUCCESS && camera.width && camera.height &&
      std::isfinite(camera.fx) && std::isfinite(camera.fy) &&
      std::isfinite(camera.cx) && std::isfinite(camera.cy) &&
      std::all_of(std::begin(camera.distortion), std::end(camera.distortion),
                  [](double value) { return std::isfinite(value); })) {
    out << ",\"width\":" << camera.width << ",\"height\":" << camera.height
        << ",\"model\":" << camera.calibration_type
        << ",\"fx\":" << camera.fx << ",\"fy\":" << camera.fy
        << ",\"cx\":" << camera.cx << ",\"cy\":" << camera.cy << ",\"distortion\":[";
    for (size_t i = 0; i < 5; ++i) {
      if (i) out << ',';
      out << camera.distortion[i];
    }
    out << ']';
  }
  out << '}';
}

void WriteImuExtrinsic(std::ostream& out, TangoCoordinateFrameType frame, const char* name) {
  TangoPoseData pose{};
  const TangoCoordinateFramePair pair{TANGO_COORDINATE_FRAME_IMU, frame};
  const auto status = TangoService_getPoseAtTime(0.0, pair, &pose);
  out << "\"" << name << "\":{\"api_status\":" << status;
  if (status == TANGO_SUCCESS) {
    out << ",\"pose_status\":" << pose.status_code;
    if (pose.status_code == TANGO_POSE_VALID &&
        std::all_of(std::begin(pose.translation), std::end(pose.translation),
                    [](double value) { return std::isfinite(value); }) &&
        std::all_of(std::begin(pose.orientation), std::end(pose.orientation),
                    [](double value) { return std::isfinite(value); })) {
      out << ",\"translation_m\":[" << pose.translation[0] << ',' << pose.translation[1]
          << ',' << pose.translation[2] << "],\"rotation_xyzw\":["
          << pose.orientation[0] << ',' << pose.orientation[1] << ','
          << pose.orientation[2] << ',' << pose.orientation[3] << ']';
    }
  }
  out << '}';
}

bool SaveTangoMetadata(const std::string& path) {
  std::ofstream out(path + "/tango_hardware.json");
  if (!out) {
    return false;
  }
  out << std::setprecision(17)
      << "{\n\"schema_version\":1,\n\"camera_intrinsics\":{\n";
  WriteCameraMetadata(out, TANGO_CAMERA_FISHEYE, "fisheye");
  out << ",\n";
  WriteCameraMetadata(out, TANGO_CAMERA_COLOR, "color");
  out << ",\n";
  WriteCameraMetadata(out, TANGO_CAMERA_DEPTH, "depth");
  out << ",\n";
  WriteCameraMetadata(out, TANGO_CAMERA_RGBIR, "rgbir");
  out << "\n},\n\"imu_from_frame\":{\n";
  WriteImuExtrinsic(out, TANGO_COORDINATE_FRAME_CAMERA_FISHEYE, "fisheye");
  out << ",\n";
  WriteImuExtrinsic(out, TANGO_COORDINATE_FRAME_CAMERA_COLOR, "color");
  out << ",\n";
  WriteImuExtrinsic(out, TANGO_COORDINATE_FRAME_CAMERA_DEPTH, "depth");
  out << ",\n";
  WriteImuExtrinsic(out, TANGO_COORDINATE_FRAME_DEVICE, "device");
  out << "\n},\n\"recording\":{\"color_width\":" << kColorWidth
      << ",\"color_height\":" << kColorHeight << ",\"color_min_interval_ns\":" << kColorPeriod
      << ",\"fisheye_min_interval_ns\":" << kFisheyePeriod
      << ",\"fish_from_tango_dataset\":" << (dataset ? "true" : "false");
  auto current = TangoService_getConfig(TANGO_CONFIG_CURRENT);
  if (current) {
    double period = 0;
    int32_t elements = 0;
    if (TangoConfig_getDouble(current, "depth_period_in_seconds", &period) == TANGO_SUCCESS &&
        std::isfinite(period)) {
      out << ",\"nominal_depth_period_s\":" << period;
    }
    if (TangoConfig_getInt32(current, "max_point_cloud_elements", &elements) == TANGO_SUCCESS) {
      out << ",\"max_point_cloud_elements\":" << elements;
    }
    TangoConfig_free(current);
  }
  out << "}\n}\n";
  out.close();
  return bool(out);
}

const char* Start(JNIEnv* env, jclass activity, jobject binder, const std::string& path,
                  bool permit_dataset) {
  session_path = path;
  dataset = false;
  if (TangoService_setBinder(env, binder) != TANGO_SUCCESS) {
    return "Cannot attach to Tango service";
  }
  TangoConfig config = TangoService_getConfig(TANGO_CONFIG_DEFAULT);
  if (!config) {
    return "Cannot get Tango configuration";
  }
  const bool configured =
      TangoConfig_setBool(config, "config_enable_depth", true) == TANGO_SUCCESS &&
      TangoConfig_setInt32(config, "config_depth_mode", TANGO_POINTCLOUD_XYZC) == TANGO_SUCCESS &&
      TangoConfig_setBool(config, "config_enable_color_camera", true) == TANGO_SUCCESS;
  TangoConfig_setBool(config, "config_enable_low_latency_imu_integration", true);
  const bool callbacks = configured &&
      TangoService_connectOnPointCloudAvailable(Depth) == TANGO_SUCCESS &&
      TangoService_connectOnFrameAvailable(TANGO_CAMERA_COLOR, nullptr, Camera) == TANGO_SUCCESS;
  if (!callbacks) {
    TangoConfig_free(config);
    return "Cannot enable Tango color and depth callbacks";
  }
  const bool direct = TangoService_connectOnFrameAvailable(
      TANGO_CAMERA_FISHEYE, nullptr, Camera) == TANGO_SUCCESS;
  if (!direct) {
    dataset = permit_dataset &&
        TangoConfig_setInt32(config, "config_dataset_recording_mode",
                             TANGO_RECORDING_MODE_MOTION_TRACKING_AND_FISHEYE) == TANGO_SUCCESS &&
        TangoConfig_setString(config, "config_datasets_path",
                              (path + "/tango").c_str()) == TANGO_SUCCESS &&
        TangoConfig_setBool(config, "config_enable_dataset_recording", true) == TANGO_SUCCESS;
    if (!dataset) {
      TangoConfig_free(config);
      return "Direct fisheye is unavailable. Allow Tango dataset permission and retry.";
    }
  }
  const auto result = TangoService_connect(&queue, config);
  TangoConfig_free(config);
  if (result != TANGO_SUCCESS) {
    return result == TANGO_NO_DATASET_PERMISSION
        ? "Tango dataset permission was denied"
        : "Cannot start Tango color/depth capture";
  }
  connected = true;
  TangoSupport_initialize(TangoService_getPoseAtTime, TangoService_getCameraIntrinsics);
  if (!SaveCalibration(path)) {
    return "Cannot save color camera calibration";
  }
  if (!SaveTangoMetadata(path)) {
    return "Cannot save Tango hardware metadata";
  }
  JavaVM* vm = nullptr;
  const auto encoder = env->GetStaticMethodID(activity, "encodeColorJpeg", "([BZII)[B");
  if (!encoder || env->GetJavaVM(&vm) != JNI_OK) {
    if (env->ExceptionCheck()) {
      env->ExceptionClear();
    }
    return "Cannot initialize the color JPEG encoder";
  }
  encoder_class = static_cast<jclass>(env->NewGlobalRef(activity));
  if (!encoder_class) {
    if (env->ExceptionCheck()) {
      env->ExceptionClear();
    }
    return "Cannot initialize the color JPEG encoder";
  }
  error.clear();
  for (int stream = 0; stream < kStreamCount; ++stream) {
    files[stream].open(path + "/" + kNames[stream] + ".bin", std::ios::binary);
    if (!files[stream]) {
      return "Cannot open recording files";
    }
  }
  {
    std::lock_guard<std::mutex> guard(lock);
    written.fill(0);
    dropped.fill(0);
    next_fisheye = 0;
    next_color = 0;
    accepting = true;
  }
  writer = std::thread(Writer, vm, encoder);
  return nullptr;
}
}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_projecttango_examples_recorder_RecorderActivity_nativeStart(
    JNIEnv* env, jclass activity, jobject binder, jstring path, jboolean permit_dataset) {
  const char* directory = env->GetStringUTFChars(path, nullptr);
  if (!directory) {
    return nullptr;
  }
  const std::string output(directory);
  env->ReleaseStringUTFChars(path, directory);
  const char* failure = Start(env, activity, binder, output, permit_dataset);
  if (failure) {
    Stop(env);
    return env->NewStringUTF(failure);
  }
  return nullptr;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_projecttango_examples_recorder_RecorderActivity_nativeStop(JNIEnv* env, jclass) {
  Stop(env);
  if (dataset) {
    try {
      written[kFisheye] = ExportDatasetFisheye(session_path, kFisheyePeriod);
    } catch (const std::exception& failure) {
      error = std::string("Could not save 15 Hz fisheye: ") + failure.what()
          + ". Original Tango files kept in the session's tango directory.";
    }
  }
  return env->NewStringUTF(Status().c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_projecttango_examples_recorder_RecorderActivity_nativeStatus(JNIEnv* env, jclass) {
  return env->NewStringUTF(Status().c_str());
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_com_projecttango_examples_recorder_RecorderActivity_nativeCounts(JNIEnv* env, jclass) {
  constexpr jsize size = 2 * kStreamCount + 1;
  jlong samples[size];
  {
    std::lock_guard<std::mutex> guard(lock);
    for (int stream = 0; stream < kStreamCount; ++stream) {
      samples[stream] = written[stream];
      samples[stream + kStreamCount] = dropped[stream];
    }
    samples[2 * kStreamCount] = dataset;
  }
  jlongArray result = env->NewLongArray(size);
  if (result) {
    env->SetLongArrayRegion(result, 0, size, samples);
  }
  return result;
}
