// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "onnxruntime_cxx_api.h"
#include "onnxruntime_session_options_config_keys.h"
#if !defined(ORT_MINIMAL_BUILD)
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <mutex>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>

#include "test/util/env_var_utils.h"

#include "test/unittest_util/qdq_test_utils.h"
#include "test/util/include/test_utils.h"
#include "test/util/include/test/test_environment.h"

#include "gtest/gtest.h"

// QNN SDK headers for platform attribute queries.
#include "HTP/QnnHtpDevice.h"
#include "QnnDevice.h"
#include "QnnInterface.h"
#include "QnnLog.h"
#include "QnnTypes.h"

#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC)) && !BUILD_QNN_EP_STATIC_LIB
#include <d3d12.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;
#endif  // _WIN32 && ...

namespace onnxruntime {
namespace test {

constexpr const char* kOnnxDomain = "";
// ONNX domain used by the QNN block-op test models.
constexpr const char* kQtiAiswDomain = "qti_aisw";
constexpr const char* kQnnExecutionProvider = "QNNExecutionProvider";
constexpr const char* kCpuExecutionProvider = "CPUExecutionProvider";

#define QNN_TEST_UNUSED_PARAMETER(x) (void)(x)

// Thread-safe capture of session diagnostics for assertions on EP-owned messages.
struct QnnTestLogCapture {
  mutable std::mutex mutex;
  std::vector<std::string> messages;
  void Push(const char* message) {
    std::lock_guard<std::mutex> lock(mutex);
    messages.emplace_back(message);
  }
  size_t CountContaining(std::string_view needle) const {
    std::lock_guard<std::mutex> lock(mutex);
    return std::count_if(messages.begin(), messages.end(), [needle](const auto& message) {
      return message.find(needle) != std::string::npos;
    });
  }
  static void ORT_API_CALL Log(void* param, OrtLoggingLevel, const char*, const char*, const char*, const char* message) {
    static_cast<QnnTestLogCapture*>(param)->Push(message);
  }
};

inline void AttachQnnTestLogCapture(Ort::SessionOptions& options, QnnTestLogCapture& capture) {
  Ort::ThrowOnError(Ort::GetApi().SetUserLoggingFunction(options, QnnTestLogCapture::Log, &capture));
  options.SetLogSeverityLevel(ORT_LOGGING_LEVEL_VERBOSE);
}

class QnnScopedTempDir {
 public:
  QnnScopedTempDir() {
    auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    auto sanitize = [](std::string s) {
      for (char& c : s) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
            c == '"' || c == '<' || c == '>' || c == '|') {
          c = '_';
        }
      }
      return s;
    };
    path_ = std::filesystem::temp_directory_path() /
            (sanitize(info->test_suite_name()) + "_" + sanitize(info->name()));
    // Remove any stale state left by a previous crashed test run before
    // creating a fresh directory.
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_);
  }

  QnnScopedTempDir(const QnnScopedTempDir&) = delete;
  QnnScopedTempDir& operator=(const QnnScopedTempDir&) = delete;

  ~QnnScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

inline gsl::span<const std::byte> AsByteSpan(const void* data, size_t size) {
  return gsl::span<const std::byte>(reinterpret_cast<const std::byte*>(data), size);
}

inline gsl::span<const int64_t> AsSpan(std::initializer_list<int64_t> list) {
  return gsl::span<const int64_t>(list.begin(), list.size());
}

// Signature for function that builds a float32 model.
using GetTestModelFn = std::function<void(ModelTestBuilder& builder)>;
using ProviderOptions = std::unordered_map<std::string, std::string>;

// Holds a serialized model and the builder used to construct it.
struct ModelAndBuilder {
  std::string model_data;
  ModelTestBuilder builder;
};

// Builds a model via `model_build_fn` and serializes it into `result->model_data`.
void CreateModelInMemory(std::unique_ptr<ModelAndBuilder>& result,
                         const GetTestModelFn& model_build_fn,
                         int opset_version = 18);

// Forward declaration for QnnHTPBackendTests used in template functions below.
class QnnHTPBackendTests;

// Forward declaration of ConditionalCheckAndSkipTestOnLinuxARM64 — defined after QnnHTPBackendTests below.
template <typename QuantType = void>
inline bool ConditionalCheckAndSkipTestOnLinuxARM64(const ProviderOptions& qnn_options,
                                                    QnnHtpDevice_Arch_t arch,
                                                    std::string_view test_type,
                                                    std::string& skip_reason);

size_t SizeHelper(std::vector<int64_t> shape, size_t start, size_t end);
size_t SizeToDimension(std::vector<int64_t> shape, size_t dimension);
size_t SizeFromDimension(std::vector<int64_t> shape, size_t dimension);
size_t SizeOfShape(std::vector<int64_t> shape);

inline float RoundHalfToEven(float input) {
  if (!std::isfinite(input)) {
    return input;
  }
  // std::remainder returns x - n, where n is the integral value nearest to x. When |x - n| = 0.5, n is chosen to be even
  return input - std::remainderf(input, 1.f);
}

// Class that stores quantization params (scale, zero point).
// Has a static function that computes quantization parameters from a floating-point range.
template <typename QType = uint8_t>
struct QuantParams {
  float scale;
  QType zero_point;

  inline std::pair<float, float> CalcRminRmax() const {
    constexpr float qmin = static_cast<float>(std::numeric_limits<QType>::min());
    constexpr float qmax = static_cast<float>(std::numeric_limits<QType>::max());
    const float qrange = (qmax - qmin);
    const float rrange = this->scale * qrange;
    const float rmin = -(static_cast<float>(this->zero_point) - qmin) * this->scale;
    const float rmax = rrange + rmin;

    return {rmin, rmax};
  }

  inline bool IsSymmetric() const {
    constexpr float qmin = static_cast<float>(std::numeric_limits<QType>::min());
    constexpr float qmax = static_cast<float>(std::numeric_limits<QType>::max());
    float init_zero_point = (qmin + qmax) / 2.0;
    const QType symm_zero_point = static_cast<QType>(RoundHalfToEven(
        std::max(qmin, std::min(qmax, init_zero_point))));

    return this->zero_point == symm_zero_point;
  }

  static QuantParams<QType> Compute(float rmin, float rmax, bool symmetric = false) {
    return Compute(
        rmin,
        rmax,
        std::numeric_limits<QType>::min(),
        std::numeric_limits<QType>::max(),
        symmetric);
  }

  static QuantParams<QType> Compute(float rmin, float rmax, QType qmin, QType qmax, bool symmetric = false) {
    // Ensure a minimum range of 0.0001 (required by QNN)
    rmax = std::max(rmax, rmin + 0.0001f);

    // Both QNN and ORT require the range to include 0.0f
    rmin = std::min(rmin, 0.0f);
    rmax = std::max(rmax, 0.0f);

    if (symmetric) {
      const float abs_max = std::max(std::abs(rmin), std::abs(rmax));
      rmax = abs_max;
      rmin = -abs_max;
    }

    const float qmin_flt = qmin;
    const float qmax_flt = qmax;
    const float scale = (rmax - rmin) / (qmax_flt - qmin_flt);
    float initial_zero_point = 0.0f;

    if (symmetric) {
      // Symmetric uses same formula for zero-point as asymmetric, but we can cancel out terms for
      // increased numerical accuracy.
      initial_zero_point = (qmin_flt + qmax_flt) / 2.0f;
    } else {
      initial_zero_point = qmin_flt - (rmin / scale);
    }

    const QType zero_point = static_cast<QType>(RoundHalfToEven(std::max(qmin_flt,
                                                                         std::min(qmax_flt, initial_zero_point))));

    return QuantParams<QType>{scale, zero_point};
  }
};

// Utitity that converts quantization parameters from one type to another (e.g., uint8 to uint16).
template <typename SrcQType, typename DstQType>
inline QuantParams<DstQType> ConvertQuantParams(QuantParams<SrcQType> src_qparams) {
  std::pair<float, float> src_rmin_rmax = src_qparams.CalcRminRmax();
  return QuantParams<DstQType>::Compute(src_rmin_rmax.first, src_rmin_rmax.second, src_qparams.IsSymmetric());
}

// Signature for function that builds a QDQ model.
// The parameter `output_qparams` contains quantization parameters that *can* be used for the QDQ model output.
// These output quantization parameters are computed by first running the float32 model and determining the
// range of output values. Note that the function is able to overwrite the output_qparams parameter if necessary
// (Example: MaxPool must have identical input and output quantization params).
template <typename QuantType>
using GetTestQDQModelFn = std::function<void(ModelTestBuilder& builder,
                                             std::vector<QuantParams<QuantType>>& output_qparams)>;

// Computes quantization parameters for an array of floating-point values.
template <typename QType = uint8_t>
inline QuantParams<QType> GetDataQuantParams(gsl::span<const float> data, bool symmetric = false) {
  // Get min/max of raw data.
  float min_val = std::numeric_limits<float>::max();
  float max_val = std::numeric_limits<float>::min();

  for (auto val : data) {
    min_val = std::min(min_val, val);
    max_val = std::max(max_val, val);
  }

  return QuantParams<QType>::Compute(min_val, max_val, symmetric);
}

/**
 * Returns a float vector with data in the specified range. Uses linear interpolation to fill the elements in the array
 * and ensures that min_val, 0.0f, and max_val are all included.
 * TODO(adrianlizarraga): Should use this instead of random *float* test inputs for test repeatability/stability!
 *
 * \param min_val The minimum value.
 * \param max_val The maximum value.
 * \param num_elems The number of elements in the result. Should be at least 3 to include min, 0, and max.
 * \return A vector of floats with elements set to values in the specified range.
 */
std::vector<float> GetFloatDataInRange(float min_val, float max_val, size_t num_elems);

/**
 * Returns a float vector with sequential data.
 *
 * \param shape The tensor shape used to determine the number of values.
 * \param start The starting value.
 * \param step The step size.
 * \return A vector of sequential floats.
 */
std::vector<float> GetSequentialFloatData(const std::vector<int64_t>& shape, float start = 0.0f, float step = 1.0f);

// Class that defines an input that can be created with ModelTestBuilder.
// Defines whether the input is an initializer and if the data should be randomized or if
// set to an explicit value.
template <typename T>
struct TestInputDef {
  struct RawData {
    std::vector<T> data;
  };

  struct RandomData {
    T min;
    T max;
  };

  TestInputDef() = default;

  TestInputDef(bool is_optional) : is_optional_(is_optional) {};

  // Creates a random input definition. Specify its shape, whether it's an initializer, and
  // the min/max range.
  TestInputDef(std::vector<int64_t> shape, bool is_initializer, T rand_min, T rand_max)
      : shape_(std::move(shape)),
        data_info_(RandomData{rand_min, rand_max}),
        is_initializer_(is_initializer),
        has_range_override_(false),
        range_override_() {}

  // Create an input definition with explicit data. Specify its shape, whether it's an initializer,
  // and the raw data.
  TestInputDef(std::vector<int64_t> shape, bool is_initializer, std::vector<T> data)
      : shape_(std::move(shape)),
        data_info_(RawData{std::move(data)}),
        is_initializer_(is_initializer),
        has_range_override_(false),
        range_override_() {}

  TestInputDef(TestInputDef&& other) = default;
  TestInputDef(const TestInputDef& other) = default;

  TestInputDef& operator=(const TestInputDef& other) = default;
  TestInputDef& operator=(TestInputDef&& other) = default;

  // Overrides the range of input values reported by TestInputDef::GetRange().
  // This is useful when you want to quantize over a range that is larger or smaller
  // than the actual range of the data.
  //
  // Returns a reference to this object to allow chaining.
  TestInputDef& OverrideValueRange(T range_min, T range_max) {
    range_override_.first = range_min;
    range_override_.second = range_max;
    has_range_override_ = true;
    return *this;
  }

  const std::vector<int64_t>& GetShape() const {
    return shape_;
  }

  bool IsInitializer() const {
    return is_initializer_;
  }

  bool IsRandomData() const {
    return data_info_.index() == 1;
  }

  const RandomData& GetRandomDataInfo() const {
    return std::get<RandomData>(data_info_);
  }

  bool IsRawData() const {
    return data_info_.index() == 0;
  }

  const std::vector<T>& GetRawData() const {
    return std::get<RawData>(data_info_).data;
  }

  // Get the range of values represented by this input, which is necessary for computing quantization parameters.
  // For raw data, we return [min, max] of the elements.
  // For random data, we return [rand_min, rand_max].
  // Optionally, the user can override this range by using OverrideValueRange().
  std::pair<T, T> GetRange() const {
    if (has_range_override_) {
      return range_override_;
    }

    auto which_type = data_info_.index();
    std::pair<T, T> range;

    if (which_type == 0) {
      // Get min/max of raw data.
      range.first = std::numeric_limits<T>::max();
      range.second = std::numeric_limits<T>::min();

      for (auto val : std::get<RawData>(data_info_).data) {
        range.first = std::min(range.first, val);
        range.second = std::max(range.second, val);
      }
    } else {
      QNN_ASSERT(which_type == 1);
      RandomData rand_info = std::get<RandomData>(data_info_);
      range.first = rand_info.min;
      range.second = rand_info.max;
    }

    return range;
  }

  std::vector<std::pair<T, T>> GetRangePerChannel(size_t axis) const {
    auto which_type = data_info_.index();
    const size_t num_ranges = static_cast<size_t>(shape_.at(axis));

    // Random. All axis dims get the same ranges (rand_min -> rand_max)
    if (which_type == 1) {
      RandomData rand_info = std::get<RandomData>(data_info_);
      return std::vector<std::pair<T, T>>(num_ranges, std::pair<T, T>(rand_info.min, rand_info.max));
    }

    // Raw data. Get min/max per axis dim val
    QNN_ASSERT(which_type == 0);

    const std::vector<T>& raw_data = std::get<RawData>(data_info_).data;
    std::pair<T, T> init_range(std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest());
    std::vector<std::pair<T, T>> per_axis_ranges(num_ranges, init_range);
    size_t num_blocks = SizeToDimension(shape_, axis);
    size_t block_size = SizeFromDimension(shape_, axis + 1);

    size_t i = 0;
    for (size_t n = 0; n < num_blocks; n++) {
      for (size_t r = 0; r < num_ranges; r++) {
        for (size_t j = 0; j < block_size; j++) {
          std::pair<T, T>& range = per_axis_ranges[r];
          range.first = std::min(range.first, raw_data[i]);
          range.second = std::max(range.second, raw_data[i]);
          i++;
        }
      }
    }
    QNN_ASSERT(i == raw_data.size());

    return per_axis_ranges;
  }

  std::vector<std::pair<T, T>> GetRangePerBlock(int64_t block_size, int64_t axis) const {
    QNN_ASSERT(shape_.size() >= 2);
    QNN_ASSERT(axis == 0 || axis == 1);
    QNN_ASSERT(block_size > 0);

    const int64_t axis_dim = shape_[static_cast<size_t>(axis)];
    const int64_t non_axis_dim = shape_[static_cast<size_t>(1 - axis)];
    const int64_t num_blocks = (axis_dim + block_size - 1) / block_size;
    const size_t num_ranges = static_cast<size_t>(num_blocks * non_axis_dim);

    // Random data: all blocks share the same range.
    if (data_info_.index() == 1) {
      RandomData rand_info = std::get<RandomData>(data_info_);
      return std::vector<std::pair<T, T>>(num_ranges, std::pair<T, T>(rand_info.min, rand_info.max));
    }

    // Raw data: compute min/max per (block, channel) pair.
    const std::vector<T>& raw_data = std::get<RawData>(data_info_).data;
    const int64_t N = shape_[1];  // stride for row-major 2D indexing
    std::pair<T, T> init_range(std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest());
    std::vector<std::pair<T, T>> per_block_ranges(num_ranges, init_range);

    for (int64_t b = 0; b < num_blocks; ++b) {
      const int64_t block_start = b * block_size;
      const int64_t block_end = std::min(block_start + block_size, axis_dim);

      for (int64_t c = 0; c < non_axis_dim; ++c) {
        const int64_t range_idx = (axis == 0) ? (b * non_axis_dim + c) : (c * num_blocks + b);
        std::pair<T, T>& range = per_block_ranges[static_cast<size_t>(range_idx)];

        for (int64_t i = block_start; i < block_end; ++i) {
          const int64_t row = (axis == 0) ? i : c;
          const int64_t col = (axis == 0) ? c : i;
          T val = raw_data[static_cast<size_t>(row * N + col)];
          range.first = std::min(range.first, val);
          range.second = std::max(range.second, val);
        }
      }
    }

    return per_block_ranges;
  }

  bool IsOptional() const {
    return is_optional_;
  }

 private:
  std::vector<int64_t> shape_;
  std::variant<RawData, RandomData> data_info_;
  bool is_initializer_{false};
  bool has_range_override_{false};
  std::pair<T, T> range_override_;
  bool is_optional_{false};
};

// Convert a float input definition to a float16 input definition.
TestInputDef<Ort::Float16_t> ConvertToFP16InputDef(const TestInputDef<float>& input_def);

template <typename QType>
inline QuantParams<QType> GetTestInputQuantParams(const TestInputDef<float>& input_def, bool symmetric = false) {
  const std::pair<float, float> frange = input_def.GetRange();
  return QuantParams<QType>::Compute(frange.first, frange.second, symmetric);
}

template <typename QType>
inline QuantParams<QType> GetTestInputsQuantParams(const std::vector<TestInputDef<float>>& input_defs,
                                                   bool symmetric = false) {
  // We initialize the value using std::numeric_limits<float>::lowest() to ensure that negative values are
  // also handled correctly.
  std::pair<float, float> frange = {std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()};

  // Compute global range across all inputs
  for (const auto& input_def : input_defs) {
    const auto input_range = input_def.GetRange();
    frange.first = std::min(frange.first, input_range.first);
    frange.second = std::max(frange.second, input_range.second);
  }

  // Compute QuantParams using combined range.
  return QuantParams<QType>::Compute(frange.first, frange.second, symmetric);
}

template <typename QType>
static void GetTestInputQuantParamsPerChannel(const TestInputDef<float>& input_def, std::vector<float>& scales,
                                              std::vector<QType>& zero_points, size_t axis, bool symmetric = false) {
  const auto f32_ranges = input_def.GetRangePerChannel(axis);

  scales.reserve(f32_ranges.size());
  zero_points.reserve(f32_ranges.size());

  for (const auto& range : f32_ranges) {
    QuantParams<QType> params = QuantParams<QType>::Compute(range.first, range.second, symmetric);
    scales.push_back(params.scale);
    zero_points.push_back(params.zero_point);
  }
}

// Define functions to get the quantization parameters (i.e., scale/zp) for input data that will be quantized
// as int4 per-channel.
#define DEF_GET_INPUT_QPARAMS_PER_CHAN_INT4_FUNC(INT4x2_TYPE)                                                 \
  template <>                                                                                                 \
  inline void GetTestInputQuantParamsPerChannel<INT4x2_TYPE>(const TestInputDef<float>& input_def,            \
                                                             std::vector<float>& scales,                      \
                                                             std::vector<INT4x2_TYPE>& zero_points,           \
                                                             size_t axis, bool symmetric) {                   \
    using UnpackedType = typename INT4x2_TYPE::UnpackedType;                                                  \
    const auto f32_ranges = input_def.GetRangePerChannel(axis);                                               \
    const size_t num_ranges = f32_ranges.size();                                                              \
                                                                                                              \
    scales.resize(num_ranges);                                                                                \
    zero_points.resize(INT4x2_TYPE::CalcNumInt4Pairs(num_ranges));                                            \
                                                                                                              \
    for (size_t i = 0; i < num_ranges; i++) {                                                                 \
      const auto& range = f32_ranges[i];                                                                      \
      QuantParams<UnpackedType> params = QuantParams<UnpackedType>::Compute(range.first, range.second,        \
                                                                            INT4x2_TYPE::min_val,             \
                                                                            INT4x2_TYPE::max_val, symmetric); \
      scales[i] = params.scale;                                                                               \
                                                                                                              \
      size_t r = i >> 1;                                                                                      \
      size_t c = i & 0x1;                                                                                     \
      zero_points[r].SetElem(c, params.zero_point);                                                           \
    }                                                                                                         \
  }

DEF_GET_INPUT_QPARAMS_PER_CHAN_INT4_FUNC(Int4x2)
DEF_GET_INPUT_QPARAMS_PER_CHAN_INT4_FUNC(UInt4x2)

template <typename FloatType, typename QuantType>
static void QuantizeValues(gsl::span<const FloatType> input, gsl::span<QuantType> output, const std::vector<int64_t>& shape,
                           gsl::span<const FloatType> scales, gsl::span<const QuantType> zero_points,
                           std::optional<int64_t> axis) {
  const size_t input_rank = shape.size();
  const size_t num_elems = SizeOfShape(shape);
  QNN_ASSERT(input.size() == num_elems);
  QNN_ASSERT(output.size() == num_elems);

  size_t block_count = 1;
  size_t broadcast_dim = 1;
  size_t block_size = num_elems;

  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + input_rank : static_cast<size_t>(*axis);
    block_count = SizeToDimension(shape, axis_no_neg);
    broadcast_dim = shape[axis_no_neg];
    block_size = SizeFromDimension(shape, axis_no_neg + 1);
  }

  QNN_ASSERT(scales.size() == broadcast_dim);
  QNN_ASSERT(zero_points.empty() || zero_points.size() == broadcast_dim);

  size_t i = 0;

  for (size_t n = 0; n < block_count; n++) {
    for (size_t bd = 0; bd < broadcast_dim; bd++) {
      const QuantType zp = zero_points.empty() ? static_cast<QuantType>(0) : zero_points[bd];
      const FloatType scale = scales[bd];

      // Avoid ParQuantizeLinearStd (internal API). Use a simple reference quantization implementation:
      //   q = round(x / scale) + zp, clamped to [min(QType), max(QType)].
      //
      // NOTE: This is used only for generating test data/initializers.
      const float qmin = static_cast<float>(std::numeric_limits<QuantType>::min());
      const float qmax = static_cast<float>(std::numeric_limits<QuantType>::max());

      for (size_t e = 0; e < block_size; e++) {
        const float x = static_cast<float>(input[i + e]);
        const float q_unclamped = RoundHalfToEven(x / static_cast<float>(scale)) + static_cast<float>(zp);
        const float q_clamped = std::min(qmax, std::max(qmin, q_unclamped));
        output[i + e] = static_cast<QuantType>(q_clamped);
      }

      i += block_size;
    }
  }
}

// Define functions to quantize input data to 4-bits. Quantization can be done per-tensor or per-channel.
// Avoid using ParQuantizeLinearStdS4/ParQuantizeLinearStdU4 (internal APIs). Use a simple reference
// quantization implementation that packs 2 int4/uint4 values per byte.
//
// For each element: q = round(x / scale) + zp, clamped to [min_val, max_val].
// Values are then packed into Int4x2/UInt4x2 (2 elements per byte).
template <>
inline void QuantizeValues<float, Int4x2>(gsl::span<const float> input,
                                          gsl::span<Int4x2> output,
                                          const std::vector<int64_t>& shape,
                                          gsl::span<const float> scales,
                                          gsl::span<const Int4x2> zero_points,
                                          std::optional<int64_t> axis) {
  const size_t input_rank = shape.size();
  const size_t num_int4_elems = SizeOfShape(shape);
  QNN_ASSERT(input.size() == num_int4_elems);
  QNN_ASSERT(output.size() == Int4x2::CalcNumInt4Pairs(num_int4_elems));

  size_t block_count = 1;
  size_t broadcast_dim = 1;
  size_t block_size = num_int4_elems;

  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + input_rank : static_cast<size_t>(*axis);
    block_count = SizeToDimension(shape, axis_no_neg);
    broadcast_dim = shape[axis_no_neg];
    block_size = SizeFromDimension(shape, axis_no_neg + 1);
  }

  QNN_ASSERT(scales.size() == broadcast_dim);
  QNN_ASSERT(zero_points.empty() || zero_points.size() == Int4x2::CalcNumInt4Pairs(broadcast_dim));

  std::fill(output.begin(), output.end(), Int4x2{});

  size_t i = 0;
  for (size_t n = 0; n < block_count; n++) {
    for (size_t bd = 0; bd < broadcast_dim; bd++) {
      const auto [zp_pair_idx, zp_elem_idx] = Int4x2::GetTensorElemIndices(bd);
      const int8_t zp = !zero_points.empty() ? zero_points[zp_pair_idx].GetElem(zp_elem_idx) : static_cast<int8_t>(0);
      const float scale = scales[bd];

      for (size_t e = 0; e < block_size; e++, i++) {
        const float q_unclamped = RoundHalfToEven(input[i] / scale) + static_cast<float>(zp);
        const float q_clamped = std::min(static_cast<float>(Int4x2::max_val),
                                         std::max(static_cast<float>(Int4x2::min_val), q_unclamped));
        const int8_t q = static_cast<int8_t>(q_clamped);

        const auto [out_pair_idx, out_elem_idx] = Int4x2::GetTensorElemIndices(i);
        output[out_pair_idx].SetElem(out_elem_idx, q);
      }
    }
  }
  QNN_ASSERT(i == (block_count * broadcast_dim * block_size));
}

template <>
inline void QuantizeValues<float, UInt4x2>(gsl::span<const float> input,
                                           gsl::span<UInt4x2> output,
                                           const std::vector<int64_t>& shape,
                                           gsl::span<const float> scales,
                                           gsl::span<const UInt4x2> zero_points,
                                           std::optional<int64_t> axis) {
  const size_t input_rank = shape.size();
  const size_t num_uint4_elems = SizeOfShape(shape);
  QNN_ASSERT(input.size() == num_uint4_elems);
  QNN_ASSERT(output.size() == UInt4x2::CalcNumInt4Pairs(num_uint4_elems));

  size_t block_count = 1;
  size_t broadcast_dim = 1;
  size_t block_size = num_uint4_elems;

  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + input_rank : static_cast<size_t>(*axis);
    block_count = SizeToDimension(shape, axis_no_neg);
    broadcast_dim = shape[axis_no_neg];
    block_size = SizeFromDimension(shape, axis_no_neg + 1);
  }

  QNN_ASSERT(scales.size() == broadcast_dim);
  QNN_ASSERT(zero_points.empty() || zero_points.size() == UInt4x2::CalcNumInt4Pairs(broadcast_dim));

  std::fill(output.begin(), output.end(), UInt4x2{});

  size_t i = 0;
  for (size_t n = 0; n < block_count; n++) {
    for (size_t bd = 0; bd < broadcast_dim; bd++) {
      const auto [zp_pair_idx, zp_elem_idx] = UInt4x2::GetTensorElemIndices(bd);
      const uint8_t zp = !zero_points.empty() ? zero_points[zp_pair_idx].GetElem(zp_elem_idx) : static_cast<uint8_t>(0);
      const float scale = scales[bd];

      for (size_t e = 0; e < block_size; e++, i++) {
        const float q_unclamped = RoundHalfToEven(input[i] / scale) + static_cast<float>(zp);
        const float q_clamped = std::min(static_cast<float>(UInt4x2::max_val),
                                         std::max(static_cast<float>(UInt4x2::min_val), q_unclamped));
        const uint8_t q = static_cast<uint8_t>(q_clamped);

        const auto [out_pair_idx, out_elem_idx] = UInt4x2::GetTensorElemIndices(i);
        output[out_pair_idx].SetElem(out_elem_idx, q);
      }
    }
  }
  QNN_ASSERT(i == (block_count * broadcast_dim * block_size));
}

// Computes per-block quantization parameters for a weight tensor.
template <typename QType>
static void GetTestInputQuantParamsBlockQuant(
    const TestInputDef<float>& input_def,
    std::vector<float>& scales,
    std::vector<QType>& zero_points,
    int64_t block_size,
    int64_t axis,
    bool symmetric = true) {
  const auto f32_ranges = input_def.GetRangePerBlock(block_size, axis);

  scales.reserve(f32_ranges.size());
  zero_points.reserve(f32_ranges.size());

  for (const auto& range : f32_ranges) {
    QuantParams<QType> params = QuantParams<QType>::Compute(range.first, range.second, symmetric);
    scales.push_back(params.scale);
    zero_points.push_back(params.zero_point);
  }
}

// Specialization for Int4x2/UInt4x2: zero_points are packed
#define DEF_GET_INPUT_QPARAMS_BLOCK_QUANT_INT4_FUNC(INT4x2_TYPE)                                                 \
  template <>                                                                                                    \
  inline void GetTestInputQuantParamsBlockQuant<INT4x2_TYPE>(const TestInputDef<float>& input_def,               \
                                                             std::vector<float>& scales,                         \
                                                             std::vector<INT4x2_TYPE>& zero_points,              \
                                                             int64_t block_size, int64_t axis, bool symmetric) { \
    using UnpackedType = typename INT4x2_TYPE::UnpackedType;                                                     \
    const auto f32_ranges = input_def.GetRangePerBlock(block_size, axis);                                        \
    const size_t num_ranges = f32_ranges.size();                                                                 \
                                                                                                                 \
    scales.resize(num_ranges);                                                                                   \
    zero_points.resize(INT4x2_TYPE::CalcNumInt4Pairs(num_ranges));                                               \
                                                                                                                 \
    for (size_t i = 0; i < num_ranges; i++) {                                                                    \
      const auto& range = f32_ranges[i];                                                                         \
      QuantParams<UnpackedType> params = QuantParams<UnpackedType>::Compute(range.first, range.second,           \
                                                                            INT4x2_TYPE::min_val,                \
                                                                            INT4x2_TYPE::max_val, symmetric);    \
      scales[i] = params.scale;                                                                                  \
                                                                                                                 \
      size_t r = i >> 1;                                                                                         \
      size_t c = i & 0x1;                                                                                        \
      zero_points[r].SetElem(c, params.zero_point);                                                              \
    }                                                                                                            \
  }

DEF_GET_INPUT_QPARAMS_BLOCK_QUANT_INT4_FUNC(Int4x2)
DEF_GET_INPUT_QPARAMS_BLOCK_QUANT_INT4_FUNC(UInt4x2)

// Quantizes a weight tensor using per-block scales.
template <typename FloatType, typename QType>
static void QuantizeValuesBlockQuant(
    gsl::span<const FloatType> input,
    std::vector<QType>& output,
    const std::vector<int64_t>& shape,
    const std::vector<float>& scales,
    const std::vector<QType>& zero_points,
    int64_t block_size,
    int64_t axis) {
  QNN_ASSERT(shape.size() >= 2);
  QNN_ASSERT(axis == 0 || axis == 1);

  const int64_t K = shape[0];
  const int64_t N = shape[1];
  const int64_t axis_dim = shape[static_cast<size_t>(axis)];
  const int64_t non_axis_dim = shape[static_cast<size_t>(1 - axis)];
  const int64_t num_blocks = (axis_dim + block_size - 1) / block_size;

  const size_t num_elems = static_cast<size_t>(K * N);
  QNN_ASSERT(input.size() == num_elems);
  output.resize(num_elems);

  const float qmin = static_cast<float>(std::numeric_limits<QType>::min());
  const float qmax = static_cast<float>(std::numeric_limits<QType>::max());

  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N; ++n) {
      const float val = static_cast<float>(input[static_cast<size_t>(k * N + n)]);
      const int64_t b = (axis == 0) ? (k / block_size) : (n / block_size);
      const int64_t c = (axis == 0) ? n : k;
      const int64_t scale_idx = (axis == 0) ? (b * non_axis_dim + c) : (c * num_blocks + b);
      const float scale = scales[static_cast<size_t>(scale_idx)];
      const QType zp = zero_points.empty() ? static_cast<QType>(0) : zero_points[static_cast<size_t>(scale_idx)];
      const float q_unclamped = RoundHalfToEven(val / scale) + static_cast<float>(zp);
      output[static_cast<size_t>(k * N + n)] = static_cast<QType>(std::min(qmax, std::max(qmin, q_unclamped)));
    }
  }
}

// Specialization for Int4x2: packed output, max_val = 7, min_val = -8.
template <>
inline void QuantizeValuesBlockQuant<float, Int4x2>(
    gsl::span<const float> input,
    std::vector<Int4x2>& output,
    const std::vector<int64_t>& shape,
    const std::vector<float>& scales,
    const std::vector<Int4x2>& zero_points,
    int64_t block_size,
    int64_t axis) {
  QNN_ASSERT(shape.size() >= 2);
  QNN_ASSERT(axis == 0 || axis == 1);

  const int64_t K = shape[0];
  const int64_t N = shape[1];
  const int64_t axis_dim = shape[static_cast<size_t>(axis)];
  const int64_t non_axis_dim = shape[static_cast<size_t>(1 - axis)];
  const int64_t num_blocks = (axis_dim + block_size - 1) / block_size;

  const size_t num_elems = static_cast<size_t>(K * N);
  QNN_ASSERT(input.size() == num_elems);
  output.resize(Int4x2::CalcNumInt4Pairs(num_elems));
  std::fill(output.begin(), output.end(), Int4x2{});

  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N; ++n) {
      const size_t elem_idx = static_cast<size_t>(k * N + n);
      const float val = input[elem_idx];
      const int64_t b = (axis == 0) ? (k / block_size) : (n / block_size);
      const int64_t c = (axis == 0) ? n : k;
      const int64_t scale_idx = (axis == 0) ? (b * non_axis_dim + c) : (c * num_blocks + b);
      const float scale = scales[static_cast<size_t>(scale_idx)];

      int8_t zp = 0;
      if (!zero_points.empty()) {
        const auto [zp_pair_idx, zp_elem_idx] = Int4x2::GetTensorElemIndices(static_cast<size_t>(scale_idx));
        zp = zero_points[zp_pair_idx].GetElem(zp_elem_idx);
      }

      const float q_unclamped = RoundHalfToEven(val / scale) + static_cast<float>(zp);
      const float q_clamped = std::min(static_cast<float>(Int4x2::max_val),
                                       std::max(static_cast<float>(Int4x2::min_val), q_unclamped));
      const auto [out_pair_idx, out_elem_idx] = Int4x2::GetTensorElemIndices(elem_idx);
      output[out_pair_idx].SetElem(out_elem_idx, static_cast<int8_t>(q_clamped));
    }
  }
}

// Specialization for UInt4x2: packed output, max_val = 15, min_val = 0.
template <>
inline void QuantizeValuesBlockQuant<float, UInt4x2>(
    gsl::span<const float> input,
    std::vector<UInt4x2>& output,
    const std::vector<int64_t>& shape,
    const std::vector<float>& scales,
    const std::vector<UInt4x2>& zero_points,
    int64_t block_size,
    int64_t axis) {
  QNN_ASSERT(shape.size() >= 2);
  QNN_ASSERT(axis == 0 || axis == 1);

  const int64_t K = shape[0];
  const int64_t N = shape[1];
  const int64_t axis_dim = shape[static_cast<size_t>(axis)];
  const int64_t non_axis_dim = shape[static_cast<size_t>(1 - axis)];
  const int64_t num_blocks = (axis_dim + block_size - 1) / block_size;

  const size_t num_elems = static_cast<size_t>(K * N);
  QNN_ASSERT(input.size() == num_elems);
  output.resize(UInt4x2::CalcNumInt4Pairs(num_elems));
  std::fill(output.begin(), output.end(), UInt4x2{});

  for (int64_t k = 0; k < K; ++k) {
    for (int64_t n = 0; n < N; ++n) {
      const size_t elem_idx = static_cast<size_t>(k * N + n);
      const float val = input[elem_idx];
      const int64_t b = (axis == 0) ? (k / block_size) : (n / block_size);
      const int64_t c = (axis == 0) ? n : k;
      const int64_t scale_idx = (axis == 0) ? (b * non_axis_dim + c) : (c * num_blocks + b);
      const float scale = scales[static_cast<size_t>(scale_idx)];

      uint8_t zp = 0;
      if (!zero_points.empty()) {
        const auto [zp_pair_idx, zp_elem_idx] = UInt4x2::GetTensorElemIndices(static_cast<size_t>(scale_idx));
        zp = zero_points[zp_pair_idx].GetElem(zp_elem_idx);
      }

      const float q_unclamped = RoundHalfToEven(val / scale) + static_cast<float>(zp);
      const float q_clamped = std::min(static_cast<float>(UInt4x2::max_val),
                                       std::max(static_cast<float>(UInt4x2::min_val), q_unclamped));
      const auto [out_pair_idx, out_elem_idx] = UInt4x2::GetTensorElemIndices(elem_idx);
      output[out_pair_idx].SetElem(out_elem_idx, static_cast<uint8_t>(q_clamped));
    }
  }
}

// Refer to test_autoep_utils.h for leveraging unique pointer to unregister plugin EP.
using RegisteredEpDeviceUniquePtr = std::unique_ptr<const OrtEpDevice, std::function<void(const OrtEpDevice*)>>;

// Register QnnEP as plugin EP.
void RegisterQnnEpLibrary(RegisteredEpDeviceUniquePtr& registered_ep_device,
                          Ort::SessionOptions& session_options,
                          const std::string& registration_name,
                          const std::unordered_map<std::string, std::string>& ep_options,
                          bool simulated = false);

// RAII holder that ensures Ort::Session is destroyed before RegisteredEpDeviceUniquePtr.
// Construct after registering the EP and creating the session:
//
//   RegisteredEpDeviceUniquePtr ep;
//   RegisterQnnEpLibrary(ep, so, name, options);
//   ScopedOrtSession scoped(std::move(ep), Ort::Session(env, model_path, so));
//
// ORDER MATTERS — non-static members are destroyed in reverse declaration order,
// so ep_device_ is declared first (destroyed last) and session_ second (destroyed first).
class ScopedOrtSession {
 public:
  ScopedOrtSession(RegisteredEpDeviceUniquePtr ep, Ort::Session session)
      : ep_device_(std::move(ep)), session_(std::move(session)) {}

  ScopedOrtSession(const ScopedOrtSession&) = delete;
  ScopedOrtSession& operator=(const ScopedOrtSession&) = delete;
  ScopedOrtSession(ScopedOrtSession&&) = delete;
  ScopedOrtSession& operator=(ScopedOrtSession&&) = delete;

  Ort::Session& session() { return session_; }
  const Ort::Session& session() const { return session_; }
  const OrtEpDevice* ep_device() const { return ep_device_.get(); }

 private:
  // ORDER MATTERS — destroyed in reverse decl order: session_ first, then ep_device_.
  RegisteredEpDeviceUniquePtr ep_device_;
  Ort::Session session_;
};

/**
 * Inferences a given serialized model. Returns output values via an out-param.
 *
 * \param model_data The serialized ONNX model to inference.
 * \param log_id The logger ID.
 * \param provider_options provider options key value pair.
 * \param expected_ep_assignment Describes "which nodes" should be assigned to the EP.
 * \param feeds The input feeds.
 * \param output_vals Initialized to the inference results.
 * \param is_qnn_ep Ture: QNN EP is used. False: CPU EP is used (default).
 * \param session_option_pairs extra session options.
 */
void InferenceModelCPU(const std::string& model_data,
                       const char* log_id,
                       std::unordered_map<std::string, Ort::Value>& feeds,
                       std::vector<Ort::Value>& output_vals,
                       std::optional<GraphOptimizationLevel> graph_optimization_level = std::nullopt,
                       Ort::CustomOpDomain* custom_op_domain = nullptr);

void InferenceModel(const std::string& model_data,
                    const char* log_id,
                    const ProviderOptions& provider_options,
                    ExpectedEPNodeAssignment expected_ep_assignment,
                    std::unordered_map<std::string, Ort::Value>& feeds,
                    std::vector<Ort::Value>& output_vals,
                    OrtLoggingLevel log_severity = OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                    const std::unordered_map<std::string, std::string>& session_option_pairs = {},
                    std::optional<GraphOptimizationLevel> graph_optimization_level = std::nullopt,
                    std::function<void(const Ort::Session&)>* graph_checker = nullptr,
                    Ort::CustomOpDomain* custom_op_domain = nullptr);

// Creates a session with the QNN EP for the given serialized model and verifies node-to-EP
// assignment, WITHOUT running inference. Use for the qti_aisw block ops (Buffer / StatefulLstm /
// StatefulGru), which have no CPU kernel (so there is no meaningful reference to compare against)
// and whose graphs compile on the QNN HTP backend but require real NPU hardware to finalize/run.
// The QNN EP factory supplies the qti_aisw placeholder schema, so the model loads even though
// these ops have no registered ONNX schema.
void VerifyQnnEpModelAssignment(const std::string& model_data,
                                const char* log_id,
                                const ProviderOptions& provider_options,
                                ExpectedEPNodeAssignment expected_ep_assignment,
                                OrtLoggingLevel log_severity = OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR);

// Creates a session without running the malformed model and checks that QNN EP
// declines the node during graph partitioning. RunQnnModelTest with
// ExpectedEPNodeAssignment::None still runs inference on the CPU fallback, even
// with verify_outputs=false. CPU kernels may reject malformed models at execution
// time, so use this helper to check rejection without running inference.
void VerifyMalformedNdIndexShapeIsRejected(const GetTestModelFn& build_model);

// Runs a stateful QNN model in one session. With a reset input it runs true, false, true and
// verifies that reset restores the initial state. Without one it runs twice and verifies that the
// BlockOp default reset=false retains state. The model must have an output sensitive to retained
// state. Pass nullptr for reset_input_name when the model omits the optional reset input.
void VerifyQnnStatefulResetBehavior(const GetTestModelFn& build_test_case,
                                    const char* log_id,
                                    const ProviderOptions& provider_options,
                                    int opset,
                                    const char* reset_input_name);

// Compares a stateful QNN RNN against an equivalent standard ONNX RNN on CPU. It runs the
// stateful model with reset=true, then with reset=false, and feeds the first QNN state outputs
// into the standard model for the second reference inference.
void VerifyQnnStatefulRnnNumerics(const GetTestModelFn& build_stateful_case,
                                  const GetTestModelFn& build_reference_case,
                                  const char* log_id,
                                  const ProviderOptions& provider_options,
                                  int opset,
                                  const char* reset_input_name,
                                  const std::vector<std::string>& reference_state_input_names,
                                  float abs_tolerance);

/**
 * If the ORT_UNIT_TEST_ENABLE_QNN_SAVER environment variable is enabled (set to 1), this function modifies
 * the QNN EP provider options to enable the QNN Saver backend, which dumps QNN API calls (and weights) to disk.
 *
 * - saver_output/saver_output.c: C file containing all QNN API calls.
 * - saver_output/params.bin: binary file containing all input/output/parameter tensor data provided during tensor
 *                            creation, op config validation, and graph execution.
 *
 * Enabling the QNN Saver backend has 2 note-worthy effects:
 * 1. All QNN API calls will succeed.
 * 2. Inference output returns dummy data.
 *
 * Because output files from QNN Saver are always overwritten, it is recommended to run individual unit tests via the
 * --gtest_filter command-line option. Ex: --gtest_filter=QnnHTPBackendTests.Resize_DownSample_Linear_AlignCorners
 *
 * \param qnn_options QNN EP provider options that may be modified to enable QNN Saver.
 */
void TryEnableQNNSaver(ProviderOptions& qnn_options);

struct QDQTolerance {
  // When comparing output activations between QNN EP and CPU EP (both running the QDQ model),
  // this value defines the maximum tolerable difference as a percentage of the output range.
  // Ex: (qdq@QNN_EP - qdq@CPU_EP) / (rmax_output - rmin_output) <= DEFAULT_QDQ_TOLERANCE.
  static constexpr float DEFAULT_QDQ_TOLERANCE = 0.004f;  // 0.4% is equivalent to 1 int8 quantization unit
                                                          // or 262 int16 quantization units.

  QDQTolerance() : value(DEFAULT_QDQ_TOLERANCE) {}
  explicit QDQTolerance(float tolerance) : value(tolerance) {}

  float value;
};

class QNNTestEnvironment {
 public:
  // Delete copy constructor and assignment operator
  QNNTestEnvironment(const QNNTestEnvironment&) = delete;
  QNNTestEnvironment& operator=(const QNNTestEnvironment&) = delete;

  // Static method to get the singleton instance
  static QNNTestEnvironment& GetInstance() {
    static QNNTestEnvironment instance;
    return instance;
  }

  bool dump_onnx() const { return dump_onnx_; }
  bool dump_json() const { return dump_json_; }
  bool dump_dlc() const { return dump_dlc_; }
  bool verbose() const { return verbose_; }

  std::filesystem::path CreateTestcaseDirs() {
    std::string test_suite_name = ::testing::UnitTest::GetInstance()->current_test_info()->test_suite_name();
    std::string test_name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
    std::filesystem::path output_dir = std::filesystem::current_path() / (test_suite_name + "_" + test_name);
    std::filesystem::create_directories(output_dir);

    return output_dir;
  }

 private:
  // Private constructor for singleton
  QNNTestEnvironment() {
    ParseEnvironmentVars();
  }

  // Helper function to check if an environment variable is set
  bool IsEnvVarSet(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr) {
      return false;
    }

    // Consider the variable set if it's not empty and not "0"
    return *value != '\0' && *value != '0';
  }

  void ParseEnvironmentVars() {
    if (IsEnvVarSet("QNN_DUMP_ONNX")) {
      std::cout << "[QNN only] ONNX model dumping enabled via environment variable." << std::endl;
      dump_onnx_ = true;
    }

    if (IsEnvVarSet("QNN_DUMP_JSON")) {
      std::cout << "[QNN only] Json QNN Graph dumping enabled via environment variable." << std::endl;
      dump_json_ = true;
    }

    if (IsEnvVarSet("QNN_DUMP_DLC")) {
      std::cout << "[QNN only] DLC dumping enabled via environment variable." << std::endl;
      dump_dlc_ = true;
    }

    if (IsEnvVarSet("QNN_VERBOSE")) {
      std::cout << "Verbose enabled via environment variable." << std::endl;
      verbose_ = true;
    }
  }

  bool dump_onnx_ = false;
  bool dump_json_ = false;
  bool dump_dlc_ = false;
  bool verbose_ = false;
};

template <typename QuantType>
void VerifyQDQOutput(const std::vector<Ort::Value>& cpu_qdq_outputs,
                     const std::vector<Ort::Value>& qnn_qdq_outputs,
                     const std::vector<Ort::Value>& cpu_f32_outputs,
                     const std::vector<QuantParams<QuantType>>& output_qparams,
                     const std::vector<gsl::span<const float>>& output_vals,
                     const std::vector<int32_t>& output_types,
                     const QDQTolerance& tolerance) {
  const size_t num_outputs = cpu_f32_outputs.size();
  ASSERT_EQ(cpu_qdq_outputs.size(), num_outputs);
  ASSERT_EQ(qnn_qdq_outputs.size(), num_outputs);

  // limit the error message count in case test with large data failed
  size_t max_error_count = 10;
  size_t error_count = 0;

  // Compare accuracy of QDQ results with float model.
  // QNN EP must be at least as accurate as CPU EP when running the QDQ model.
  const std::string base_output_name = "output_";
  for (size_t i = 0; i < num_outputs; i++) {
    std::string debug_output_name = base_output_name + std::to_string(i);
    // Get tensor info
    auto cpu_f32_info = cpu_f32_outputs[i].GetTensorTypeAndShapeInfo();
    auto cpu_qdq_info = cpu_qdq_outputs[i].GetTensorTypeAndShapeInfo();
    auto qnn_qdq_info = qnn_qdq_outputs[i].GetTensorTypeAndShapeInfo();

    ASSERT_EQ(cpu_qdq_info.GetElementType(), output_types[i]);
    ASSERT_EQ(qnn_qdq_info.GetElementType(), output_types[i]);

    if (output_types[i] == ONNX_NAMESPACE::TensorProto_DataType_FLOAT) {
      const size_t num_vals = output_vals[i].size();
      // Get data pointers using public API
      const float* cpu_f32_data = cpu_f32_outputs[i].GetTensorData<float>();
      const float* cpu_qdq_data = cpu_qdq_outputs[i].GetTensorData<float>();
      const float* qnn_qdq_data = qnn_qdq_outputs[i].GetTensorData<float>();
      // Create spans over the data
      gsl::span<const float> cpu_f32_vals(cpu_f32_data, cpu_f32_info.GetElementCount());
      gsl::span<const float> cpu_qdq_vals(cpu_qdq_data, cpu_qdq_info.GetElementCount());
      gsl::span<const float> qnn_qdq_vals(qnn_qdq_data, qnn_qdq_info.GetElementCount());

      constexpr QuantType qmin = std::numeric_limits<QuantType>::min();
      constexpr QuantType qmax = std::numeric_limits<QuantType>::max();
      const float output_range = output_qparams[i].scale * static_cast<float>(qmax - qmin);

      ASSERT_EQ(num_vals, cpu_qdq_vals.size());
      ASSERT_EQ(num_vals, qnn_qdq_vals.size());

      float max_f32_err = 0.0f;
      float max_qdq_err = 0.0f;
      bool print_accuracy_warning = false;

      for (size_t j = 0; j < num_vals && error_count < max_error_count; j++) {
        const float expected_val = cpu_f32_vals[j];  // f32@CPU_EP val ("ground-truth")
        const float qnn_qdq_val = qnn_qdq_vals[j];   // qdq@QNN_EP val
        const float cpu_qdq_val = cpu_qdq_vals[j];   // qdq@CPU_EP val

        // Get errors of qdq@CPU_EP and qdq@QNN_EP against f32@CPU_EP.
        const float cpu_err = std::fabs(expected_val - cpu_qdq_val);
        const float cpu_err_norm = cpu_err / output_range;
        const float qnn_err = std::fabs(expected_val - qnn_qdq_val);
        const float qnn_err_norm = qnn_err / output_range;

        // Also compare the QDQ values against each other.
        // This is equivalent to abs(qdq@QNN_EP - qdq@CPU_EP) / output_range
        const float qdq_vals_err_norm = std::fabs(qnn_err_norm - cpu_err_norm);

        // True if qdq@QNN_EP is at least as accurate as qdq@CPU_EP when compared to expected f32@CPU_EP value.
        const bool is_as_accurate_as_cpu_ep = qnn_err_norm <= cpu_err_norm;

        // True if the normalized difference between qdq@QNN_EP and qdq@CPU_EP is within tolerance.
        const bool qdq_vals_diff_within_tolerance = qdq_vals_err_norm <= tolerance.value;

        const bool passed_test = is_as_accurate_as_cpu_ep || qdq_vals_diff_within_tolerance;
        if (!passed_test) {
          ++error_count;
        }
        EXPECT_TRUE(passed_test)
            << "Inaccuracy detected for output '" << debug_output_name
            << "', element " << j
            << "\noutput_range=" << output_range << ", tolerance=" << (tolerance.value * 100) << "%"
            << ".\nExpected val (f32@CPU_EP): " << expected_val << "\n"
            << "qdq@QNN_EP val: " << qnn_qdq_val << " (err: " << qnn_err << ", err/output_range: "
            << qnn_err_norm * 100.0f << "%)\n"
            << "qdq@CPU_EP val: " << cpu_qdq_val << " (err: " << cpu_err << ", err/output_range: "
            << cpu_err_norm * 100.0f << "%)\n"
            << "abs(qdq@QNN_EP - qdq@CPU_EP) / output_range = " << qdq_vals_err_norm * 100.0f << "%";

        max_f32_err = std::max(max_f32_err, qnn_err_norm);
        max_qdq_err = std::max(max_qdq_err, qdq_vals_err_norm);
        if (passed_test && !is_as_accurate_as_cpu_ep && (qdq_vals_err_norm > QDQTolerance::DEFAULT_QDQ_TOLERANCE)) {
          print_accuracy_warning = true;
        }
      }

      if (print_accuracy_warning) {
        std::cerr << std::endl
                  << "[WARNING]: Output " << i
                  << " required larger tolerance to pass accuracy checks" << std::endl
                  << "Max normalized error against f32@CPU_EP = " << max_f32_err * 100.0f << "%" << std::endl
                  << "Max normalized error against qdq@CPU_EP = " << max_qdq_err * 100.0f << "%" << std::endl
                  << "Default tolerance = " << QDQTolerance::DEFAULT_QDQ_TOLERANCE * 100.0f << "%" << std::endl
                  << "Tolerance used = " << tolerance.value * 100.0f << "%" << std::endl;
      }
    } else {
      VerifyOutput(
          debug_output_name,
          cpu_f32_outputs[i],
          qnn_qdq_outputs[i],
          ElementwiseAbsoluteVerifier(1e-4f));
    }
  }
}

/**
 * Tests the accuracy of a QDQ model on QNN EP by runnning 3 inferences:
 *
 * 1. float model on CPU EP (baseline)
 * 2. QDQ model on CPU EP
 * 3. QDQ model on QNN EP
 *
 * This function checks that running the QDQ model on QNN EP (#3) is at least as accurate (+- small tolerance)
 * as running the QDQ model on CPU EP (#2). We primarily measure accuracy by comparing to the baseline (#1).
 *
 * \param f32_model_fn Function that builds the float model (baseline for comparison).
 * \param qdq_model_fn Function that builds the QDQ model (run by CPU EP and QNN EP).
 * \param qnn_options QNN EP provider options.
 * \param opset_version The opset version.
 * \param expected_ep_assignment Describes "which nodes" should be assigned to the EP.
 * \param tolerance The percent tolerance (as fraction) QNN EP results are allowed to differ from the QDQ model
 *                  on CPU EP. This tolerance is a percentage of the output range.
 * \param log_severity The logger's severity setting.
 * \param ep_graph_checker Function called on the Session after EP assignment. Used to check node
 *                         EP assignment via public API.
 */

// Helper macro to check if QuantType is a supported QDQ type
#define QNN_IS_SUPPORTED_QDQ_TYPE(QuantType)                                    \
  (std::is_same_v<QuantType, uint8_t> || std::is_same_v<QuantType, int8_t> ||   \
   std::is_same_v<QuantType, uint16_t> || std::is_same_v<QuantType, int16_t> || \
   std::is_same_v<QuantType, uint32_t> || std::is_same_v<QuantType, int32_t> || \
   std::is_same_v<QuantType, Int4x2> || std::is_same_v<QuantType, UInt4x2>)

// Macro for test skip logic based on provider options and architecture
// Parameters: qnn_options (const ProviderOptions&), arch (QnnHtpDevice_Arch_t),
//             test_type (QDQ, FP16, FP32, GPU), QuantType (optional, for QDQ tests)
// Only skips tests on Linux ARM64 (__aarch64__)
#if defined(__aarch64__)
#define CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(qnn_options, arch, test_type, ...)                                  \
  do {                                                                                                           \
    std::string skip_reason;                                                                                     \
    if (ConditionalCheckAndSkipTestOnLinuxARM64<__VA_ARGS__>((qnn_options), (arch), (test_type), skip_reason)) { \
      GTEST_SKIP() << skip_reason;                                                                               \
    }                                                                                                            \
  } while (0)
#else
#define CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(qnn_options, arch, test_type, ...) \
  do {                                                                          \
  } while (0)
#endif  // defined(__aarch64__)

template <typename QuantType>
inline void TestQDQModelAccuracy(const GetTestModelFn& f32_model_fn,
                                 const GetTestQDQModelFn<QuantType>& qdq_model_fn,
                                 ProviderOptions qnn_options, int opset_version,
                                 ExpectedEPNodeAssignment expected_ep_assignment,
                                 QDQTolerance tolerance = QDQTolerance(),
                                 OrtLoggingLevel log_severity = OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                 const std::string& qnn_ctx_model_path = "",
                                 const std::unordered_map<std::string, std::string>& session_option_pairs = {},
                                 std::optional<GraphOptimizationLevel> graph_optimization_level = std::nullopt,
                                 std::function<void(const Ort::Session&)>* qnn_ep_graph_checker = nullptr,
                                 Ort::CustomOpDomain* custom_op_domain = nullptr,
                                 bool skip_v68_qdq = true) {
  if (skip_v68_qdq) {
    CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(qnn_options, QNN_HTP_DEVICE_ARCH_V68, "QDQ", QuantType);
  }
  std::filesystem::path output_dir;
  if (QNNTestEnvironment::GetInstance().dump_onnx() ||
      QNNTestEnvironment::GetInstance().dump_dlc() ||
      QNNTestEnvironment::GetInstance().dump_json()) {
    output_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  }
  // Add kMSDomain to cover contrib op like Gelu
  const std::unordered_map<std::string, int> domain_to_version = {{"", opset_version}, {kMSDomain, 1}};

  // Create float model and serialize it to a string.
  ModelTestBuilder f32_helper;
  std::string f32_model_data;
  f32_model_fn(f32_helper);
  for (const auto& [domain, version] : domain_to_version) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{f32_helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  f32_helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  f32_helper.model_.SerializeToString(&f32_model_data);

  if (QNNTestEnvironment::GetInstance().dump_onnx()) {
    auto dump_path = output_dir / "dumped_f32_model.onnx";
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(f32_model_data.data(), static_cast<std::streamsize>(f32_model_data.size()));
  }

  // Run f32 model on CPU EP and collect outputs.
  std::vector<Ort::Value> cpu_f32_outputs;
  InferenceModelCPU(f32_model_data, "f32_model_logger", f32_helper.feeds_, cpu_f32_outputs, graph_optimization_level, custom_op_domain);
  ASSERT_FALSE(cpu_f32_outputs.empty());

  const size_t num_outputs = cpu_f32_outputs.size();

  // Compute output range(s) and quantization params.
  std::vector<QuantParams<QuantType>> output_qparams;
  std::vector<gsl::span<const float>> output_vals;
  std::vector<int32_t> output_types;
  output_qparams.resize(num_outputs);
  output_vals.resize(num_outputs);
  output_types.resize(num_outputs);

  for (size_t i = 0; i < num_outputs; i++) {
    auto tensor_type_info = cpu_f32_outputs[i].GetTensorTypeAndShapeInfo();
    auto elem_type = tensor_type_info.GetElementType();

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      const float* tensor_data = cpu_f32_outputs[i].GetTensorData<float>();
      size_t tensor_size = tensor_type_info.GetElementCount();
      output_vals[i] = gsl::span<const float>(tensor_data, tensor_size);
      output_qparams[i] = GetDataQuantParams<QuantType>(output_vals[i]);
    }

    output_types[i] = elem_type;
  }

  // Create QDQ model and serialize it to a string.
  ModelTestBuilder qdq_helper;
  std::string qdq_model_data;
  qdq_model_fn(qdq_helper, output_qparams);

  for (const auto& [domain, version] : domain_to_version) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{qdq_helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  qdq_helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);

  qdq_helper.model_.SerializeToString(&qdq_model_data);

  if (QNNTestEnvironment::GetInstance().dump_onnx()) {
    auto dump_path = output_dir / "dumped_qdq_model.onnx";
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(qdq_model_data.data(), static_cast<std::streamsize>(qdq_model_data.size()));
  }

  // Run QDQ model on CPU EP and collect outputs.
  std::vector<Ort::Value> cpu_qdq_outputs;
  InferenceModelCPU(qdq_model_data, "qdq_model_logger", qdq_helper.feeds_, cpu_qdq_outputs, graph_optimization_level, custom_op_domain);

  qnn_options["dump_json_qnn_graph"] = "1";

  if (QNNTestEnvironment::GetInstance().dump_dlc()) {
    qnn_options["dump_qnn_ir_dlc"] = "1";
    qnn_options["dump_qnn_ir_dlc_dir"] = output_dir.string();
#if defined(_WIN32)
    qnn_options["qnn_ir_backend_path"] = "QnnIr.dll";
#else
    qnn_options["qnn_ir_backend_path"] = "libQnnIr.so";
#endif  // defined(_WIN32)
  }
  if (QNNTestEnvironment::GetInstance().dump_json()) {
    qnn_options["dump_json_qnn_graph"] = "1";
    qnn_options["json_qnn_graph_dir"] = output_dir.string();
  }

  TryEnableQNNSaver(qnn_options);

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  // By default, 8 is used, which will impact time to run all
  // unit tests due to overhead of thread creation/destruction
  qnn_options["num_graph_prepare_threads"] = "1";
#endif

  // Run with QNN.
  std::vector<Ort::Value> qnn_qdq_outputs;
  if (!qnn_ctx_model_path.empty()) {
    onnx::ModelProto model_proto;
    std::ifstream ifs(qnn_ctx_model_path, std::ios::in | std::ios::binary);
    model_proto.ParseFromIstream(&ifs);
    std::string qnn_ctx_model_data;
    model_proto.SerializeToString(&qnn_ctx_model_data);
    InferenceModel(qnn_ctx_model_data,
                   "qnn_ctx_model_logger",
                   qnn_options,
                   expected_ep_assignment,
                   qdq_helper.feeds_,
                   qnn_qdq_outputs,
                   log_severity,
                   session_option_pairs,
                   graph_optimization_level,
                   nullptr,
                   custom_op_domain);
  } else {
    InferenceModel(qdq_model_data,
                   "qdq_model_logger",
                   qnn_options,
                   expected_ep_assignment,
                   qdq_helper.feeds_,
                   qnn_qdq_outputs,
                   log_severity,
                   session_option_pairs,
                   graph_optimization_level,
                   qnn_ep_graph_checker,
                   custom_op_domain);
  }

  if (expected_ep_assignment != ExpectedEPNodeAssignment::None) {
    VerifyQDQOutput(cpu_qdq_outputs,
                    qnn_qdq_outputs,
                    cpu_f32_outputs,
                    output_qparams,
                    output_vals,
                    output_types,
                    tolerance);
  }
}

inline void VerifyFp16Output(const std::vector<Ort::Value>& cpu_f16_outputs,
                             const std::vector<Ort::Value>& qnn_f16_outputs,
                             const std::vector<gsl::span<const float>>& output_vals,
                             const std::vector<int32_t>& output_types,
                             const float tolerance) {
  const size_t num_outputs = output_vals.size();
  ASSERT_EQ(cpu_f16_outputs.size(), num_outputs);
  ASSERT_EQ(qnn_f16_outputs.size(), num_outputs);

  // limit the error message count in case test with large data failed
  size_t max_error_count = 10;
  size_t error_count = 0;

  // Compare accuracy of QDQ results with float model.
  // QNN EP must be at least as accurate as CPU EP when running the QDQ model.
  const std::string base_output_name = "output_";
  for (size_t i = 0; i < num_outputs; i++) {
    std::string debug_output_name = base_output_name + std::to_string(i);
    auto cpu_f16_info = cpu_f16_outputs[i].GetTensorTypeAndShapeInfo();
    auto qnn_f16_info = qnn_f16_outputs[i].GetTensorTypeAndShapeInfo();

    ASSERT_EQ(cpu_f16_info.GetElementType(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    ASSERT_EQ(qnn_f16_info.GetElementType(), ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
    ASSERT_EQ(output_types[i], ONNX_NAMESPACE::TensorProto_DataType_FLOAT);

    const size_t num_vals = output_vals[i].size();
    gsl::span<const float> cpu_f32_vals = output_vals[i];
    const Ort::Float16_t* cpu_f16_data = cpu_f16_outputs[i].GetTensorData<Ort::Float16_t>();
    const Ort::Float16_t* qnn_f16_data = qnn_f16_outputs[i].GetTensorData<Ort::Float16_t>();
    // Create spans over the data
    gsl::span<const Ort::Float16_t> cpu_f16_vals(cpu_f16_data, cpu_f16_info.GetElementCount());
    gsl::span<const Ort::Float16_t> qnn_f16_vals(qnn_f16_data, qnn_f16_info.GetElementCount());

    ASSERT_EQ(num_vals, cpu_f16_vals.size());
    ASSERT_EQ(num_vals, qnn_f16_vals.size());

    float max_f16_cpu_err = 0.0f;
    float max_f16_qnn_err = 0.0f;

    for (size_t j = 0; j < num_vals && error_count < max_error_count; j++) {
      const float expected_val = cpu_f32_vals[j];           // f32@CPU_EP val ("ground-truth")
      const float qnn_f16_val = qnn_f16_vals[j].ToFloat();  // f16@QNN_EP val
      const float cpu_f16_val = cpu_f16_vals[j].ToFloat();  // f16@CPU_EP val

      // Get errors of f16@CPU_EP and f16@QNN_EP against f32@CPU_EP.
      constexpr float epsilon = 1e-16f;
      const float cpu_relative_err = std::fabs(expected_val - cpu_f16_val) / (std::fabs(expected_val) + epsilon);
      const float qnn_relative_err = std::fabs(expected_val - qnn_f16_val) / (std::fabs(expected_val) + epsilon);

      // Also compare the FP16 values against each other.
      const float f16_vals_err = std::fabs(qnn_relative_err - cpu_relative_err);

      // True if f16@QNN_EP is at least as accurate as f16@CPU_EP when compared to expected f32@CPU_EP value.
      const bool is_as_accurate_as_cpu_ep = qnn_relative_err <= cpu_relative_err;

      // True if the normalized difference between f16@QNN_EP and f16@CPU_EP is within tolerance.
      const bool f16_vals_diff_within_tolerance = f16_vals_err <= tolerance;

      const bool passed_test = is_as_accurate_as_cpu_ep || f16_vals_diff_within_tolerance;
      if (!passed_test) {
        ++error_count;
      }
      EXPECT_TRUE(passed_test)
          << "Inaccuracy detected for output '" << debug_output_name
          << "', element " << j << ", tolerance=" << (tolerance * 100) << "%"
          << ".\nExpected val (f32@CPU_EP): " << expected_val << "\n"
          << "f16@QNN_EP val: " << qnn_f16_val << " (err: " << qnn_relative_err << ")\n"
          << "f16@CPU_EP val: " << cpu_f16_val << " (err: " << cpu_relative_err << ")\n";

      max_f16_cpu_err = std::max(max_f16_cpu_err, cpu_relative_err);
      max_f16_qnn_err = std::max(max_f16_qnn_err, qnn_relative_err);
    }

    if (error_count > 0) {
      std::cerr << std::endl
                << "[WARNING]: Output " << i
                << " required larger tolerance to pass accuracy checks" << std::endl
                << "Max relative error against f32@CPU_EP = " << max_f16_cpu_err << std::endl
                << "Max relative error against f16@CPU_EP = " << max_f16_qnn_err << std::endl;
    }
  }
}

/**
 * Tests the accuracy of a FP16 model on QNN EP by runnning 3 inferences:
 *
 * 1. float32 model on CPU EP (baseline)
 * 2. FP16 model on CPU EP
 * 3. FP16 model on QNN EP
 *
 * This function checks that running the FP16 model on QNN EP (#3) is at least as accurate (+- small tolerance)
 * as running the FP16 model on CPU EP (#2). We primarily measure accuracy by comparing to the baseline (#1).
 *
 * \param f32_model_fn Function that builds the float model (baseline for comparison).
 * \param f16_model_fn Function that builds the FP16 model (run by CPU EP and QNN EP).
 * \param qnn_options QNN EP provider options.
 * \param opset_version The opset version.
 * \param expected_ep_assignment Describes "which nodes" should be assigned to the EP.
 * \param tolerance The percent tolerance (as fraction) QNN EP results are allowed to differ from the FP16 model
 *                  on CPU EP. This tolerance is a percentage of the output range.
 * \param log_severity The logger's severity setting.
 */
inline void TestFp16ModelAccuracy(const GetTestModelFn& f32_model_fn,
                                  const GetTestModelFn& f16_model_fn,
                                  ProviderOptions qnn_options,
                                  int opset_version,
                                  ExpectedEPNodeAssignment expected_ep_assignment,
                                  float tolerance = 0.004,
                                  OrtLoggingLevel log_severity = OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                                  const std::string& qnn_ctx_model_path = "",
                                  const std::unordered_map<std::string, std::string>& session_option_pairs = {}) {
  CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64(qnn_options, QNN_HTP_DEVICE_ARCH_V68, "FP16");

  std::filesystem::path output_dir;
  if (QNNTestEnvironment::GetInstance().dump_onnx() ||
      QNNTestEnvironment::GetInstance().dump_dlc() ||
      QNNTestEnvironment::GetInstance().dump_json()) {
    output_dir = QNNTestEnvironment::GetInstance().CreateTestcaseDirs();
  }
  // Add kMSDomain to cover contrib op like Gelu
  const std::unordered_map<std::string, int> domain_to_version = {{"", opset_version}, {kMSDomain, 1}};

  // Create float model and serialize it to a string.
  ModelTestBuilder f32_helper;
  std::string f32_model_data;
  f32_model_fn(f32_helper);
  for (const auto& [domain, version] : domain_to_version) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{f32_helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  f32_helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  f32_helper.model_.SerializeToString(&f32_model_data);

  if (QNNTestEnvironment::GetInstance().dump_onnx()) {
    auto dump_path = output_dir / "dumped_f32_model.onnx";
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(f32_model_data.data(), static_cast<std::streamsize>(f32_model_data.size()));
  }

  // Run f32 model on CPU EP and collect outputs.
  std::vector<Ort::Value> cpu_f32_outputs;
  InferenceModelCPU(f32_model_data, "f32_model_logger", f32_helper.feeds_, cpu_f32_outputs);
  ASSERT_FALSE(cpu_f32_outputs.empty());

  const size_t num_outputs = cpu_f32_outputs.size();

  // Compute output range(s) and quantization params.
  std::vector<gsl::span<const float>> output_vals;
  std::vector<int32_t> output_types;
  output_vals.resize(num_outputs);
  output_types.resize(num_outputs);

  for (size_t i = 0; i < num_outputs; i++) {
    auto tensor_type_info = cpu_f32_outputs[i].GetTensorTypeAndShapeInfo();
    auto elem_type = tensor_type_info.GetElementType();

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      const float* tensor_data = cpu_f32_outputs[i].GetTensorData<float>();
      size_t tensor_size = tensor_type_info.GetElementCount();
      output_vals[i] = gsl::span<const float>(tensor_data, tensor_size);
    }

    output_types[i] = elem_type;
  }

  // Create FP16 model and serialize it to a string.
  ModelTestBuilder f16_helper;
  std::string f16_model_data;
  f16_model_fn(f16_helper);
  for (const auto& [domain, version] : domain_to_version) {
    const gsl::not_null<ONNX_NAMESPACE::OperatorSetIdProto*> opset_id_proto{f16_helper.model_.add_opset_import()};
    opset_id_proto->set_domain(domain);
    opset_id_proto->set_version(version);
  }
  f16_helper.model_.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
  f16_helper.model_.SerializeToString(&f16_model_data);

  if (QNNTestEnvironment::GetInstance().dump_onnx()) {
    auto dump_path = output_dir / "dumped_f16_model.onnx";
    std::ofstream ofs(dump_path, std::ios::binary);
    ofs.write(f16_model_data.data(), static_cast<std::streamsize>(f16_model_data.size()));
  }

  // Run QDQ model on CPU EP and collect outputs.
  std::vector<Ort::Value> cpu_f16_outputs;
  InferenceModelCPU(f16_model_data, "fp16_model_logger", f16_helper.feeds_, cpu_f16_outputs);

  if (QNNTestEnvironment::GetInstance().dump_dlc()) {
    qnn_options["dump_qnn_ir_dlc"] = "1";
    qnn_options["dump_qnn_ir_dlc_dir"] = output_dir.string();
#if defined(_WIN32)
    qnn_options["qnn_ir_backend_path"] = "QnnIr.dll";
#else
    qnn_options["qnn_ir_backend_path"] = "libQnnIr.so";
#endif  // defined(_WIN32)
  }
  if (QNNTestEnvironment::GetInstance().dump_json()) {
    qnn_options["dump_json_qnn_graph"] = "1";
    qnn_options["json_qnn_graph_dir"] = output_dir.string();
  }

#if defined(_WIN32) && (defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
  // By default, 8 is used, which will impact time to run all
  // unit tests due to overhead of thread creation/destruction
  qnn_options["num_graph_prepare_threads"] = "1";
#endif

  TryEnableQNNSaver(qnn_options);

  // Run with QNN.
  std::vector<Ort::Value> qnn_f16_outputs;
  if (!qnn_ctx_model_path.empty()) {
    onnx::ModelProto model_proto;
    std::ifstream ifs(qnn_ctx_model_path, std::ios::in | std::ios::binary);
    model_proto.ParseFromIstream(&ifs);
    std::string qnn_ctx_model_data;
    model_proto.SerializeToString(&qnn_ctx_model_data);
    InferenceModel(qnn_ctx_model_data,
                   "qnn_ctx_model_logger",
                   qnn_options,
                   expected_ep_assignment,
                   f16_helper.feeds_,
                   qnn_f16_outputs,
                   log_severity,
                   session_option_pairs);
  } else {
    InferenceModel(f16_model_data,
                   "fp16_model_logger",
                   qnn_options,
                   expected_ep_assignment,
                   f16_helper.feeds_,
                   qnn_f16_outputs,
                   log_severity,
                   session_option_pairs);
  }

  if (expected_ep_assignment != ExpectedEPNodeAssignment::None) {
    VerifyFp16Output(cpu_f16_outputs, qnn_f16_outputs, output_vals, output_types, tolerance);
  }
}

/**
 * Creates and returns an input in a test model graph. The input's characteristics are defined
 * by the provided input definition.
 *
 * \param builder Model builder object used to build the model's inputs, outputs, and nodes.
 * \param input_def Input definition that describes what kind of input to create.
 * \return A pointer to the new input.
 */
template <typename T>
inline void MakeTestInput(ModelTestBuilder& builder,
                          std::string name,
                          const TestInputDef<T>& input_def) {
  const auto& shape = input_def.GetShape();
  const bool is_initializer = input_def.IsInitializer();

  if (input_def.IsRawData()) {  // Raw data.
    const std::vector<T>& raw_data = input_def.GetRawData();

    if (is_initializer) {
      builder.MakeInitializer<T>(name, shape, raw_data);
    } else {
      builder.MakeInput<T>(name, shape, raw_data);
    }
  } else {  // Random data
    const auto& rand_info = input_def.GetRandomDataInfo();

    if (is_initializer) {
      builder.MakeInitializer<T>(name, shape, rand_info.min, rand_info.max);
    } else {
      builder.MakeInput<T>(name, shape, rand_info.min, rand_info.max);
    }
  }

  return;
}

template <>
inline void MakeTestInput(ModelTestBuilder& builder,
                          std::string name,
                          const TestInputDef<bool>& input_def) {
  const auto& shape = input_def.GetShape();
  const bool is_initializer = input_def.IsInitializer();

  if (input_def.IsRawData()) {  // Raw data.
    const std::vector<bool>& raw_data = input_def.GetRawData();

    if (is_initializer) {
      builder.MakeInitializerBool(name, shape, raw_data);
    } else {
      builder.MakeInput<bool>(name, shape, raw_data);
    }
  } else {  // Random data
    if (is_initializer) {
      builder.MakeRandInitializerBool(name, shape);
    } else {
      builder.MakeInputBool(name, shape);
    }
  }

  return;
}

// ONNX spec does not allow quantizing float to int32. However, this function will create an int32
// input (divide by scale) and then return the output of DequantizeLinear. Note that bias_scale should
// be generally be equal to input_scale * weights_scale.
// See quantization tool: onnx_quantizer.py::quantize_bias_static()
//
// i.e., initial bias => manual quantization (int32) => DQ => final float bias
std::string MakeTestQDQBiasInput(ModelTestBuilder& builder, const std::string& name, const TestInputDef<float>& bias_def, float bias_scale,
                                 bool use_contrib_qdq = false, int32_t bias_zero_point = 0);

/**
 * Returns a function that builds a model with a single operator with N inputs type InputType1 and M inputs
 * of type InputType2.
 *
 * \param op_type The operator to instantiate.
 * \param input_defs_1 List of input definitions of type InputType1.
 * \param input_defs_2 List of input definitions of type InputType2.
 * \param attrs List of operator attributes.
 * \param op_domain The operator's domain. Defaults to the ONNX domain (i.e., "").
 * \returns A model building function.
 */
template <typename InputType1, typename InputType2 = int64_t>
inline GetTestModelFn BuildOpTestCase(const std::string& node_name,
                                      const std::string& op_type,
                                      const std::vector<TestInputDef<InputType1>>& input_defs_1,
                                      const std::vector<TestInputDef<InputType2>>& input_defs_2,
                                      const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                      const std::string& op_domain = kOnnxDomain) {
  return [node_name, op_type, input_defs_1, input_defs_2, attrs, op_domain](ModelTestBuilder& builder) {
    std::vector<std::string> op_input_names;
    op_input_names.reserve(input_defs_1.size() + input_defs_2.size());

    for (size_t i = 0; i < input_defs_1.size(); i++) {
      const std::string tmp_name = "input_defs_1_" + std::to_string(i);
      MakeTestInput<InputType1>(builder, tmp_name, input_defs_1[i]);
      op_input_names.push_back(tmp_name);
    }

    for (size_t i = 0; i < input_defs_2.size(); i++) {
      if (input_defs_2[i].IsOptional()) {
        op_input_names.push_back("");
      } else {
        const std::string tmp_name = "input_defs_2_" + std::to_string(i);
        MakeTestInput<InputType2>(builder, tmp_name, input_defs_2[i]);
        op_input_names.push_back(tmp_name);
      }
    }

    builder.MakeOutput("Y");
    builder.AddNode(
        node_name,
        op_type,
        op_input_names,
        {"Y"},
        op_domain,
        attrs);
  };
}

template <typename InputType1, typename InputType2 = int64_t>
inline GetTestModelFn BuildOpTestCase(const std::string& node_name,
                                      const std::string& op_type,
                                      const std::vector<TestInputDef<InputType1>>& input_defs_1,
                                      const std::vector<TestInputDef<InputType2>>& input_defs_2,
                                      const std::vector<TestInputDef<InputType1>>& input_defs_3,
                                      const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
                                      const std::string& op_domain = kOnnxDomain) {
  return [node_name, op_type, input_defs_1, input_defs_2, input_defs_3, attrs, op_domain](ModelTestBuilder& builder) {
    std::vector<std::string> op_input_names;
    op_input_names.reserve(input_defs_1.size() + input_defs_2.size() + input_defs_3.size());

    for (size_t i = 0; i < input_defs_1.size(); i++) {
      const std::string tmp_name = "input_defs_1_" + std::to_string(i);
      MakeTestInput<InputType1>(builder, tmp_name, input_defs_1[i]);
      op_input_names.push_back(tmp_name);
    }

    for (size_t i = 0; i < input_defs_2.size(); i++) {
      const std::string tmp_name = "input_defs_2_" + std::to_string(i);
      MakeTestInput<InputType2>(builder, tmp_name, input_defs_2[i]);
      op_input_names.push_back(tmp_name);
    }

    for (size_t i = 0; i < input_defs_3.size(); i++) {
      const std::string tmp_name = "input_defs_3_" + std::to_string(i);
      MakeTestInput<InputType1>(builder, tmp_name, input_defs_3[i]);
      op_input_names.push_back(tmp_name);
    }

    builder.MakeOutput("Y");
    builder.AddNode(
        node_name,
        op_type,
        op_input_names,
        {"Y"},
        op_domain,
        attrs);
  };
}

// QNN_HTP_GRAPH_CONFIG_OPTION_FP16_CLAMP_OVERFLOW is available from QNN API 2.38 (QAIRT 2.49).
// Defined here (duplicated from core/providers/qnn/builder/qnn_def.h) so test files that must
// not include EP-private headers can gate on it without breaking the public-API-only boundary.
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 38)
#define QNN_TEST_HTP_FP16_CLAMP_OVERFLOW_AVAILABLE
#endif

// Returns a function that builds a single fp16 Conv model with overflow-triggering
// inputs and weights (300.0f). Each output element = 8 * (300 * 300) = 720000,
// which overflows fp16 max (~65504): without fp16_clamp_overflow the output is NaN;
// with it it saturates to fp16-max (finite), making an isfinite assertion a real fence.
// Used by EPContext and SSR tests for enable_htp_fp16_clamp_overflow validation.
inline GetTestModelFn BuildFp16ClampOverflowConvTestCase() {
  return [](ModelTestBuilder& builder) {
    auto input_def = TestInputDef<float>({1, 2, 4, 4}, false, std::vector<float>(32, 300.0f));
    auto weights_def = TestInputDef<float>({2, 2, 2, 2}, true, std::vector<float>(16, 300.0f));
    auto bias_def = TestInputDef<float>({2}, true, {0.0f, 0.0f});

    MakeTestInput<float>(builder, "input", input_def);
    MakeTestInput<float>(builder, "weights", weights_def);
    MakeTestInput<float>(builder, "bias", bias_def);

    std::vector<ONNX_NAMESPACE::AttributeProto> conv_attrs;
    conv_attrs.push_back(builder.MakeStringAttribute("auto_pad", "NOTSET"));
    conv_attrs.push_back(builder.MakeScalarAttribute("group", static_cast<int64_t>(1)));
    conv_attrs.push_back(builder.MakeIntsAttribute("pads", {0, 0, 0, 0}));
    conv_attrs.push_back(builder.MakeIntsAttribute("strides", {1, 1}));
    conv_attrs.push_back(builder.MakeIntsAttribute("dilations", {1, 1}));

    builder.MakeOutput("output");
    builder.AddNode("Conv", "Conv", {"input", "weights", "bias"}, {"output"}, kOnnxDomain, conv_attrs);
  };
}

/**
 * Returns a function that builds a model with a single QDQ operator with N float (quantizeable) inputs
 * and M inputs of a potentially different type.
 *
 * \param op_type The operator to instantiate.
 * \param input_defs List of input definitions.
 * \param attrs List of operator attributes.
 * \param op_domain The operator's domain. Defaults to the ONNX domain (i.e., "").
 * \param use_contrib_qdq Whether to use Q/DQ ops from the MS domain instead of the ONNX domain.
 * \returns A model building function.
 */
template <typename QuantType, typename OtherInputType = int64_t>
inline GetTestQDQModelFn<QuantType> BuildQDQOpTestCase(
    const std::string& node_name,
    const std::string& op_type,
    const std::vector<TestInputDef<float>>& quant_input_defs,
    const std::vector<TestInputDef<OtherInputType>>& non_quant_input_defs,
    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
    const std::string& op_domain = kOnnxDomain,
    bool use_contrib_qdq = false) {
  return [node_name, op_type, quant_input_defs, non_quant_input_defs, attrs, op_domain,
          use_contrib_qdq](
             ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_qparams) {
    std::vector<std::string> op_input_names;
    op_input_names.reserve(quant_input_defs.size() + non_quant_input_defs.size());

    // Create QDQ inputs
    for (size_t i = 0; i < quant_input_defs.size(); i++) {
      const std::string tmp_name = "quant_input_defs_" + std::to_string(i);
      MakeTestInput<float>(builder, tmp_name, quant_input_defs[i]);
      QuantParams<QuantType> input_qparams = GetTestInputQuantParams<QuantType>(quant_input_defs[i]);

      op_input_names.push_back(
          AddQDQNodePair<QuantType>(builder, "qdq_in" + std::to_string(i), tmp_name, input_qparams.scale,
                                    input_qparams.zero_point, use_contrib_qdq));
    }

    // Create non-QDQ inputs
    for (size_t i = 0; i < non_quant_input_defs.size(); i++) {
      if (non_quant_input_defs[i].IsOptional()) {
        op_input_names.push_back("");
      } else {
        const std::string tmp_name = "non_quant_input_defs_" + std::to_string(i);
        MakeTestInput<OtherInputType>(builder, tmp_name, non_quant_input_defs[i]);
        op_input_names.push_back(tmp_name);
      }
    }

    builder.AddNode(node_name, op_type,
                    op_input_names,
                    {"Y"},
                    op_domain,
                    attrs);

    // op_output -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y", output_qparams[0].scale,
                                                     output_qparams[0].zero_point, use_contrib_qdq);
  };
}
template <typename QuantType, typename OtherInputType = int64_t>
inline GetTestQDQModelFn<QuantType> BuildQDQOpTestCase(
    const std::string& node_name,
    const std::string& op_type,
    const std::vector<TestInputDef<float>>& quant_input_defs,
    const std::vector<TestInputDef<OtherInputType>>& non_quant_input_defs,
    const std::vector<TestInputDef<float>>& quant_input_defs_2,
    const std::vector<ONNX_NAMESPACE::AttributeProto>& attrs,
    const std::string& op_domain = kOnnxDomain,
    bool use_contrib_qdq = false,
    bool combine_quant_inputs_qparams = false) {
  return [node_name, op_type, quant_input_defs, non_quant_input_defs, quant_input_defs_2, attrs, op_domain,
          use_contrib_qdq, combine_quant_inputs_qparams](
             ModelTestBuilder& builder, std::vector<QuantParams<QuantType>>& output_qparams) {
    std::vector<std::string> op_input_names;

    op_input_names.reserve(quant_input_defs.size() + non_quant_input_defs.size() + quant_input_defs_2.size());

    std::vector<TestInputDef<float>> combined_input_defs;
    combined_input_defs.reserve(quant_input_defs.size() + quant_input_defs_2.size());
    combined_input_defs.insert(combined_input_defs.end(), quant_input_defs.begin(), quant_input_defs.end());
    combined_input_defs.insert(combined_input_defs.end(), quant_input_defs_2.begin(), quant_input_defs_2.end());
    QuantParams<QuantType> combined_input_qparams = GetTestInputsQuantParams<QuantType>(combined_input_defs);

    // Create QDQ inputs
    for (size_t i = 0; i < quant_input_defs.size(); i++) {
      const std::string tmp_name = "quant_input_defs_" + std::to_string(i);
      MakeTestInput<float>(builder, tmp_name, quant_input_defs[i]);
      QuantParams<QuantType> input_qparams = combine_quant_inputs_qparams ? combined_input_qparams : GetTestInputQuantParams<QuantType>(quant_input_defs[i]);

      op_input_names.push_back(
          AddQDQNodePair<QuantType>(builder, "qdq_in" + std::to_string(i), tmp_name, input_qparams.scale,
                                    input_qparams.zero_point, use_contrib_qdq));
    }

    // Create non-QDQ inputs
    for (size_t i = 0; i < non_quant_input_defs.size(); i++) {
      const std::string tmp_name = "non_quant_input_defs_" + std::to_string(i);
      MakeTestInput<OtherInputType>(builder, tmp_name, non_quant_input_defs[i]);
      op_input_names.push_back(tmp_name);
    }

    // Create QDQ inputs
    for (size_t i = 0; i < quant_input_defs_2.size(); i++) {
      const std::string tmp_name = "quant_input_defs_2_" + std::to_string(i);
      MakeTestInput<float>(builder, tmp_name, quant_input_defs_2[i]);
      QuantParams<QuantType> input_qparams = combine_quant_inputs_qparams ? combined_input_qparams : GetTestInputQuantParams<QuantType>(quant_input_defs_2[i]);

      op_input_names.push_back(
          AddQDQNodePair<QuantType>(builder, "qdq2_in" + std::to_string(i), tmp_name, input_qparams.scale,
                                    input_qparams.zero_point, use_contrib_qdq));
    }

    // Op -> op_output
    builder.AddNode(
        node_name,
        op_type,
        op_input_names,
        {"Y"},
        op_domain,
        attrs);

    // op_output -> Q -> DQ -> output
    AddQDQNodePairWithOutputAsGraphOutput<QuantType>(builder, "qdq_out", "Y", output_qparams[0].scale,
                                                     output_qparams[0].zero_point, use_contrib_qdq);
  };
}
/**
 * Runs a test model on the QNN EP. Checks the graph node assignment, and that inference
 * outputs for QNN and CPU match.
 *
 * \param build_test_case Function that builds a test model. See test/unittest_util/qdq_test_utils.h
 * \param provider_options Provider options for QNN EP.
 * \param opset_version The opset version.
 * \param verification_params Describes node assignment, output verification, and graph verification.
 * \param log_severity The logger's minimum severity level.
 * \param verify_outputs True to verify that the outputs match (within tolerance).
 * \param ep_graph_checker Function called on the Session after EP assignment. Used to check node
 *                         EP assignment via public API.
 */
void RunQnnModelTest(const GetTestModelFn& build_test_case, ProviderOptions provider_options,
                     int opset_version, const EPVerificationParams& verification_params,
                     OrtLoggingLevel log_severity = OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR,
                     bool verify_outputs = true,
                     Ort::CustomOpDomain* custom_op_domain = nullptr);

enum class BackendSupport {
  SUPPORT_UNKNOWN,
  UNSUPPORTED,
  SUPPORTED,
  SUPPORT_ERROR,
};

// Testing fixture class for tests that require the QNN HTP backend. Checks if HTP is available before the test begins.
// The test is skipped if HTP is unavailable (may occur on Windows ARM64).
// TODO: Remove once HTP can be emulated on Windows ARM64.
class QnnHTPBackendTests : public ::testing::Test {
 public:
  // Platform capability attributes queried from QNN.
  struct QnnPlatformAttributes {
    QnnHtpDevice_Arch_t htp_arch{QNN_HTP_DEVICE_ARCH_NONE};
    bool dlbc_supported{false};
    uint32_t vtcm_size_mb{0};
    uint32_t soc_model{QNN_SOC_MODEL_UNKNOWN};
    std::string sdk_version;
    Qnn_Version_t core_api_version = QNN_VERSION_INIT;
    Qnn_Version_t backend_api_version = QNN_VERSION_INIT;
  };

 protected:
  void SetUp() override;

  // Some tests need the Ir backend, which is not always available.
  [[nodiscard]] BackendSupport IsIRBackendSupported() const;

 public:
  // Returns true if platform attributes are available.
  static bool HasPlatformAttributes() {
    return cached_platform_attrs_.has_value();
  }

  // Cached platform attributes for HTP backend to avoid repeated queries.
  static const QnnPlatformAttributes& GetPlatformAttributes() {
    if (!cached_platform_attrs_.has_value()) {
      throw std::runtime_error("QNN platform attributes are not available.");
    }
    return *cached_platform_attrs_;
  }

  // Returns true if the test should be skipped because HTP architecture is less than or equal to the provided arch.
  // Example: if (QnnHTPBackendTests::ShouldSkipIfHTPArchIsLessThanOrEqualTo(QNN_HTP_DEVICE_ARCH_V68)) { GTEST_SKIP() << "..."; }
  static bool ShouldSkipIfHtpArchIsLessThanOrEqualTo([[maybe_unused]] QnnHtpDevice_Arch_t arch) {
#if defined(_WIN32) || (defined(__linux__) && defined(__aarch64__))
    return HasPlatformAttributes() && GetPlatformAttributes().htp_arch <= arch;
#else
    return false;
#endif  // defined(_WIN32) || (defined(__linux__) && defined(__aarch64__))
  }

  // Initializes and caches QNN HTP platform attributes without requiring this test fixture's SetUp().
  static Ort::Status EnsurePlatformAttributes(const Ort::Logger& logger);

  // Query QNN platform attributes by directly calling QNN APIs
  static Ort::Status QueryQnnPlatformAttributesDirectly(QnnPlatformAttributes& out, const Ort::Logger& logger);

  static std::optional<QnnHTPBackendTests::QnnPlatformAttributes> cached_platform_attrs_;  // Set by the first test using this fixture.
  static BackendSupport cached_htp_support_;                                               // Set by the first test using this fixture.
  static BackendSupport cached_ir_support_;
};

// V79+ HTP devices can resolve quantization half-way cases differently from V73.
// Adjust tolerance for boundary unsigned 8-bit (U8) quantization levels in each
// fixed test vector. Pre-V79 targets retain the default tolerance.
inline QDQTolerance GetV79OrLaterTieRoundingTolerance(unsigned int max_output_quantization_levels) {
  if (!QnnHTPBackendTests::HasPlatformAttributes() ||
      QnnHTPBackendTests::GetPlatformAttributes().htp_arch < QNN_HTP_DEVICE_ARCH_V79) {
    return QDQTolerance{};
  }

  constexpr float kU8QuantizationRange = 255.0f;
  constexpr float kFloatingPointComparisonSlack = 1.0e-5f;
  return QDQTolerance(static_cast<float>(max_output_quantization_levels) / kU8QuantizationRange +
                      kFloatingPointComparisonSlack);
}

// Testing fixture class for tests that require the QNN GPU backend. Checks if QNN GPU is available before the test
// begins. The test is skipped if the GPU backend is unavailable (may occur on Windows ARM64).
class QnnGPUBackendTests : public ::testing::Test {
 public:
  // Platform capability attributes queried from QNN.
  struct QnnPlatformAttributes {
    uint32_t adreno_tier{0};  // e.g. 830, 880. 0 if unknown.
    std::string sdk_version;
  };

 protected:
  void SetUp() override;

 public:
  // Returns true if platform attributes are available.
  static bool HasPlatformAttributes() {
    return cached_platform_attrs_.has_value();
  }

  // Cached platform attributes for GPU backend to avoid repeated queries.
  static const QnnPlatformAttributes& GetPlatformAttributes() {
    if (!cached_platform_attrs_.has_value()) {
      throw std::runtime_error("QNN platform attributes are not available.");
    }
    return *cached_platform_attrs_;
  }

  // Returns true if the test should be skipped because the GPU Adreno tier is less than the provided tier.
  // An unknown tier (0) does not skip.
  // Example: if (QnnGPUBackendTests::ShouldSkipIfAdrenoTierIsLessThan(800)) { GTEST_SKIP() << "..."; }
  static bool ShouldSkipIfAdrenoTierIsLessThan([[maybe_unused]] uint32_t tier) {
#if defined(_WIN32) || (defined(__linux__) && defined(__aarch64__))
    return HasPlatformAttributes() && GetPlatformAttributes().adreno_tier != 0 &&
           GetPlatformAttributes().adreno_tier < tier;
#else
    return false;
#endif  // defined(_WIN32) || (defined(__linux__) && defined(__aarch64__))
  }

  // Initializes and caches QNN GPU platform attributes without requiring this test fixture's SetUp().
  static Ort::Status EnsurePlatformAttributes(const Ort::Logger& logger);

  // Query QNN platform attributes by directly calling QNN APIs
  static Ort::Status QueryQnnPlatformAttributesDirectly(QnnPlatformAttributes& out, const Ort::Logger& logger);

  static std::optional<QnnGPUBackendTests::QnnPlatformAttributes> cached_platform_attrs_;  // Set by the first test using this fixture.
  static BackendSupport cached_gpu_support_;                                               // Set by the first test using this fixture.
};

#define SKIP_GPU_TEST_ON_ADRENO_TIER_LESS_THAN(tier)                                                 \
  if (QnnGPUBackendTests::ShouldSkipIfAdrenoTierIsLessThan(tier)) {                                  \
    if (::testing::internal::AlwaysTrue()) {                                                         \
      GTEST_SKIP() << "GPU test skipped on Adreno tier < " + std::to_string(static_cast<int>(tier)); \
    } else                                                                                           \
      static_assert(true, "");                                                                       \
  }

// Testing fixture class for tests that require the QNN CPU backend. Checks if QNN CPU is available before the test
// begins. The test is skipped if the CPU backend is unavailable (may occur on Windows ARM64 VM).
// TODO: Remove once QNN CPU backend works on Windows ARM64 pipeline VM.
class QnnCPUBackendTests : public ::testing::Test {
 protected:
  void SetUp() override;

  [[nodiscard]] BackendSupport IsIRBackendSupported() const;

  static BackendSupport cached_cpu_support_;  // Set by the first test using this fixture.
  static BackendSupport cached_ir_support_;   // Set by the first test using this fixture.
};

// Testing fixture class for Genie backend tests. Checks if the Genie backend is available before the test
// begins. The test is skipped if the Genie backend is unavailable.
class GenieBackendTests : public ::testing::Test {
 protected:
  void SetUp() override;
};

// Template function implementing the test skip logic for CONDITIONAL_SKIP_TEST_ON_LINUX_ARM64.
// Placed after the class definitions so QnnHTPBackendTests is fully defined.
// QuantType defaults to void (no type specified); when provided, skipping is gated on QNN_IS_SUPPORTED_QDQ_TYPE.
// Returns true if the test should be skipped, and sets skip_reason with the reason.
template <typename QuantType>
inline bool ConditionalCheckAndSkipTestOnLinuxARM64(const ProviderOptions& qnn_options,
                                                    QnnHtpDevice_Arch_t arch,
                                                    std::string_view test_type,
                                                    std::string& skip_reason) {
  std::string backend_name = "htp";
  if (qnn_options.find("backend_type") != qnn_options.end()) {
    backend_name = qnn_options.at("backend_type");
    std::transform(backend_name.begin(), backend_name.end(), backend_name.begin(), ::tolower);
  }

  if (backend_name == "gpu" || test_type == "GPU") {
    skip_reason = "GPU test skipped on ARM64 architecture";
    return true;
  } else if (backend_name == "htp") {
    if (test_type == "QDQ") {
      if (QnnHTPBackendTests::ShouldSkipIfHtpArchIsLessThanOrEqualTo(arch)) {
        if constexpr (std::is_same_v<QuantType, void>) {
          skip_reason = "QDQ test skipped on HTP architecture <= " + std::to_string(static_cast<int>(arch));
          return true;
        } else if (QNN_IS_SUPPORTED_QDQ_TYPE(QuantType)) {
          skip_reason = "QDQ test skipped on HTP architecture <= " + std::to_string(static_cast<int>(arch));
          return true;
        }
      }
    } else if (test_type == "FP16" || test_type == "FP32") {
      if (QnnHTPBackendTests::ShouldSkipIfHtpArchIsLessThanOrEqualTo(arch)) {
        skip_reason = "FP16/FP32 HTP test skipped on architecture <= " + std::to_string(static_cast<int>(arch));
        return true;
      }
    }
  }
  return false;
}

// Testing fixture class for tests that require the QNN Ir backend. Checks if QNN IR is available before the test
// begins. The test is skipped if the IR backend is unavailable (may occur with certain QNN versions).
class QnnIRBackendTests : public ::testing::Test {
 protected:
  void SetUp() override;

  static BackendSupport cached_ir_support_;  // Set by the first test using this fixture.
};

/**
 * Returns true if the given reduce operator type (e.g., "ReduceSum") and opset version (e.g., 13)
 * supports "axes" as an input (instead of an attribute).
 *
 * \param op_type The string denoting the reduce operator's type (e.g., "ReduceSum").
 * \param opset_version The opset of the operator.
 *
 * \return True if "axes" is an input, or false if "axes" is an attribute.
 */
bool ReduceOpHasAxesInput(const std::string& op_type, int opset_version);

#define QNN_SKIP_TEST_IF_NO_PLATFORM_ATTRS()                                         \
  do {                                                                               \
    if (!QnnHTPBackendTests::HasPlatformAttributes()) {                              \
      GTEST_SKIP() << "Test requires platform attributes, which are not available."; \
    }                                                                                \
  } while (0)

// Skips the test on any ARM64 platform.
// Matches: __aarch64__   (GCC/Clang — Linux/Android AArch64)
//          _M_ARM64      (MSVC — Windows ARM64, native ABI)
//          _M_ARM64EC    (MSVC — Windows ARM64EC, x64-compatible ABI on ARM64 hw)
// Uses AlwaysTrue() guard to prevent MSVC C4702 (unreachable code) after the skip.
#if defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC)
#define QNN_SKIP_TEST_ON_ARM64(reason)     \
  if (::testing::internal::AlwaysTrue()) { \
    GTEST_SKIP() << (reason);              \
  } else                                   \
    static_assert(true, "")
#else
#define QNN_SKIP_TEST_ON_ARM64(reason) \
  do {                                 \
  } while (0)
#endif

// Skips the test when compiled for AArch64 with GCC/Clang (__aarch64__).
// Does NOT skip on MSVC Windows ARM64 (_M_ARM64 / _M_ARM64EC).
// Use QNN_SKIP_TEST_ON_ARM64 instead if the test should also skip on Windows ARM64.
#if defined(__aarch64__)
#define QNN_SKIP_TEST_ON_AARCH64(reason)   \
  if (::testing::internal::AlwaysTrue()) { \
    GTEST_SKIP() << (reason);              \
  } else                                   \
    static_assert(true, "")
#else
#define QNN_SKIP_TEST_ON_AARCH64(reason) \
  do {                                   \
  } while (0)
#endif

// Skips the test on any Linux platform (__linux__), including both x86_64 and AArch64.
#if defined(__linux__)
#define QNN_SKIP_TEST_ON_LINUX(reason)     \
  if (::testing::internal::AlwaysTrue()) { \
    GTEST_SKIP() << (reason);              \
  } else                                   \
    static_assert(true, "")
#else
#define QNN_SKIP_TEST_ON_LINUX(reason) \
  do {                                 \
  } while (0)
#endif

// Skips the test on Linux x86_64 only (__linux__ and NOT __aarch64__).
// Targets the HTP simulator environment (x86_64 host running Linux).
// Does NOT skip on Linux AArch64 (real HTP hardware) or Android.
#if defined(__linux__) && !defined(__aarch64__)
#define QNN_SKIP_TEST_ON_LINUX_X86_64(reason) \
  if (::testing::internal::AlwaysTrue()) {    \
    GTEST_SKIP() << (reason);                 \
  } else                                      \
    static_assert(true, "")
#else
#define QNN_SKIP_TEST_ON_LINUX_X86_64(reason) \
  do {                                        \
  } while (0)
#endif

// Skips the test on any Windows platform (_WIN32), regardless of architecture.
// Uses AlwaysTrue() guard to prevent MSVC C4702 (unreachable code) after the skip.
#if defined(_WIN32)
#define QNN_SKIP_TEST_ON_WINDOWS(reason)   \
  if (::testing::internal::AlwaysTrue()) { \
    GTEST_SKIP() << (reason);              \
  } else                                   \
    static_assert(true, "")
#else
#define QNN_SKIP_TEST_ON_WINDOWS(reason) \
  do {                                   \
  } while (0)
#endif

// Skips the test on every platform EXCEPT ARM64/ARM64EC Windows.
// The Genie execution pathway in the QNN EP is only available on ARM64 Windows
// (_WIN32 + _M_ARM64, _M_ARM64EC, or __aarch64__). All other platforms must skip.
// Uses AlwaysTrue() guard to prevent MSVC C4702 (unreachable code) after the skip.
#if !defined(_WIN32) || (!defined(__aarch64__) && !defined(_M_ARM64) && !defined(_M_ARM64EC))
#define QNN_SKIP_TEST_ON_NON_ARM64_WINDOWS(reason) \
  if (::testing::internal::AlwaysTrue()) {         \
    GTEST_SKIP() << (reason);                      \
  } else                                           \
    static_assert(true, "")
#else
#define QNN_SKIP_TEST_ON_NON_ARM64_WINDOWS(reason) \
  do {                                             \
  } while (0)
#endif

#define SKIP_HTP_TEST_ON_ARCH_LESS_THAN_OR_EQUAL_TO(arch)                                              \
  if (QnnHTPBackendTests::ShouldSkipIfHtpArchIsLessThanOrEqualTo(arch)) {                              \
    if (::testing::internal::AlwaysTrue()) {                                                           \
      GTEST_SKIP() << "HTP test skipped on architecture <= " + std::to_string(static_cast<int>(arch)); \
    } else                                                                                             \
      static_assert(true, "");                                                                         \
  }

#define SKIP_HTP_TEST_ON_ARCH_EQUAL_TO(arch)                                                             \
  do {                                                                                                   \
    if (QnnHTPBackendTests::HasPlatformAttributes() &&                                                   \
        QnnHTPBackendTests::GetPlatformAttributes().htp_arch == (arch)) {                                \
      if (::testing::internal::AlwaysTrue()) {                                                           \
        GTEST_SKIP() << "HTP test skipped on architecture == " + std::to_string(static_cast<int>(arch)); \
      } else                                                                                             \
        static_assert(true, "");                                                                         \
    }                                                                                                    \
  } while (0)

#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC)) && !BUILD_QNN_EP_STATIC_LIB

inline HRESULT CreateD3D12Buffer(
    ID3D12Device* device,
    UINT64 size,
    D3D12_HEAP_FLAGS heap_flags,
    D3D12_HEAP_TYPE heap_type,
    ID3D12Resource** resource) {
  D3D12_HEAP_PROPERTIES heap_props = {};
  heap_props.Type = heap_type;

  D3D12_RESOURCE_DESC desc = {};
  desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  desc.Width = size;
  desc.Height = 1;
  desc.DepthOrArraySize = 1;
  desc.MipLevels = 1;
  desc.SampleDesc.Count = 1;
  desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

  return device->CreateCommittedResource(
      &heap_props,
      heap_flags,
      &desc,
      D3D12_RESOURCE_STATE_COMMON,
      nullptr,
      IID_PPV_ARGS(resource));
}

#endif  // _WIN32 && ...

// QAIRT 2.47 uses QNN API 2.36.
#if QNN_API_VERSION_MAJOR > 2 || \
    (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 36)
#define QNN_TEST_HTP_CONTEXT_INIT_ACCELERATION_AVAILABLE
#endif

// HTP native BQ support starts from QAIRT 2.51 (QNN API 2.40).
#if QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)
#define QNN_HTP_NATIVE_BQ_AVAILABLE
#endif  // QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)

// Cross device prepare is available on WoS starting from QAIRT 2.51 (QNN API 2.40).
#if defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))
#if QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)
#define QNN_HTP_CROSS_DEVICE_PREPARE_AVAILABLE
#endif  // QNN_API_VERSION_MAJOR > 2 || (QNN_API_VERSION_MAJOR == 2 && QNN_API_VERSION_MINOR >= 40)
#endif  // defined(_WIN32) && (defined(_M_ARM64) || defined(_M_ARM64EC))

}  // namespace test
}  // namespace onnxruntime

#endif  // !defined(ORT_MINIMAL_BUILD)
