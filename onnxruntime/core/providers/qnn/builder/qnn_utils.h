// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gsl/gsl>

#include "nlohmann/json.hpp"
#include "QnnInterface.h"
#include "QnnTypes.h"

#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/common/inlined_containers.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {

// Domain of ONNX Runtime Extensions-style contrib ops (e.g. ai.onnx.contrib:GridSample).
// Distinct from kQtiAiswDomain ("qti_aisw").
inline constexpr const char* kOrtContribDomain = "ai.onnx.contrib";

namespace qnn {
class QnnOpConfigWrapper;
class QnnModelWrapper;
class QnnQuantParamsWrapper;

namespace utils {

template <typename T>
inline bool IsCompatibleFcBiasShape(const std::vector<T>& bias_shape, T output_channels) {
  return (bias_shape.empty() && output_channels == 1) ||
         (bias_shape.size() == 1 && bias_shape[0] == output_channels) ||
         (bias_shape.size() == 2 && bias_shape[0] == 1 && bias_shape[1] == output_channels);
}

/**
 * Returns a lowercase version of the input string.
 * /param str The string to lowercase.
 * /return The lowercased string.
 */
inline std::string GetLowercaseString(std::string str) {
  // https://en.cppreference.com/w/cpp/string/byte/tolower
  // The behavior of tolower from <cctype> is undefined if the argument is neither representable as unsigned char
  // nor equal to EOF. To use tolower safely with a plain char (or signed char), the argument must be converted to
  // unsigned char.
  std::transform(str.begin(), str.end(), str.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return str;
}

/**
 * Splits a string into substrings delimited by the given delimiter string.
 * @param string_to_split The string to split.
 * @param delimiter The delimiter string.
 * @param keep_empty Whether to keep empty substrings.
 * @return The split substrings.
 */
inline InlinedVector<std::string_view> SplitString(std::string_view string_to_split, std::string_view delimiter,
                                                   bool keep_empty = false) {
  if (delimiter.empty()) {
    ORT_CXX_API_THROW("delimiter must not be empty", ORT_EP_FAIL);
  }
  InlinedVector<std::string_view> result{};
  std::string_view::size_type segment_begin_pos = 0;
  while (segment_begin_pos != std::string_view::npos) {
    const std::string_view::size_type segment_end_pos = string_to_split.find(delimiter, segment_begin_pos);
    const bool is_segment_empty = segment_begin_pos == segment_end_pos || segment_begin_pos == string_to_split.size();
    if (!is_segment_empty || keep_empty) {
      result.push_back(string_to_split.substr(segment_begin_pos, segment_end_pos - segment_begin_pos));
    }
    segment_begin_pos = (segment_end_pos == std::string_view::npos)
                            ? segment_end_pos
                            : segment_end_pos + delimiter.size();
  }
  return result;
}

size_t GetElementSizeByType(const Qnn_DataType_t& data_type);

size_t GetElementSizeByType(ONNXTensorElementDataType elem_type);

std::string_view GetElementNameByType(ONNXTensorElementDataType elem_type);

// Class that allows building a JSON representation of a QNN graph.
// The JSON graph is built in a format that can be loaded with Qualcomm's QNN Netron visualizer.
class QnnJSONGraph {
 public:
  QnnJSONGraph();

  /**
   * Add QNN operator to JSON graph.
   *
   * /param op_conf_wrapper QNN operator to add.
   */
  void AddOp(const QnnOpConfigWrapper& op_conf_wrapper);

  /**
   * Finalizes JSON graph (i.e., adds top-level graph metadata) and returns a reference
   * to the JSON object.
   *
   * /return A const reference to the finalized JSON graph object.
   */
  const nlohmann::json& Finalize();

 private:
  void AddOpTensors(gsl::span<const Qnn_Tensor_t> tensors);

  nlohmann::json json_;
  std::unordered_set<std::string> seen_tensors_;   // Tracks tensors already added to JSON graph.
  std::unordered_set<std::string> seen_op_types_;  // Tracks unique operator types.
};

size_t GetOnnxTensorDataSizeInBytes(size_t num_elements, ONNXTensorElementDataType element_type);
size_t GetOnnxTensorDataSizeInBytes(gsl::span<const int64_t> shape, ONNXTensorElementDataType element_type);

size_t GetQnnTensorDataSizeInBytes(size_t num_elements, Qnn_DataType_t element_data_type);
size_t GetQnnTensorDataSizeInBytes(gsl::span<const uint32_t> shape, Qnn_DataType_t element_data_type);
Ort::Status GetQnnTensorDataSizeInBytes(gsl::span<const uint32_t> shape,
                                        Qnn_DataType_t element_data_type,
                                        size_t& data_size);
size_t GetQnnTensorDataSizeInBytes(const Qnn_Tensor_t& tensor);

bool QnnTensorHasDynamicShape(const Qnn_Tensor_t& tensor);

// TODO: make these work with Wrappers?
std::ostream& operator<<(std::ostream& out, const Qnn_DataType_t& data_type);
std::ostream& operator<<(std::ostream& out, const Qnn_Param_t& qnn_param);
std::ostream& operator<<(std::ostream& out, const Qnn_Tensor_t& tensor);
std::ostream& operator<<(std::ostream& out, const QnnOpConfigWrapper& op_conf_wrapper);

Ort::Status GetQnnDataType(const bool is_quantized_tensor,
                           const ONNXTensorElementDataType onnx_data_type,
                           Qnn_DataType_t& tensor_data_type,
                           QnnBackendType backend_type = QnnBackendType::CPU);

// Returns true if the QNN data type is a 16-bit fixed-point quantized type.
inline bool IsQuant16bit(Qnn_DataType_t qnn_data_type) {
  return qnn_data_type == QNN_DATATYPE_UFIXED_POINT_16 ||
         qnn_data_type == QNN_DATATYPE_SFIXED_POINT_16;
}

// Returns true if the QNN data type is an 8-bit fixed-point quantized type.
inline bool IsQuant8bit(Qnn_DataType_t qnn_data_type) {
  return qnn_data_type == QNN_DATATYPE_UFIXED_POINT_8 ||
         qnn_data_type == QNN_DATATYPE_SFIXED_POINT_8;
}

// Returns true if the QNN data type is a 4-bit fixed-point quantized type.
inline bool IsQuant4bit(Qnn_DataType_t qnn_data_type) {
  return qnn_data_type == QNN_DATATYPE_UFIXED_POINT_4 ||
         qnn_data_type == QNN_DATATYPE_SFIXED_POINT_4;
}

// Bit width (4, 8, 16) of a fixed-point QNN type, or 0 if not fixed-point.
inline int FixedPointBitWidth(Qnn_DataType_t qnn_data_type) {
  if (IsQuant4bit(qnn_data_type)) return 4;
  if (IsQuant8bit(qnn_data_type)) return 8;
  if (IsQuant16bit(qnn_data_type)) return 16;
  return 0;
}

// True if `a` and `b` are a mismatched convertible (4/8/16-bit) fixed-point pair.
inline bool NeedsPrecisionConvert(Qnn_DataType_t a, Qnn_DataType_t b) {
  return a != b && FixedPointBitWidth(a) != 0 && FixedPointBitWidth(b) != 0;
}

inline bool IsNarrowingQuantOutput(Qnn_DataType_t activation_qnn_data_type, Qnn_DataType_t output_qnn_data_type) {
  const int act_bitwidth = FixedPointBitWidth(activation_qnn_data_type);
  const int output_bitwidth = FixedPointBitWidth(output_qnn_data_type);
  return act_bitwidth != 0 && output_bitwidth != 0 && act_bitwidth > output_bitwidth;
}

// Name generator that produces unique QNN node names by appending a counter suffix,
// (e.g., "_2") when the same base + suffix combination is requested more than once.
class UniqueNameGeneratorImpl {
 public:
  void Reset();
  std::string New(std::string_view base, std::string_view suffix = {});
  std::string New(const OrtNodeUnit& node_unit, std::string_view suffix = {});

 private:
  std::unordered_map<std::string, int> counter_;
  std::mutex mutex_;
};

UniqueNameGeneratorImpl& UniqueNameGenerator();

// Returns a stable, non-empty base name for a node unit.
// Uses node_unit.Name() when non-empty; falls back to OpType()+Index() for unnamed nodes,
// matching the behaviour of UniqueNameGeneratorImpl::New(const OrtNodeUnit&, suffix).
// Use this instead of node_unit.Name() when constructing intermediate tensor names that
// must be deterministic and collision-free across GetCapability and Compile passes.
inline std::string NodeUnitBaseName(const OrtNodeUnit& node_unit) {
  const std::string& name = node_unit.Name();
  return name.empty() ? node_unit.OpType() + std::to_string(node_unit.Index()) : name;
}

bool OnnxDataTypeToQnnDataType(const ONNXTensorElementDataType onnx_data_type,
                               Qnn_DataType_t& qnn_data_type,
                               bool is_quantized = false,
                               QnnBackendType backend_type = QnnBackendType::CPU);

inline Ort::Status GetOnnxTensorElemDataType(const OrtValueInfo* value_info,
                                             /*out*/ ONNXTensorElementDataType& onnx_data_type) {
  RETURN_IF(value_info == nullptr, "Given value info must not be nullptr.");
  onnx_data_type = Ort::ConstValueInfo(value_info).TypeInfo().GetTensorTypeAndShapeInfo().GetElementType();
  return Ort::Status();
}

template <typename IntType>
static Ort::Status InvertPerm(gsl::span<const IntType> perm, /*out*/ gsl::span<IntType> perm_inv) {
  static_assert(std::is_integral<IntType>::value, "permutation arrays must contain integer elements");

  size_t rank = perm.size();
  RETURN_IF_NOT(perm_inv.size() == rank, "perm.size() != perm_inv.size()");

  for (size_t i = 0; i < rank; ++i) {
    size_t j = static_cast<size_t>(perm[i]);
    RETURN_IF_NOT(j < rank, "perm element out of range [0, rank - 1]");
    perm_inv[j] = static_cast<IntType>(i);
  }

  return Ort::Status();
}

template <typename IntType>
inline bool IsIdentityPerm(gsl::span<const IntType> perm) {
  static_assert(std::is_integral<IntType>::value, "permutation arrays must contain integer elements");
  for (size_t i = 0; i < perm.size(); ++i) {
    if (perm[i] != static_cast<IntType>(i)) {
      return false;
    }
  }
  return true;
}

// Utility function that checks if an array of strings contains a specific string.
// Used to validate ONNX operator attributes.
template <size_t N>
static bool ArrayHasString(const std::array<std::string_view, N>& strings, std::string_view str) {
  for (auto s : strings) {
    if (s == str) {
      return true;
    }
  }

  return false;
}

// Unary ops SimpleOpBuilder can Convert to a differing declared output precision.
inline bool IsConvertCompatibleUnaryOp(std::string_view op_type) {
  static constexpr std::array<std::string_view, 22> kOps = {
      "Abs", "Asin", "Atan", "Ceil", "Cos", "Elu", "Exp", "Floor", "Gelu", "HardSigmoid", "HardSwish",
      "LeakyRelu", "Log", "Neg", "Relu", "Round", "Sigmoid", "Sign", "Sin", "Softplus", "Sqrt", "Tanh"};
  return ArrayHasString(kOps, op_type);
}

// Binary ops SimpleOpBuilder can Convert across a mismatched input or output precision.
inline bool IsConvertCompatibleBinaryOp(std::string_view op_type) {
  static constexpr std::array<std::string_view, 5> kOps = {"Add", "Div", "Mul", "Pow", "Sub"};
  return ArrayHasString(kOps, op_type);
}

std::pair<float, float> CheckMinMax(float rmin, float rmax);

template <typename T>
Ort::Status GetQminQmax(const Qnn_DataType_t qnn_data_type,
                        T& qmin,
                        T& qmax,
                        bool symmetric = false) {
  if (qnn_data_type == QNN_DATATYPE_SFIXED_POINT_8) {
    qmin = static_cast<T>(std::numeric_limits<int8_t>::min() + static_cast<int8_t>(symmetric));
    qmax = static_cast<T>(std::numeric_limits<int8_t>::max());
  } else if (qnn_data_type == QNN_DATATYPE_UFIXED_POINT_8) {
    qmin = static_cast<T>(std::numeric_limits<uint8_t>::min());
    qmax = static_cast<T>(std::numeric_limits<uint8_t>::max());
  } else if (qnn_data_type == QNN_DATATYPE_SFIXED_POINT_16) {
    qmin = static_cast<T>(std::numeric_limits<int16_t>::min() + static_cast<int16_t>(symmetric));
    qmax = static_cast<T>(std::numeric_limits<int16_t>::max());
  } else if (qnn_data_type == QNN_DATATYPE_UFIXED_POINT_16) {
    qmin = static_cast<T>(std::numeric_limits<uint16_t>::min());
    qmax = static_cast<T>(std::numeric_limits<uint16_t>::max());
  } else if (qnn_data_type == QNN_DATATYPE_SFIXED_POINT_4) {
    qmin = static_cast<T>(-8 + static_cast<int32_t>(symmetric));
    qmax = static_cast<T>(7);
  } else if (qnn_data_type == QNN_DATATYPE_UFIXED_POINT_4) {
    qmin = static_cast<T>(0);
    qmax = static_cast<T>(15);
  } else if (qnn_data_type == QNN_DATATYPE_SFIXED_POINT_32) {
    qmin = static_cast<T>(std::numeric_limits<int32_t>::min() + static_cast<int32_t>(symmetric));
    qmax = static_cast<T>(std::numeric_limits<int32_t>::max());
  } else {
    RETURN_IF(true, ("Qnn Data Type: " + std::to_string(qnn_data_type) + " not supported yet.").c_str());
  }
  return Ort::Status();
}

template <typename T>
inline T Saturate(const T qmax,
                  const T qmin,
                  const T quant_value) {
  if (quant_value > qmax) {
    return qmax;
  } else if (quant_value < qmin) {
    return qmin;
  } else {
    return quant_value;
  }
}

Ort::Status GetQuantParams(float rmin,
                           float rmax,
                           const Qnn_DataType_t qnn_data_type,
                           float& scale,
                           int32_t& zero_point,
                           bool symmetric = false);

double Dequantize(int32_t offset, float scale, const double quant_value);

// Dequantizes the given quantized data using the provided quantization parameters (scales and offsets).
// Supports both per-tensor and per-channel quantization. Must provide an axis argument
// for per-channel quantization.
// The provided offsets must use the QNN convention where offset = -zero_point.
Ort::Status DequantizePerChannel(gsl::span<const uint8_t> quant_bytes, gsl::span<const uint32_t> shape,
                                 gsl::span<const float> scales, gsl::span<const int32_t> offsets,
                                 /*out*/ gsl::span<float> data, Qnn_DataType_t data_type,
                                 std::optional<int64_t> axis = std::nullopt);

// Recovers the true two's-complement value of sub-byte data that UnpackInitializerData() expanded
// to one byte per element with the unused high bits masked off (UnpackInt4ToInt8 / UnpackInt2ToInt8
// mask to work around a QNN INT4 accuracy bug; that mask must stay). Consumers that read those
// bytes as plain integers need this: DequantizePerChannel is told SFIXED_POINT_8, since
// CreateMapQuantize collapses INT4 into it on non-GPU backends, so a negative 4-bit value would
// read back as q + 16. UINT4/UINT2 are never masked and are left alone.
void SignExtendUnpackedSubByteData(ONNXTensorElementDataType onnx_data_type,
                                   /*in,out*/ gsl::span<uint8_t> bytes);

Ort::Status Quantize(const double double_value,
                     const float scale,
                     const int32_t zero_point,
                     const Qnn_DataType_t qnn_data_type,
                     int& quant_value);

size_t ShapeSizeCalc(gsl::span<const uint32_t> shape, size_t start, size_t end);

// Computes the quantization parameters (scales and offsets) for the given data.
// Supports both per-tensor and per-channel quantization. Must provide an axis argument
// for per-channel quantization.
// The offsets use the QNN convention where offset = -zero_point.
Ort::Status GetDataQuantParams(gsl::span<const float> data, gsl::span<const uint32_t> shape,
                               /*out*/ gsl::span<float> scales, /*out*/ gsl::span<int32_t> offsets,
                               Qnn_DataType_t data_type, bool symmetric = false,
                               std::optional<int64_t> axis = std::nullopt);

// Quantizes the given float data using the provided quantization parameters (scales and offsets).
// Supports both per-tensor and per-channel quantization. Must provide an axis argument
// for per-channel quantization.
// The provided offsets must use the QNN convention where offset = -zero_point.
Ort::Status QuantizeData(gsl::span<const float> data, gsl::span<const uint32_t> shape,
                         gsl::span<const float> scales, gsl::span<const int32_t> offsets,
                         /*out*/ gsl::span<uint8_t> quant_bytes, Qnn_DataType_t data_type,
                         std::optional<int64_t> axis = std::nullopt);

// Converts ONNX block quantization (BQ) scales to QNN LPBQ (BLOCKWISE_EXPANSION) format.
// Supports int4 (bitwidth=4) weight block quantization.
//
// The ONNX BQ scale tensor has shape [num_blocks_per_channel, num_channels] in block-major order
// (i.e., the block axis is axis 0 and the channel axis is axis 1). If the ONNX block axis is 1
// instead of 0, the caller must transpose the scale data before calling this function.
//
// Algorithm :
//   max_int_scale             = 2^bitwidth  (16 for int4)
//   per_channel_scale[c]      = max(bq_scales[:, c]) / max_int_scale
//   per_block_int_scale[c, b] = clamp(round(bq_scales[b, c] / per_channel_scale[c]), 1, max_int_scale)
//
// The output per_block_int_scales is in channel-major order [num_channels * num_blocks_per_channel],
// which is the layout required by QNN LPBQ (BLOCKWISE_EXPANSION).
//
// Returns failure if:
//   - The encoding is asymmetric (non-zero offsets), which LPBQ does not support.
//   - Any block scale is negative or non-finite.
//   - Input sizes are inconsistent.
Ort::Status ConvertBlockQuantScalesToLpbq(gsl::span<const float> bq_scales,
                                          gsl::span<const int32_t> bq_offsets,
                                          uint32_t num_blocks_per_channel,
                                          uint32_t num_channels,
                                          uint32_t bitwidth,
                                          /*out*/ std::vector<float>& per_channel_scales,
                                          /*out*/ std::vector<uint8_t>& per_block_int_scales,
                                          /*out*/ std::vector<int32_t>& offsets);

// Quantizes the given float data using the provided Low Power Block Quantization parameters
// (float channel_scales, int block_scales and offsets)
// The provided offsets must use the QNN convention where offset = -zero_point.
Ort::Status LowPowerBlockQuantizeData(gsl::span<const float> data,
                                      gsl::span<const uint32_t> data_shape,
                                      gsl::span<const float> channel_scales,
                                      gsl::span<const uint8_t> block_scales,
                                      gsl::span<const int32_t> offsets,
                                      /*out*/ gsl::span<uint8_t> quant_bytes,
                                      Qnn_DataType_t data_type,
                                      int64_t data_axis,
                                      int64_t block_scales_axis,
                                      size_t channel_block_size,
                                      gsl::span<const uint32_t> block_scales_shape);

// Quantizes (per-tensor) the given float data using the provided scale and offset.
// The provided offset must use the QNN convention where offset = -zero_point.
template <typename QuantType>
inline Ort::Status QuantizeData(gsl::span<const float> data, float scale, int32_t offset,
                                /*out*/ gsl::span<uint8_t> quant_bytes) {
  const size_t num_elems = data.size();
  const size_t expected_output_bytes = sizeof(QuantType) * num_elems;
  RETURN_IF_NOT(expected_output_bytes == quant_bytes.size(),
                "Output buffer is not large enough to hold quantized bytes.");
  const double clip_min = static_cast<double>(std::numeric_limits<QuantType>::lowest());
  const double clip_max = static_cast<double>(std::numeric_limits<QuantType>::max());

  QuantType* output = reinterpret_cast<QuantType*>(quant_bytes.data());
  for (size_t i = 0; i < num_elems; ++i) {
    const double scale_dbl = static_cast<double>(scale);
    const double offset_dbl = static_cast<double>(offset);
    double float_val = std::nearbyint(static_cast<double>(data[i]) / scale_dbl) - offset_dbl;
    float_val = std::max(float_val, clip_min);
    float_val = std::min(float_val, clip_max);
    output[i] = static_cast<QuantType>(float_val);
  }
  return Ort::Status();
}

// Define a specialized struct for Int4 quantization traits
// This allows us to use template specialization for Int4 quantization while
// maintaining a consistent interface with other quantization types
struct Int4QuantTraits {
  // The storage type used for Int4 values (int8_t is used since QNN expects
  // Int4 values to be stored in 8-bit containers with the upper 4 bits unused)
  using StorageType = int8_t;

  // Clipping range for Int4 values:
  // - For signed Int4, the range is [-8, 7]
  // - We use these constants to ensure quantized values stay within valid range
  static constexpr double clip_min = -8.0;
  static constexpr double clip_max = 7.0;
};

// Template specialization for Int4 quantization
// Quantizes (per-tensor) the given float data using the provided scale and offset.
// The provided offset must use the QNN convention where offset = -zero_point.
template <>
inline Ort::Status QuantizeData<Int4QuantTraits>(gsl::span<const float> data, float scale, int32_t offset,
                                                 /*out*/ gsl::span<uint8_t> quant_bytes) {
  const size_t num_elems = data.size();
  const size_t expected_output_bytes = sizeof(int8_t) * num_elems;
  RETURN_IF_NOT(expected_output_bytes == quant_bytes.size(),
                "Output buffer is not large enough to hold quantized bytes.");
  const double clip_min = static_cast<double>(Int4QuantTraits::clip_min);
  const double clip_max = static_cast<double>(Int4QuantTraits::clip_max);

  int8_t* output = reinterpret_cast<int8_t*>(quant_bytes.data());
  for (size_t i = 0; i < num_elems; ++i) {
    const double scale_dbl = static_cast<double>(scale);
    const double offset_dbl = static_cast<double>(offset);
    double float_val = std::nearbyint(static_cast<double>(data[i]) / scale_dbl) - offset_dbl;
    float_val = std::max(float_val, clip_min);
    float_val = std::min(float_val, clip_max);
    output[i] = static_cast<int8_t>(float_val);
  }
  return Ort::Status();
}

// Re-writes a buffer of packed 4-bit elements to a buffer of unpacked 8-bit elements.
// QNN requires that 4-bit weights are unpacked to 8-bit.
template <bool Signed>
Ort::Status UnpackInt4ToInt8(size_t num_int4_elems, std::vector<uint8_t>& data_bytes) {
  if constexpr (Signed) {  // INT4
    std::vector<uint8_t> packed_int4_bytes = std::move(data_bytes);
    data_bytes = std::vector<uint8_t>(num_int4_elems);

    auto dst = gsl::make_span(reinterpret_cast<int8_t*>(data_bytes.data()), data_bytes.size());
    auto src = gsl::make_span(reinterpret_cast<const Int4x2*>(packed_int4_bytes.data()), packed_int4_bytes.size());
    RETURN_IF_NOT(Int4x2::Unpack(dst, src), "Failed to unpack Tensor<Int4x2> for QNN");

    // NOTE: Masking off top 4 bits to workaround a QNN INT4 accuracy bug.
    // Docs explicitly state that masking off top 4 bits should not be required, but we have to do it.
    for (size_t i = 0; i < dst.size(); i++) {
      dst[i] &= 0x0F;  // -3 (0b1111_1101) becomes 13 (0b0000_1101)
    }
  } else {  // UINT4
    std::vector<uint8_t> packed_uint4_bytes = std::move(data_bytes);
    data_bytes = std::vector<uint8_t>(num_int4_elems);

    auto dst = gsl::make_span(reinterpret_cast<uint8_t*>(data_bytes.data()), data_bytes.size());
    auto src = gsl::make_span(reinterpret_cast<const UInt4x2*>(packed_uint4_bytes.data()), packed_uint4_bytes.size());
    RETURN_IF_NOT(UInt4x2::Unpack(dst, src), "Failed to unpack Tensor<UInt4x2> for QNN");
  }

  return Ort::Status();
}

// Re-writes a buffer of packed 2-bit elements to a buffer of unpacked 8-bit elements.
// QNN requires that 2-bit weights are unpacked to 8-bit (stored in lower 2 bits).
template <bool Signed>
Ort::Status UnpackInt2ToInt8(size_t num_int2_elems, std::vector<uint8_t>& data_bytes) {
  if constexpr (Signed) {  // INT2
    std::vector<uint8_t> packed_int2_bytes = std::move(data_bytes);
    data_bytes = std::vector<uint8_t>(num_int2_elems);

    auto dst = gsl::make_span(reinterpret_cast<int8_t*>(data_bytes.data()), data_bytes.size());
    auto src = gsl::make_span(reinterpret_cast<const Int2x4*>(packed_int2_bytes.data()), packed_int2_bytes.size());
    RETURN_IF_NOT(Int2x4::Unpack(dst, src), "Failed to unpack Tensor<Int2x4> for QNN");

    // Mask off top 6 bits (keep lower 2 bits), consistent with the INT4 masking workaround for QNN.
    for (size_t i = 0; i < dst.size(); i++) {
      dst[i] &= 0x03;  // e.g., -1 (0b11111111) becomes 3 (0b00000011)
    }
  } else {  // UINT2
    std::vector<uint8_t> packed_uint2_bytes = std::move(data_bytes);
    data_bytes = std::vector<uint8_t>(num_int2_elems);

    auto dst = gsl::make_span(reinterpret_cast<uint8_t*>(data_bytes.data()), data_bytes.size());
    auto src = gsl::make_span(reinterpret_cast<const UInt2x4*>(packed_uint2_bytes.data()), packed_uint2_bytes.size());
    RETURN_IF_NOT(UInt2x4::Unpack(dst, src), "Failed to unpack Tensor<UInt2x4> for QNN");
  }

  return Ort::Status();
}

// This function exploits bit-manipulation trick to transform from unsigned to signed.
// Formally, an unsigned value subtracts zero point (i.e.,  1 << (bits - 1)) to become a signed value. This subtraction
// is essentially "flipping" the most-significant bit, which can be achieved through XOR with the zero point. While
// taking the data being packed into consideration, simultaneously flipping all packed values can be faster than a
// sequence of shifting, subtracting, and repacking operations for each packed value one by one.
inline Ort::Status TransformUnsignedToSignedFixedPoint(std::vector<uint8_t>& quant_data, int64_t bits) {
  uint8_t mask = 0;
  if (bits == 2) {
    mask = 0b10101010;
  } else if (bits == 4) {
    mask = 0b10001000;
  } else if (bits == 8) {
    mask = 0b10000000;
  } else {
    return MAKE_EP_FAIL("Unsupported bits to transform data from unsigned to signed.");
  }

  for (size_t idx = 0; idx < quant_data.size(); ++idx) {
    quant_data[idx] ^= mask;
  }

  return Ort::Status();
}

inline std::vector<int64_t> GetInitializerShape(const OrtValueInfo* initializer, const OrtApi& ort_api) {
  const OrtTypeInfo* type_info = nullptr;
  OrtStatus* status = ort_api.GetValueInfoTypeInfo(initializer, &type_info);
  if (status != nullptr) return {};

  const OrtTensorTypeAndShapeInfo* tensor_type_and_shape_info = nullptr;
  status = ort_api.CastTypeInfoToTensorInfo(type_info, &tensor_type_and_shape_info);
  if (status != nullptr) return {};

  size_t num_dims;
  status = ort_api.GetDimensionsCount(tensor_type_and_shape_info, &num_dims);
  if (status != nullptr) return {};

  std::vector<int64_t> tensor_shape_vec;
  tensor_shape_vec.resize(num_dims, 0);
  status = ort_api.GetDimensions(tensor_type_and_shape_info, tensor_shape_vec.data(), tensor_shape_vec.size());
  if (status != nullptr) return {};

  return tensor_shape_vec;
}

// TensorShape GetTensorProtoShape(const ONNX_NAMESPACE::TensorShapeProto& tensor_shape_proto);

template <typename T, typename P>
Ort::Status PermuteShape(gsl::span<const T> input_shape, gsl::span<const P> perm, gsl::span<T> output_shape) {
  const size_t rank = input_shape.size();
  RETURN_IF_NOT(rank == perm.size() && rank == output_shape.size(),
                "PermuteShape(): expect all arguments to have the same rank.");

  for (size_t i = 0; i < rank; ++i) {
    size_t p = static_cast<size_t>(perm[i]);
    output_shape[i] = input_shape[p];
  }

  return Ort::Status();
}

// Workaround for a QNN HTP backend bug: a non-identity, shape-changing Transpose that only
// moves dimensions of size 1 preserves the flat element order and is therefore equivalent to a
// Reshape. HTP can silently miscompute such a Transpose (for example, [128, 1, 128] with perm
// [1, 0, 2] returns the transposed data instead of the original order).
//
// The lowering is semantically valid on every QNN backend, so callers apply it unconditionally.
// `output_shape` must equal the permuted input shape, and `perm` must be a valid permutation.
// Zero-sized dimensions are rejected to keep empty tensors on the original Transpose path.
// TODO: Remove this workaround and its call sites once the downstream QNN HTP bug is fixed.
// https://github.com/onnxruntime/onnxruntime-qnn/issues/1020
inline bool NeedsHtpTransposeReshapeWorkaround(gsl::span<const uint32_t> input_shape,
                                               gsl::span<const uint32_t> perm,
                                               gsl::span<const uint32_t> output_shape) {
  const size_t rank = input_shape.size();
  if (perm.size() != rank || output_shape.size() != rank || IsIdentityPerm(perm) ||
      std::equal(input_shape.begin(), input_shape.end(), output_shape.begin())) {
    return false;
  }

  std::vector<bool> seen_axis(rank, false);
  bool has_previous_non_unit_axis = false;
  uint32_t previous_non_unit_axis = 0;

  for (size_t i = 0; i < rank; ++i) {
    const uint32_t axis = perm[i];
    if (axis >= rank || seen_axis[axis]) {
      return false;
    }
    seen_axis[axis] = true;

    const uint32_t dim = input_shape[axis];
    if (dim == 0 || output_shape[i] != dim) {
      return false;
    }

    // Moving size-1 dimensions does not change the flat element order. Non-unit dimensions must
    // keep their relative order.
    if (dim != 1) {
      if (has_previous_non_unit_axis && axis < previous_non_unit_axis) {
        return false;
      }
      previous_non_unit_axis = axis;
      has_previous_non_unit_axis = true;
    }
  }

  return true;
}

// Computes the broadcasted shape of two shapes following NumPy/ONNX broadcasting rules
// (right-aligned dimensions; a dim of 1 broadcasts against any dim).
template <typename T>
Ort::Status BroadcastShape(const std::vector<T>& a, const std::vector<T>& b,
                           /*out*/ std::vector<T>& out) {
  const size_t rank = std::max(a.size(), b.size());
  out.assign(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    const T da = (i < a.size()) ? a[a.size() - 1 - i] : 1;
    const T db = (i < b.size()) ? b[b.size() - 1 - i] : 1;
    T dim = 0;
    if (da == db) {
      dim = da;
    } else if (da == 1) {
      dim = db;
    } else if (db == 1) {
      dim = da;
    } else {
      return MAKE_EP_FAIL("BroadcastShape: incompatible dimensions, cannot broadcast.");
    }
    out[rank - 1 - i] = dim;
  }
  return Ort::Status();
}

// Gets error message associated with QNN error handle value.
std::string GetQnnErrorMessage(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                               Qnn_ErrorHandle_t qnn_error_handle);

// Gets verbose error message associated with QNN error handle value.
std::string GetVerboseQnnErrorMessage(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                      Qnn_ErrorHandle_t qnn_error_handle);

// Returns "Error: <qnn_message>, Code: <code>" suffix for error messages.
std::string FormatQnnError(const QNN_INTERFACE_VER_TYPE& qnn_interface, Qnn_ErrorHandle_t error);

// NCHW shape to channel last
template <typename T>
Ort::Status NchwShapeToNhwc(gsl::span<const T> nchw_shape, gsl::span<T> nhwc_shape) {
  RETURN_IF_NOT(nchw_shape.size() == 4, "shape should have 4 dimension NCHW.");
  nhwc_shape[0] = nchw_shape[0];
  nhwc_shape[1] = nchw_shape[2];
  nhwc_shape[2] = nchw_shape[3];
  nhwc_shape[3] = nchw_shape[1];

  return Ort::Status();
}

// Returns the channel-first (NCHW/NCDHW) -> channel-last (NHWC/NDHWC) permutation for the
// given tensor rank. Works for any rank >= 2: e.g. rank 4 -> {0,2,3,1}, rank 5 -> {0,2,3,4,1}.
inline std::vector<uint32_t> ChannelFirstToLastPerm(size_t rank) {
  std::vector<uint32_t> perm(rank);
  perm[0] = 0;
  for (size_t i = 2; i < rank; ++i) {
    perm[i - 1] = static_cast<uint32_t>(i);
  }
  perm[rank - 1] = 1;
  return perm;
}

// Returns the channel-last (NHWC/NDHWC) -> channel-first (NCHW/NCDHW) permutation for the
// given tensor rank (inverse of ChannelFirstToLastPerm).
inline std::vector<uint32_t> ChannelLastToFirstPerm(size_t rank) {
  std::vector<uint32_t> perm(rank);
  perm[0] = 0;
  perm[1] = static_cast<uint32_t>(rank - 1);
  for (size_t i = 2; i < rank; ++i) {
    perm[i] = static_cast<uint32_t>(i - 1);
  }
  return perm;
}

// Applies a permutation to a shape vector and returns the permuted shape.
inline std::vector<uint32_t> ApplyPermToShape(const std::vector<uint32_t>& shape,
                                              const std::vector<uint32_t>& perm) {
  std::vector<uint32_t> out(shape.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    out[i] = shape[perm[i]];
  }
  return out;
}

// NCHW shape to HWCN shape, required for Conv weight
template <typename T>
Ort::Status NchwShapeToHwcn(gsl::span<const T> nchw_shape, gsl::span<T> hwcn_shape) {
  if (nchw_shape.size() == 4) {
    hwcn_shape[0] = nchw_shape[2];
    hwcn_shape[1] = nchw_shape[3];
    hwcn_shape[2] = nchw_shape[1];
    hwcn_shape[3] = nchw_shape[0];
  } else if (nchw_shape.size() == 5) {
    hwcn_shape[0] = nchw_shape[2];
    hwcn_shape[1] = nchw_shape[3];
    hwcn_shape[2] = nchw_shape[4];
    hwcn_shape[3] = nchw_shape[1];
    hwcn_shape[4] = nchw_shape[0];
  } else {
    return MAKE_EP_FAIL("Unsupported rank! only support 4 or 5.");
  }

  return Ort::Status();
}

// CNHW shape to HWCN shape, required for Conv weight
template <typename T>
Ort::Status CnhwShapeToHwcn(gsl::span<const T> cnhw_shape, gsl::span<T> hwcn_shape) {
  if (cnhw_shape.size() == 4) {
    hwcn_shape[0] = cnhw_shape[2];
    hwcn_shape[1] = cnhw_shape[3];
    hwcn_shape[2] = cnhw_shape[0];
    hwcn_shape[3] = cnhw_shape[1];
  } else if (cnhw_shape.size() == 5) {
    hwcn_shape[0] = cnhw_shape[2];
    hwcn_shape[1] = cnhw_shape[3];
    hwcn_shape[2] = cnhw_shape[4];
    hwcn_shape[3] = cnhw_shape[0];
    hwcn_shape[4] = cnhw_shape[1];
  } else {
    return MAKE_EP_FAIL("Unsupported rank! only support 4 or 5.");
  }

  return Ort::Status();
}

Ort::Status TransposeFromNchwToHwcn(const QnnModelWrapper& qnn_model_wrapper,
                                    const OrtValueInfo* initializer,
                                    std::vector<uint8_t>& transposed_data,
                                    bool is_3d = false);
Ort::Status TransposeFromNchwToHwcn(std::vector<int64_t>&& input_shape_dims,
                                    size_t elem_byte_size,
                                    gsl::span<const uint8_t> input_buffer,
                                    gsl::span<uint8_t> output_buffer,
                                    bool is_3d = false);

Ort::Status TransposeFromCnhwToHwcn(const QnnModelWrapper& qnn_model_wrapper,
                                    const OrtValueInfo* initializer,
                                    std::vector<uint8_t>& transposed_data,
                                    bool is_3d = false);
Ort::Status TransposeFromCnhwToHwcn(std::vector<int64_t>&& input_shape_dims,
                                    size_t elem_byte_size,
                                    gsl::span<const uint8_t> input_buffer,
                                    gsl::span<uint8_t> output_buffer,
                                    bool is_3d = false);

Ort::Status TwoDimensionTranspose(const QnnModelWrapper& qnn_model_wrapper,
                                  std::vector<uint32_t>& data_shape,
                                  const OrtValueInfo* initializer,
                                  std::vector<uint8_t>& transposed_data,
                                  const Ort::Logger& logger,
                                  bool skip_output_data_copy = false);

// Transposes a [rows, cols] buffer of `elem_byte_size`-wide elements into a [cols, rows] buffer.
// Both buffers must hold exactly rows * cols * elem_byte_size bytes.
Ort::Status TwoDimensionTranspose(size_t rows,
                                  size_t cols,
                                  size_t elem_byte_size,
                                  gsl::span<const uint8_t> input_buffer,
                                  gsl::span<uint8_t> output_buffer);

Ort::Status ValidateTwoDimensionTransposeInput(gsl::span<const uint32_t> data_shape,
                                               size_t data_size);

template <typename T>
Ort::Status TwoDimensionTranspose(const std::vector<T>& data,
                                  const std::vector<uint32_t>& data_shape,
                                  /* out */ std::vector<T>& transposed_data,
                                  const Ort::Logger& logger,
                                  bool skip_output_data_copy = false) {
  RETURN_IF_ERROR(ValidateTwoDimensionTransposeInput(data_shape, data.size()));
  const size_t rows = data_shape[0];
  const size_t cols = data_shape[1];
  const size_t element_count = rows * cols;
  transposed_data.resize(element_count, 0);

  if (skip_output_data_copy) {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                "Only shape and dtype validation are required, so we can use dummy tensor to avoid heavy memcpy.");
    return Ort::Status();
  }

  const auto input = gsl::make_span(data);
  auto output = gsl::make_span(transposed_data);

  for (size_t row = 0; row < rows; row++) {
    for (size_t col = 0; col < cols; col++) {
      const size_t src_index = (row * cols + col);
      const size_t dst_index = (col * rows + row);
      output[dst_index] = input[src_index];
    }
  }

  return Ort::Status();
}

Ort::Status InsertConvertOp(QnnModelWrapper& qnn_model_wrapper,
                            const std::string& convert_input_name,
                            const std::string& convert_output_name,
                            Qnn_DataType_t input_qnn_data_type,
                            Qnn_DataType_t output_qnn_data_type,
                            int32_t input_offset,
                            float input_scale,
                            const std::vector<uint32_t>& output_shape,
                            bool output_symmetric,
                            bool do_op_validation,
                            Qnn_TensorType_t output_tensor_type = QNN_TENSOR_TYPE_NATIVE);

// Adds `output_name` and the op producing it. HTP Conv/MatMul/FullyConnected only emit their activation's
// datatype, so a 16-bit activation with an 8-bit output is built as the op into a 16-bit intermediate
// spanning exactly the output's range, followed by a Convert into `output_name`. HTP also lacks float32
// kernels for a quantized weight, so a float32 activation with a quantized weight runs the op in float16
// between Casts.
Ort::Status AddOpWithQuantizedOutput(QnnModelWrapper& qnn_model_wrapper,
                                     const std::string& node_name,
                                     const std::string& op_type,
                                     std::vector<std::string>&& input_names,
                                     std::vector<std::string>&& param_tensor_names,
                                     const std::string& output_name,
                                     Qnn_TensorType_t output_tensor_type,
                                     Qnn_DataType_t output_qnn_data_type,
                                     QnnQuantParamsWrapper&& output_quant_param,
                                     std::vector<uint32_t>&& output_shape,
                                     Qnn_DataType_t activation_qnn_data_type,
                                     bool do_op_validation);

// Derives a `to_dtype` scale/offset that covers the same real-value range as `from_offset`/`from_scale`
// (a `from_dtype` encoding), without building a Convert node. Shared by InsertConvertOp and the
// mixed-precision bridge in mixed_precision_convert_utils.cc so the range-derivation math has one source.
Ort::Status DeriveScaleOffsetForDtype(Qnn_DataType_t from_dtype, int32_t from_offset, float from_scale,
                                      Qnn_DataType_t to_dtype, bool to_symmetric,
                                      float& to_scale, int32_t& to_offset);

/**
 * Get permutation to transpose given axis to the last one.
 *
 * @param[in] axis the current axis to be transposed
 * @param[in] rank the expected rank for permutation
 * @param[out] perm the permutation for transpose
 * @return execution status of this function
 */
Ort::Status GetPermToLastAxis(uint32_t axis, uint32_t rank, std::vector<uint32_t>& perm);

/**
 * Get the current timestamp in microseconds
 *
 * @return the current timestamp in microseconds
 */
uint64_t GetTimeStampInUs();

// Checks that a quantized bias scale is exactly the scale a (weights_scale * activation_scale).
// Any other value has to be requantized before emission.
// The comparison is exact because quantizers emit exactly float(weights_scale * activation_scale).
// It must not use an absolute epsilon: bias scales are a product of two small scales and get as
// small as 1e-10, so an epsilon like 1e-5 is far larger than the scales being compared
bool CheckBiasScaleMatch(float bias_scale, float weights_scale, float activation_scale);

// Extracts weight scales from a QnnQuantParamsWrapper.
// Supports per-tensor (SCALE_OFFSET, BW_SCALE_OFFSET), per-channel (AXIS_SCALE_OFFSET,
// BW_AXIS_SCALE_OFFSET), and LPBQ (BLOCKWISE_EXPANSION).
Ort::Status GetWeightQuantScales(const QnnQuantParamsWrapper& weight_quant_param,
                                 std::vector<float>& weights_scales);

// Extracts scales, offsets, and the quantization axis from a per-tensor or per-axis quantization encoding
// (used for biases and for 8/16-bit weights). Per-tensor encodings return one scale/offset and axis 0.
// Supports SCALE_OFFSET, BW_SCALE_OFFSET, AXIS_SCALE_OFFSET, BW_AXIS_SCALE_OFFSET.
// Returns failure for unsupported encodings.
Ort::Status GetScalesAndOffsets(const QnnQuantParamsWrapper& quant_param,
                                std::vector<float>& scales,
                                std::vector<int32_t>& offsets,
                                int32_t& axis);

// Quantizes a float bias tensor to int32 using bias_scale = activation_scale * weight_scale.
// Used when the bias is provided as float (no quantization info) but activation and weight are quantized.
// If weights_scales has a single element, per-tensor bias quantization is used (all channels share one scale).
// Otherwise, per-channel bias quantization is used (one scale per output channel).
// The output quantized_bias_bytes contains packed int32 values (4 bytes per channel).
// bias_offsets is always all-zeros (symmetric quantization).
Ort::Status QuantizeFloatBiasTensor(gsl::span<const float> float_bias_data,
                                    gsl::span<const float> weights_scales,
                                    float activation_scale,
                                    /*out*/ std::vector<uint8_t>& quantized_bias_bytes,
                                    /*out*/ std::vector<float>& bias_scales,
                                    /*out*/ std::vector<int32_t>& bias_offsets);

// Requantizes a static bias tensor with new quantization parameters
// This function:
// 1. Dequantizes the bias tensor to float using current parameters
// 2. Calculates new bias_scale[i] = weights_scale[i] * activation_scale for each channel
// 3. Quantizes back to the target data type with new parameters
Ort::Status RequantizeBiasTensor(const std::vector<uint8_t>& original_bias_data,
                                 const std::vector<uint32_t>& bias_shape,
                                 gsl::span<const float> current_scales,
                                 gsl::span<const int32_t> current_offsets,
                                 gsl::span<const float> weights_scales,
                                 float activation_scale,
                                 Qnn_DataType_t data_type,
                                 /*out*/ std::vector<uint8_t>& requantized_bias_data,
                                 /*out*/ std::vector<float>& new_scales,
                                 /*out*/ std::vector<int32_t>& new_offsets,
                                 std::optional<int64_t> axis = std::nullopt);

#define CASE_UNPACK(TYPE, ELEMENT_TYPE, DATA_SIZE)                                                             \
  case ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_##TYPE: {                                      \
    const OrtTypeInfo* type_info_##TYPE = nullptr;                                                             \
    auto status = ort_api.GetValueInfoTypeInfo(initializer, &type_info_##TYPE);                                \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get value info type info");                                               \
    }                                                                                                          \
    const OrtTensorTypeAndShapeInfo* tensor_type_and_shape_info_##TYPE = nullptr;                              \
    status = ort_api.CastTypeInfoToTensorInfo(type_info_##TYPE, &tensor_type_and_shape_info_##TYPE);           \
    if (status != nullptr || tensor_type_and_shape_info_##TYPE == nullptr) {                                   \
      return MAKE_EP_FAIL("Failed to cast type info to tensor info");                                          \
    }                                                                                                          \
    size_t num_dims_##TYPE = 0;                                                                                \
    status = ort_api.GetDimensionsCount(tensor_type_and_shape_info_##TYPE, &num_dims_##TYPE);                  \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get dimensions count");                                                   \
    }                                                                                                          \
    std::vector<int64_t> dims_##TYPE(num_dims_##TYPE);                                                         \
    status = ort_api.GetDimensions(tensor_type_and_shape_info_##TYPE, dims_##TYPE.data(), dims_##TYPE.size()); \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get dimensions");                                                         \
    }                                                                                                          \
                                                                                                               \
    /* Calculate element count from shape */                                                                   \
    size_t element_count = 1;                                                                                  \
    for (size_t i = 0; i < num_dims_##TYPE; ++i) {                                                             \
      element_count *= static_cast<size_t>(dims_##TYPE[i]);                                                    \
    }                                                                                                          \
                                                                                                               \
    /* Calculate tensor byte size */                                                                           \
    size_t tensor_byte_size = element_count * sizeof(ELEMENT_TYPE);                                            \
                                                                                                               \
    /* Get tensor data */                                                                                      \
    const OrtValue* initializer_value = nullptr;                                                               \
    status = ort_api.ValueInfo_GetInitializerValue(initializer, &initializer_value);                           \
    if (status != nullptr || initializer_value == nullptr) {                                                   \
      return MAKE_EP_FAIL("Failed to get initializer value");                                                  \
    }                                                                                                          \
    const void* data = nullptr;                                                                                \
    status = ort_api.GetTensorData(initializer_value, &data);                                                  \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get tensor data");                                                        \
    }                                                                                                          \
                                                                                                               \
    /* Resize output buffer and copy data */                                                                   \
    unpacked_tensor.resize(tensor_byte_size);                                                                  \
    if (data != nullptr && tensor_byte_size > 0) {                                                             \
      std::memcpy(unpacked_tensor.data(), data, tensor_byte_size);                                             \
    }                                                                                                          \
    return Ort::Status();                                                                                      \
  }

#define CASE_UNPACK_INT4(TYPE, ELEMENT_TYPE, DATA_SIZE)                                                        \
  case ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_##TYPE: {                                      \
    /* Get tensor shape to calculate element count */                                                          \
    const OrtTypeInfo* type_info_##TYPE = nullptr;                                                             \
    auto status = ort_api.GetValueInfoTypeInfo(initializer, &type_info_##TYPE);                                \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get value info type info");                                               \
    }                                                                                                          \
    const OrtTensorTypeAndShapeInfo* tensor_type_and_shape_info_##TYPE = nullptr;                              \
    status = ort_api.CastTypeInfoToTensorInfo(type_info_##TYPE, &tensor_type_and_shape_info_##TYPE);           \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to cast type info to tensor info");                                          \
    }                                                                                                          \
    size_t num_dims_##TYPE = 0;                                                                                \
    status = ort_api.GetDimensionsCount(tensor_type_and_shape_info_##TYPE, &num_dims_##TYPE);                  \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get dimensions count");                                                   \
    }                                                                                                          \
    std::vector<int64_t> dims_##TYPE(num_dims_##TYPE);                                                         \
    status = ort_api.GetDimensions(tensor_type_and_shape_info_##TYPE, dims_##TYPE.data(), dims_##TYPE.size()); \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get dimensions");                                                         \
    }                                                                                                          \
                                                                                                               \
    /* Calculate element count from shape */                                                                   \
    size_t element_count = 1;                                                                                  \
    for (size_t i = 0; i < num_dims_##TYPE; ++i) {                                                             \
      element_count *= static_cast<size_t>(dims_##TYPE[i]);                                                    \
    }                                                                                                          \
                                                                                                               \
    /* Calculate packed element count and tensor byte size for INT4/UINT4 */                                   \
    size_t packed_element_count = ELEMENT_TYPE::CalcNumInt4Pairs(element_count);                               \
    size_t tensor_byte_size = packed_element_count * sizeof(ELEMENT_TYPE);                                     \
                                                                                                               \
    /* Get tensor data */                                                                                      \
    const OrtValue* initializer_value = nullptr;                                                               \
    status = ort_api.ValueInfo_GetInitializerValue(initializer, &initializer_value);                           \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get initializer value");                                                  \
    }                                                                                                          \
    const void* data = nullptr;                                                                                \
    status = ort_api.GetTensorData(initializer_value, &data);                                                  \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get tensor data");                                                        \
    }                                                                                                          \
                                                                                                               \
    /* Resize output buffer and copy data */                                                                   \
    unpacked_tensor.resize(tensor_byte_size);                                                                  \
    if (data != nullptr && tensor_byte_size > 0) {                                                             \
      std::memcpy(unpacked_tensor.data(), data, tensor_byte_size);                                             \
    }                                                                                                          \
    return Ort::Status();                                                                                      \
  }

// Analogous to CASE_UNPACK_INT4 but for 2-bit types (4 elements per byte).
// Uses CalcNumInt2Quads instead of CalcNumInt4Pairs.
#define CASE_UNPACK_INT2(TYPE, ELEMENT_TYPE, DATA_SIZE)                                                        \
  case ONNXTensorElementDataType::ONNX_TENSOR_ELEMENT_DATA_TYPE_##TYPE: {                                      \
    const OrtTypeInfo* type_info_##TYPE = nullptr;                                                             \
    auto status = ort_api.GetValueInfoTypeInfo(initializer, &type_info_##TYPE);                                \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get value info type info");                                               \
    }                                                                                                          \
    const OrtTensorTypeAndShapeInfo* tensor_type_and_shape_info_##TYPE = nullptr;                              \
    status = ort_api.CastTypeInfoToTensorInfo(type_info_##TYPE, &tensor_type_and_shape_info_##TYPE);           \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to cast type info to tensor info");                                          \
    }                                                                                                          \
    size_t num_dims_##TYPE = 0;                                                                                \
    status = ort_api.GetDimensionsCount(tensor_type_and_shape_info_##TYPE, &num_dims_##TYPE);                  \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get dimensions count");                                                   \
    }                                                                                                          \
    std::vector<int64_t> dims_##TYPE(num_dims_##TYPE);                                                         \
    status = ort_api.GetDimensions(tensor_type_and_shape_info_##TYPE, dims_##TYPE.data(), dims_##TYPE.size()); \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get dimensions");                                                         \
    }                                                                                                          \
                                                                                                               \
    size_t element_count = 1;                                                                                  \
    for (size_t i = 0; i < num_dims_##TYPE; ++i) {                                                             \
      element_count *= static_cast<size_t>(dims_##TYPE[i]);                                                    \
    }                                                                                                          \
                                                                                                               \
    /* Calculate packed element count and tensor byte size for INT2/UINT2 (4 elements per byte) */             \
    size_t packed_element_count = ELEMENT_TYPE::CalcNumInt2Quads(element_count);                               \
    size_t tensor_byte_size = packed_element_count * sizeof(ELEMENT_TYPE);                                     \
                                                                                                               \
    const OrtValue* initializer_value = nullptr;                                                               \
    status = ort_api.ValueInfo_GetInitializerValue(initializer, &initializer_value);                           \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get initializer value");                                                  \
    }                                                                                                          \
    const void* data = nullptr;                                                                                \
    status = ort_api.GetTensorData(initializer_value, &data);                                                  \
    if (status != nullptr) {                                                                                   \
      return MAKE_EP_FAIL("Failed to get tensor data");                                                        \
    }                                                                                                          \
                                                                                                               \
    unpacked_tensor.resize(tensor_byte_size);                                                                  \
    if (data != nullptr && tensor_byte_size > 0) {                                                             \
      std::memcpy(unpacked_tensor.data(), data, tensor_byte_size);                                             \
    }                                                                                                          \
    return Ort::Status();                                                                                      \
  }

Ort::Status ReadExternalData(const OrtApi& ort_api,
                             const OrtExternalInitializerInfo* initializer,
                             const std::filesystem::path& model_path,
                             std::vector<uint8_t>& unpacked_tensor);

Ort::Status ResolveExternalDataPath(const std::filesystem::path& model_directory,
                                    const std::filesystem::path& relative_data_path,
                                    std::filesystem::path& resolved_data_path);

// expected_byte_size checks external storage before allocating or reading it.
// QnnModelWrapper also validates the size returned for embedded initializers.
Ort::Status UnpackInitializerData(const OrtApi& ort_api,
                                  const OrtValueInfo* initializer,
                                  const std::filesystem::path& model_path,
                                  std::vector<uint8_t>& unpacked_tensor,
                                  std::optional<size_t> expected_byte_size = std::nullopt);

/*
   Converts a pointer into a string
   Intended for ORT logging
*/
std::string PtrToString(const void* const ptr);

/**
 * Dequantizes a packed INT32 bias tensor to FP16 bytes.
 * Each element is computed as: fp16(int32[i] * scale[i or 0]).
 * @param raw_int32_bytes  Packed INT32 data (num_elems * sizeof(int32_t) bytes).
 * @param scales           Per-tensor (size 1) or per-channel (size num_elems) float scales.
 *                         Empty means all scales are 1.0f.
 * @param fp16_bytes       Output: FP16 bytes (num_elems * sizeof(uint16_t) bytes).
 */
Ort::Status DequantizeInt32BiasToFp16(gsl::span<const uint8_t> raw_int32_bytes,
                                      gsl::span<const float> scales,
                                      std::vector<uint8_t>& fp16_bytes);

// Dequantizes per-tensor or per-channel quantized data to FP16 bytes. `quant_param` supplies the
// scales, offsets and (for per-channel) the axis within `shape`.
Ort::Status DequantizeToFp16(gsl::span<const uint8_t> quant_bytes,
                             gsl::span<const uint32_t> shape,
                             const QnnQuantParamsWrapper& quant_param,
                             Qnn_DataType_t data_type,
                             /*out*/ std::vector<uint8_t>& fp16_bytes);

// Sets `saturates` when ProcessBiasForQuantizedOp would quantize the rank-1 initializer `bias_def` to
// weight_scale[c] * activation_scale and at least one channel would not fit in int32. Covers an int32 bias that
// is requantized and a float32 bias that is quantized. False for any other bias, and for an int32 bias already at
// that scale (no requantization happens).
Ort::Status BiasRequantizationSaturates(QnnModelWrapper& qnn_model_wrapper,
                                        const OrtNodeUnitIODef& bias_def,
                                        const QnnQuantParamsWrapper& weight_quant_param,
                                        float activation_scale,
                                        /*out*/ bool& saturates);

// Sets `max_abs` to the largest absolute real value of the constant `def` (NaN counts as infinity). A quantized
// per-tensor or per-axis initializer is dequantized first; a float32 initializer is read as is. `is_supported` is
// false (and `max_abs` 0) when `def` is not such an initializer.
Ort::Status GetConstantMaxAbs(QnnModelWrapper& qnn_model_wrapper,
                              const OrtNodeUnitIODef& def,
                              /*out*/ float& max_abs,
                              /*out*/ bool& is_supported);

// Processes a bias tensor for quantized ops (LPBQ Conv2D, etc.).
// Handles: INT32 quantized (check/requantize if mismatch), float (quantize).
// Sets was_handled=true if the bias was added to input_names.
// Sets was_handled=false if the bias should be processed normally by the caller
// (e.g., non-initializer, or activation/weight not quantized).
Ort::Status ProcessBiasForQuantizedOp(QnnModelWrapper& qnn_model_wrapper,
                                      const Ort::Logger& logger,
                                      const OrtNodeUnit& node_unit,
                                      const OrtNodeUnitIODef& bias_def,
                                      const QnnQuantParamsWrapper& act_quant_param,
                                      const QnnQuantParamsWrapper& weight_quant_param,
                                      std::vector<std::string>& input_names,
                                      bool& was_handled);

}  // namespace utils
}  // namespace qnn
}  // namespace onnxruntime
