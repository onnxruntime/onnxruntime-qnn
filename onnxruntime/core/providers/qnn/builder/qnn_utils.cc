// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/qnn/builder/qnn_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"

#include "core/providers/qnn/ort_api.h"
#include "core/providers/qnn/builder/qnn_def.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"

namespace onnxruntime {
namespace qnn {
namespace utils {

void UniqueNameGeneratorImpl::Reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  counter_.clear();
}

std::string UniqueNameGeneratorImpl::New(std::string_view base, std::string_view suffix) {
  std::string name(base);
  if (!suffix.empty()) {
    name.append(suffix);
  }
  std::lock_guard<std::mutex> lock(mutex_);
  int& count = counter_[name];
  if (count++ > 0) {
    name.append("_").append(std::to_string(count));
  }
  return name;
}

std::string UniqueNameGeneratorImpl::New(const OrtNodeUnit& node_unit, std::string_view suffix) {
  const std::string base = node_unit.Name();
  if (base.empty()) {
    return New(node_unit.OpType() + std::to_string(node_unit.Index()), suffix);
  }
  return New(base, suffix);
}

UniqueNameGeneratorImpl& UniqueNameGenerator() {
  static UniqueNameGeneratorImpl instance;
  return instance;
}

size_t GetElementSizeByType(const Qnn_DataType_t& data_type) {
  const static std::unordered_map<Qnn_DataType_t, size_t> data_type_to_size = {
      {QNN_DATATYPE_INT_8, 1},
      {QNN_DATATYPE_INT_16, 2},
      {QNN_DATATYPE_INT_32, 4},
      {QNN_DATATYPE_INT_64, 8},
      {QNN_DATATYPE_UINT_8, 1},
      {QNN_DATATYPE_UINT_16, 2},
      {QNN_DATATYPE_UINT_32, 4},
      {QNN_DATATYPE_UINT_64, 8},
      {QNN_DATATYPE_FLOAT_16, 2},
      {QNN_DATATYPE_FLOAT_32, 4},
      {QNN_DATATYPE_FLOAT_64, 8},
      {QNN_DATATYPE_BFLOAT_16, 2},
      {QNN_DATATYPE_BOOL_8, 1},
      {QNN_DATATYPE_SFIXED_POINT_4, sizeof(Int4x2)},
      {QNN_DATATYPE_SFIXED_POINT_8, 1},
      {QNN_DATATYPE_SFIXED_POINT_16, 2},
      {QNN_DATATYPE_SFIXED_POINT_32, 4},
      {QNN_DATATYPE_UFIXED_POINT_4, sizeof(Int4x2)},
      {QNN_DATATYPE_UFIXED_POINT_8, 1},
      {QNN_DATATYPE_UFIXED_POINT_16, 2},
      {QNN_DATATYPE_UFIXED_POINT_32, 4},
      {QNN_DATATYPE_UNDEFINED, 1}};

  auto pos = data_type_to_size.find(data_type);
  if (pos == data_type_to_size.end()) {
    ORT_CXX_API_THROW("Unknown QNN data type " + std::to_string(data_type), ORT_EP_FAIL);
  }
  return pos->second;
}

size_t GetElementSizeByType(ONNXTensorElementDataType elem_type) {
  const static std::unordered_map<ONNXTensorElementDataType, size_t> elem_type_to_size = {
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2, sizeof(Int2x4)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2, sizeof(UInt2x4)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4, sizeof(Int4x2)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4, sizeof(UInt4x2)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, sizeof(int8_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16, sizeof(int16_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, sizeof(int32_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, sizeof(int64_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, sizeof(uint8_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, sizeof(uint16_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32, sizeof(uint32_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64, sizeof(uint64_t)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN, 1},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ, 1},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2, 1},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ, 1},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, 2},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16, 2},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, sizeof(float)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, sizeof(double)},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, sizeof(bool)}};

  auto pos = elem_type_to_size.find(elem_type);
  if (pos == elem_type_to_size.end()) {
    ORT_CXX_API_THROW("Unknown element type " + std::to_string(elem_type), ORT_EP_FAIL);
  }
  return pos->second;
}

std::string_view GetElementNameByType(ONNXTensorElementDataType elem_type) {
  const static std::unordered_map<ONNXTensorElementDataType, std::string_view> elem_type_to_name = {
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2, "int2_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2, "uint2_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4, "int4_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4, "uint4_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, "int8_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16, "int16_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, "int32_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, "int64_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, "uint8_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, "uint16_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32, "uint32_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64, "uint64_t"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, "float16"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, "float32"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, "double"},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, "bool"}};

  auto pos = elem_type_to_name.find(elem_type);
  if (pos == elem_type_to_name.end()) {
    ORT_CXX_API_THROW("Unknown element type " + std::to_string(elem_type), ORT_EP_FAIL);
  }
  return pos->second;
}

size_t GetOnnxTensorDataSizeInBytes(size_t num_elements, ONNXTensorElementDataType element_type) {
  SafeInt<size_t> safe_num_elements = num_elements;
  if (element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2 || element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2) {
    return (safe_num_elements + 3) / 4;
  } else if (element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4 || element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4) {
    return (safe_num_elements + 1) / 2;
  }
  return (safe_num_elements * GetElementSizeByType(element_type));
}

size_t GetOnnxTensorDataSizeInBytes(gsl::span<const int64_t> shape, ONNXTensorElementDataType element_type) {
  // Empty shape means a 0D scalar: exactly 1 element.
  if (shape.empty()) {
    return GetOnnxTensorDataSizeInBytes(static_cast<size_t>(1), element_type);
  }
  SafeInt<size_t> num_elements = std::accumulate(shape.begin(), shape.end(), SafeInt<size_t>{1}, std::multiplies<>{});
  return GetOnnxTensorDataSizeInBytes(num_elements, element_type);
}

size_t GetQnnTensorDataSizeInBytes(size_t num_elements, Qnn_DataType_t element_type) {
  SafeInt<size_t> safe_num_elements = num_elements;
  if (element_type == QNN_DATATYPE_SFIXED_POINT_4 || element_type == QNN_DATATYPE_UFIXED_POINT_4) {
    return (safe_num_elements + 1) / 2;
  }
  return (safe_num_elements * GetElementSizeByType(element_type));
}

size_t GetQnnTensorDataSizeInBytes(gsl::span<const uint32_t> shape, Qnn_DataType_t element_type) {
  // Empty shape means a 0D scalar: exactly 1 element.
  if (shape.empty()) {
    return GetQnnTensorDataSizeInBytes(static_cast<size_t>(1), element_type);
  }
  SafeInt<size_t> num_elements = std::accumulate(shape.begin(), shape.end(), SafeInt<size_t>{1}, std::multiplies<>{});
  return GetQnnTensorDataSizeInBytes(num_elements, element_type);
}

Ort::Status GetQnnTensorDataSizeInBytes(gsl::span<const uint32_t> shape,
                                        Qnn_DataType_t element_type,
                                        size_t& data_size) {
  size_t num_elements = 1;
  for (uint32_t dim : shape) {
    size_t next_num_elements = 0;
    RETURN_IF_NOT(SafeMultiply(num_elements, static_cast<size_t>(dim), next_num_elements),
                  "QNN tensor element count overflow.");
    num_elements = next_num_elements;
  }

  if (element_type == QNN_DATATYPE_SFIXED_POINT_4 || element_type == QNN_DATATYPE_UFIXED_POINT_4) {
    data_size = num_elements / 2 + num_elements % 2;
    return Ort::Status();
  }

  const size_t element_size = GetElementSizeByType(element_type);
  RETURN_IF_NOT(SafeMultiply(num_elements, element_size, data_size),
                "QNN tensor byte size overflow.");
  return Ort::Status();
}

size_t GetQnnTensorDataSizeInBytes(const Qnn_Tensor_t& tensor) {
  uint32_t rank = GetQnnTensorRank(tensor);
  uint32_t* dims = GetQnnTensorDims(tensor);
  gsl::span<const uint32_t> shape{dims, static_cast<size_t>(rank)};
  return GetQnnTensorDataSizeInBytes(shape, GetQnnTensorDataType(tensor));
}

bool QnnTensorHasDynamicShape(const Qnn_Tensor_t& tensor) {
  const uint8_t* is_dynamic_dimensions = GetQnnTensorIsDynamicDimensions(tensor);
  if (is_dynamic_dimensions == nullptr) {
    return false;
  }

  const auto rank = GetQnnTensorRank(tensor);
  return std::any_of(is_dynamic_dimensions, is_dynamic_dimensions + rank,
                     [](uint8_t is_dynamic_dimension) { return is_dynamic_dimension != 0; });
}

std::ostream& operator<<(std::ostream& out, const Qnn_Scalar_t& scalar) {
  switch (scalar.dataType) {
    case QNN_DATATYPE_INT_8:
      out << static_cast<int32_t>(scalar.int8Value);
      break;
    case QNN_DATATYPE_INT_16:
      out << scalar.int16Value;
      break;
    case QNN_DATATYPE_INT_32:
      out << scalar.int32Value;
      break;
    case QNN_DATATYPE_INT_64:
      out << "int64_t is not supported";
      break;
    case QNN_DATATYPE_UINT_8:
      out << static_cast<int32_t>(scalar.uint8Value);
      break;
    case QNN_DATATYPE_UINT_16:
      out << scalar.uint16Value;
      break;
    case QNN_DATATYPE_UINT_32:
      out << scalar.uint32Value;
      break;
    case QNN_DATATYPE_UINT_64:
      out << "uint64_t is not supported";
      break;
    case QNN_DATATYPE_FLOAT_16:
      break;
    case QNN_DATATYPE_FLOAT_32:
      out << scalar.floatValue;
      break;
    case QNN_DATATYPE_FLOAT_64:
      out << scalar.doubleValue;
      break;
    case QNN_DATATYPE_SFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_16:
    case QNN_DATATYPE_SFIXED_POINT_32:
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_UFIXED_POINT_16:
    case QNN_DATATYPE_UFIXED_POINT_32:
      out << "usigned fixedpoint data is not supported";
      break;
    case QNN_DATATYPE_BOOL_8:
      out << static_cast<int32_t>(scalar.bool8Value);
      break;
    default:
      ORT_CXX_API_THROW("Unknown Qnn Data type", ORT_EP_FAIL);
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_DataType_t& data_type) {
  switch (data_type) {
    case QNN_DATATYPE_INT_8:
      out << "QNN_DATATYPE_INT_8";
      break;
    case QNN_DATATYPE_INT_16:
      out << "QNN_DATATYPE_INT_16";
      break;
    case QNN_DATATYPE_INT_32:
      out << "QNN_DATATYPE_INT_32";
      break;
    case QNN_DATATYPE_INT_64:
      out << "QNN_DATATYPE_INT_64";
      break;
    case QNN_DATATYPE_UINT_8:
      out << "QNN_DATATYPE_UINT_8";
      break;
    case QNN_DATATYPE_UINT_16:
      out << "QNN_DATATYPE_UINT_16";
      break;
    case QNN_DATATYPE_UINT_32:
      out << "QNN_DATATYPE_UINT_32";
      break;
    case QNN_DATATYPE_UINT_64:
      out << "QNN_DATATYPE_UINT_64";
      break;
    case QNN_DATATYPE_FLOAT_16:
      out << "QNN_DATATYPE_FLOAT_16";
      break;
    case QNN_DATATYPE_FLOAT_32:
      out << "QNN_DATATYPE_FLOAT_32";
      break;
    case QNN_DATATYPE_FLOAT_64:
      out << "QNN_DATATYPE_FLOAT_64";
      break;
    case QNN_DATATYPE_SFIXED_POINT_8:
      out << "QNN_DATATYPE_SFIXED_POINT_8";
      break;
    case QNN_DATATYPE_SFIXED_POINT_16:
      out << "QNN_DATATYPE_SFIXED_POINT_16";
      break;
    case QNN_DATATYPE_SFIXED_POINT_32:
      out << "QNN_DATATYPE_SFIXED_POINT_32";
      break;
    case QNN_DATATYPE_UFIXED_POINT_8:
      out << "QNN_DATATYPE_UFIXED_POINT_8";
      break;
    case QNN_DATATYPE_UFIXED_POINT_16:
      out << "QNN_DATATYPE_UFIXED_POINT_16";
      break;
    case QNN_DATATYPE_UFIXED_POINT_32:
      out << "QNN_DATATYPE_UFIXED_POINT_32";
      break;
    case QNN_DATATYPE_BFLOAT_16:
      out << "QNN_DATATYPE_BFLOAT_16";
      break;
    case QNN_DATATYPE_BOOL_8:
      out << "QNN_DATATYPE_BOOL_8";
      break;
    case QNN_DATATYPE_SFIXED_POINT_4:
      out << "QNN_DATATYPE_SFIXED_POINT_4";
      break;
    case QNN_DATATYPE_UFIXED_POINT_4:
      out << "QNN_DATATYPE_UFIXED_POINT_4";
      break;
    case QNN_DATATYPE_UNDEFINED:
      out << "QNN_DATATYPE_UNDEFINED";
      break;
    default:
      ORT_CXX_API_THROW("Unknown Qnn Data type", ORT_EP_FAIL);
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_Definition_t& definition) {
  switch (definition) {
    case QNN_DEFINITION_IMPL_GENERATED:
      out << "QNN_DEFINITION_IMPL_GENERATED";
      break;
    case QNN_DEFINITION_DEFINED:
      out << "QNN_DEFINITION_DEFINED";
      break;
    case QNN_DEFINITION_UNDEFINED:
      out << "QNN_DEFINITION_UNDEFINED";
      break;
    default:
      out << "Undefined";
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_QuantizationEncoding_t& encoding) {
  switch (encoding) {
    case QNN_QUANTIZATION_ENCODING_SCALE_OFFSET:
      out << "QNN_QUANTIZATION_ENCODING_SCALE_OFFSET";
      break;
    case QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET:
      out << "QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET";
      break;
    case QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
      out << "QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET";
      break;
    case QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET:
      out << "QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET";
      break;
    case QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION:
      out << "QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION";
      break;
    case QNN_QUANTIZATION_ENCODING_UNDEFINED:
      out << "QNN_QUANTIZATION_ENCODING_UNDEFINED";
      break;
    default:
      out << "Unknown quantization encoding";
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_QuantizeParams_t& quantize_params) {
  out << " encodingDefinition=" << quantize_params.encodingDefinition;
  out << " quantizationEncoding=" << quantize_params.quantizationEncoding;
  if (quantize_params.encodingDefinition == QNN_DEFINITION_IMPL_GENERATED ||
      quantize_params.encodingDefinition == QNN_DEFINITION_DEFINED) {
    if (quantize_params.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
      out << " scale=" << quantize_params.scaleOffsetEncoding.scale;
      out << " offset=" << quantize_params.scaleOffsetEncoding.offset;
    } else if (quantize_params.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
      out << " bitwidth=" << quantize_params.bwScaleOffsetEncoding.bitwidth;
      out << " scale=" << quantize_params.bwScaleOffsetEncoding.scale;
      out << " offset=" << quantize_params.bwScaleOffsetEncoding.offset;
    } else if (quantize_params.quantizationEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
      out << " axis=" << quantize_params.axisScaleOffsetEncoding.axis;
      size_t num_elems = quantize_params.axisScaleOffsetEncoding.numScaleOffsets;
      bool truncate = num_elems > 20;
      num_elems = truncate ? 20 : num_elems;
      out << " scales=(";
      for (size_t i = 0; i < num_elems; i++) {
        out << quantize_params.axisScaleOffsetEncoding.scaleOffset[i].scale << (i == num_elems - 1 ? "" : " ");
      }
      out << ") offsets=(";
      for (size_t i = 0; i < num_elems; i++) {
        out << quantize_params.axisScaleOffsetEncoding.scaleOffset[i].offset << (i == num_elems - 1 ? "" : " ");
      }
      out << (truncate ? "...)" : ")");
    } else if (quantize_params.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET) {
      out << " axis=" << quantize_params.bwAxisScaleOffsetEncoding.axis;
      out << " bw=" << quantize_params.bwAxisScaleOffsetEncoding.bitwidth;
      size_t num_elems = quantize_params.bwAxisScaleOffsetEncoding.numElements;
      bool truncate = num_elems > 20;
      num_elems = truncate ? 20 : num_elems;
      out << " scales=(";
      for (size_t i = 0; i < num_elems; i++) {
        out << quantize_params.bwAxisScaleOffsetEncoding.scales[i] << (i == num_elems - 1 ? "" : " ");
      }
      out << ") offsets=(";
      for (size_t i = 0; i < num_elems; i++) {
        out << quantize_params.bwAxisScaleOffsetEncoding.offsets[i] << (i == num_elems - 1 ? "" : " ");
      }
      out << (truncate ? "...)" : ")");
    } else if (quantize_params.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION &&
               quantize_params.blockwiseExpansion != nullptr) {
      const Qnn_BlockwiseExpansion_t& lpbq = *quantize_params.blockwiseExpansion;
      out << " axis=" << lpbq.axis
          << " numBlocksPerAxis=" << lpbq.numBlocksPerAxis
          << " blockScaleBitwidth=" << lpbq.blockScaleBitwidth;
      // Neither LPBQ array length can be validated without the tensor's axis size.
      // Keep this generic printer limited to scalar metadata.
    } else {
      out << " encoding not supported.";
    }
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_TensorType_t& tensor_type) {
  switch (tensor_type) {
    case QNN_TENSOR_TYPE_APP_WRITE:
      out << "QNN_TENSOR_TYPE_APP_WRITE";
      break;
    case QNN_TENSOR_TYPE_APP_READ:
      out << "QNN_TENSOR_TYPE_APP_READ";
      break;
    case QNN_TENSOR_TYPE_APP_READWRITE:
      out << "QNN_TENSOR_TYPE_APP_READWRITE";
      break;
    case QNN_TENSOR_TYPE_NATIVE:
      out << "QNN_TENSOR_TYPE_NATIVE";
      break;
    case QNN_TENSOR_TYPE_STATIC:
      out << "QNN_TENSOR_TYPE_STATIC";
      break;
    case QNN_TENSOR_TYPE_NULL:
      out << "QNN_TENSOR_TYPE_NULL";
      break;
    default:
      out << "Unsupported type";
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_TensorMemType_t& mem_type) {
  switch (mem_type) {
    case QNN_TENSORMEMTYPE_RAW:
      out << "QNN_TENSORMEMTYPE_RAW";
      break;
    case QNN_TENSORMEMTYPE_MEMHANDLE:
      out << "QNN_TENSORMEMTYPE_MEMHANDLE";
      break;
    default:
      out << "Unsupported mem type";
  }
  return out;
}
template <typename T>
std::ostream& operator<<(std::ostream& out, const Qnn_ClientBuffer_t& client_bufer) {
  T* data = reinterpret_cast<T*>(client_bufer.data);
  out << " dataSize=" << client_bufer.dataSize;
  uint32_t count = client_bufer.dataSize / sizeof(T);
  const bool truncate = count > 100;

  count = truncate ? 100 : count;  // limit to 100 data
  out << " clientBuf=(";
  for (uint32_t i = 0; i < count; i++) {
    if constexpr (sizeof(T) == 1) {
      out << static_cast<int32_t>(data[i]) << " ";
    } else {
      out << data[i] << " ";
    }
  }
  out << (truncate ? "..." : "") << ")";
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_Tensor_t& tensor) {
  out << " name=" << GetQnnTensorName(tensor);
  out << " id=" << GetQnnTensorID(tensor);
  out << " version=" << tensor.version;
  out << " type=" << GetQnnTensorType(tensor);
  out << " dataFormat=" << GetQnnTensorDataFormat(tensor);
  out << " dataType=" << GetQnnTensorDataType(tensor);
  out << " rank=" << GetQnnTensorRank(tensor);
  out << " dimensions=(";
  for (uint32_t i = 0; i < GetQnnTensorRank(tensor); i++) {
    out << GetQnnTensorDims(tensor)[i] << " ";
  }
  out << ")";
  out << " memType=" << GetQnnTensorMemType(tensor);
// TODO: the code below has compilation errors with the latest ABSL
#if 0
  if (GetQnnTensorMemType(tensor) == QNN_TENSORMEMTYPE_RAW) {
    if (GetQnnTensorDataType(tensor) == QNN_DATATYPE_FLOAT_32) {
      operator<< <float>(out, GetQnnTensorClientBuf(tensor));
    } else if (GetQnnTensorDataType(tensor) == QNN_DATATYPE_UINT_32 ||
               GetQnnTensorDataType(tensor) == QNN_DATATYPE_UFIXED_POINT_32) {
      operator<< <uint32_t>(out, GetQnnTensorClientBuf(tensor));
    } else if (GetQnnTensorDataType(tensor) == QNN_DATATYPE_INT_32 ||
               GetQnnTensorDataType(tensor) == QNN_DATATYPE_SFIXED_POINT_32) {
      operator<< <int32_t>(out, GetQnnTensorClientBuf(tensor));
    } else if (GetQnnTensorDataType(tensor) == QNN_DATATYPE_UINT_16 ||
               GetQnnTensorDataType(tensor) == QNN_DATATYPE_UFIXED_POINT_16) {
      operator<< <uint16_t>(out, GetQnnTensorClientBuf(tensor));
    } else if (GetQnnTensorDataType(tensor) == QNN_DATATYPE_INT_16 ||
               GetQnnTensorDataType(tensor) == QNN_DATATYPE_SFIXED_POINT_16) {
      operator<< <int16_t>(out, GetQnnTensorClientBuf(tensor));
    } else if (GetQnnTensorDataType(tensor) == QNN_DATATYPE_UINT_8 ||
               GetQnnTensorDataType(tensor) == QNN_DATATYPE_UFIXED_POINT_8) {
      operator<< <uint8_t>(out, GetQnnTensorClientBuf(tensor));
    } else {
      operator<< <int8_t>(out, GetQnnTensorClientBuf(tensor));
    }
  }
#endif
  out << " quantizeParams:" << GetQnnTensorQParams(tensor);
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_ParamType_t& param_type) {
  switch (param_type) {
    case QNN_PARAMTYPE_SCALAR:
      out << "QNN_PARAMTYPE_SCALAR";
      break;
    case QNN_PARAMTYPE_TENSOR:
      out << "QNN_PARAMTYPE_TENSOR";
      break;
    default:
      out << "Unknown type";
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const Qnn_Param_t& qnn_param) {
  out << " type=" << qnn_param.paramType;
  out << " name=" << qnn_param.name;
  if (qnn_param.paramType == QNN_PARAMTYPE_TENSOR) {
    out << qnn_param.tensorParam;
  } else {
    out << " value=" << qnn_param.scalarParam;
  }
  return out;
}

std::ostream& operator<<(std::ostream& out, const QnnOpConfigWrapper& op_conf_wrapper) {
  out << "Qnn_OpConfig node name: " << op_conf_wrapper.GetOpName()
      << " package_name: " << op_conf_wrapper.GetPackageName()
      << " QNN_op_type: " << op_conf_wrapper.GetTypeName()
      << " num_of_inputs: " << op_conf_wrapper.GetInputsNum()
      << " num_of_outputs: " << op_conf_wrapper.GetOutputsNum()
      << " num_of_params: " << op_conf_wrapper.GetParamsNum();

  out << std::endl
      << " node_inputs:" << std::endl;
  for (uint32_t i = 0; i < op_conf_wrapper.GetInputsNum(); i++) {
    out << op_conf_wrapper.GetInputTensors()[i] << std::endl;
  }
  out << " node_outputs:" << std::endl;
  for (uint32_t i = 0; i < op_conf_wrapper.GetOutputsNum(); i++) {
    out << op_conf_wrapper.GetOutputTensors()[i] << std::endl;
  }
  out << " node_params:" << std::endl;
  for (uint32_t i = 0; i < op_conf_wrapper.GetParamsNum(); i++) {
    out << op_conf_wrapper.GetParams()[i] << std::endl;
  }
  return out;
}

// Returns a JSON array from a gsl::span.
template <typename T>
static inline nlohmann::json JSONFromSpan(gsl::span<const T> elems) {
  nlohmann::json json_array = nlohmann::json::array();

  for (auto elem : elems) {
    json_array.push_back(elem);
  }

  return json_array;
}

// Fills json array with elements from the raw source buffer.
// Returns the number of bytes copied from the raw source buffer.
template <typename T>
static inline uint32_t FillJSONArrayFromRawData(nlohmann::json* json_array, const void* ptr, uint32_t num_elems) {
  gsl::span<const T> elems{reinterpret_cast<const T*>(ptr), static_cast<size_t>(num_elems)};
  for (auto elem : elems) {
    json_array->push_back(elem);
  }

  return num_elems * sizeof(T);
}

template <>
inline uint32_t FillJSONArrayFromRawData<Ort::Float16_t>(nlohmann::json* json_array, const void* ptr, uint32_t num_elems) {
  gsl::span<const Ort::Float16_t> elems{reinterpret_cast<const Ort::Float16_t*>(ptr), static_cast<size_t>(num_elems)};
  for (auto elem : elems) {
    json_array->push_back(elem.ToFloat());
  }

  return num_elems * sizeof(Ort::Float16_t);
}

// Fills json array with typed elements from the raw source buffer.
// Returns the number of bytes copied from the raw source buffer.
static uint32_t AppendQnnElemsToJSONArray(nlohmann::json* json_array, const void* data, uint32_t num_elems, Qnn_DataType_t data_type) {
  switch (data_type) {
    case QNN_DATATYPE_BOOL_8:  // Handle bool the same as int8 (0 or 1)
    case QNN_DATATYPE_INT_8:
      return FillJSONArrayFromRawData<int8_t>(json_array, data, num_elems);
    case QNN_DATATYPE_INT_16:
      return FillJSONArrayFromRawData<int16_t>(json_array, data, num_elems);
    case QNN_DATATYPE_INT_32:
      return FillJSONArrayFromRawData<int32_t>(json_array, data, num_elems);
    case QNN_DATATYPE_INT_64:
      return FillJSONArrayFromRawData<int64_t>(json_array, data, num_elems);
    case QNN_DATATYPE_UINT_8:
      return FillJSONArrayFromRawData<uint8_t>(json_array, data, num_elems);
    case QNN_DATATYPE_UINT_16:
      return FillJSONArrayFromRawData<uint16_t>(json_array, data, num_elems);
    case QNN_DATATYPE_UINT_32:
      return FillJSONArrayFromRawData<uint32_t>(json_array, data, num_elems);
    case QNN_DATATYPE_UINT_64:
      return FillJSONArrayFromRawData<uint64_t>(json_array, data, num_elems);
    case QNN_DATATYPE_FLOAT_32:
      return FillJSONArrayFromRawData<float>(json_array, data, num_elems);
    case QNN_DATATYPE_FLOAT_16:
      return FillJSONArrayFromRawData<Ort::Float16_t>(json_array, data, num_elems);
    default:
      return 0;  // Do not append anything for unsupported types.
  }
}

// Returns a JSON array that contains static tensor data. The resulting JSON array is constructed hierarchically
// according to the provided dimensions/shape.
//
// Example:
// If buf = [0, 1, 2, 3, 4, 5] and dims = [1, 2, 3]
//   => returns JSON array [[[0, 1, 2], [3, 4, 5]]]
static nlohmann::json GetQnnClientBufJSON(const Qnn_ClientBuffer_t& buf, Qnn_DataType_t data_type,
                                          gsl::span<const uint32_t> dims) {
  using json = nlohmann::json;
  const char* data_ptr = reinterpret_cast<const char*>(buf.data);

  // Calculate number of elements.
  uint32_t num_elems = 1;
  for (auto d : dims) {
    num_elems *= d;
  }

  if (num_elems == 0) {
    return json::array();
  }

  const uint32_t last_dim = dims.back();
  const uint32_t num_dims = gsl::narrow_cast<uint32_t>(dims.size());
  std::vector<json> curr;
  curr.reserve(num_elems / last_dim);

  // Group raw data into individual JSON arrays of size `last_dim` each.
  // Store these JSON arrays in the `curr` vector.
  for (uint32_t j = num_elems; j > 0; j -= last_dim) {
    curr.push_back(json::array());
    data_ptr += AppendQnnElemsToJSONArray(&curr.back(), data_ptr, last_dim, data_type);
  }

  // Iterate through dimension values backwards (starting at second-to-last).
  // In each iteration, we collect the JSON arrays in the `curr` vector into groups (i.e., new JSON arrays) of
  // size `dim_val`. This new/smaller collection of JSON arrays becomes the input for the next iteration.
  for (uint32_t i = num_dims - 1; i-- > 0;) {
    const uint32_t dim_val = dims[i];
    std::vector<json> next;

    for (uint32_t j = 0; j < curr.size(); ++j) {
      if (j % dim_val == 0) {
        next.push_back(json::array());
      }

      next.back().emplace_back(std::move(curr[j]));
    }

    curr = std::move(next);
  }

  assert(curr.size() == 1);
  return curr[0];
}

// Returns a JSON representation of a QNN tensor.
// Example:
//
// {
//     "id" : 1652639423,
//     "type" : 3
//     "dataFormat" : 0,
//     "data_type" : 562,
//     "dims" : [ 1, 224, 224, 3 ],
//     "quant_params" : { ... },
//     "axis_format" : "NOT_YET_DEFINED",
//     "src_axis_format" : "NOT_YET_DEFINED",
// }
static nlohmann::json GetQnnTensorJSON(const Qnn_Tensor_t& tensor, bool include_static_data = false) {
  using json = nlohmann::json;
  json tensor_json = json::object();
  const Qnn_TensorType_t tensor_type = GetQnnTensorType(tensor);

  tensor_json["id"] = GetQnnTensorID(tensor);
  tensor_json["type"] = tensor_type;
  tensor_json["dataFormat"] = GetQnnTensorDataFormat(tensor);
  tensor_json["data_type"] = GetQnnTensorDataType(tensor);
  tensor_json["src_axis_format"] = "NOT_YET_DEFINED";
  tensor_json["axis_format"] = "NOT_YET_DEFINED";

  const Qnn_QuantizeParams_t& quant_params = GetQnnTensorQParams(tensor);
  // quant_params JSON layout matches the QAIRT official qairt-dlc-to-json schema.
  // Always serialize the definition and encoding fields. Only serialize the
  // encoding-specific union payload when the definition says those fields are valid.
  nlohmann::json quant_params_json = {{"definition", quant_params.encodingDefinition},
                                      {"encoding", quant_params.quantizationEncoding}};
  if (quant_params.encodingDefinition == QNN_DEFINITION_IMPL_GENERATED ||
      quant_params.encodingDefinition == QNN_DEFINITION_DEFINED) {
    switch (quant_params.quantizationEncoding) {
      case QNN_QUANTIZATION_ENCODING_SCALE_OFFSET:
        quant_params_json["scale_offset"] = {{"scale", quant_params.scaleOffsetEncoding.scale},
                                             {"offset", quant_params.scaleOffsetEncoding.offset}};
        break;
      case QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
        quant_params_json["bw_scale_offset"] = {{"bitwidth", quant_params.bwScaleOffsetEncoding.bitwidth},
                                                {"scale", quant_params.bwScaleOffsetEncoding.scale},
                                                {"offset", quant_params.bwScaleOffsetEncoding.offset}};
        break;
      case QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET: {
        const auto& enc = quant_params.axisScaleOffsetEncoding;
        nlohmann::json scale_offsets = nlohmann::json::array();
        for (uint32_t i = 0; i < enc.numScaleOffsets; ++i) {
          scale_offsets.push_back({{"scale", enc.scaleOffset[i].scale}, {"offset", enc.scaleOffset[i].offset}});
        }
        quant_params_json["axis_scale_offset"] = {{"axis", enc.axis},
                                                  {"num_scale_offsets", enc.numScaleOffsets},
                                                  {"scale_offsets", std::move(scale_offsets)}};
        break;
      }
      case QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: {
        const auto& enc = quant_params.bwAxisScaleOffsetEncoding;
        nlohmann::json scale_offsets = nlohmann::json::array();
        // offsets may be NULL for symmetric quantization (all offsets implicitly 0).
        for (uint32_t i = 0; i < enc.numElements; ++i) {
          scale_offsets.push_back({{"scale", enc.scales[i]},
                                   {"offset", enc.offsets ? enc.offsets[i] : 0}});
        }
        quant_params_json["bw_axis_scale_offset"] = {{"bitwidth", enc.bitwidth},
                                                     {"axis", enc.axis},
                                                     {"num_elements", enc.numElements},
                                                     {"scale_offsets", std::move(scale_offsets)}};
        break;
      }
      default:
        quant_params_json["payload_status"] = "unsupported_quantization_encoding";
        break;
    }
  }
  tensor_json["quant_params"] = std::move(quant_params_json);

  gsl::span<const uint32_t> dims{GetQnnTensorDims(tensor), GetQnnTensorRank(tensor)};
  tensor_json["dims"] = JSONFromSpan(dims);

  if (tensor_type == Qnn_TensorType_t::QNN_TENSOR_TYPE_STATIC) {
    if (include_static_data) {
      tensor_json["data"] = GetQnnClientBufJSON(GetQnnTensorClientBuf(tensor), GetQnnTensorDataType(tensor), dims);
    } else {
      std::stringstream ss;
      ss << CalcQnnTensorNumElems(tensor);
      tensor_json["params_count"] = ss.str();
    }
  }

  return tensor_json;
}

// Returns a JSON object representation of a QNN scalar parameter. Example: { "306": 1 }
// Note that the key is the stringified data type.
static nlohmann::json GetQnnScalarParamJSON(const Qnn_Scalar_t& param) {
  nlohmann::json param_json = nlohmann::json::object();
  std::stringstream ss;
  ss << static_cast<uint64_t>(param.dataType);

  switch (param.dataType) {
    case QNN_DATATYPE_BOOL_8:  // Print bool the same as int8 (0 or 1)
    case QNN_DATATYPE_INT_8:
      param_json[ss.str()] = param.int8Value;
      break;
    case QNN_DATATYPE_INT_16:
      param_json[ss.str()] = param.int16Value;
      break;
    case QNN_DATATYPE_INT_32:
      param_json[ss.str()] = param.int32Value;
      break;
    case QNN_DATATYPE_UINT_8:
      param_json[ss.str()] = param.uint8Value;
      break;
    case QNN_DATATYPE_UINT_16:
      param_json[ss.str()] = param.uint16Value;
      break;
    case QNN_DATATYPE_UINT_32:
      param_json[ss.str()] = param.uint32Value;
      break;
    case QNN_DATATYPE_FLOAT_32:
      param_json[ss.str()] = param.floatValue;
      break;
    default:
      // Do nothing for unsupported types.
      break;
  }

  return param_json;
}

// Returns a JSON array initialized with the names of the provided QNN tensors.
static nlohmann::json GetQnnTensorNamesJSON(gsl::span<const Qnn_Tensor_t> tensors) {
  nlohmann::json names_json = nlohmann::json::array();

  for (const auto& tensor : tensors) {
    names_json.push_back(GetQnnTensorName(tensor));
  }

  return names_json;
}

// Returns a JSON representation of a QNN operator.
// Example:
// {
//     "package": "qti.aisw",
//     "type": "Conv2d",
//     "input_names": [ "Transpose_token_2012_out0", "weight_quantized", "beta_quantized" ],
//     "output_names": [ "resnetv17_relu0_fwd_QuantizeLinear" ],
//     "scalar_params": { "group": {...} },
//     "tensor_params": { "stride": {...} },
//     "macs_per_inference": ""
// }
static nlohmann::json GetQnnOpJSON(const QnnOpConfigWrapper& op_config) {
  using json = nlohmann::json;
  json op_json = json::object();
  op_json["package"] = op_config.GetPackageName();
  op_json["type"] = op_config.GetTypeName();

  json tensor_params_json = json::object();
  json scalar_params_json = json::object();

  gsl::span<const Qnn_Param_t> params{op_config.GetParams(), op_config.GetParamsNum()};
  for (const auto& param : params) {
    if (param.paramType == QNN_PARAMTYPE_SCALAR) {
      scalar_params_json[param.name] = GetQnnScalarParamJSON(param.scalarParam);
    } else if (param.paramType == QNN_PARAMTYPE_TENSOR) {
      tensor_params_json[param.name][GetQnnTensorName(param.tensorParam)] = GetQnnTensorJSON(param.tensorParam, true);
    }
  }

  op_json["tensor_params"] = std::move(tensor_params_json);
  op_json["scalar_params"] = std::move(scalar_params_json);
  op_json["input_names"] = GetQnnTensorNamesJSON(gsl::span<const Qnn_Tensor_t>{op_config.GetInputTensors(),
                                                                               op_config.GetInputsNum()});
  op_json["output_names"] = GetQnnTensorNamesJSON(gsl::span<const Qnn_Tensor_t>{op_config.GetOutputTensors(),
                                                                                op_config.GetOutputsNum()});
  op_json["macs_per_inference"] = "";  // Metadata set by QNN converter tools. Not needed.

  return op_json;
}

QnnJSONGraph::QnnJSONGraph() {
  using json = nlohmann::json;

  json_ = {
      // Use dummy model.cpp and model.bin files when loading JSON with QNN Netron.
      // They don't have to exist in order to visualize the graph.
      {"model.cpp", "N/A"},
      {"model.bin", "N/A"},
      {"converter_command", ""},
      {"copyright_str", "Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries."},
      {"op_types", json::array()},
      {"Total parameters", ""},
      {"Total MACs per inference", ""},
      {"graph", {{"tensors", json::object()}, {"nodes", json::object()}}}};
}

void QnnJSONGraph::AddOp(const QnnOpConfigWrapper& op_conf_wrapper) {
  // Serialize inputs and outputs.
  AddOpTensors({op_conf_wrapper.GetInputTensors(), op_conf_wrapper.GetInputsNum()});
  AddOpTensors({op_conf_wrapper.GetOutputTensors(), op_conf_wrapper.GetOutputsNum()});

  // Track unique op types (serialized in Finalize()).
  const std::string& op_type = op_conf_wrapper.GetTypeName();
  if (seen_op_types_.count(op_type) == 0) {
    seen_op_types_.insert(op_type);
  }

  // Serialize op
  json_["graph"]["nodes"][op_conf_wrapper.GetOpName()] = GetQnnOpJSON(op_conf_wrapper);
}

void QnnJSONGraph::AddOpTensors(gsl::span<const Qnn_Tensor_t> tensors) {
  for (const auto& tensor : tensors) {
    std::string name = GetQnnTensorName(tensor);  // Copies name into std::string, which is moved into seen_tensors_.
    if (seen_tensors_.count(name) == 0) {
      json_["graph"]["tensors"][name] = GetQnnTensorJSON(tensor);
      seen_tensors_.insert(std::move(name));
    }
  }
}

const nlohmann::json& QnnJSONGraph::Finalize() {
  json_["op_types"] = seen_op_types_;
  return json_;
}

Ort::Status GetQnnDataType(const bool is_quantized_tensor,
                           const ONNXTensorElementDataType onnx_data_type,
                           Qnn_DataType_t& tensor_data_type, QnnBackendType backend_type) {
  RETURN_IF_NOT(OnnxDataTypeToQnnDataType(onnx_data_type, tensor_data_type, is_quantized_tensor, backend_type),
                "Failed to map Onnx data type to Qnn data type!");

  return Ort::Status();
}

namespace {
// Maps are built once on first use (function-local statics) instead of being
// rebuilt on every call, since this sits on the partition-time hot path.
const std::unordered_map<ONNXTensorElementDataType, Qnn_DataType_t>& CreateMap(QnnBackendType backend_type) {
  static const std::unordered_map<ONNXTensorElementDataType, Qnn_DataType_t> base = {
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, QNN_DATATYPE_INT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16, QNN_DATATYPE_INT_16},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, QNN_DATATYPE_INT_32},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, QNN_DATATYPE_INT_64},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, QNN_DATATYPE_UINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, QNN_DATATYPE_UINT_16},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32, QNN_DATATYPE_UINT_32},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64, QNN_DATATYPE_UINT_64},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, QNN_DATATYPE_FLOAT_16},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_DATATYPE_FLOAT_32},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, QNN_DATATYPE_FLOAT_64},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, QNN_DATATYPE_BOOL_8},
  };

  static const std::unordered_map<ONNXTensorElementDataType, Qnn_DataType_t> gpu = [] {
    auto m = base;
    m[ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4] = QNN_DATATYPE_SFIXED_POINT_4;
    m[ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4] = QNN_DATATYPE_UFIXED_POINT_4;
    return m;
  }();

  return IsGpuBackend(backend_type) ? gpu : base;
}

const std::unordered_map<ONNXTensorElementDataType, Qnn_DataType_t>& CreateMapQuantize(QnnBackendType backend_type) {
  static const std::unordered_map<ONNXTensorElementDataType, Qnn_DataType_t> base = {
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2, QNN_DATATYPE_SFIXED_POINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4, QNN_DATATYPE_SFIXED_POINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8, QNN_DATATYPE_SFIXED_POINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16, QNN_DATATYPE_SFIXED_POINT_16},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, QNN_DATATYPE_SFIXED_POINT_32},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, QNN_DATATYPE_INT_64},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4, QNN_DATATYPE_UFIXED_POINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT2, QNN_DATATYPE_UFIXED_POINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, QNN_DATATYPE_UFIXED_POINT_8},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, QNN_DATATYPE_UFIXED_POINT_16},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32, QNN_DATATYPE_UFIXED_POINT_32},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64, QNN_DATATYPE_UINT_64},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, QNN_DATATYPE_FLOAT_16},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, QNN_DATATYPE_FLOAT_32},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE, QNN_DATATYPE_FLOAT_64},
      {ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, QNN_DATATYPE_BOOL_8},
  };

  static const std::unordered_map<ONNXTensorElementDataType, Qnn_DataType_t> gpu = [] {
    auto m = base;
    m[ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4] = QNN_DATATYPE_SFIXED_POINT_4;
    m[ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4] = QNN_DATATYPE_UFIXED_POINT_4;
    return m;
  }();

  return IsGpuBackend(backend_type) ? gpu : base;
}
}  // namespace

bool OnnxDataTypeToQnnDataType(const ONNXTensorElementDataType onnx_data_type,
                               Qnn_DataType_t& qnn_data_type,
                               bool is_quantized,
                               QnnBackendType backend_type) {
  const auto& onnx_to_qnn_data_type = CreateMap(backend_type);
  const auto& onnx_to_qnn_data_type_quantized = CreateMapQuantize(backend_type);

  const auto do_type_mapping = [](const std::unordered_map<ONNXTensorElementDataType,
                                                           Qnn_DataType_t>& mapping_table,
                                  const ONNXTensorElementDataType onnx_data_type,
                                  Qnn_DataType_t& qnn_data_type) -> bool {
    auto pos = mapping_table.find(onnx_data_type);
    if (pos == mapping_table.end()) {
      return false;
    }
    qnn_data_type = pos->second;
    return true;
  };

  if (is_quantized) {
    return do_type_mapping(onnx_to_qnn_data_type_quantized, onnx_data_type, qnn_data_type);
  } else {
    return do_type_mapping(onnx_to_qnn_data_type, onnx_data_type, qnn_data_type);
  }
}

std::pair<float, float> CheckMinMax(float rmin, float rmax) {
  // Both QNN and ORT require the range to include 0.0f
  rmin = std::min(rmin, 0.0f);
  rmax = std::max(rmax, 0.0f);

  // Ensure a minimum range of 0.0001 (required by QNN)
  rmax = std::max(rmax, rmin + 0.0001f);

  return std::make_pair(rmin, rmax);
}

inline float RoundHalfToEven(float input) {
  if (!std::isfinite(input)) {
    return input;
  }
  // std::remainder returns x - n, where n is the integral value nearest to x. When |x - n| = 0.5, n is chosen to be even
  return input - std::remainderf(input, 1.f);
}

Ort::Status GetQuantParams(float rmin,
                           float rmax,
                           const Qnn_DataType_t qnn_data_type,
                           float& scale,
                           int32_t& zero_point,
                           bool symmetric) {
  std::tie(rmin, rmax) = CheckMinMax(rmin, rmax);
  if (symmetric) {
    float abs_max = std::max(abs(rmax), abs(rmin));
    rmax = abs_max;
    rmin = -abs_max;
  }

  double rmin_dbl = static_cast<double>(rmin);
  double rmax_dbl = static_cast<double>(rmax);
  double qmin = 0.0;
  double qmax = 0.0;
  RETURN_IF_ERROR(GetQminQmax(qnn_data_type, qmin, qmax, symmetric));

  double scale_dbl = (rmax_dbl - rmin_dbl) / (qmax - qmin);
  double initial_zero_point = 0.0;
  if (!symmetric) {
    // Asymmetric
    initial_zero_point = qmin - (rmin_dbl / scale_dbl);
  } else if ((qnn_data_type == QNN_DATATYPE_SFIXED_POINT_32 ||
              qnn_data_type == QNN_DATATYPE_SFIXED_POINT_16 ||
              qnn_data_type == QNN_DATATYPE_SFIXED_POINT_8 ||
              qnn_data_type == QNN_DATATYPE_SFIXED_POINT_4)) {
    // Signed symmetric
    initial_zero_point = std::round(rmin_dbl + rmax_dbl) / 2;
  } else {
    // Unsigned symmetric
    initial_zero_point = std::round(qmax + qmin) / 2;
  }
  zero_point = static_cast<int32_t>(RoundHalfToEven(static_cast<float>(Saturate(qmax, qmin, initial_zero_point))));
  zero_point = -zero_point;  // Negate to match QNN quantization definition.
  scale = static_cast<float>(scale_dbl);
  return Ort::Status();
}

double Dequantize(int32_t offset, float scale, const double quant_value) {
  double offset_d = static_cast<double>(offset);
  double scale_d = static_cast<double>(scale);
  return (quant_value + offset_d) * scale_d;
}

Ort::Status Quantize(const double double_value,
                     const float scale,
                     const int32_t zero_point,
                     const Qnn_DataType_t qnn_data_type,
                     int& quant_value) {
  int qmin = 0;
  int qmax = 255;
  RETURN_IF_ERROR(GetQminQmax(qnn_data_type, qmin, qmax));
  quant_value = Saturate(qmax, qmin, static_cast<int>(std::round((double_value / scale) - zero_point)));
  return Ort::Status();
}

size_t ShapeSizeCalc(gsl::span<const uint32_t> shape, size_t start, size_t end) {
  size_t size = 1;
  for (size_t i = start; i < end; i++) {
    size *= shape[i];
  }
  return size;
}

Ort::Status GetDataQuantParams(gsl::span<const float> data, gsl::span<const uint32_t> shape,
                               /*out*/ gsl::span<float> scales, /*out*/ gsl::span<int32_t> offsets,
                               Qnn_DataType_t data_type, bool symmetric, std::optional<int64_t> axis) {
  const size_t num_dims = shape.size();
  const size_t num_elems = ShapeSizeCalc(shape, 0, num_dims);
  RETURN_IF_NOT(num_elems == data.size(), "Shape mismatch with data to quantize");

  size_t block_count = 1;
  size_t broadcast_dim = 1;
  size_t block_size = num_elems;

  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + num_dims : static_cast<size_t>(*axis);
    block_count = ShapeSizeCalc(shape, 0, axis_no_neg);
    broadcast_dim = shape[axis_no_neg];
    block_size = ShapeSizeCalc(shape, axis_no_neg + 1, num_dims);
  }

  RETURN_IF_NOT(scales.size() == broadcast_dim, "Unexpected size of scales output buffer");
  RETURN_IF_NOT(offsets.size() == broadcast_dim, "Unexpected size of offsets output buffer");

  size_t i = 0;
  for (size_t n = 0; n < block_count; n++) {
    for (size_t bd = 0; bd < broadcast_dim; bd++) {
      float rmin = std::numeric_limits<float>::max();
      float rmax = std::numeric_limits<float>::lowest();
      for (size_t j = 0; j < block_size; j++) {
        rmin = std::min(rmin, data[i]);
        rmax = std::max(rmax, data[i]);
        i++;
      }

      scales[bd] = 1.0f;
      offsets[bd] = 0;
      RETURN_IF_ERROR(GetQuantParams(rmin, rmax, data_type, scales[bd], offsets[bd], symmetric));
    }
  }

  assert(i == data.size());
  return Ort::Status();
}

Ort::Status QuantizeData(gsl::span<const float> data, gsl::span<const uint32_t> shape,
                         gsl::span<const float> scales, gsl::span<const int32_t> offsets,
                         /*out*/ gsl::span<uint8_t> quant_bytes, Qnn_DataType_t data_type,
                         std::optional<int64_t> axis) {
  const size_t num_dims = shape.size();
  const size_t num_elems = ShapeSizeCalc(shape, 0, num_dims);
  RETURN_IF_NOT(num_elems == data.size(), "Shape mismatch with data to quantize");
  size_t expected_num_quant_bytes = GetQnnTensorDataSizeInBytes(data.size(), data_type);
  RETURN_IF_NOT(quant_bytes.size() == expected_num_quant_bytes,
                "Cannot quantize data because output buffer is not the correct size");

  size_t block_count = 1;
  size_t broadcast_dim = 1;
  size_t block_size = num_elems;

  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + num_dims : static_cast<size_t>(*axis);
    block_count = ShapeSizeCalc(shape, 0, axis_no_neg);
    broadcast_dim = shape[axis_no_neg];
    block_size = ShapeSizeCalc(shape, axis_no_neg + 1, num_dims);
  }

  RETURN_IF_NOT(scales.size() == broadcast_dim, "Unexpected size of scales output buffer");
  RETURN_IF_NOT(offsets.size() == broadcast_dim, "Unexpected size of offsets output buffer");

  size_t i = 0;
  for (size_t n = 0; n < block_count; n++) {
    for (size_t bd = 0; bd < broadcast_dim; bd++) {
      switch (data_type) {
        case QNN_DATATYPE_SFIXED_POINT_8: {
          auto input_span = gsl::make_span<const float>(&data[i], block_size);
          auto output_span = gsl::make_span<uint8_t>(&quant_bytes[i * sizeof(int8_t)], sizeof(int8_t) * block_size);
          RETURN_IF_ERROR(QuantizeData<int8_t>(input_span, scales[bd], offsets[bd], output_span));
          break;
        }
        case QNN_DATATYPE_UFIXED_POINT_8: {
          auto input_span = gsl::make_span<const float>(&data[i], block_size);
          auto output_span = gsl::make_span<uint8_t>(&quant_bytes[i * sizeof(uint8_t)], sizeof(uint8_t) * block_size);
          RETURN_IF_ERROR(QuantizeData<uint8_t>(input_span, scales[bd], offsets[bd], output_span));
          break;
        }
        case QNN_DATATYPE_SFIXED_POINT_16: {
          auto input_span = gsl::make_span<const float>(&data[i], block_size);
          auto output_span = gsl::make_span<uint8_t>(&quant_bytes[i * sizeof(int16_t)], sizeof(int16_t) * block_size);
          RETURN_IF_ERROR(QuantizeData<int16_t>(input_span, scales[bd], offsets[bd], output_span));
          break;
        }
        case QNN_DATATYPE_UFIXED_POINT_16: {
          auto input_span = gsl::make_span<const float>(&data[i], block_size);
          auto output_span = gsl::make_span<uint8_t>(&quant_bytes[i * sizeof(uint16_t)], sizeof(uint16_t) * block_size);
          RETURN_IF_ERROR(QuantizeData<uint16_t>(input_span, scales[bd], offsets[bd], output_span));
          break;
        }
        case QNN_DATATYPE_SFIXED_POINT_32: {
          auto input_span = gsl::make_span<const float>(&data[i], block_size);
          auto output_span = gsl::make_span<uint8_t>(&quant_bytes[i * sizeof(int32_t)], sizeof(int32_t) * block_size);
          RETURN_IF_ERROR(QuantizeData<int32_t>(input_span, scales[bd], offsets[bd], output_span));
          break;
        }
        default:
          return MAKE_EP_FAIL("Unsupported quantization data type for QuantizeData");
      }
      i += block_size;
    }
  }
  assert(i == data.size());

  return Ort::Status();
}

Ort::Status DequantizePerChannel(gsl::span<const uint8_t> quant_bytes, gsl::span<const uint32_t> shape,
                                 gsl::span<const float> scales, gsl::span<const int32_t> offsets,
                                 /*out*/ gsl::span<float> data, Qnn_DataType_t data_type,
                                 std::optional<int64_t> axis) {
  const size_t num_dims = shape.size();
  const size_t num_elems = ShapeSizeCalc(shape, 0, num_dims);
  RETURN_IF_NOT(num_elems == data.size(), "Shape mismatch with data to dequantize");
  size_t expected_num_quant_bytes = GetElementSizeByType(data_type) * data.size();
  RETURN_IF_NOT(quant_bytes.size() == expected_num_quant_bytes,
                "Cannot dequantize data because input buffer is not the correct size");

  size_t block_count = 1;
  size_t broadcast_dim = 1;
  size_t block_size = num_elems;

  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + num_dims : static_cast<size_t>(*axis);
    block_count = ShapeSizeCalc(shape, 0, axis_no_neg);
    broadcast_dim = shape[axis_no_neg];
    block_size = ShapeSizeCalc(shape, axis_no_neg + 1, num_dims);
  }

  RETURN_IF_NOT(scales.size() == broadcast_dim, "Unexpected size of scales input buffer");
  RETURN_IF_NOT(offsets.size() == broadcast_dim, "Unexpected size of offsets input buffer");

  size_t i = 0;
  for (size_t n = 0; n < block_count; n++) {
    for (size_t bd = 0; bd < broadcast_dim; bd++) {
      switch (data_type) {
        // 4-bit data must already be unpacked to one sign/zero-extended byte per element, as
        // QnnModelWrapper::UnpackInitializerData does by default; GetElementSizeByType reports 1 byte for it.
        case QNN_DATATYPE_SFIXED_POINT_4:
        case QNN_DATATYPE_SFIXED_POINT_8: {
          const int8_t* input = reinterpret_cast<const int8_t*>(&quant_bytes[i * sizeof(int8_t)]);
          for (size_t j = 0; j < block_size; j++) {
            data[i + j] = static_cast<float>(Dequantize(offsets[bd], scales[bd], static_cast<double>(input[j])));
          }
          break;
        }
        case QNN_DATATYPE_UFIXED_POINT_4:
        case QNN_DATATYPE_UFIXED_POINT_8: {
          const uint8_t* input = reinterpret_cast<const uint8_t*>(&quant_bytes[i * sizeof(uint8_t)]);
          for (size_t j = 0; j < block_size; j++) {
            data[i + j] = static_cast<float>(Dequantize(offsets[bd], scales[bd], static_cast<double>(input[j])));
          }
          break;
        }
        case QNN_DATATYPE_SFIXED_POINT_16: {
          const int16_t* input = reinterpret_cast<const int16_t*>(&quant_bytes[i * sizeof(int16_t)]);
          for (size_t j = 0; j < block_size; j++) {
            data[i + j] = static_cast<float>(Dequantize(offsets[bd], scales[bd], static_cast<double>(input[j])));
          }
          break;
        }
        case QNN_DATATYPE_UFIXED_POINT_16: {
          const uint16_t* input = reinterpret_cast<const uint16_t*>(&quant_bytes[i * sizeof(uint16_t)]);
          for (size_t j = 0; j < block_size; j++) {
            data[i + j] = static_cast<float>(Dequantize(offsets[bd], scales[bd], static_cast<double>(input[j])));
          }
          break;
        }
        case QNN_DATATYPE_SFIXED_POINT_32: {
          const int32_t* input = reinterpret_cast<const int32_t*>(&quant_bytes[i * sizeof(int32_t)]);
          for (size_t j = 0; j < block_size; j++) {
            data[i + j] = static_cast<float>(Dequantize(offsets[bd], scales[bd], static_cast<double>(input[j])));
          }
          break;
        }
        default:
          return Ort::Status("Unsupported quantization data type for DequantizeData", ORT_INVALID_ARGUMENT);
      }
      i += block_size;
    }
  }

  return Ort::Status();
}

void SignExtendUnpackedSubByteData(ONNXTensorElementDataType onnx_data_type,
                                   /*in,out*/ gsl::span<uint8_t> bytes) {
  // The masks keep this well-defined for any input byte, and idempotent: SignExtendLower*Bits()
  // left-shifts its argument, so it needs a byte holding nothing above the sub-byte element.
  switch (onnx_data_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4:
      for (uint8_t& byte : bytes) {
        byte = static_cast<uint8_t>(Int4x2::SignExtendLower4Bits(static_cast<std::byte>(byte & 0x0F)));
      }
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT2:
      for (uint8_t& byte : bytes) {
        byte = static_cast<uint8_t>(Int2x4::SignExtendLower2Bits(static_cast<std::byte>(byte & 0x03)));
      }
      break;
    default:
      // UINT4/UINT2 hold their value in the masked byte; nothing else was ever masked.
      break;
  }
}

Ort::Status ConvertBlockQuantScalesToLpbq(gsl::span<const float> bq_scales,
                                          gsl::span<const int32_t> bq_offsets,
                                          uint32_t num_blocks_per_channel,
                                          uint32_t num_channels,
                                          uint32_t bitwidth,
                                          /*out*/ std::vector<float>& per_channel_scales,
                                          /*out*/ std::vector<uint8_t>& per_block_int_scales,
                                          /*out*/ std::vector<int32_t>& offsets) {
  RETURN_IF_NOT(bq_scales.size() == static_cast<size_t>(num_blocks_per_channel) * num_channels,
                "BQ scales size does not match num_blocks_per_channel * num_channels");
  RETURN_IF_NOT(bq_offsets.empty() || bq_offsets.size() == bq_scales.size(),
                "BQ offsets size must be empty or equal to bq_scales size");
  RETURN_IF_NOT(bitwidth == 4, "BQ to LPBQ conversion is only supported for 4-bit");

  const uint32_t max_int_scale = (1u << bitwidth);  // 2^bitwidth

  // Require symmetric quantization (all offsets must be zero).
  if (!bq_offsets.empty()) {
    for (size_t i = 0; i < bq_offsets.size(); ++i) {
      RETURN_IF_NOT(bq_offsets[i] == 0,
                    "LPBQ conversion requires symmetric quantization (all block zero-points must be 0)");
    }
  }

  // Validate that all scales are non-negative and finite.
  for (size_t i = 0; i < bq_scales.size(); ++i) {
    RETURN_IF_NOT(std::isfinite(bq_scales[i]) && bq_scales[i] >= 0.0f,
                  "BQ scales must be non-negative and finite");
  }

  // Algorithm:
  //   max_int_scale             = 2^bitwidth
  //   per_channel_scale[c]      = max(bq_scales[:, c]) / max_int_scale
  //   per_block_int_scale[c, b] = clamp(round(bq_scales[b, c] / per_channel_scale[c]), 1, max_int_scale)
  //
  // Note: This conversion is inherently approximate — the block scales are arbitrary floats and
  // are rounded to the nearest integer multiple of per_channel_scale. The rounding error is
  // bounded by 0.5 * per_channel_scale per block, which is the expected LPBQ quantization noise.

  per_channel_scales.resize(num_channels, 0.0f);
  per_block_int_scales.resize(static_cast<size_t>(num_channels) * num_blocks_per_channel, 0);
  offsets.assign(num_channels, 0);

  // Step 1: Compute per-channel float scales.
  // bq_scales is in block-major order: bq_scales[b * num_channels + c]
  for (uint32_t c = 0; c < num_channels; ++c) {
    float max_scale = 0.0f;
    for (uint32_t b = 0; b < num_blocks_per_channel; ++b) {
      float s = bq_scales[static_cast<size_t>(b) * num_channels + c];
      if (s > max_scale) max_scale = s;
    }
    per_channel_scales[c] = max_scale / static_cast<float>(max_int_scale);
  }

  // Step 2: Compute per-block integer scales in channel-major order.
  // Output layout: per_block_int_scales[c * num_blocks_per_channel + b]
  for (uint32_t c = 0; c < num_channels; ++c) {
    const float pc_scale = per_channel_scales[c];
    for (uint32_t b = 0; b < num_blocks_per_channel; ++b) {
      const float raw_scale = bq_scales[static_cast<size_t>(b) * num_channels + c];
      uint8_t int_scale;
      if (pc_scale <= 0.0f) {
        int_scale = 1;
      } else {
        const float tentative = std::round(raw_scale / pc_scale);
        const uint32_t clamped = std::max(1u, std::min(static_cast<uint32_t>(tentative), max_int_scale));
        int_scale = static_cast<uint8_t>(clamped);
      }
      per_block_int_scales[static_cast<size_t>(c) * num_blocks_per_channel + b] = int_scale;
    }
  }

  return Ort::Status();
}

/**
 * @brief QuantizeData with LPBQ encodings (per_channel_float_scales, per_block_int_scales)
 * @pre-condition data should have axis at 0
 *
 * @param data float data of Gemm weight
 * @param data_shape shape of Gemm weight
 * @param channel_scales per-channel float scales
 * @param block_scales per-block int scales
 * @param offsets per-channel offsets
 * @param quant_bytes data (int4 data) stored in uint8
 * @param data_type data_type of quantized tensor (int4)
 * @param data_axis channel dimension (default: 0)
 * @param block_scales_axis size of block in a channel
 * @param block_scales_shape shape of block scales
 */
Ort::Status LowPowerBlockQuantizeData(gsl::span<const float> data,
                                      gsl::span<const uint32_t> data_shape,
                                      gsl::span<const float> channel_scales,
                                      gsl::span<const uint8_t> block_scales,
                                      gsl::span<const int32_t> offsets,
                                      /*out*/ gsl::span<uint8_t> quant_bytes,
                                      Qnn_DataType_t data_type,
                                      int64_t data_axis,
                                      int64_t block_scales_axis,
                                      size_t data_block_size,
                                      gsl::span<const uint32_t> block_scales_shape) {
  RETURN_IF_NOT(data_block_size != 0, "Data block size must be greater than zero");

  // transpose weight to match [K, N] where K : In Channel and N : Out Channel
  const size_t num_dims = data_shape.size();
  const size_t num_elems = ShapeSizeCalc(data_shape, 0, num_dims);
  RETURN_IF_NOT(num_elems == data.size(), "Shape mismatch with data to quantize");
  // LPBQ is currently supported for INT4 and INT8 types. INT4 weight is stored in INT8 buffer.
  size_t expected_num_quant_bytes = GetElementSizeByType(QNN_DATATYPE_SFIXED_POINT_8) * data.size();
  RETURN_IF_NOT(quant_bytes.size() == expected_num_quant_bytes,
                "Cannot quantize data because output buffer is not the correct size");

  size_t data_axis_no_neg = data_axis < 0 ? static_cast<size_t>(data_axis) + num_dims : static_cast<size_t>(data_axis);

  size_t block_scales_axis_no_neg = block_scales_axis < 0 ? static_cast<size_t>(block_scales_axis) + num_dims : static_cast<size_t>(block_scales_axis);

  // Assumption: data is of rank-2 with OutChannels at 0-dim
  RETURN_IF_NOT(data_axis_no_neg == 0, "BlockQuantize works for Output Channel at axis 0");  // Data is expected in format: OI or OIHW; Output channel at axis-0
  // Current implementation is expecting block axis at axis-0
  RETURN_IF_NOT(data_shape[data_axis_no_neg] == block_scales_shape[block_scales_axis_no_neg], "Incompatible shape of block_scales w.r.t data");

  size_t channel_count = data_shape[data_axis_no_neg];
  size_t block_count = (block_scales_axis_no_neg == 0) ? block_scales_shape[1] : block_scales_shape[0];
  size_t data_block_count = ShapeSizeCalc(data_shape, data_axis_no_neg + 1, num_dims) / data_block_size;

  RETURN_IF_NOT(data_block_count == block_count, "Incompatible LowPowerBlockQuantization encodings.");
  RETURN_IF_NOT(channel_scales.size() == channel_count, "Unexpected size of per-channel-float-scales output buffer");
  RETURN_IF_NOT(offsets.size() == channel_count, "Unexpected size of offsets output buffer");
  RETURN_IF_NOT(block_scales.size() == channel_count * block_count, "Unexpected size of Per-block-int-scales output buffer");

  // Pre-determine the block_scales_index calculation method based on the axis configuration
  // If block_scales_axis is 0, then the channel dimension comes first in the block scales tensor
  // Otherwise, the block dimension comes first
  bool is_channel_first = (block_scales_axis_no_neg == 0);

  size_t i = 0;
  for (size_t cn = 0; cn < channel_count; ++cn) {
    for (size_t bn = 0; bn < block_count; ++bn) {
      auto input_span = gsl::make_span<const float>(&data[i], data_block_size);
      auto output_span = gsl::make_span<uint8_t>(&quant_bytes[i * sizeof(int8_t)], sizeof(int8_t) * data_block_size);

      // Calculate the index into the block_scales array based on the layout
      // For channel-first layout: index = cn * block_count + bn
      // For block-first layout: index = bn * channel_count + cn
      size_t block_scales_index = is_channel_first ? (cn * block_count + bn) : (bn * channel_count + cn);

      // Combine the per-channel float scale with the per-block int scale
      const float scale = channel_scales[cn] * static_cast<float>(block_scales[block_scales_index]);

      switch (data_type) {
        case QNN_DATATYPE_SFIXED_POINT_8: {
          RETURN_IF_ERROR(QuantizeData<int8_t>(input_span, scale, offsets[cn], output_span));
          break;
        }
        case QNN_DATATYPE_SFIXED_POINT_4: {
          RETURN_IF_ERROR(QuantizeData<Int4QuantTraits>(input_span, scale, offsets[cn], output_span));
          break;
        }
        default:
          return MAKE_EP_FAIL("Unsupported quantization data type for LowPowerBlockQuantizeData");
      }
      i += data_block_size;
    }
  }

  RETURN_IF_NOT(i == data.size(), "Failed to LowPowerBlockQuantize due to mismatch per-channel and per-block scales");

  return Ort::Status();
}

std::string GetQnnErrorMessage(const QNN_INTERFACE_VER_TYPE& qnn_interface, Qnn_ErrorHandle_t qnn_error_handle) {
  const char* error_msg = nullptr;
  if (qnn_interface.errorGetMessage != nullptr &&
      QNN_GET_ERROR_CODE(qnn_interface.errorGetMessage(qnn_error_handle, &error_msg)) == QNN_SUCCESS &&
      error_msg != nullptr) {
    return error_msg;
  }
  return "Unknown error. QNN error handle: " + std::to_string(qnn_error_handle);
}

std::string FormatQnnError(const QNN_INTERFACE_VER_TYPE& qnn_interface, Qnn_ErrorHandle_t error) {
  return "Error: " + GetQnnErrorMessage(qnn_interface, error) + ", Code: " + std::to_string(error);
}

std::string GetVerboseQnnErrorMessage(const QNN_INTERFACE_VER_TYPE& qnn_interface,
                                      Qnn_ErrorHandle_t qnn_error_handle) {
  const char* error_msg = nullptr;
  if (qnn_interface.errorGetVerboseMessage(qnn_error_handle, &error_msg) == QNN_SUCCESS) {
    auto free_error_msg = gsl::finally([&qnn_interface, error_msg] {
      qnn_interface.errorFreeVerboseMessage(error_msg);
    });
    return error_msg;
  }
  return "Unknown error. QNN error handle: " + std::to_string(qnn_error_handle);
}

// Calculate strides for a given shape without using TensorShape
static Ort::Status GetTransposeStrides(gsl::span<const int64_t> input_shape,
                                       gsl::span<const size_t> perm,
                                       gsl::span<size_t> input_strides,
                                       gsl::span<size_t> output_strides) {
  const size_t rank = input_shape.size();
  RETURN_IF_NOT(perm.size() == rank, ("Expected perm size of " + std::to_string(rank)).c_str());
  RETURN_IF_NOT(input_strides.size() == rank, ("Expected input_strides size of " + std::to_string(rank)).c_str());
  RETURN_IF_NOT(output_strides.size() == rank, ("Expected output_strides size of " + std::to_string(rank)).c_str());

  // Calculate output shape by applying permutation
  std::vector<int64_t> output_shape_dims(rank);
  RETURN_IF_ERROR((qnn::utils::PermuteShape<int64_t, size_t>(input_shape, perm, output_shape_dims)));

  // Calculate input strides
  for (size_t i = 0; i < rank; ++i) {
    size_t stride = 1;
    for (size_t j = i + 1; j < rank; ++j) {
      RETURN_IF_NOT(input_shape[j] > 0, "Expected positive shape dims when computing strides.");
      stride *= static_cast<size_t>(input_shape[j]);
    }
    input_strides[i] = stride;
  }

  // Calculate output strides
  for (size_t i = 0; i < rank; ++i) {
    size_t stride = 1;
    for (size_t j = i + 1; j < rank; ++j) {
      RETURN_IF_NOT(output_shape_dims[j] > 0, "Expected positive shape dims when computing strides.");
      stride *= static_cast<size_t>(output_shape_dims[j]);
    }
    output_strides[i] = stride;
  }

  return Ort::Status();
}

// Internal function to transpose data of rank 5 with the given permutation.
// Example: transpose input from either (N,C,H,W,D) or (C,N,H,W,D) to (H,W,D,C,N).
static Ort::Status TransposeDataRank5(gsl::span<const int64_t> input_shape,
                                      gsl::span<const size_t> perm,
                                      size_t elem_byte_size,
                                      gsl::span<const uint8_t> input_buffer,
                                      gsl::span<uint8_t> output_buffer) {
  const size_t rank = 5;
  RETURN_IF_NOT(input_shape.size() == rank, "Expected input shape to have rank 5");

  std::array<size_t, 5> input_strides = {};
  std::array<size_t, 5> output_strides = {};
  RETURN_IF_ERROR(GetTransposeStrides(input_shape, perm, input_strides, output_strides));

  std::vector<size_t> perm_inverse(perm.size());
  RETURN_IF_ERROR(qnn::utils::InvertPerm<size_t>(perm, perm_inverse));

  for (int64_t d0 = 0; d0 < input_shape[0]; ++d0) {
    for (int64_t d1 = 0; d1 < input_shape[1]; ++d1) {
      for (int64_t d2 = 0; d2 < input_shape[2]; ++d2) {
        for (int64_t d3 = 0; d3 < input_shape[3]; ++d3) {
          for (int64_t d4 = 0; d4 < input_shape[4]; ++d4) {
            const size_t src_elem_index = ((d0 * input_strides[0]) +
                                           (d1 * input_strides[1]) +
                                           (d2 * input_strides[2]) +
                                           (d3 * input_strides[3]) +
                                           (d4 * input_strides[4]));
            const size_t dst_elem_index = ((d0 * output_strides[perm_inverse[0]]) +
                                           (d1 * output_strides[perm_inverse[1]]) +
                                           (d2 * output_strides[perm_inverse[2]]) +
                                           (d3 * output_strides[perm_inverse[3]]) +
                                           (d4 * output_strides[perm_inverse[4]]));

            const size_t src_byte_index = src_elem_index * elem_byte_size;
            const size_t dst_byte_index = dst_elem_index * elem_byte_size;
            assert(src_byte_index < input_buffer.size());
            assert(dst_byte_index < output_buffer.size());

            std::memcpy(&output_buffer[dst_byte_index], &input_buffer[src_byte_index], elem_byte_size);
          }
        }
      }
    }
  }

  return Ort::Status();
}

// Internal function to transpose a rank-2 buffer of fixed-size elements, one cache tile at a time.
template <size_t ElementSize>
static void TransposeTiled2D(size_t rows,
                             size_t cols,
                             gsl::span<const uint8_t> input_buffer,
                             gsl::span<uint8_t> output_buffer) {
  // A 32x32 tile of elements up to 8 bytes wide spans at most 32 cache lines on each of the source
  // and destination sides (2 KB per side), which stays resident in L1 for the whole tile. Every
  // source line is therefore loaded once and fully consumed, instead of once per element as in the
  // untiled loop below.
  constexpr size_t tile_size = 32;
  for (size_t row_start = 0; row_start < rows; row_start += tile_size) {
    const size_t row_end = std::min(row_start + tile_size, rows);
    for (size_t col_start = 0; col_start < cols; col_start += tile_size) {
      const size_t col_end = std::min(col_start + tile_size, cols);
      for (size_t col = col_start; col < col_end; ++col) {
        size_t dst_byte_index = (col * rows + row_start) * ElementSize;
        for (size_t row = row_start; row < row_end; ++row) {
          const size_t src_byte_index = (row * cols + col) * ElementSize;
          assert(src_byte_index < input_buffer.size());
          assert(dst_byte_index < output_buffer.size());
          std::memcpy(&output_buffer[dst_byte_index], &input_buffer[src_byte_index], ElementSize);
          dst_byte_index += ElementSize;
        }
      }
    }
  }
}

Ort::Status TwoDimensionTranspose(size_t rows,
                                  size_t cols,
                                  size_t elem_byte_size,
                                  gsl::span<const uint8_t> input_buffer,
                                  gsl::span<uint8_t> output_buffer) {
  RETURN_IF_NOT(elem_byte_size != 0, "Expected a non-zero element byte size");

  RETURN_IF(rows != 0 && cols > std::numeric_limits<size_t>::max() / rows,
            "Transpose shape element count overflows size_t");
  const size_t element_count = rows * cols;
  RETURN_IF(element_count != 0 && elem_byte_size > std::numeric_limits<size_t>::max() / element_count,
            "Transpose byte count overflows size_t");
  const size_t num_bytes = element_count * elem_byte_size;
  RETURN_IF_NOT(input_buffer.size() == num_bytes && output_buffer.size() == num_bytes,
                "Expected both transpose buffers to hold rows * cols * elem_byte_size bytes");

  switch (elem_byte_size) {
    case 1:
      TransposeTiled2D<1>(rows, cols, input_buffer, output_buffer);
      break;
    case 2:
      TransposeTiled2D<2>(rows, cols, input_buffer, output_buffer);
      break;
    case 4:
      TransposeTiled2D<4>(rows, cols, input_buffer, output_buffer);
      break;
    case 8:
      TransposeTiled2D<8>(rows, cols, input_buffer, output_buffer);
      break;
    default:
      // Uncommon element size: fall back to an untiled element-by-element transpose.
      for (size_t row = 0; row < rows; ++row) {
        for (size_t col = 0; col < cols; ++col) {
          const size_t src_byte_index = (row * cols + col) * elem_byte_size;
          const size_t dst_byte_index = (col * rows + row) * elem_byte_size;
          std::memcpy(&output_buffer[dst_byte_index], &input_buffer[src_byte_index], elem_byte_size);
        }
      }
      break;
  }

  return Ort::Status();
}

Ort::Status ValidateTwoDimensionTransposeInput(gsl::span<const uint32_t> data_shape,
                                               size_t data_size) {
  RETURN_IF_NOT(data_shape.size() == 2, "Expected shape of rank 2");

  const size_t rows = data_shape[0];
  const size_t cols = data_shape[1];
  RETURN_IF(rows != 0 && cols > std::numeric_limits<size_t>::max() / rows,
            "Transpose shape element count overflows size_t");
  RETURN_IF_NOT(data_size == rows * cols,
                "Transpose data size does not match rows * cols");

  return Ort::Status();
}

Ort::Status TwoDimensionTranspose(const QnnModelWrapper& qnn_model_wrapper,
                                  std::vector<uint32_t>& data_shape,
                                  const OrtValueInfo* initializer,
                                  std::vector<uint8_t>& transposed_data,
                                  const Ort::Logger& logger,
                                  bool skip_output_data_copy) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();

  RETURN_IF_NOT(data_shape.size() == 2, "Expected shape of rank 2");

  std::array<size_t, 2> perm = {1, 0};
  std::vector<uint32_t> output_shape(data_shape.size());
  RETURN_IF_ERROR((qnn::utils::PermuteShape<uint32_t, size_t>(data_shape, perm, output_shape)));

  const OrtTypeInfo* type_info = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetValueInfoTypeInfo(initializer, &type_info));

  const OrtTensorTypeAndShapeInfo* type_shape = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.CastTypeInfoToTensorInfo(type_info, &type_shape));

  ONNXTensorElementDataType onnx_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorElementType(type_shape, &onnx_type));

  const size_t elem_byte_size = qnn::utils::GetElementSizeByType(onnx_type);
  RETURN_IF_NOT(elem_byte_size != 0, "Can't get element byte size from given ONNX type");

  const size_t rows = data_shape[0];
  const size_t cols = data_shape[1];
  RETURN_IF(rows != 0 && cols > std::numeric_limits<size_t>::max() / rows,
            "Transpose shape element count overflows size_t");
  const size_t element_count = rows * cols;
  RETURN_IF(element_count != 0 && elem_byte_size > std::numeric_limits<size_t>::max() / element_count,
            "Transpose byte count overflows size_t");
  const size_t num_bytes = element_count * elem_byte_size;

  if (skip_output_data_copy) {  // Only shape & dtype validation are needed, no need for real tensor
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                "Only shape and dtype validation are required, so we can use dummy tensor to avoid heavy memcpy.");
    // Callers still size their QNN tensor from this buffer, so keep the byte count and skip only the
    // initializer read and the transpose itself.
    transposed_data.assign(num_bytes, 0);
    data_shape = std::move(output_shape);  // Update parameter with final transposed shape
    return Ort::Status();
  }

  // Actual tensor content is required.
  std::vector<uint8_t> input_buffer;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(initializer, input_buffer));
  transposed_data.resize(input_buffer.size(), 0);
  RETURN_IF_ERROR(TwoDimensionTranspose(rows, cols, elem_byte_size, input_buffer, transposed_data));

  data_shape = std::move(output_shape);  // Update parameter with final transposed shape
  return Ort::Status();
}

Ort::Status TransposeFromNchwToHwcn(const QnnModelWrapper& qnn_model_wrapper,
                                    const OrtValueInfo* initializer,
                                    std::vector<uint8_t>& transposed_data,
                                    bool is_3d) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();
  const OrtTypeInfo* type_info = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetValueInfoTypeInfo(initializer, &type_info));

  const OrtTensorTypeAndShapeInfo* type_shape = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.CastTypeInfoToTensorInfo(type_info, &type_shape));

  ONNXTensorElementDataType onnx_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorElementType(type_shape, &onnx_type));

  const size_t elem_byte_size = qnn::utils::GetElementSizeByType(onnx_type);
  std::vector<int64_t> input_shape = qnn::utils::GetInitializerShape(initializer, ort_api);
  std::vector<uint8_t> input_buffer;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(initializer, input_buffer));
  transposed_data.resize(input_buffer.size());
  return TransposeFromNchwToHwcn(std::move(input_shape), elem_byte_size, input_buffer, transposed_data, is_3d);
}

Ort::Status TransposeFromNchwToHwcn(std::vector<int64_t>&& original_input_shape_dims,
                                    size_t elem_byte_size,
                                    gsl::span<const uint8_t> input_buffer,
                                    gsl::span<uint8_t> output_buffer,
                                    bool is_3d) {
  std::vector<int64_t> input_shape_dims = std::move(original_input_shape_dims);
  const size_t rank = input_shape_dims.size();
  RETURN_IF_NOT((is_3d && rank == 5) || (!is_3d && rank == 4),
                ("Only support input of rank 4 or 5 but got rank " + std::to_string(rank)).c_str());
  RETURN_IF_NOT(output_buffer.size() == input_buffer.size(),
                ("Expected output buffer's size to equal the input buffer's size: " +
                 std::to_string(output_buffer.size()) + " != " + std::to_string(input_buffer.size()))
                    .c_str());
  RETURN_IF_NOT(elem_byte_size != 0, "Invalid element byte size due to potentially unsupported type");

  if (!is_3d) {
    input_shape_dims.push_back(1);  // Make it 3D by making shape (N,C,H,W,1)
  }

  return TransposeDataRank5(input_shape_dims,
                            nchw2hwcn_perm_3d,
                            elem_byte_size,
                            input_buffer,
                            output_buffer);
}

Ort::Status TransposeFromCnhwToHwcn(const QnnModelWrapper& qnn_model_wrapper,
                                    const OrtValueInfo* initializer,
                                    std::vector<uint8_t>& transposed_data,
                                    bool is_3d) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();
  const OrtTypeInfo* type_info = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetValueInfoTypeInfo(initializer, &type_info));

  const OrtTensorTypeAndShapeInfo* type_shape = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.CastTypeInfoToTensorInfo(type_info, &type_shape));

  ONNXTensorElementDataType onnx_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorElementType(type_shape, &onnx_type));

  const size_t elem_byte_size = qnn::utils::GetElementSizeByType(onnx_type);
  std::vector<int64_t> input_shape = qnn::utils::GetInitializerShape(initializer, ort_api);
  std::vector<uint8_t> input_buffer;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(initializer, input_buffer));
  transposed_data.resize(input_buffer.size());
  return TransposeFromCnhwToHwcn(std::move(input_shape), elem_byte_size, input_buffer, transposed_data, is_3d);
}

Ort::Status TransposeFromCnhwToHwcn(std::vector<int64_t>&& original_input_shape_dims,
                                    size_t elem_byte_size,
                                    gsl::span<const uint8_t> input_buffer,
                                    gsl::span<uint8_t> output_buffer,
                                    bool is_3d) {
  std::vector<int64_t> input_shape_dims = std::move(original_input_shape_dims);
  const size_t rank = input_shape_dims.size();
  RETURN_IF_NOT((is_3d && rank == 5) || (!is_3d && rank == 4),
                ("Only support input of rank 4 or 5 but got rank " + std::to_string(rank)).c_str());
  RETURN_IF_NOT(output_buffer.size() == input_buffer.size(),
                ("Expected output buffer's size to equal the input buffer's size: " +
                 std::to_string(output_buffer.size()) + " != " + std::to_string(input_buffer.size()))
                    .c_str());
  RETURN_IF_NOT(elem_byte_size != 0, "Invalid element byte size due to potentially unsupported type");

  if (!is_3d) {
    input_shape_dims.push_back(1);  // Make it 3D by making shape (C,N,H,W,1)
  }

  return TransposeDataRank5(input_shape_dims,
                            cnhw2hwcn_perm_3d,
                            elem_byte_size,
                            input_buffer,
                            output_buffer);
}

// Inserts a QNN Convert operator to convert from one quantization type (e.g., uint16) to another (e.g., uint8).
// (OR) Convert from Asymmetric (e.g., UINT16) to Symmetric (e.g., INT16) quantization type
Ort::Status DeriveScaleOffsetForDtype(Qnn_DataType_t from_dtype, int32_t from_offset, float from_scale,
                                      Qnn_DataType_t to_dtype, bool to_symmetric,
                                      float& to_scale, int32_t& to_offset) {
  float qmin = 0.0f;
  float qmax = 255.0f;
  RETURN_IF_ERROR(qnn::utils::GetQminQmax(from_dtype, qmin, qmax));
  const double value_min = qnn::utils::Dequantize(from_offset, from_scale, qmin);
  const double value_max = qnn::utils::Dequantize(from_offset, from_scale, qmax);
  return qnn::utils::GetQuantParams(static_cast<float>(value_min), static_cast<float>(value_max),
                                    to_dtype, to_scale, to_offset, to_symmetric);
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
                            Qnn_TensorType_t output_tensor_type) {
  // Assume input is already handled.
  float scale = 0.0f;
  int32_t offset = 0;
  RETURN_IF_ERROR(DeriveScaleOffsetForDtype(input_qnn_data_type, input_offset, input_scale,
                                            output_qnn_data_type, output_symmetric, scale, offset));

  std::vector<uint32_t> output_shape_copy = output_shape;
  QnnTensorWrapper convert_output_tensorwrapper(convert_output_name,
                                                output_tensor_type,
                                                output_qnn_data_type,
                                                QnnQuantParamsWrapper::PerTensor(scale, offset),
                                                std::move(output_shape_copy));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(convert_output_tensorwrapper)), "Failed to add tensor.");
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(UniqueNameGenerator().New(convert_output_name, QNN_OP_CONVERT),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                QNN_OP_CONVERT,
                                                {convert_input_name},
                                                {convert_output_name},
                                                {},
                                                do_op_validation),
                "Failed to add node.");
  return Ort::Status();
}

// Every output level maps onto an intermediate level, so the Convert only drops the extra precision and the
// result matches quantizing directly to the output encoding.
static Ort::Status GetNarrowingIntermediateQuantParams(Qnn_DataType_t activation_qnn_data_type,
                                                       Qnn_DataType_t output_qnn_data_type,
                                                       const QnnQuantParamsWrapper& output_quant_param,
                                                       QnnQuantParamsWrapper& intermediate_quant_param) {
  RETURN_IF_NOT(output_quant_param.IsPerTensor(), "Narrowing output requires a per-tensor encoding");
  const Qnn_ScaleOffset_t& out_encoding = output_quant_param.Get().scaleOffsetEncoding;

  int64_t qmin_out = 0;
  int64_t qmax_out = 0;
  int64_t qmin_act = 0;
  int64_t qmax_act = 0;
  RETURN_IF_ERROR(GetQminQmax(output_qnn_data_type, qmin_out, qmax_out));
  RETURN_IF_ERROR(GetQminQmax(activation_qnn_data_type, qmin_act, qmax_act));
  const int64_t ratio = (qmax_act - qmin_act) / (qmax_out - qmin_out);  // 257 for 16-bit to 8-bit

  // QNN encoding: real = scale * (q + offset).
  const float scale = static_cast<float>(static_cast<double>(out_encoding.scale) / static_cast<double>(ratio));
  const int64_t offset = (qmin_out + out_encoding.offset) * ratio - qmin_act;
  intermediate_quant_param = QnnQuantParamsWrapper::PerTensor(scale, gsl::narrow<int32_t>(offset));
  return Ort::Status();
}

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
                                     bool do_op_validation) {
  const bool is_float_act_quant_weight = IsNpuBackend(qnn_model_wrapper.GetQnnBackendType()) &&
                                         activation_qnn_data_type == QNN_DATATYPE_FLOAT_32 &&
                                         input_names.size() > 1 &&
                                         qnn_model_wrapper.GetQnnTensorWrapper(input_names[1])
                                             .GetQnnQuantParams()
                                             .IsQuantized();
  if (is_float_act_quant_weight) {
    for (auto& input_name : input_names) {
      const auto& input_tensor = qnn_model_wrapper.GetQnnTensorWrapper(input_name);
      if (input_tensor.GetTensorDataType() != QNN_DATATYPE_FLOAT_32) {
        continue;
      }
      const std::string cast_output_name = UniqueNameGenerator().New(input_name, "_cast_fp16");
      RETURN_IF_ERROR(qnn_model_wrapper.AddCastNode(UniqueNameGenerator().New(cast_output_name, QNN_OP_CAST),
                                                    input_name, cast_output_name, QNN_TENSOR_TYPE_NATIVE,
                                                    QNN_DATATYPE_FLOAT_16, QnnQuantParamsWrapper(),
                                                    std::vector<uint32_t>(input_tensor.GetTensorDims()),
                                                    do_op_validation));
      input_name = cast_output_name;
    }
  }

  std::string op_output_name = output_name;
  if (is_float_act_quant_weight) {
    op_output_name = UniqueNameGenerator().New(output_name, "_fp16");
    QnnTensorWrapper fp16_tensorwrapper(op_output_name, QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_16,
                                        QnnQuantParamsWrapper(), std::vector<uint32_t>(output_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fp16_tensorwrapper)), "Failed to add tensor.");
  } else if (IsNarrowingQuantOutput(activation_qnn_data_type, output_qnn_data_type)) {
    QnnQuantParamsWrapper intermediate_quant_param;
    RETURN_IF_ERROR(GetNarrowingIntermediateQuantParams(activation_qnn_data_type, output_qnn_data_type,
                                                        output_quant_param, intermediate_quant_param));
    op_output_name = UniqueNameGenerator().New(output_name, "_pre_convert");
    QnnTensorWrapper intermediate_tensorwrapper(op_output_name, QNN_TENSOR_TYPE_NATIVE, activation_qnn_data_type,
                                                std::move(intermediate_quant_param),
                                                std::vector<uint32_t>(output_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(intermediate_tensorwrapper)), "Failed to add tensor.");
  }

  QnnTensorWrapper output_tensorwrapper(output_name, output_tensor_type, output_qnn_data_type,
                                        std::move(output_quant_param), std::move(output_shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(output_tensorwrapper)), "Failed to add tensor.");
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(node_name,
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                op_type,
                                                std::move(input_names),
                                                {op_output_name},
                                                std::move(param_tensor_names),
                                                do_op_validation),
                "Failed to add node.");

  if (op_output_name != output_name) {
    const char* op = is_float_act_quant_weight ? QNN_OP_CAST : QNN_OP_CONVERT;
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(UniqueNameGenerator().New(output_name, op),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                  op,
                                                  {op_output_name},
                                                  {output_name},
                                                  {},
                                                  do_op_validation),
                  "Failed to add output conversion node.");
  }
  return Ort::Status();
}

Ort::Status GetPermToLastAxis(uint32_t axis, uint32_t rank, std::vector<uint32_t>& perm) {
  RETURN_IF_NOT(axis < rank,
                ("Expected axis must be smaller than rank: " +
                 std::to_string(axis) + " >= " + std::to_string(rank))
                    .c_str());

  perm.reserve(rank);
  for (uint32_t dim = 0; dim < rank; ++dim) {
    perm.push_back(dim);
  }

  // Swap axis with the last one.
  perm[axis] = rank - 1;
  perm[rank - 1] = axis;

  return Ort::Status();
}

uint64_t GetTimeStampInUs() {
  auto timestamp = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(timestamp).count();
}

bool CheckBiasScaleMatch(float bias_scale, float weights_scale, float activation_scale) {
  const float expected_scale = weights_scale * activation_scale;
  return bias_scale == expected_scale;
}

Ort::Status GetWeightQuantScales(const QnnQuantParamsWrapper& weight_quant_param,
                                 std::vector<float>& weights_scales) {
  const auto& qp = weight_quant_param.Get();

  if (weight_quant_param.IsPerTensor()) {
    if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
      weights_scales.push_back(qp.scaleOffsetEncoding.scale);
    } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
      weights_scales.push_back(qp.bwScaleOffsetEncoding.scale);
    }
  } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
    RETURN_IF_NOT(qp.axisScaleOffsetEncoding.scaleOffset != nullptr &&
                      qp.axisScaleOffsetEncoding.numScaleOffsets > 0,
                  "Invalid AXIS_SCALE_OFFSET weight quant params");
    for (size_t i = 0; i < qp.axisScaleOffsetEncoding.numScaleOffsets; ++i) {
      weights_scales.push_back(qp.axisScaleOffsetEncoding.scaleOffset[i].scale);
    }
  } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET) {
    RETURN_IF_NOT(qp.bwAxisScaleOffsetEncoding.scales != nullptr &&
                      qp.bwAxisScaleOffsetEncoding.numElements > 0,
                  "Invalid BW_AXIS_SCALE_OFFSET weight quant params");
    for (size_t i = 0; i < qp.bwAxisScaleOffsetEncoding.numElements; ++i) {
      weights_scales.push_back(qp.bwAxisScaleOffsetEncoding.scales[i]);
    }
  } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION) {
    RETURN_IF_NOT(qp.blockwiseExpansion != nullptr &&
                      qp.blockwiseExpansion->scaleOffsets != nullptr &&
                      weight_quant_param.GetPerChannelScalesSize() > 0,
                  "Invalid BLOCKWISE_EXPANSION weight quant params");
    for (size_t c = 0; c < weight_quant_param.GetPerChannelScalesSize(); ++c) {
      weights_scales.push_back(qp.blockwiseExpansion->scaleOffsets[c].scale);
    }
  } else {
    return MAKE_EP_FAIL("Unsupported weight quantization encoding for bias quantization.");
  }

  return Ort::Status();
}

Ort::Status GetScalesAndOffsets(const QnnQuantParamsWrapper& quant_param,
                                std::vector<float>& scales,
                                std::vector<int32_t>& offsets,
                                int32_t& axis) {
  const auto& qp = quant_param.Get();
  axis = 0;

  if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
    scales = {qp.scaleOffsetEncoding.scale};
    offsets = {qp.scaleOffsetEncoding.offset};
  } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET) {
    scales = {qp.bwScaleOffsetEncoding.scale};
    offsets = {qp.bwScaleOffsetEncoding.offset};
  } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET) {
    RETURN_IF_NOT(qp.axisScaleOffsetEncoding.scaleOffset != nullptr &&
                      qp.axisScaleOffsetEncoding.numScaleOffsets > 0,
                  "Invalid AXIS_SCALE_OFFSET quant params");
    axis = qp.axisScaleOffsetEncoding.axis;
    const size_t n = qp.axisScaleOffsetEncoding.numScaleOffsets;
    scales.resize(n);
    offsets.resize(n);
    for (size_t i = 0; i < n; ++i) {
      scales[i] = qp.axisScaleOffsetEncoding.scaleOffset[i].scale;
      offsets[i] = qp.axisScaleOffsetEncoding.scaleOffset[i].offset;
    }
  } else if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET) {
    RETURN_IF_NOT(qp.bwAxisScaleOffsetEncoding.scales != nullptr &&
                      qp.bwAxisScaleOffsetEncoding.offsets != nullptr &&
                      qp.bwAxisScaleOffsetEncoding.numElements > 0,
                  "Invalid BW_AXIS_SCALE_OFFSET quant params");
    axis = qp.bwAxisScaleOffsetEncoding.axis;
    const size_t n = qp.bwAxisScaleOffsetEncoding.numElements;
    scales.resize(n);
    offsets.resize(n);
    for (size_t i = 0; i < n; ++i) {
      scales[i] = qp.bwAxisScaleOffsetEncoding.scales[i];
      offsets[i] = qp.bwAxisScaleOffsetEncoding.offsets[i];
    }
  } else {
    return MAKE_EP_FAIL("Unsupported quantization encoding: expected per-tensor or per-axis scale/offset.");
  }

  return Ort::Status();
}

Ort::Status QuantizeFloatBiasTensor(gsl::span<const float> float_bias_data,
                                    gsl::span<const float> weights_scales,
                                    float activation_scale,
                                    /*out*/ std::vector<uint8_t>& quantized_bias_bytes,
                                    /*out*/ std::vector<float>& bias_scales,
                                    /*out*/ std::vector<int32_t>& bias_offsets) {
  RETURN_IF(float_bias_data.empty(), "Float bias data must not be empty");
  RETURN_IF(weights_scales.empty(), "Weight scales must not be empty");
  const size_t num_channels = float_bias_data.size();
  bias_scales.resize(num_channels);
  bias_offsets.assign(num_channels, 0);
  // Compute bias_scale = activation_scale * weight_scale and quantize to int32.
  // If weights_scales has a single element (per-tensor weight), all channels share the same scale.
  std::vector<int32_t> quantized_bias(num_channels, 0);
  for (size_t c = 0; c < num_channels; ++c) {
    const float weight_scale = (c < weights_scales.size()) ? weights_scales[c] : weights_scales[0];
    bias_scales[c] = activation_scale * weight_scale;
    RETURN_IF_NOT(bias_scales[c] > 0.0f, "Bias scale value is non-positive");
    const double rounded = std::round(static_cast<double>(float_bias_data[c]) / static_cast<double>(bias_scales[c]));
    quantized_bias[c] = static_cast<int32_t>(std::clamp(rounded,
                                                        static_cast<double>(std::numeric_limits<int32_t>::min()),
                                                        static_cast<double>(std::numeric_limits<int32_t>::max())));
  }
  // Pack quantized int32 values into bytes
  quantized_bias_bytes.resize(num_channels * sizeof(int32_t));
  std::memcpy(quantized_bias_bytes.data(), quantized_bias.data(), quantized_bias_bytes.size());
  return Ort::Status();
}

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
                                 std::optional<int64_t> axis) {
  const size_t num_dims = bias_shape.size();
  const size_t num_elems = ShapeSizeCalc(bias_shape, 0, num_dims);

  // Step 1: Dequantize the bias tensor to float
  std::vector<float> float_bias_data(num_elems);
  RETURN_IF_ERROR(DequantizePerChannel(original_bias_data, bias_shape, current_scales, current_offsets,
                                       float_bias_data, data_type, axis));

  // Step 2: Calculate new quantization parameters
  size_t broadcast_dim = 1;
  if (axis.has_value()) {
    size_t axis_no_neg = *axis < 0 ? static_cast<size_t>(*axis) + num_dims : static_cast<size_t>(*axis);
    broadcast_dim = bias_shape[axis_no_neg];
  }

  // Resize output vectors
  new_scales.resize(broadcast_dim);
  new_offsets.resize(broadcast_dim);

  // Calculate per-channel bias scales: bias_scale[i] = weights_scale[i] * activation_scale
  for (size_t i = 0; i < broadcast_dim; ++i) {
    // Use the corresponding weight scale if available, otherwise use the first one
    float weight_scale = (i < weights_scales.size()) ? weights_scales[i] : weights_scales[0];
    new_scales[i] = weight_scale * activation_scale;
    new_offsets[i] = 0;
  }

  // Step 3: Quantize back with new parameters
  size_t expected_output_bytes = GetElementSizeByType(data_type) * num_elems;
  requantized_bias_data.resize(expected_output_bytes);

  RETURN_IF_ERROR(QuantizeData(float_bias_data, bias_shape, new_scales, new_offsets,
                               requantized_bias_data, data_type, axis));

  return Ort::Status();
}

Ort::Status ResolveExternalDataPath(const std::filesystem::path& model_directory,
                                    const std::filesystem::path& relative_data_path,
                                    std::filesystem::path& resolved_data_path) {
  RETURN_IF(relative_data_path.empty(), "External initializer location must not be empty.");
  RETURN_IF(relative_data_path.has_root_path(),
            "External initializer location must be relative to the model directory.");

  const std::filesystem::path normalized_relative_path = relative_data_path.lexically_normal();
  for (const auto& component : normalized_relative_path) {
    RETURN_IF(component == "..", "External initializer location must not leave the model directory.");
  }

  const std::filesystem::path effective_model_directory =
      model_directory.empty() ? std::filesystem::path{"."} : model_directory;

  std::error_code error_code;
  const std::filesystem::path canonical_model_directory =
      std::filesystem::weakly_canonical(effective_model_directory, error_code);
  RETURN_IF(error_code, ("Failed to resolve the model directory: " + error_code.message()).c_str());

  const std::filesystem::path candidate_path =
      std::filesystem::weakly_canonical(canonical_model_directory / normalized_relative_path, error_code);
  RETURN_IF(error_code, ("Failed to resolve the external initializer path: " + error_code.message()).c_str());

  const std::filesystem::path path_relative_to_model = candidate_path.lexically_relative(canonical_model_directory);
  RETURN_IF(path_relative_to_model.empty() || path_relative_to_model.has_root_path(),
            "External initializer location must remain inside the model directory.");
  for (const auto& component : path_relative_to_model) {
    RETURN_IF(component == "..", "External initializer location must remain inside the model directory.");
  }

  resolved_data_path = candidate_path;
  return Ort::Status();
}

Ort::Status ReadExternalData(const OrtApi& ort_api,
                             const OrtExternalInitializerInfo* initializer,
                             const std::filesystem::path& model_path,
                             std::vector<uint8_t>& unpacked_tensor) {
  const ORTCHAR_T* file_path = ort_api.ExternalInitializerInfo_GetFilePath(initializer);
  int64_t offset = ort_api.ExternalInitializerInfo_GetFileOffset(initializer);
  size_t byte_size = ort_api.ExternalInitializerInfo_GetByteSize(initializer);

  std::filesystem::path external_file_path;
  RETURN_IF_ERROR(ResolveExternalDataPath(model_path.parent_path(), file_path, external_file_path));

  unpacked_tensor.resize(byte_size);
  RETURN_IF_ERROR(ReadFileIntoBuffer(
      external_file_path.c_str(),
      offset,
      byte_size,
      gsl::make_span(reinterpret_cast<char*>(unpacked_tensor.data()), byte_size)));

  return Ort::Status();
}

Ort::Status UnpackInitializerData(const OrtApi& ort_api,
                                  const OrtValueInfo* initializer,
                                  const std::filesystem::path& model_path,
                                  std::vector<uint8_t>& unpacked_tensor,
                                  std::optional<size_t> expected_byte_size) {
  RETURN_IF(initializer == nullptr, "Initializer to unpack must not be null.");
  OrtExternalInitializerInfo* external_initializer = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_GetExternalInitializerInfo(initializer, &external_initializer));
  if (external_initializer) {
    const Ort::ExternalInitializerInfo external_info(external_initializer);
    RETURN_IF(expected_byte_size.has_value() && external_info.GetByteSize() != *expected_byte_size,
              "Initializer byte count does not match its declared shape and element type.");
    return ReadExternalData(ort_api, external_info, model_path, unpacked_tensor);
  }

  const OrtTypeInfo* type_info = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetValueInfoTypeInfo(initializer, &type_info));
  const OrtTensorTypeAndShapeInfo* tensor_type_and_shape_info = nullptr;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.CastTypeInfoToTensorInfo(type_info, &tensor_type_and_shape_info));
  RETURN_IF(tensor_type_and_shape_info == nullptr, "initializer is not a tensor.");
  ONNXTensorElementDataType onnx_data_type;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorElementType(tensor_type_and_shape_info, &onnx_data_type));

  switch (onnx_data_type) {
    CASE_UNPACK(FLOAT, float, float_data_size);
    CASE_UNPACK(DOUBLE, double, double_data_size);
    CASE_UNPACK(BOOL, bool, int32_data_size);
    CASE_UNPACK(INT8, int8_t, int32_data_size);
    CASE_UNPACK(INT16, int16_t, int32_data_size);
    CASE_UNPACK(INT32, int32_t, int32_data_size);
    CASE_UNPACK(INT64, int64_t, int64_data_size);
    CASE_UNPACK(UINT8, uint8_t, int32_data_size);
    CASE_UNPACK(UINT16, uint16_t, int32_data_size);
    CASE_UNPACK(UINT32, uint32_t, uint64_data_size);
    CASE_UNPACK(UINT64, uint64_t, uint64_data_size);
    CASE_UNPACK(FLOAT16, Ort::Float16_t, int32_data_size);
    CASE_UNPACK(BFLOAT16, Ort::BFloat16_t, int32_data_size);
#if !defined(DISABLE_FLOAT8_TYPES)
    // Refer to core/session/onnxruntime_cxx_api.h.
    CASE_UNPACK(FLOAT8E4M3FN, uint8_t, int32_data_size);
    CASE_UNPACK(FLOAT8E4M3FNUZ, uint8_t, int32_data_size);
    CASE_UNPACK(FLOAT8E5M2, uint8_t, int32_data_size);
    CASE_UNPACK(FLOAT8E5M2FNUZ, uint8_t, int32_data_size);
#endif
    CASE_UNPACK_INT4(INT4, Int4x2, int32_data_size);
    CASE_UNPACK_INT4(UINT4, UInt4x2, int32_data_size);
    CASE_UNPACK_INT2(INT2, Int2x4, int32_data_size);
    CASE_UNPACK_INT2(UINT2, UInt2x4, int32_data_size);
    default:
      return MAKE_EP_FAIL(("Unsupported type: " + std::to_string(onnx_data_type)).c_str());
  }
}

std::string PtrToString(const void* const ptr) {
  return (std::ostringstream() << ptr).str();
}

Ort::Status DequantizeInt32BiasToFp16(gsl::span<const uint8_t> raw_int32_bytes,
                                      gsl::span<const float> scales,
                                      std::vector<uint8_t>& fp16_bytes) {
  RETURN_IF_NOT(raw_int32_bytes.size() % sizeof(int32_t) == 0,
                "raw_int32_bytes size must be a multiple of sizeof(int32_t)");
  const size_t num_elems = raw_int32_bytes.size() / sizeof(int32_t);
  RETURN_IF_NOT(scales.empty() || scales.size() == 1 || scales.size() == num_elems,
                "scales must be empty (all 1.0f), per-tensor (size 1), or per-channel (size num_elems)");

  const bool is_per_channel = (scales.size() == num_elems);
  fp16_bytes.resize(num_elems * sizeof(uint16_t));

  const auto* i32_ptr = reinterpret_cast<const int32_t*>(raw_int32_bytes.data());
  auto* u16_ptr = reinterpret_cast<uint16_t*>(fp16_bytes.data());

  for (size_t i = 0; i < num_elems; ++i) {
    const float scale = scales.empty() ? 1.0f : (is_per_channel ? scales[i] : scales[0]);
    const float f = static_cast<float>(i32_ptr[i]) * scale;
    const Ort::Float16_t fp16_val(f);
    std::memcpy(&u16_ptr[i], &fp16_val.val, sizeof(uint16_t));
  }

  return Ort::Status();
}

// Dequantizes per-tensor or per-axis quantized data to float32 using `quant_param`'s scales, offsets and (for
// per-axis) the axis within `shape`.
static Ort::Status DequantizeToFloat(gsl::span<const uint8_t> quant_bytes,
                                     gsl::span<const uint32_t> shape,
                                     const QnnQuantParamsWrapper& quant_param,
                                     Qnn_DataType_t data_type,
                                     std::vector<float>& values) {
  std::vector<float> scales;
  std::vector<int32_t> offsets;
  int32_t axis = 0;
  RETURN_IF_ERROR(GetScalesAndOffsets(quant_param, scales, offsets, axis));

  values.resize(ShapeSizeCalc(shape, 0, shape.size()));
  const auto axis_opt = (scales.size() > 1) ? std::optional<int64_t>(axis) : std::nullopt;
  return DequantizePerChannel(quant_bytes, shape, scales, offsets, values, data_type, axis_opt);
}

Ort::Status DequantizeToFp16(gsl::span<const uint8_t> quant_bytes,
                             gsl::span<const uint32_t> shape,
                             const QnnQuantParamsWrapper& quant_param,
                             Qnn_DataType_t data_type,
                             std::vector<uint8_t>& fp16_bytes) {
  std::vector<float> values;
  RETURN_IF_ERROR(DequantizeToFloat(quant_bytes, shape, quant_param, data_type, values));

  fp16_bytes.resize(values.size() * sizeof(uint16_t));
  auto* fp16_ptr = reinterpret_cast<uint16_t*>(fp16_bytes.data());
  for (size_t i = 0; i < values.size(); ++i) {
    const Ort::Float16_t fp16_val(values[i]);
    std::memcpy(&fp16_ptr[i], &fp16_val.val, sizeof(uint16_t));
  }
  return Ort::Status();
}

static bool BiasNeedsRequantization(gsl::span<const float> current_scales,
                                    gsl::span<const int32_t> current_offsets,
                                    gsl::span<const float> weights_scales,
                                    float activation_scale) {
  for (size_t i = 0; i < current_scales.size(); ++i) {
    const float w = (i < weights_scales.size()) ? weights_scales[i] : weights_scales[0];
    if (current_offsets[i] != 0 || !CheckBiasScaleMatch(current_scales[i], w, activation_scale)) {
      return true;
    }
  }
  return false;
}

// Reads a constant initializer in real units: a quantized per-tensor or per-axis tensor is dequantized with its
// own scales and offsets, a float32 tensor is copied. Sets `is_supported` to false for anything else.
static Ort::Status ReadConstantAsFloat(QnnModelWrapper& qnn_model_wrapper,
                                       const TensorInfo& info,
                                       std::vector<float>& values,
                                       bool& is_supported) {
  is_supported = false;
  if (!info.is_initializer) {
    return Ort::Status();
  }

  const size_t num_elems = ShapeSizeCalc(info.shape, 0, info.shape.size());
  if (info.qnn_data_type == QNN_DATATYPE_FLOAT_32 && !info.quant_param.IsQuantized()) {
    std::vector<uint8_t> raw;
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(info.initializer_tensor, raw));
    RETURN_IF_NOT(raw.size() == num_elems * sizeof(float), "Unexpected float initializer size");
    values.resize(num_elems);
    std::memcpy(values.data(), raw.data(), raw.size());
    is_supported = true;
    return Ort::Status();
  }

  if (!(info.quant_param.IsPerTensor(/*include_bw*/ true) || info.quant_param.IsPerChannel())) {
    return Ort::Status();
  }
  std::vector<uint8_t> raw;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(info.initializer_tensor, raw));
  RETURN_IF_ERROR(DequantizeToFloat(raw, info.shape, info.quant_param, info.qnn_data_type, values));
  is_supported = true;
  return Ort::Status();
}

Ort::Status GetConstantMaxAbs(QnnModelWrapper& qnn_model_wrapper,
                              const OrtNodeUnitIODef& def,
                              float& max_abs,
                              bool& is_supported) {
  max_abs = 0.0f;
  TensorInfo info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(def, info));
  std::vector<float> values;
  RETURN_IF_ERROR(ReadConstantAsFloat(qnn_model_wrapper, info, values, is_supported));
  for (float v : values) {
    // NaN compares false, so map it to infinity to make callers treat it as out of range.
    max_abs = std::isnan(v) ? std::numeric_limits<float>::infinity() : std::max(max_abs, std::abs(v));
  }
  return Ort::Status();
}

Ort::Status BiasRequantizationSaturates(QnnModelWrapper& qnn_model_wrapper,
                                        const OrtNodeUnitIODef& bias_def,
                                        const QnnQuantParamsWrapper& weight_quant_param,
                                        float activation_scale,
                                        bool& saturates) {
  saturates = false;

  TensorInfo bias_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(bias_def, bias_info));
  // ProcessBiasForQuantizedOp handles an int32 bias (requantized) and a float32 bias (quantized). Both go through
  // ProcessBiasForQuantizedOp only as rank-1 initializers.
  const bool is_int32_bias = bias_info.qnn_data_type == QNN_DATATYPE_SFIXED_POINT_32;
  const bool is_float_bias = bias_info.qnn_data_type == QNN_DATATYPE_FLOAT_32 && !bias_info.quant_param.IsQuantized();
  if (!bias_info.is_initializer || bias_info.shape.size() != 1 || !(is_int32_bias || is_float_bias)) {
    return Ort::Status();
  }

  std::vector<float> weights_scales;
  RETURN_IF_ERROR(GetWeightQuantScales(weight_quant_param, weights_scales));
  if (weights_scales.empty()) {
    return Ort::Status();
  }

  if (is_int32_bias) {
    if (!(bias_info.quant_param.IsPerTensor(/*include_bw*/ true) || bias_info.quant_param.IsPerChannel())) {
      return Ort::Status();
    }
    std::vector<float> current_scales;
    std::vector<int32_t> current_offsets;
    int32_t bias_quant_axis = 0;
    RETURN_IF_ERROR(GetScalesAndOffsets(bias_info.quant_param, current_scales, current_offsets,
                                        bias_quant_axis));
    if (!BiasNeedsRequantization(current_scales, current_offsets, weights_scales, activation_scale)) {
      return Ort::Status();
    }
  }

  std::vector<float> float_bias;
  bool is_supported = false;
  RETURN_IF_ERROR(ReadConstantAsFloat(qnn_model_wrapper, bias_info, float_bias, is_supported));
  if (!is_supported) {
    return Ort::Status();
  }

  // Mirrors the rounding of the path that will run: RequantizeBiasTensor + QuantizeData use nearbyint for an int32
  // bias, QuantizeFloatBiasTensor uses round for a float bias. Both divide in double by a float32 scale product.
  for (size_t c = 0; c < float_bias.size(); ++c) {
    const float weight_scale = (c < weights_scales.size()) ? weights_scales[c] : weights_scales[0];
    const double new_scale = static_cast<double>(weight_scale * activation_scale);
    RETURN_IF_NOT(new_scale > 0.0, "Bias scale value is non-positive");
    const double ratio = static_cast<double>(float_bias[c]) / new_scale;
    const double quantized = is_int32_bias ? std::nearbyint(ratio) : std::round(ratio);
    if (quantized > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
        quantized < static_cast<double>(std::numeric_limits<int32_t>::min())) {
      saturates = true;
      break;
    }
  }
  return Ort::Status();
}

static Ort::Status RequantizeBiasIfNeeded(QnnModelWrapper& qnn_model_wrapper,
                                          const Ort::Logger& logger,
                                          const OrtNodeUnit& node_unit,
                                          const OrtNodeUnitIODef& bias_def,
                                          const TensorInfo& bias_info,
                                          gsl::span<const float> weights_scales,
                                          float activation_scale,
                                          std::vector<std::string>& input_names,
                                          bool& was_requantized) {
  was_requantized = false;
  int32_t bias_quant_axis = 0;
  std::vector<float> current_scales;
  std::vector<int32_t> current_offsets;
  RETURN_IF_ERROR(GetScalesAndOffsets(bias_info.quant_param, current_scales,
                                      current_offsets, bias_quant_axis));

  const size_t num_channels = current_scales.size();
  if (!BiasNeedsRequantization(current_scales, current_offsets, weights_scales, activation_scale)) {
    return Ort::Status();  // Scales already match; caller processes bias normally.
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Requantizing bias " + bias_def.name).c_str());

  std::vector<uint8_t> original_bias_data;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(bias_info.initializer_tensor, original_bias_data));

  std::vector<uint8_t> new_bias_data;
  std::vector<float> new_scales;
  std::vector<int32_t> new_offsets;
  const auto axis_opt = (num_channels > 1) ? std::optional<int64_t>(bias_quant_axis) : std::nullopt;
  RETURN_IF_ERROR(RequantizeBiasTensor(
      original_bias_data, bias_info.shape, current_scales, current_offsets,
      weights_scales, activation_scale, bias_info.qnn_data_type,
      new_bias_data, new_scales, new_offsets, axis_opt));

  // Widening activation can saturate bias. Channel slicing requires an outermost channel axis.
  if (!axis_opt.has_value() || axis_opt.value() == 0) {
    const size_t num_elems = ShapeSizeCalc(bias_info.shape, 0, bias_info.shape.size());
    if (num_elems > 0) {
      std::vector<float> original_float(num_elems);
      RETURN_IF_ERROR(DequantizePerChannel(original_bias_data, bias_info.shape, current_scales,
                                           current_offsets, original_float, bias_info.qnn_data_type,
                                           axis_opt));
      std::vector<float> requantized_float(num_elems);
      RETURN_IF_ERROR(DequantizePerChannel(new_bias_data, bias_info.shape, new_scales, new_offsets,
                                           requantized_float, bias_info.qnn_data_type, axis_opt));

      const size_t new_num_channels = new_scales.size();
      const size_t channel_size = new_num_channels > 0 ? num_elems / new_num_channels : num_elems;
      size_t clipped = 0;
      for (size_t i = 0; i < num_elems; ++i) {
        const size_t channel = (new_num_channels <= 1 || channel_size == 0) ? 0 : i / channel_size;
        const float scale = new_scales[std::min(channel, new_num_channels - 1)];
        if (std::abs(requantized_float[i] - original_float[i]) > 0.5f * scale) {
          ++clipped;
        }
      }
      if (clipped > 0) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                    ("Requantized bias " + bias_def.name + " clipped " + std::to_string(clipped) +
                     " of " + std::to_string(num_elems) +
                     " elements: the target scale cannot represent the bias range.")
                        .c_str());
      }
    }
  }

  QnnQuantParamsWrapper new_quant_params = (new_scales.size() == 1)
                                               ? QnnQuantParamsWrapper::PerTensor(new_scales[0], new_offsets[0])
                                               : QnnQuantParamsWrapper::PerChannel(new_scales, new_offsets, bias_quant_axis);

  const std::string rq_bias_name = NodeUnitBaseName(node_unit) + "_bias_rq";
  RETURN_IF_ERROR(qnn_model_wrapper.AddStaticBiasTensor(rq_bias_name, bias_info.shape, bias_info.qnn_data_type,
                                                        std::move(new_quant_params), std::move(new_bias_data), input_names));
  was_requantized = true;
  return Ort::Status();
}

static Ort::Status QuantizeFloatBias(QnnModelWrapper& qnn_model_wrapper,
                                     const Ort::Logger& logger,
                                     const OrtNodeUnit& node_unit,
                                     const OrtNodeUnitIODef& bias_def,
                                     const TensorInfo& bias_info,
                                     gsl::span<const float> weights_scales,
                                     float activation_scale,
                                     std::vector<std::string>& input_names) {
  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
              ("Quantizing float bias " + bias_def.name + " using activation_scale * weight_scale[c]").c_str());
  std::vector<uint8_t> original_bias_data;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(bias_info.initializer_tensor, original_bias_data));
  const size_t num_channels = bias_info.shape[0];
  RETURN_IF_NOT(original_bias_data.size() == num_channels * sizeof(float),
                "Unexpected bias data size for float bias quantization");
  std::vector<uint8_t> new_bias_data;
  std::vector<float> new_scales;
  std::vector<int32_t> new_offsets;
  RETURN_IF_ERROR(QuantizeFloatBiasTensor(
      gsl::make_span<const float>(reinterpret_cast<const float*>(original_bias_data.data()), num_channels),
      weights_scales, activation_scale, new_bias_data, new_scales, new_offsets));

  constexpr int32_t bias_quant_axis = 0;
  QnnQuantParamsWrapper new_quant_params = (new_scales.size() == 1)
                                               ? QnnQuantParamsWrapper::PerTensor(new_scales[0], new_offsets[0])
                                               : QnnQuantParamsWrapper::PerChannel(new_scales, new_offsets, bias_quant_axis);

  const std::string q_bias_name = NodeUnitBaseName(node_unit) + "_bias_q";
  return qnn_model_wrapper.AddStaticBiasTensor(q_bias_name, bias_info.shape, QNN_DATATYPE_SFIXED_POINT_32,
                                               std::move(new_quant_params), std::move(new_bias_data), input_names);
}

Ort::Status ProcessBiasForQuantizedOp(QnnModelWrapper& qnn_model_wrapper,
                                      const Ort::Logger& logger,
                                      const OrtNodeUnit& node_unit,
                                      const OrtNodeUnitIODef& bias_def,
                                      const QnnQuantParamsWrapper& act_quant_param,
                                      const QnnQuantParamsWrapper& weight_quant_param,
                                      std::vector<std::string>& input_names,
                                      bool& was_handled) {
  was_handled = false;

  TensorInfo bias_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(bias_def, bias_info));
  std::string bias_name = NodeUnitBaseName(node_unit) + "_bias";

  if (!bias_info.is_initializer) {
    return Ort::Status();  // Non-initializer: caller handles normally.
  }

  if (!act_quant_param.IsQuantized() || !weight_quant_param.IsQuantized()) {
    return Ort::Status();  // Not quantized: caller handles normally.
  }

  // Collapse bias [1, N] → [N]: Gemm might have bias as [1], [N] or [1, N];
  // QNN Conv2D require rank-1 bias [1] or [N].
  if (bias_info.shape.size() == 2 && bias_info.shape[0] == 1) {
    bias_info.shape = {bias_info.shape[1]};
    bias_name = NodeUnitBaseName(node_unit) + "_bias_1d";
    // If Gemm bias is per channel quantized and it was collapsed from [1, N] to [N],
    // Change the quantization axis from 1 to 0
    if (bias_info.quant_param.IsQuantized()) {
      std::vector<float> scales;
      std::vector<int32_t> offsets;
      int32_t quant_axis = 0;
      RETURN_IF_ERROR(GetScalesAndOffsets(bias_info.quant_param, scales, offsets, quant_axis));
      if (quant_axis != 0) {
        bias_info.quant_param = (scales.size() == 1)
                                    ? QnnQuantParamsWrapper::PerTensor(scales[0], offsets[0])
                                    : QnnQuantParamsWrapper::PerChannel(scales, offsets, /*axis=*/0);
      }
    }
  }
  RETURN_IF_NOT(act_quant_param.IsPerTensor(/*include_bw*/ true),
                "Activation must be per-tensor quantized for quantized-domain bias processing");
  float activation_scale = 0.0f;
  int32_t unused_activation_offset = 0;
  RETURN_IF_ERROR(act_quant_param.GetPerTensorScaleOffset(activation_scale, unused_activation_offset));

  std::vector<float> weights_scales;
  RETURN_IF_ERROR(GetWeightQuantScales(weight_quant_param, weights_scales));
  RETURN_IF(weights_scales.empty(), "No weight scales found for bias quantization");

  if (bias_info.quant_param.IsQuantized()) {
    bool was_requantized = false;
    RETURN_IF_ERROR(RequantizeBiasIfNeeded(qnn_model_wrapper, logger, node_unit, bias_def, bias_info,
                                           weights_scales, activation_scale, input_names,
                                           was_requantized));
    if (!was_requantized) {
      // Scales already match, register the bias as is.
      std::vector<uint8_t> bias_data;
      RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(bias_info.initializer_tensor, bias_data));
      RETURN_IF_ERROR(qnn_model_wrapper.AddStaticBiasTensor(bias_name, bias_info.shape, bias_info.qnn_data_type,
                                                            bias_info.quant_param.Copy(), std::move(bias_data), input_names));
    }
    was_handled = true;
    return Ort::Status();
  } else {
    // Float bias: quantize using activation_scale * weight_scale[c].
    RETURN_IF_ERROR(QuantizeFloatBias(qnn_model_wrapper, logger, node_unit, bias_def, bias_info,
                                      weights_scales, activation_scale, input_names));
    was_handled = true;
    return Ort::Status();
  }
}

}  // namespace utils
}  // namespace qnn
}  // namespace onnxruntime
