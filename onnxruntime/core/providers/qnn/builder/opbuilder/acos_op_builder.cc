// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr size_t kMaxRank = 4;  // HTP Atan, SquareRoot and Asin support rank <= 4 only.
constexpr size_t kLutSize = 256;

enum class AcosPath {
  kFloat,    // FP32 / FP16: 2 * atan(sqrt((1 - x) / (1 + x)))
  kLut8Bit,  // u8 / s8 per-tensor QDQ: Cast + Gather over a static table
  kAsin16,   // u16 per-tensor QDQ: pi/2 - asin(x)
};

// Selects the lowering path from the QNN data type of the input. Returns false if not supported.
bool SelectPath(Qnn_DataType_t qnn_data_type, AcosPath& path) {
  switch (qnn_data_type) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_FLOAT_16:
      path = AcosPath::kFloat;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
      path = AcosPath::kLut8Bit;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_16:
      path = AcosPath::kAsin16;
      return true;
    default:
      return false;
  }
}

// Builds the raw bytes of a single float-typed scalar (FP32 or FP16).
Ort::Status MakeFloatScalarBytes(Qnn_DataType_t qnn_data_type, float value, std::vector<uint8_t>& bytes) {
  if (qnn_data_type == QNN_DATATYPE_FLOAT_16) {
    Ort::Float16_t half(value);
    bytes.resize(sizeof(Ort::Float16_t));
    std::memcpy(bytes.data(), &half.val, sizeof(Ort::Float16_t));
    return Ort::Status();
  }
  RETURN_IF_NOT(qnn_data_type == QNN_DATATYPE_FLOAT_32, "Acos: unexpected float data type.");
  bytes.resize(sizeof(float));
  std::memcpy(bytes.data(), &value, sizeof(float));
  return Ort::Status();
}

// Quantizes `value` into the range of a fixed-point type. QNN encoding: real = scale * (q + offset).
// Round-half-to-even (default FP environment), then clamp. NaN maps to the zero-point.
int32_t QuantizeClamped(double value, float scale, int32_t offset, int32_t q_min, int32_t q_max) {
  if (std::isnan(value)) {
    return std::clamp(-offset, q_min, q_max);
  }
  const double q = std::nearbyint(value / static_cast<double>(scale)) - static_cast<double>(offset);
  return static_cast<int32_t>(std::clamp(q, static_cast<double>(q_min), static_cast<double>(q_max)));
}

class AcosOpBuilder : public BaseOpBuilder {
 public:
  AcosOpBuilder() : BaseOpBuilder("AcosOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(AcosOpBuilder);

  Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger) const override final ORT_MUST_USE_RESULT;

 protected:
  Ort::Status ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          std::vector<std::string>&& input_names,
                                          const Ort::Logger& logger,
                                          bool do_op_validation) const override ORT_MUST_USE_RESULT;

 private:
  Ort::Status ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                           const std::string& input_name, const TensorInfo& input_info,
                           TensorInfo& output_info, bool do_op_validation) const ORT_MUST_USE_RESULT;
  Ort::Status ProcessLut8Bit(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                             const std::string& input_name, const TensorInfo& input_info,
                             TensorInfo& output_info, bool do_op_validation) const ORT_MUST_USE_RESULT;
  Ort::Status ProcessAsin16(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                            const std::string& input_name, const TensorInfo& input_info,
                            TensorInfo& output_info, bool do_op_validation) const ORT_MUST_USE_RESULT;

  static Ort::Status AddStaticTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& name,
                                     Qnn_DataType_t data_type, QnnQuantParamsWrapper&& quant_params,
                                     std::vector<uint32_t>&& shape, std::vector<uint8_t>&& data) ORT_MUST_USE_RESULT;
  static Ort::Status AddNativeTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& name,
                                     Qnn_DataType_t data_type, QnnQuantParamsWrapper&& quant_params,
                                     std::vector<uint32_t>&& shape) ORT_MUST_USE_RESULT;
  static Ort::Status AddOutputTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& output_name,
                                     TensorInfo& output_info) ORT_MUST_USE_RESULT;
};

Ort::Status AcosOpBuilder::AddStaticTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& name,
                                           Qnn_DataType_t data_type, QnnQuantParamsWrapper&& quant_params,
                                           std::vector<uint32_t>&& shape, std::vector<uint8_t>&& data) {
  QnnTensorWrapper wrapper(name, QNN_TENSOR_TYPE_STATIC, data_type, std::move(quant_params),
                           std::move(shape), std::move(data));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(wrapper)), "Acos: failed to add static tensor.");
  return Ort::Status();
}

Ort::Status AcosOpBuilder::AddNativeTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& name,
                                           Qnn_DataType_t data_type, QnnQuantParamsWrapper&& quant_params,
                                           std::vector<uint32_t>&& shape) {
  QnnTensorWrapper wrapper(name, QNN_TENSOR_TYPE_NATIVE, data_type, std::move(quant_params), std::move(shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(wrapper)), "Acos: failed to add native tensor.");
  return Ort::Status();
}

Ort::Status AcosOpBuilder::AddOutputTensor(QnnModelWrapper& qnn_model_wrapper, const std::string& output_name,
                                           TensorInfo& output_info) {
  const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(output_name);
  const Qnn_TensorType_t tensor_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
  QnnTensorWrapper wrapper(output_name, tensor_type, output_info.qnn_data_type, output_info.quant_param.Copy(),
                           std::vector<uint32_t>(output_info.shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(wrapper)), "Acos: failed to add output tensor.");
  return Ort::Status();
}

Ort::Status AcosOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger) const {
  ORT_UNUSED_PARAMETER(logger);

  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "Acos operator must have exactly 1 input.");
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "Acos operator must have exactly 1 output.");

  // Only HTP is claimed; ElementWiseAtan / SquareRoot / Gather support on other backends is unverified.
  RETURN_IF_NOT(qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP,
                "Acos is only supported on the HTP backend.");

  std::vector<uint32_t> shape;
  RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputs[0].shape, shape), "Acos: cannot get input shape.");
  RETURN_IF_NOT(shape.size() <= kMaxRank, "Acos: rank > 4 is not supported.");

  // Per-channel quantization on input or output is not supported.
  for (const auto* io_def : {&inputs[0], &outputs[0]}) {
    bool is_per_channel = false;
    int64_t axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(*io_def, is_per_channel, axis));
    RETURN_IF(is_per_channel, "Acos: per-channel quantization is not supported.");
  }

  // GetTensorInfo fails for non-constant (dynamic) scale / zero-point.
  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_info));

  AcosPath path = AcosPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Acos: unsupported input data type.");
  RETURN_IF_NOT(input_info.qnn_data_type == output_info.qnn_data_type,
                "Acos: input and output data types must match.");

  if (path != AcosPath::kFloat) {
    RETURN_IF_NOT(input_info.quant_param.IsPerTensor() && output_info.quant_param.IsPerTensor(),
                  "Acos: quantized path requires per-tensor encodings with constant scale and zero-point.");
  } else {
    RETURN_IF(input_info.quant_param.IsQuantized() || output_info.quant_param.IsQuantized(),
              "Acos: float path requires unquantized tensors.");
  }

  return Ort::Status();
}

// acos(x) = 2 * atan(sqrt((1 - x) / (1 + x)))
Ort::Status AcosOpBuilder::ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                                        const std::string& input_name, const TensorInfo& input_info,
                                        TensorInfo& output_info, bool do_op_validation) const {
  const Qnn_DataType_t dtype = input_info.qnn_data_type;

  std::vector<uint8_t> one_bytes;
  RETURN_IF_ERROR(MakeFloatScalarBytes(dtype, 1.0f, one_bytes));
  std::vector<uint8_t> two_bytes;
  RETURN_IF_ERROR(MakeFloatScalarBytes(dtype, 2.0f, two_bytes));

  const std::string one_name = utils::UniqueNameGenerator().New(node_unit, "_one");
  const std::string two_name = utils::UniqueNameGenerator().New(node_unit, "_two");
  RETURN_IF_ERROR(AddStaticTensor(qnn_model_wrapper, one_name, dtype, QnnQuantParamsWrapper(),
                                  std::vector<uint32_t>{1}, std::move(one_bytes)));
  RETURN_IF_ERROR(AddStaticTensor(qnn_model_wrapper, two_name, dtype, QnnQuantParamsWrapper(),
                                  std::vector<uint32_t>{1}, std::move(two_bytes)));

  const std::string one_minus_x = utils::UniqueNameGenerator().New(node_unit, "_one_minus_x");
  const std::string one_plus_x = utils::UniqueNameGenerator().New(node_unit, "_one_plus_x");
  const std::string ratio = utils::UniqueNameGenerator().New(node_unit, "_ratio");
  const std::string sqrt_out = utils::UniqueNameGenerator().New(node_unit, "_sqrt");
  const std::string atan_out = utils::UniqueNameGenerator().New(node_unit, "_atan");
  for (const std::string* name : {&one_minus_x, &one_plus_x, &ratio, &sqrt_out, &atan_out}) {
    RETURN_IF_ERROR(AddNativeTensor(qnn_model_wrapper, *name, dtype, QnnQuantParamsWrapper(),
                                    std::vector<uint32_t>(input_info.shape)));
  }

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  auto add_node = [&](const char* suffix, const char* qnn_op, std::vector<std::string>&& in,
                      const std::string& out) -> Ort::Status {
    std::vector<std::string> param_names;
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, suffix),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, qnn_op, std::move(in), {out},
                                                  std::move(param_names), do_op_validation),
                  "Acos: failed to create QNN node.");
    return Ort::Status();
  };

  RETURN_IF_ERROR(add_node("_Sub", QNN_OP_ELEMENT_WISE_SUBTRACT, {one_name, input_name}, one_minus_x));
  RETURN_IF_ERROR(add_node("_Add", QNN_OP_ELEMENT_WISE_ADD, {input_name, one_name}, one_plus_x));
  RETURN_IF_ERROR(add_node("_Div", QNN_OP_ELEMENT_WISE_DIVIDE, {one_minus_x, one_plus_x}, ratio));
  RETURN_IF_ERROR(add_node("_Sqrt", QNN_OP_ELEMENT_WISE_SQUARE_ROOT, {ratio}, sqrt_out));
  RETURN_IF_ERROR(add_node("_Atan", QNN_OP_ELEMENT_WISE_ATAN, {sqrt_out}, atan_out));
  RETURN_IF_ERROR(add_node("_Mul", QNN_OP_ELEMENT_WISE_MULTIPLY, {atan_out, two_name}, output_name));
  return Ort::Status();
}

// 8-bit LUT: Cast(input -> INT_32) -> [s8: Add 128] -> Gather(static 256-entry table, indices).
Ort::Status AcosOpBuilder::ProcessLut8Bit(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                                          const std::string& input_name, const TensorInfo& input_info,
                                          TensorInfo& output_info, bool do_op_validation) const {
  const bool is_signed = input_info.qnn_data_type == QNN_DATATYPE_SFIXED_POINT_8;

  float in_scale = 0.0f;
  int32_t in_offset = 0;
  RETURN_IF_ERROR(input_info.quant_param.GetPerTensorScaleOffset(in_scale, in_offset));
  float out_scale = 0.0f;
  int32_t out_offset = 0;
  RETURN_IF_ERROR(output_info.quant_param.GetPerTensorScaleOffset(out_scale, out_offset));
  RETURN_IF_NOT(out_scale > 0.0f && in_scale > 0.0f, "Acos: quantization scales must be positive.");

  const int32_t q_min = is_signed ? -128 : 0;
  const int32_t q_max = is_signed ? 127 : 255;
  const int32_t index_bias = is_signed ? 128 : 0;

  // T[k] = quantize(acos(dequantize(code = k - index_bias))), built in FP64.
  // Out-of-domain (|x| > 1) entries are NaN and quantize to the zero-point (see QuantizeClamped).
  // TODO: confirm against ORT CPU EP output for DQ -> Acos -> Q on device.
  std::vector<uint8_t> table_bytes(kLutSize);
  for (size_t k = 0; k < kLutSize; ++k) {
    const int32_t code = static_cast<int32_t>(k) - index_bias;
    // Dequantize in float, as the DequantizeLinear kernel does: in double, scale * 255 can land a few ULP above 1.0
    // for a [-1, 0] range, turning the endpoint acos(-1) = pi into NaN.
    const float x = in_scale * static_cast<float>(code + in_offset);
    const double y = std::acos(static_cast<double>(x));  // NaN when |x| > 1
    const int32_t q = QuantizeClamped(y, out_scale, out_offset, q_min, q_max);
    table_bytes[k] = is_signed ? static_cast<uint8_t>(static_cast<int8_t>(q)) : static_cast<uint8_t>(q);
  }

  const std::string table_name = utils::UniqueNameGenerator().New(node_unit, "_lut");
  RETURN_IF_ERROR(AddStaticTensor(qnn_model_wrapper, table_name, output_info.qnn_data_type,
                                  output_info.quant_param.Copy(),
                                  std::vector<uint32_t>{static_cast<uint32_t>(kLutSize)}, std::move(table_bytes)));

  // Cast the raw quantized codes to INT_32. Assumes HTP Cast returns the raw code (to be verified on device).
  std::string indices_name = utils::UniqueNameGenerator().New(node_unit, "_idx_cast");
  RETURN_IF_ERROR(qnn_model_wrapper.AddCastNode(utils::UniqueNameGenerator().New(node_unit, "_Cast"),
                                                input_name, indices_name, QNN_TENSOR_TYPE_NATIVE,
                                                QNN_DATATYPE_INT_32, QnnQuantParamsWrapper(),
                                                std::vector<uint32_t>(input_info.shape), do_op_validation));

  if (is_signed) {
    const std::string bias_name = utils::UniqueNameGenerator().New(node_unit, "_idx_bias");
    std::vector<uint8_t> bias_bytes(sizeof(int32_t));
    const int32_t bias = index_bias;
    std::memcpy(bias_bytes.data(), &bias, sizeof(int32_t));
    RETURN_IF_ERROR(AddStaticTensor(qnn_model_wrapper, bias_name, QNN_DATATYPE_INT_32, QnnQuantParamsWrapper(),
                                    std::vector<uint32_t>{1}, std::move(bias_bytes)));

    const std::string shifted_name = utils::UniqueNameGenerator().New(node_unit, "_idx_shifted");
    RETURN_IF_ERROR(AddNativeTensor(qnn_model_wrapper, shifted_name, QNN_DATATYPE_INT_32, QnnQuantParamsWrapper(),
                                    std::vector<uint32_t>(input_info.shape)));
    std::vector<std::string> add_params;
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, "_IdxAdd"),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_ADD,
                                                  {indices_name, bias_name}, {shifted_name},
                                                  std::move(add_params), do_op_validation),
                  "Acos: failed to create index-shift Add node.");
    indices_name = shifted_name;
  }

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  std::vector<std::string> gather_params;
  RETURN_IF_ERROR(AddQnnScalar<int32_t>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(), 0,
                                        QNN_OP_GATHER_PARAM_AXIS, gather_params));
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, "_Gather"),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_GATHER,
                                                {table_name, indices_name}, {output_name},
                                                std::move(gather_params), do_op_validation),
                "Acos: failed to create Gather node.");
  return Ort::Status();
}

// A16: acos(x) = pi/2 - asin(x). asin output uses a fixed analytic encoding over [-pi/2, pi/2].
Ort::Status AcosOpBuilder::ProcessAsin16(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                                         const std::string& input_name, const TensorInfo& input_info,
                                         TensorInfo& output_info, bool do_op_validation) const {
  constexpr Qnn_DataType_t kDtype = QNN_DATATYPE_UFIXED_POINT_16;
  constexpr int32_t kQMax = std::numeric_limits<uint16_t>::max();

  // Intermediate asin output: scale = pi / 65535, zero-point 32768 (QNN offset = -32768).
  const std::string asin_out = utils::UniqueNameGenerator().New(node_unit, "_asin");
  RETURN_IF_ERROR(AddNativeTensor(qnn_model_wrapper, asin_out, kDtype,
                                  QnnQuantParamsWrapper::PerTensor(static_cast<float>(kPi / kQMax), -32768),
                                  std::vector<uint32_t>(input_info.shape)));

  // Static pi/2 constant: scale = (pi/2) / 65535, zero-point 0, so code 65535 encodes pi/2.
  const std::string half_pi_name = utils::UniqueNameGenerator().New(node_unit, "_half_pi");
  const float half_pi_scale = static_cast<float>((kPi / 2.0) / kQMax);
  const int32_t half_pi_q = QuantizeClamped(kPi / 2.0, half_pi_scale, 0, 0, kQMax);
  std::vector<uint8_t> half_pi_bytes(sizeof(uint16_t));
  const uint16_t half_pi_u16 = static_cast<uint16_t>(half_pi_q);
  std::memcpy(half_pi_bytes.data(), &half_pi_u16, sizeof(uint16_t));
  RETURN_IF_ERROR(AddStaticTensor(qnn_model_wrapper, half_pi_name, kDtype,
                                  QnnQuantParamsWrapper::PerTensor(half_pi_scale, 0),
                                  std::vector<uint32_t>{1}, std::move(half_pi_bytes)));

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  std::vector<std::string> asin_params;
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, "_Asin"),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_ASIN,
                                                {input_name}, {asin_out}, std::move(asin_params),
                                                do_op_validation),
                "Acos: failed to create Asin node.");

  std::vector<std::string> sub_params;
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, "_Sub"),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_SUBTRACT,
                                                {half_pi_name, asin_out}, {output_name}, std::move(sub_params),
                                                do_op_validation),
                "Acos: failed to create Subtract node.");
  return Ort::Status();
}

Ort::Status AcosOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                       const OrtNodeUnit& node_unit,
                                                       std::vector<std::string>&& input_names,
                                                       const Ort::Logger& logger,
                                                       bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

  AcosPath path = AcosPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Acos: unsupported input data type.");

  switch (path) {
    case AcosPath::kFloat:
      return ProcessFloat(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info, do_op_validation);
    case AcosPath::kLut8Bit:
      return ProcessLut8Bit(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
                            do_op_validation);
    case AcosPath::kAsin16:
      return ProcessAsin16(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
                           do_op_validation);
  }
  return MAKE_EP_FAIL("Acos: unreachable path selection.");
}

}  // namespace

void CreateAcosOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<AcosOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
