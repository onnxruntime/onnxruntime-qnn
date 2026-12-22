// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/opbuilder/unary_lut_lowering.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

namespace {

constexpr size_t kMaxRank = 4;

// abs(x) below this uses the series; the log form loses precision near 0 in FP16. The same value scales the log branch.
constexpr float kSeriesThreshold = 0.5f;

enum class AtanhPath {
  kFloat,    // FP32 / FP16: series for abs(x) < 0.5, 0.5 * ln((1 + x) / (1 - x)) otherwise
  kLut8Bit,  // u8 / s8 per-tensor QDQ: Cast + Gather over a static table
};

// Selects the lowering path from the QNN data type of the input. Returns false if not supported.
bool SelectPath(Qnn_DataType_t qnn_data_type, AtanhPath& path) {
  switch (qnn_data_type) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_FLOAT_16:
      path = AtanhPath::kFloat;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
      path = AtanhPath::kLut8Bit;
      return true;
    default:
      return false;
  }
}

class AtanhOpBuilder : public BaseOpBuilder {
 public:
  AtanhOpBuilder() : BaseOpBuilder("AtanhOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(AtanhOpBuilder);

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
                           const TensorInfo& output_info, bool do_op_validation) const ORT_MUST_USE_RESULT;
};

Ort::Status AtanhOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          const Ort::Logger& logger) const {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "Atanh operator must have exactly 1 input.");
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "Atanh operator must have exactly 1 output.");

  // Only HTP is supported; other backends are rejected and fall back to CPU.
  RETURN_IF_NOT(qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP,
                "Atanh is only supported on the HTP backend.");

  std::vector<uint32_t> shape;
  RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputs[0].shape, shape), "Atanh: cannot get input shape.");
  RETURN_IF_NOT(shape.size() <= kMaxRank, "Atanh: rank > 4 is not supported.");

  // Per-channel quantization on input or output is not supported.
  for (const auto* io_def : {&inputs[0], &outputs[0]}) {
    bool is_per_channel = false;
    int64_t axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(*io_def, is_per_channel, axis));
    RETURN_IF(is_per_channel, "Atanh: per-channel quantization is not supported.");
  }

  // GetTensorInfo fails for non-constant (dynamic) scale / zero-point.
  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_info));

  AtanhPath path = AtanhPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Atanh: unsupported input data type.");
  RETURN_IF_NOT(input_info.qnn_data_type == output_info.qnn_data_type,
                "Atanh: input and output data types must match.");

  if (path == AtanhPath::kLut8Bit) {
    RETURN_IF_NOT(input_info.quant_param.IsPerTensor() && output_info.quant_param.IsPerTensor(),
                  "Atanh: quantized path requires per-tensor encodings with constant scale and zero-point.");
  } else {
    RETURN_IF(input_info.quant_param.IsQuantized() || output_info.quant_param.IsQuantized(),
              "Atanh: float path requires unquantized tensors.");
  }

  // The metadata checks above cannot see backend capability gaps. Run the full lowering through backend validation so
  // that an emitted node the backend rejects leaves Atanh on CPU instead of failing later in ComposeGraph.
  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

// atanh is odd and defined on (-1, 1). Two branches joined by Select:
//   abs(x) <  0.5 : x * (1 + x^2 * (1/3 + x^2 * (1/5 + x^2 * 1/7)))   (series; the log form cancels near 0)
//   abs(x) >= 0.5 : 0.5 * ln((1 + x) / (1 - x))                       (odd, so no sign handling)
// Every in-domain intermediate is at most about 4094 (the ratio at the largest FP16 input below 1). Outside the domain the
// series can overflow, but only in the branch Select discards, and Select does not multiply.
Ort::Status AtanhOpBuilder::ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                                         const std::string& input_name, const TensorInfo& input_info,
                                         const TensorInfo& output_info, bool do_op_validation) const {
  const Qnn_DataType_t dtype = input_info.qnn_data_type;
  const std::string base = utils::NodeUnitBaseName(node_unit);

  auto add_const = [&](const std::string& name, float value) -> Ort::Status {
    std::vector<uint8_t> bytes;
    RETURN_IF_ERROR(unary_lowering::MakeFloatScalarBytes(dtype, value, bytes));
    return unary_lowering::AddStaticTensor(qnn_model_wrapper, name, dtype, QnnQuantParamsWrapper(),
                                           std::vector<uint32_t>{1}, std::move(bytes));
  };
  auto add_native = [&](const std::string& name, Qnn_DataType_t type) -> Ort::Status {
    return unary_lowering::AddNativeTensor(qnn_model_wrapper, name, type, QnnQuantParamsWrapper(),
                                           std::vector<uint32_t>(input_info.shape));
  };
  auto add_node = [&](const char* suffix, const char* qnn_op, std::vector<std::string>&& in,
                      const std::string& out) -> Ort::Status {
    std::vector<std::string> param_names;
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, suffix),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, qnn_op, std::move(in), {out},
                                                  std::move(param_names), do_op_validation),
                  "Atanh: failed to create QNN node.");
    return Ort::Status();
  };

  const std::string one = base + "_one";
  const std::string half = base + "_half";
  const std::string c_third = base + "_c_1_3";
  const std::string c_fifth = base + "_c_1_5";
  const std::string c_seventh = base + "_c_1_7";
  RETURN_IF_ERROR(add_const(one, 1.0f));
  RETURN_IF_ERROR(add_const(half, kSeriesThreshold));
  RETURN_IF_ERROR(add_const(c_third, 1.0f / 3.0f));
  RETURN_IF_ERROR(add_const(c_fifth, 1.0f / 5.0f));
  RETURN_IF_ERROR(add_const(c_seventh, 1.0f / 7.0f));

  const std::string x2 = base + "_x2";
  const std::string s1 = base + "_s1";
  const std::string s2 = base + "_s2";
  const std::string s3 = base + "_s3";
  const std::string s4 = base + "_s4";
  const std::string s5 = base + "_s5";
  const std::string s6 = base + "_s6";
  const std::string series = base + "_series";
  const std::string abs_x = base + "_abs";
  const std::string num = base + "_num";
  const std::string den = base + "_den";
  const std::string ratio = base + "_ratio";
  const std::string log_ratio = base + "_log_ratio";
  const std::string log_half = base + "_log_half";
  for (const std::string* name : {&x2, &s1, &s2, &s3, &s4, &s5, &s6, &series, &abs_x, &num, &den, &ratio, &log_ratio,
                                  &log_half}) {
    RETURN_IF_ERROR(add_native(*name, dtype));
  }

  const std::string is_small = base + "_is_small";
  RETURN_IF_ERROR(add_native(is_small, QNN_DATATYPE_BOOL_8));

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(unary_lowering::AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  // Series by Horner: x * (1 + x2 * (1/3 + x2 * (1/5 + x2 * 1/7)))
  RETURN_IF_ERROR(add_node("_X2", QNN_OP_ELEMENT_WISE_MULTIPLY, {input_name, input_name}, x2));
  RETURN_IF_ERROR(add_node("_S1", QNN_OP_ELEMENT_WISE_MULTIPLY, {x2, c_seventh}, s1));
  RETURN_IF_ERROR(add_node("_S2", QNN_OP_ELEMENT_WISE_ADD, {s1, c_fifth}, s2));
  RETURN_IF_ERROR(add_node("_S3", QNN_OP_ELEMENT_WISE_MULTIPLY, {x2, s2}, s3));
  RETURN_IF_ERROR(add_node("_S4", QNN_OP_ELEMENT_WISE_ADD, {s3, c_third}, s4));
  RETURN_IF_ERROR(add_node("_S5", QNN_OP_ELEMENT_WISE_MULTIPLY, {x2, s4}, s5));
  RETURN_IF_ERROR(add_node("_S6", QNN_OP_ELEMENT_WISE_ADD, {s5, one}, s6));
  RETURN_IF_ERROR(add_node("_Series", QNN_OP_ELEMENT_WISE_MULTIPLY, {input_name, s6}, series));

  // Log form: 0.5 * ln((1 + x) / (1 - x)).
  RETURN_IF_ERROR(add_node("_Num", QNN_OP_ELEMENT_WISE_ADD, {input_name, one}, num));
  RETURN_IF_ERROR(add_node("_Den", QNN_OP_ELEMENT_WISE_SUBTRACT, {one, input_name}, den));
  RETURN_IF_ERROR(add_node("_Ratio", QNN_OP_ELEMENT_WISE_DIVIDE, {num, den}, ratio));
  RETURN_IF_ERROR(add_node("_LogRatio", QNN_OP_ELEMENT_WISE_LOG, {ratio}, log_ratio));
  RETURN_IF_ERROR(add_node("_LogHalf", QNN_OP_ELEMENT_WISE_MULTIPLY, {log_ratio, half}, log_half));

  RETURN_IF_ERROR(add_node("_Abs", QNN_OP_ELEMENT_WISE_ABS, {input_name}, abs_x));
  RETURN_IF_ERROR(add_node("_IsSmall", QNN_OP_ELEMENT_WISE_LESS, {abs_x, half}, is_small));
  RETURN_IF_ERROR(add_node("_Select", QNN_OP_ELEMENT_WISE_SELECT, {is_small, series, log_half}, output_name));
  return Ort::Status();
}

Ort::Status AtanhOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                        const OrtNodeUnit& node_unit,
                                                        std::vector<std::string>&& input_names,
                                                        const Ort::Logger& logger,
                                                        bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

  AtanhPath path = AtanhPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Atanh: unsupported input data type.");

  switch (path) {
    case AtanhPath::kFloat:
      return ProcessFloat(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info, do_op_validation);
    case AtanhPath::kLut8Bit:
      return unary_lowering::AddLut8BitLowering(
          qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
          [](double x) { return std::atanh(x); }, "Atanh", do_op_validation);
  }
  return MAKE_EP_FAIL("Atanh: unreachable path selection.");
}

}  // namespace

void CreateAtanhOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<AtanhOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
