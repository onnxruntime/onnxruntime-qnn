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

// Smallest normal FP16 value, 2^-14. Float alpha and 1/alpha must both lie in [kMinFloatAlpha, 1/kMinFloatAlpha].
constexpr float kMinFloatAlpha = 6.103515625e-05f;

enum class CeluPath {
  kFloat,    // FP32 / FP16: max(x, 0) + alpha * elu(min(x, 0) / alpha)
  kLut8Bit,  // u8 / s8 per-tensor QDQ: Cast + Gather over a static table
};

// Selects the lowering path from the QNN data type of the input. Returns false if not supported.
bool SelectPath(Qnn_DataType_t qnn_data_type, CeluPath& path) {
  switch (qnn_data_type) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_FLOAT_16:
      path = CeluPath::kFloat;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
      path = CeluPath::kLut8Bit;
      return true;
    default:
      return false;
  }
}

class CeluOpBuilder : public BaseOpBuilder {
 public:
  CeluOpBuilder() : BaseOpBuilder("CeluOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(CeluOpBuilder);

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
                           const TensorInfo& output_info, float alpha,
                           bool do_op_validation) const ORT_MUST_USE_RESULT;
};

Ort::Status CeluOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger) const {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "Celu operator must have exactly 1 input.");
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "Celu operator must have exactly 1 output.");

  // Only HTP is supported; other backends are rejected and fall back to CPU.
  RETURN_IF_NOT(qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP,
                "Celu is only supported on the HTP backend.");

  std::vector<uint32_t> shape;
  RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputs[0].shape, shape), "Celu: cannot get input shape.");
  RETURN_IF_NOT(shape.size() <= kMaxRank, "Celu: rank > 4 is not supported.");

  // Per-channel quantization on input or output is not supported.
  for (const auto* io_def : {&inputs[0], &outputs[0]}) {
    bool is_per_channel = false;
    int64_t axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(*io_def, is_per_channel, axis));
    RETURN_IF(is_per_channel, "Celu: per-channel quantization is not supported.");
  }

  // The Elu rewrite is only valid for alpha > 0, and alpha == 0 divides by zero.
  OrtNodeAttrHelper node_helper(node_unit);
  const float alpha = node_helper.Get("alpha", 1.0f);
  RETURN_IF_NOT(std::isfinite(alpha) && alpha > 0.0f, "Celu: alpha must be finite and positive.");

  // GetTensorInfo fails for non-constant (dynamic) scale / zero-point.
  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_info));

  CeluPath path = CeluPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Celu: unsupported input data type.");
  RETURN_IF_NOT(input_info.qnn_data_type == output_info.qnn_data_type,
                "Celu: input and output data types must match.");

  if (path == CeluPath::kLut8Bit) {
    RETURN_IF_NOT(input_info.quant_param.IsPerTensor() && output_info.quant_param.IsPerTensor(),
                  "Celu: quantized path requires per-tensor encodings with constant scale and zero-point.");
  } else {
    RETURN_IF(input_info.quant_param.IsQuantized() || output_info.quant_param.IsQuantized(),
              "Celu: float path requires unquantized tensors.");
    RETURN_IF_NOT(alpha >= kMinFloatAlpha && alpha <= 1.0f / kMinFloatAlpha,
                  "Celu: float alpha must be within [2^-14, 2^14] so that alpha and 1/alpha are normal FP16 values.");
  }

  // The metadata checks above cannot see backend capability gaps. Run the full lowering through backend validation so
  // that an emitted node the backend rejects leaves Celu on CPU instead of failing later in ComposeGraph.
  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

// For alpha > 0, celu(x) = max(x, 0) + alpha * elu_1(min(x, 0) / alpha), where elu_1(z) = exp(z) - 1 for z <= 0.
// Elu only sees values <= 0, so exp cannot overflow, and the positive branch passes through exactly. Scaling x by 1/alpha
// before clamping would overflow FP16 for x > 65504 * alpha.
Ort::Status CeluOpBuilder::ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                                        const std::string& input_name, const TensorInfo& input_info,
                                        const TensorInfo& output_info, float alpha, bool do_op_validation) const {
  const Qnn_DataType_t dtype = input_info.qnn_data_type;
  const std::string base = utils::NodeUnitBaseName(node_unit);

  auto add_const = [&](const std::string& name, float value) -> Ort::Status {
    std::vector<uint8_t> bytes;
    RETURN_IF_ERROR(unary_lowering::MakeFloatScalarBytes(dtype, value, bytes));
    return unary_lowering::AddStaticTensor(qnn_model_wrapper, name, dtype, QnnQuantParamsWrapper(),
                                           std::vector<uint32_t>{1}, std::move(bytes));
  };
  auto add_native = [&](const std::string& name) -> Ort::Status {
    return unary_lowering::AddNativeTensor(qnn_model_wrapper, name, dtype, QnnQuantParamsWrapper(),
                                           std::vector<uint32_t>(input_info.shape));
  };
  auto add_node = [&](const char* suffix, const char* qnn_op, std::vector<std::string>&& in,
                      const std::string& out, std::vector<std::string>&& params) -> Ort::Status {
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, suffix),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, qnn_op, std::move(in), {out},
                                                  std::move(params), do_op_validation),
                  "Celu: failed to create QNN node.");
    return Ort::Status();
  };

  const std::string zero = base + "_zero";
  const std::string inv_alpha = base + "_inv_alpha";
  const std::string alpha_name = base + "_alpha";
  RETURN_IF_ERROR(add_const(zero, 0.0f));
  RETURN_IF_ERROR(add_const(inv_alpha, 1.0f / alpha));
  RETURN_IF_ERROR(add_const(alpha_name, alpha));

  const std::string pos = base + "_pos";
  const std::string neg = base + "_neg";
  const std::string scaled = base + "_scaled";
  const std::string elu = base + "_elu";
  const std::string neg_part = base + "_neg_part";
  for (const std::string* name : {&pos, &neg, &scaled, &elu, &neg_part}) {
    RETURN_IF_ERROR(add_native(*name));
  }

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(unary_lowering::AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  RETURN_IF_ERROR(add_node("_Pos", QNN_OP_ELEMENT_WISE_MAXIMUM, {input_name, zero}, pos, {}));
  RETURN_IF_ERROR(add_node("_Neg", QNN_OP_ELEMENT_WISE_MINIMUM, {input_name, zero}, neg, {}));
  RETURN_IF_ERROR(add_node("_Scale", QNN_OP_ELEMENT_WISE_MULTIPLY, {neg, inv_alpha}, scaled, {}));

  std::vector<std::string> elu_params;
  RETURN_IF_ERROR(AddQnnScalar<float>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(), 1.0f,
                                      QNN_OP_ELU_PARAM_ALPHA, elu_params));
  RETURN_IF_ERROR(add_node("_Elu", QNN_OP_ELU, {scaled}, elu, std::move(elu_params)));

  RETURN_IF_ERROR(add_node("_Unscale", QNN_OP_ELEMENT_WISE_MULTIPLY, {elu, alpha_name}, neg_part, {}));
  RETURN_IF_ERROR(add_node("_Sum", QNN_OP_ELEMENT_WISE_ADD, {pos, neg_part}, output_name, {}));
  return Ort::Status();
}

Ort::Status CeluOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                       const OrtNodeUnit& node_unit,
                                                       std::vector<std::string>&& input_names,
                                                       const Ort::Logger& logger,
                                                       bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

  OrtNodeAttrHelper node_helper(node_unit);
  const float alpha = node_helper.Get("alpha", 1.0f);

  CeluPath path = CeluPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Celu: unsupported input data type.");

  switch (path) {
    case CeluPath::kFloat:
      return ProcessFloat(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info, alpha,
                          do_op_validation);
    case CeluPath::kLut8Bit: {
      const double alpha_d = static_cast<double>(alpha);
      return unary_lowering::AddLut8BitLowering(
          qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
          [alpha_d](double x) { return x >= 0.0 ? x : alpha_d * std::expm1(x / alpha_d); }, "Celu",
          do_op_validation);
    }
  }
  return MAKE_EP_FAIL("Celu: unreachable path selection.");
}

}  // namespace

void CreateCeluOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<CeluOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
