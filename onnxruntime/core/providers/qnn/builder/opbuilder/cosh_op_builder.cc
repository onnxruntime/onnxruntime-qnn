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

constexpr float kLn2 = 0.69314718056f;

enum class CoshPath {
  kFloat,    // FP32 / FP16: exp(|x| - ln2) * (1 + exp(-2|x|))
  kLut8Bit,  // u8 / s8 per-tensor QDQ: Cast + Gather over a static table
};

// Selects the lowering path from the QNN data type of the input. Returns false if not supported.
bool SelectPath(Qnn_DataType_t qnn_data_type, CoshPath& path) {
  switch (qnn_data_type) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_FLOAT_16:
      path = CoshPath::kFloat;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
      path = CoshPath::kLut8Bit;
      return true;
    default:
      return false;
  }
}

class CoshOpBuilder : public BaseOpBuilder {
 public:
  CoshOpBuilder() : BaseOpBuilder("CoshOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(CoshOpBuilder);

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

Ort::Status CoshOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger) const {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "Cosh operator must have exactly 1 input.");
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "Cosh operator must have exactly 1 output.");

  // Only HTP is supported; other backends are rejected and fall back to CPU.
  RETURN_IF_NOT(qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP,
                "Cosh is only supported on the HTP backend.");

  std::vector<uint32_t> shape;
  RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputs[0].shape, shape), "Cosh: cannot get input shape.");
  RETURN_IF_NOT(shape.size() <= kMaxRank, "Cosh: rank > 4 is not supported.");

  // Per-channel quantization on input or output is not supported.
  for (const auto* io_def : {&inputs[0], &outputs[0]}) {
    bool is_per_channel = false;
    int64_t axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(*io_def, is_per_channel, axis));
    RETURN_IF(is_per_channel, "Cosh: per-channel quantization is not supported.");
  }

  // GetTensorInfo fails for non-constant (dynamic) scale / zero-point.
  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_info));

  CoshPath path = CoshPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Cosh: unsupported input data type.");
  RETURN_IF_NOT(input_info.qnn_data_type == output_info.qnn_data_type,
                "Cosh: input and output data types must match.");

  if (path == CoshPath::kLut8Bit) {
    RETURN_IF_NOT(input_info.quant_param.IsPerTensor() && output_info.quant_param.IsPerTensor(),
                  "Cosh: quantized path requires per-tensor encodings with constant scale and zero-point.");
  } else {
    RETURN_IF(input_info.quant_param.IsQuantized() || output_info.quant_param.IsQuantized(),
              "Cosh: float path requires unquantized tensors.");
  }

  // The metadata checks above cannot see backend capability gaps. Run the full lowering through backend validation so
  // that an emitted node the backend rejects leaves Cosh on CPU instead of failing later in ComposeGraph.
  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

// cosh(x) = exp(|x| - ln2) * (1 + exp(-2|x|))
//
// cosh is even, so |x| is used. exp(|x| - ln2) is e^|x| / 2 and the second factor is 1 + e^(-2|x|), so the product is
// (e^|x| + e^-|x|) / 2. The textbook 0.5 * (exp(x) + exp(-x)) overflows FP16 once exp(x) does (x ~ 11.09),
// although cosh(x) stays finite until x ~ 11.78. Shifting by ln2 inside the first exp makes it overflow only where cosh
// itself does, and the second factor is at most 2, so no intermediate exceeds the result. cosh >= 1, so there is no
// cancellation.
//
// FP16 cannot represent cosh(x) above 65504 (|x| > ~11.78); the result there is unspecified on HTP. Known limit.
Ort::Status CoshOpBuilder::ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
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
  auto add_native = [&](const std::string& name) -> Ort::Status {
    return unary_lowering::AddNativeTensor(qnn_model_wrapper, name, dtype, QnnQuantParamsWrapper(),
                                           std::vector<uint32_t>(input_info.shape));
  };
  auto add_node = [&](const char* suffix, const char* qnn_op, std::vector<std::string>&& in,
                      const std::string& out) -> Ort::Status {
    std::vector<std::string> param_names;
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, suffix),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, qnn_op, std::move(in), {out},
                                                  std::move(param_names), do_op_validation),
                  "Cosh: failed to create QNN node.");
    return Ort::Status();
  };

  const std::string one = base + "_one";
  const std::string ln2 = base + "_ln2";
  const std::string c_neg2 = base + "_c_neg2";
  RETURN_IF_ERROR(add_const(one, 1.0f));
  RETURN_IF_ERROR(add_const(ln2, kLn2));
  RETURN_IF_ERROR(add_const(c_neg2, -2.0f));

  const std::string abs_x = base + "_abs";
  const std::string shifted = base + "_shifted";
  const std::string exp_hi = base + "_exp_hi";
  const std::string neg_2a = base + "_neg_2a";
  const std::string exp_lo = base + "_exp_lo";
  const std::string plus_one = base + "_plus_one";
  for (const std::string* name : {&abs_x, &shifted, &exp_hi, &neg_2a, &exp_lo, &plus_one}) {
    RETURN_IF_ERROR(add_native(*name));
  }

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(unary_lowering::AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  RETURN_IF_ERROR(add_node("_Abs", QNN_OP_ELEMENT_WISE_ABS, {input_name}, abs_x));
  RETURN_IF_ERROR(add_node("_Shift", QNN_OP_ELEMENT_WISE_SUBTRACT, {abs_x, ln2}, shifted));
  RETURN_IF_ERROR(add_node("_ExpHi", QNN_OP_ELEMENT_WISE_EXP, {shifted}, exp_hi));
  RETURN_IF_ERROR(add_node("_Neg2A", QNN_OP_ELEMENT_WISE_MULTIPLY, {abs_x, c_neg2}, neg_2a));
  RETURN_IF_ERROR(add_node("_ExpLo", QNN_OP_ELEMENT_WISE_EXP, {neg_2a}, exp_lo));
  RETURN_IF_ERROR(add_node("_PlusOne", QNN_OP_ELEMENT_WISE_ADD, {exp_lo, one}, plus_one));
  RETURN_IF_ERROR(add_node("_Mul", QNN_OP_ELEMENT_WISE_MULTIPLY, {exp_hi, plus_one}, output_name));
  return Ort::Status();
}

Ort::Status CoshOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                       const OrtNodeUnit& node_unit,
                                                       std::vector<std::string>&& input_names,
                                                       const Ort::Logger& logger,
                                                       bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

  CoshPath path = CoshPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Cosh: unsupported input data type.");

  switch (path) {
    case CoshPath::kFloat:
      return ProcessFloat(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info, do_op_validation);
    case CoshPath::kLut8Bit:
      return unary_lowering::AddLut8BitLowering(
          qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
          [](double x) { return std::cosh(x); }, "Cosh", do_op_validation);
  }
  return MAKE_EP_FAIL("Cosh: unreachable path selection.");
}

}  // namespace

void CreateCoshOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<CoshOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
