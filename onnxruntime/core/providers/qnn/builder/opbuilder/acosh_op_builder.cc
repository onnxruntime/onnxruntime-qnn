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

constexpr size_t kMaxRank = 4;  // HTP SquareRoot and Log support rank <= 4 only.

// Above this the sum x + sqrt(x-1)*sqrt(x+1) approaches 2x and overflows FP16 (65504) once x exceeds ~32752, so the
// float path switches to ln(x) + ln(2). The two forms differ by about 1/(4x^2), far below FP16 resolution here.
constexpr float kLargeThreshold = 256.0f;
constexpr float kLn2 = 0.69314718056f;

enum class AcoshPath {
  kFloat,    // FP32 / FP16: ln(x + sqrt(x - 1) * sqrt(x + 1)), ln(x) + ln(2) for large x
  kLut8Bit,  // u8 / s8 per-tensor QDQ: Cast + Gather over a static table
};

// Selects the lowering path from the QNN data type of the input. Returns false if not supported.
bool SelectPath(Qnn_DataType_t qnn_data_type, AcoshPath& path) {
  switch (qnn_data_type) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_FLOAT_16:
      path = AcoshPath::kFloat;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
      path = AcoshPath::kLut8Bit;
      return true;
    default:
      return false;
  }
}

class AcoshOpBuilder : public BaseOpBuilder {
 public:
  AcoshOpBuilder() : BaseOpBuilder("AcoshOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(AcoshOpBuilder);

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

Ort::Status AcoshOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          const Ort::Logger& logger) const {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "Acosh operator must have exactly 1 input.");
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "Acosh operator must have exactly 1 output.");

  // Only HTP is supported; other backends are rejected and fall back to CPU.
  RETURN_IF_NOT(qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP,
                "Acosh is only supported on the HTP backend.");

  std::vector<uint32_t> shape;
  RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputs[0].shape, shape), "Acosh: cannot get input shape.");
  RETURN_IF_NOT(shape.size() <= kMaxRank, "Acosh: rank > 4 is not supported.");

  // Per-channel quantization on input or output is not supported.
  for (const auto* io_def : {&inputs[0], &outputs[0]}) {
    bool is_per_channel = false;
    int64_t axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(*io_def, is_per_channel, axis));
    RETURN_IF(is_per_channel, "Acosh: per-channel quantization is not supported.");
  }

  // GetTensorInfo fails for non-constant (dynamic) scale / zero-point.
  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_info));

  AcoshPath path = AcoshPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Acosh: unsupported input data type.");
  RETURN_IF_NOT(input_info.qnn_data_type == output_info.qnn_data_type,
                "Acosh: input and output data types must match.");

  if (path == AcoshPath::kLut8Bit) {
    RETURN_IF_NOT(input_info.quant_param.IsPerTensor() && output_info.quant_param.IsPerTensor(),
                  "Acosh: quantized path requires per-tensor encodings with constant scale and zero-point.");
  } else {
    RETURN_IF(input_info.quant_param.IsQuantized() || output_info.quant_param.IsQuantized(),
              "Acosh: float path requires unquantized tensors.");
  }

  // The metadata checks above cannot see backend capability gaps. Run the full lowering through backend validation so
  // that an emitted node the backend rejects leaves Acosh on CPU instead of failing later in ComposeGraph.
  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

// acosh(x) = ln(x + sqrt(x - 1) * sqrt(x + 1))  for x <= 256
//          = ln(x) + ln(2)                       for x > 256
//
// Splitting sqrt((x - 1)(x + 1)) into two square roots keeps every intermediate below about 2x. The product form
// overflows FP16 once x exceeds ~256. The sum x + sqrt(x - 1) * sqrt(x + 1) is about 2x, so it overflows FP16 once x
// exceeds ~32752 even though acosh(x) is finite; Select takes ln(x) + ln(2) for large x instead. Select, not a mask
// multiply, so an Inf in the unselected branch cannot turn into NaN.
//
// Out-of-domain input (x < 1, NaN, +/-Inf) is not handled: ONNX leaves Acosh undefined for x < 1, and the HTP chain
// returns finite values rather than the NaN the CPU EP produces. Known difference.
Ort::Status AcoshOpBuilder::ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                                         const std::string& input_name, const TensorInfo& input_info,
                                         const TensorInfo& output_info, bool do_op_validation) const {
  const Qnn_DataType_t dtype = input_info.qnn_data_type;

  std::vector<uint8_t> one_bytes;
  RETURN_IF_ERROR(unary_lowering::MakeFloatScalarBytes(dtype, 1.0f, one_bytes));
  const std::string one_name = utils::NodeUnitBaseName(node_unit) + "_one";
  RETURN_IF_ERROR(unary_lowering::AddStaticTensor(qnn_model_wrapper, one_name, dtype, QnnQuantParamsWrapper(),
                                                  std::vector<uint32_t>{1}, std::move(one_bytes)));

  const std::string x_minus_one = utils::NodeUnitBaseName(node_unit) + "_x_minus_one";
  const std::string x_plus_one = utils::NodeUnitBaseName(node_unit) + "_x_plus_one";
  const std::string sqrt_minus = utils::NodeUnitBaseName(node_unit) + "_sqrt_minus";
  const std::string sqrt_plus = utils::NodeUnitBaseName(node_unit) + "_sqrt_plus";
  const std::string product = utils::NodeUnitBaseName(node_unit) + "_product";
  const std::string sum = utils::NodeUnitBaseName(node_unit) + "_sum";
  const std::string log_mid = utils::NodeUnitBaseName(node_unit) + "_log_mid";
  const std::string log_x = utils::NodeUnitBaseName(node_unit) + "_log_x";
  const std::string log_large = utils::NodeUnitBaseName(node_unit) + "_log_large";
  for (const std::string* name : {&x_minus_one, &x_plus_one, &sqrt_minus, &sqrt_plus, &product, &sum, &log_mid, &log_x,
                                  &log_large}) {
    RETURN_IF_ERROR(unary_lowering::AddNativeTensor(qnn_model_wrapper, *name, dtype, QnnQuantParamsWrapper(),
                                                    std::vector<uint32_t>(input_info.shape)));
  }

  std::vector<uint8_t> ln2_bytes;
  RETURN_IF_ERROR(unary_lowering::MakeFloatScalarBytes(dtype, kLn2, ln2_bytes));
  const std::string ln2_name = utils::NodeUnitBaseName(node_unit) + "_ln2";
  RETURN_IF_ERROR(unary_lowering::AddStaticTensor(qnn_model_wrapper, ln2_name, dtype, QnnQuantParamsWrapper(),
                                                  std::vector<uint32_t>{1}, std::move(ln2_bytes)));

  std::vector<uint8_t> large_bytes;
  RETURN_IF_ERROR(unary_lowering::MakeFloatScalarBytes(dtype, kLargeThreshold, large_bytes));
  const std::string large_name = utils::NodeUnitBaseName(node_unit) + "_c_large";
  RETURN_IF_ERROR(unary_lowering::AddStaticTensor(qnn_model_wrapper, large_name, dtype, QnnQuantParamsWrapper(),
                                                  std::vector<uint32_t>{1}, std::move(large_bytes)));

  const std::string is_large = utils::NodeUnitBaseName(node_unit) + "_is_large";
  RETURN_IF_ERROR(unary_lowering::AddNativeTensor(qnn_model_wrapper, is_large, QNN_DATATYPE_BOOL_8,
                                                  QnnQuantParamsWrapper(), std::vector<uint32_t>(input_info.shape)));

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(unary_lowering::AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  auto add_node = [&](const char* suffix, const char* qnn_op, std::vector<std::string>&& in,
                      const std::string& out) -> Ort::Status {
    std::vector<std::string> param_names;
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, suffix),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, qnn_op, std::move(in), {out},
                                                  std::move(param_names), do_op_validation),
                  "Acosh: failed to create QNN node.");
    return Ort::Status();
  };

  RETURN_IF_ERROR(add_node("_Sub", QNN_OP_ELEMENT_WISE_SUBTRACT, {input_name, one_name}, x_minus_one));
  RETURN_IF_ERROR(add_node("_Add", QNN_OP_ELEMENT_WISE_ADD, {input_name, one_name}, x_plus_one));
  RETURN_IF_ERROR(add_node("_SqrtMinus", QNN_OP_ELEMENT_WISE_SQUARE_ROOT, {x_minus_one}, sqrt_minus));
  RETURN_IF_ERROR(add_node("_SqrtPlus", QNN_OP_ELEMENT_WISE_SQUARE_ROOT, {x_plus_one}, sqrt_plus));
  RETURN_IF_ERROR(add_node("_Mul", QNN_OP_ELEMENT_WISE_MULTIPLY, {sqrt_minus, sqrt_plus}, product));
  RETURN_IF_ERROR(add_node("_AddX", QNN_OP_ELEMENT_WISE_ADD, {input_name, product}, sum));
  RETURN_IF_ERROR(add_node("_Log", QNN_OP_ELEMENT_WISE_LOG, {sum}, log_mid));

  RETURN_IF_ERROR(add_node("_LogX", QNN_OP_ELEMENT_WISE_LOG, {input_name}, log_x));
  RETURN_IF_ERROR(add_node("_LogLarge", QNN_OP_ELEMENT_WISE_ADD, {log_x, ln2_name}, log_large));
  RETURN_IF_ERROR(add_node("_IsLarge", QNN_OP_ELEMENT_WISE_GREATER, {input_name, large_name}, is_large));
  RETURN_IF_ERROR(add_node("_SelLarge", QNN_OP_ELEMENT_WISE_SELECT, {is_large, log_large, log_mid}, output_name));
  return Ort::Status();
}

Ort::Status AcoshOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                        const OrtNodeUnit& node_unit,
                                                        std::vector<std::string>&& input_names,
                                                        const Ort::Logger& logger,
                                                        bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

  AcoshPath path = AcoshPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Acosh: unsupported input data type.");

  switch (path) {
    case AcoshPath::kFloat:
      return ProcessFloat(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info, do_op_validation);
    case AcoshPath::kLut8Bit:
      return unary_lowering::AddLut8BitLowering(
          qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
          [](double x) { return std::acosh(x); }, "Acosh", do_op_validation);
  }
  return MAKE_EP_FAIL("Acosh: unreachable path selection.");
}

}  // namespace

void CreateAcoshOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<AcoshOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
