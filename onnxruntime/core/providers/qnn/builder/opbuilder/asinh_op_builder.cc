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

constexpr size_t kMaxRank = 4;  // HTP SquareRoot, Log and Sign support rank <= 4 only.

// |x| below this uses the series; the log form loses precision near 0 in FP16.
constexpr float kSeriesThreshold = 0.5f;

// |x| above this uses ln(|x|) + ln(2); |x|^2 would approach the FP16 maximum (65504). 256 is unusable because FP16 rounds
// 256.11 to 256 and 256^2 overflows.
constexpr float kLargeThreshold = 128.0f;

constexpr float kLn2 = 0.69314718056f;

enum class AsinhPath {
  kFloat,    // FP32 / FP16: series for small |x|, sign(x) * ln(|x| + sqrt(x^2 + 1)) otherwise
  kLut8Bit,  // u8 / s8 per-tensor QDQ: Cast + Gather over a static table
};

// Selects the lowering path from the QNN data type of the input. Returns false if not supported.
bool SelectPath(Qnn_DataType_t qnn_data_type, AsinhPath& path) {
  switch (qnn_data_type) {
    case QNN_DATATYPE_FLOAT_32:
    case QNN_DATATYPE_FLOAT_16:
      path = AsinhPath::kFloat;
      return true;
    case QNN_DATATYPE_UFIXED_POINT_8:
    case QNN_DATATYPE_SFIXED_POINT_8:
      path = AsinhPath::kLut8Bit;
      return true;
    default:
      return false;
  }
}

class AsinhOpBuilder : public BaseOpBuilder {
 public:
  AsinhOpBuilder() : BaseOpBuilder("AsinhOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(AsinhOpBuilder);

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

Ort::Status AsinhOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          const Ort::Logger& logger) const {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "Asinh operator must have exactly 1 input.");
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "Asinh operator must have exactly 1 output.");

  // Only HTP is supported; other backends are rejected and fall back to CPU.
  RETURN_IF_NOT(qnn_model_wrapper.GetQnnBackendType() == QnnBackendType::HTP,
                "Asinh is only supported on the HTP backend.");

  std::vector<uint32_t> shape;
  RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputs[0].shape, shape), "Asinh: cannot get input shape.");
  RETURN_IF_NOT(shape.size() <= kMaxRank, "Asinh: rank > 4 is not supported.");

  // Per-channel quantization on input or output is not supported.
  for (const auto* io_def : {&inputs[0], &outputs[0]}) {
    bool is_per_channel = false;
    int64_t axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(*io_def, is_per_channel, axis));
    RETURN_IF(is_per_channel, "Asinh: per-channel quantization is not supported.");
  }

  // GetTensorInfo fails for non-constant (dynamic) scale / zero-point.
  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(outputs[0], output_info));

  AsinhPath path = AsinhPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Asinh: unsupported input data type.");
  RETURN_IF_NOT(input_info.qnn_data_type == output_info.qnn_data_type,
                "Asinh: input and output data types must match.");

  if (path == AsinhPath::kLut8Bit) {
    RETURN_IF_NOT(input_info.quant_param.IsPerTensor() && output_info.quant_param.IsPerTensor(),
                  "Asinh: quantized path requires per-tensor encodings with constant scale and zero-point.");
  } else {
    RETURN_IF(input_info.quant_param.IsQuantized() || output_info.quant_param.IsQuantized(),
              "Asinh: float path requires unquantized tensors.");
  }

  // The metadata checks above cannot see backend capability gaps. Run the full lowering through backend validation so
  // that an emitted node the backend rejects leaves Asinh on CPU instead of failing later in ComposeGraph.
  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

// asinh is odd and defined for all reals. Three branches joined by Select:
//   |x| <  0.5          : x * (1 + x^2 * (-1/6 + x^2 * 3/40))        (series; the log form cancels near 0)
//   0.5 <= |x| <= 128   : sign(x) * ln(|x| + sqrt(x^2 + 1))
//   |x| >  128          : sign(x) * (ln(|x|) + ln2)                   (avoids FP16 overflow of x^2 and of 2|x|)
// The sign is applied once, after the first Select, because the series is already odd.
Ort::Status AsinhOpBuilder::ProcessFloat(QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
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
                  "Asinh: failed to create QNN node.");
    return Ort::Status();
  };

  const std::string one = base + "_one";
  const std::string ln2 = base + "_ln2";
  const std::string c_series1 = base + "_c_m1_6";
  const std::string c_series2 = base + "_c_3_40";
  const std::string c_small = base + "_c_small";
  const std::string c_large = base + "_c_large";
  RETURN_IF_ERROR(add_const(one, 1.0f));
  RETURN_IF_ERROR(add_const(ln2, kLn2));
  RETURN_IF_ERROR(add_const(c_series1, -1.0f / 6.0f));
  RETURN_IF_ERROR(add_const(c_series2, 3.0f / 40.0f));
  RETURN_IF_ERROR(add_const(c_small, kSeriesThreshold));
  RETURN_IF_ERROR(add_const(c_large, kLargeThreshold));

  const std::string x2 = base + "_x2";
  const std::string s1 = base + "_s1";
  const std::string s2 = base + "_s2";
  const std::string s3 = base + "_s3";
  const std::string s4 = base + "_s4";
  const std::string series = base + "_series";
  const std::string abs_x = base + "_abs";
  const std::string a2 = base + "_a2";
  const std::string a2p1 = base + "_a2p1";
  const std::string root = base + "_root";
  const std::string sum = base + "_sum";
  const std::string log_mid = base + "_log_mid";
  const std::string log_abs = base + "_log_abs";
  const std::string log_large = base + "_log_large";
  const std::string log_sel = base + "_log_sel";
  const std::string sign = base + "_sign";
  const std::string signed_log = base + "_signed_log";
  for (const std::string* name : {&x2, &s1, &s2, &s3, &s4, &series, &abs_x, &a2, &a2p1, &root, &sum, &log_mid,
                                  &log_abs, &log_large, &log_sel, &sign, &signed_log}) {
    RETURN_IF_ERROR(add_native(*name, dtype));
  }

  const std::string is_large = base + "_is_large";
  const std::string is_small = base + "_is_small";
  RETURN_IF_ERROR(add_native(is_large, QNN_DATATYPE_BOOL_8));
  RETURN_IF_ERROR(add_native(is_small, QNN_DATATYPE_BOOL_8));

  const std::string& output_name = node_unit.Outputs()[0].name;
  RETURN_IF_ERROR(unary_lowering::AddOutputTensor(qnn_model_wrapper, output_name, output_info));

  // Series: x * (1 + x2 * (-1/6 + x2 * 3/40))
  RETURN_IF_ERROR(add_node("_X2", QNN_OP_ELEMENT_WISE_MULTIPLY, {input_name, input_name}, x2));
  RETURN_IF_ERROR(add_node("_S1", QNN_OP_ELEMENT_WISE_MULTIPLY, {x2, c_series2}, s1));
  RETURN_IF_ERROR(add_node("_S2", QNN_OP_ELEMENT_WISE_ADD, {s1, c_series1}, s2));
  RETURN_IF_ERROR(add_node("_S3", QNN_OP_ELEMENT_WISE_MULTIPLY, {x2, s2}, s3));
  RETURN_IF_ERROR(add_node("_S4", QNN_OP_ELEMENT_WISE_ADD, {s3, one}, s4));
  RETURN_IF_ERROR(add_node("_Series", QNN_OP_ELEMENT_WISE_MULTIPLY, {input_name, s4}, series));

  // Log form on |x|.
  RETURN_IF_ERROR(add_node("_Abs", QNN_OP_ELEMENT_WISE_ABS, {input_name}, abs_x));
  RETURN_IF_ERROR(add_node("_A2", QNN_OP_ELEMENT_WISE_MULTIPLY, {abs_x, abs_x}, a2));
  RETURN_IF_ERROR(add_node("_A2P1", QNN_OP_ELEMENT_WISE_ADD, {a2, one}, a2p1));
  RETURN_IF_ERROR(add_node("_Sqrt", QNN_OP_ELEMENT_WISE_SQUARE_ROOT, {a2p1}, root));
  RETURN_IF_ERROR(add_node("_Sum", QNN_OP_ELEMENT_WISE_ADD, {abs_x, root}, sum));
  RETURN_IF_ERROR(add_node("_LogMid", QNN_OP_ELEMENT_WISE_LOG, {sum}, log_mid));

  // Large branch: ln(|x|) + ln2, so no intermediate exceeds |x|.
  RETURN_IF_ERROR(add_node("_LogAbs", QNN_OP_ELEMENT_WISE_LOG, {abs_x}, log_abs));
  RETURN_IF_ERROR(add_node("_LogLarge", QNN_OP_ELEMENT_WISE_ADD, {log_abs, ln2}, log_large));
  RETURN_IF_ERROR(add_node("_IsLarge", QNN_OP_ELEMENT_WISE_GREATER, {abs_x, c_large}, is_large));
  RETURN_IF_ERROR(add_node("_SelLarge", QNN_OP_ELEMENT_WISE_SELECT, {is_large, log_large, log_mid}, log_sel));

  // Apply the sign once to the log branch.
  RETURN_IF_ERROR(add_node("_Sign", QNN_OP_ELEMENT_WISE_SIGN, {input_name}, sign));
  RETURN_IF_ERROR(add_node("_SignedLog", QNN_OP_ELEMENT_WISE_MULTIPLY, {log_sel, sign}, signed_log));

  RETURN_IF_ERROR(add_node("_IsSmall", QNN_OP_ELEMENT_WISE_LESS, {abs_x, c_small}, is_small));
  RETURN_IF_ERROR(add_node("_SelSmall", QNN_OP_ELEMENT_WISE_SELECT, {is_small, series, signed_log}, output_name));
  return Ort::Status();
}

Ort::Status AsinhOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                        const OrtNodeUnit& node_unit,
                                                        std::vector<std::string>&& input_names,
                                                        const Ort::Logger& logger,
                                                        bool do_op_validation) const {
  ORT_UNUSED_PARAMETER(logger);

  TensorInfo input_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
  TensorInfo output_info{};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

  AsinhPath path = AsinhPath::kFloat;
  RETURN_IF_NOT(SelectPath(input_info.qnn_data_type, path), "Asinh: unsupported input data type.");

  switch (path) {
    case AsinhPath::kFloat:
      return ProcessFloat(qnn_model_wrapper, node_unit, input_names[0], input_info, output_info, do_op_validation);
    case AsinhPath::kLut8Bit:
      return unary_lowering::AddLut8BitLowering(
          qnn_model_wrapper, node_unit, input_names[0], input_info, output_info,
          [](double x) { return std::asinh(x); }, "Asinh", do_op_validation);
  }
  return MAKE_EP_FAIL("Asinh: unreachable path selection.");
}

}  // namespace

void CreateAsinhOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<AsinhOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
