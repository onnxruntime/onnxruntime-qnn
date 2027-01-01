// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include <gsl/gsl>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/opbuilder/mixed_precision_convert_utils.h"
#include "core/providers/qnn/builder/qnn_bq_utils.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/common/qnn_graph_utils.h"

namespace onnxruntime {
namespace qnn {

// ONNX convolution types supported by this builder.
// We translate node_unit.OpType() into this enum to avoid repeated string comparisons.
enum class OnnxConvType {
  kConv,
  kConvTranspose,
};

static Ort::Status GetOnnxConvType(const std::string& onnx_op_type, OnnxConvType& conv_type) {
  if (onnx_op_type == "Conv") {
    conv_type = OnnxConvType::kConv;
  } else if (onnx_op_type == "ConvTranspose") {
    conv_type = OnnxConvType::kConvTranspose;
  } else {
    return MAKE_EP_FAIL(("QNN EP: Unsupported ONNX convolution op type: " + onnx_op_type).c_str());
  }
  return Ort::Status();
}

class ConvOpBuilder : public BaseOpBuilder {
 public:
  ConvOpBuilder() : BaseOpBuilder("ConvOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ConvOpBuilder);

  Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger) const override final ORT_MUST_USE_RESULT;

 protected:
  Ort::Status ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger,
                            std::vector<std::string>& input_names,
                            bool do_op_validation) const override ORT_MUST_USE_RESULT;
  Ort::Status ProcessConv1DInputs(QnnModelWrapper& qnn_model_wrapper,
                                  const OrtNodeUnit& node_unit,
                                  const Ort::Logger& logger,
                                  std::vector<std::string>& input_names,
                                  bool do_op_validation) const ORT_MUST_USE_RESULT;
  Ort::Status ProcessConv2D3DInputs(QnnModelWrapper& qnn_model_wrapper,
                                    const OrtNodeUnit& node_unit,
                                    const Ort::Logger& logger,
                                    std::vector<std::string>& input_names,
                                    bool do_op_validation) const ORT_MUST_USE_RESULT;
  Ort::Status ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          std::vector<std::string>&& input_names,
                                          const Ort::Logger& logger,
                                          bool do_op_validation) const override ORT_MUST_USE_RESULT;

 private:
  Ort::Status GetInputChannelNumber(QnnModelWrapper& qnn_model_wrapper,
                                    const OrtNodeUnit& node_unit,
                                    uint32_t& input_channel_number) const;

  // Handles all bias strategies for Conv.
  //   1. BQ FP16 path (is_bq_weight && !use_lpbq_path): dequantize INT32 bias to FP16.
  //   2. Requantize-if-mismatch path: fix bias scales to match activation_scale * weight_scale.
  //   3. Quantize bias scale using activation_scale * weight_scale if float bias present.
  //   4. Normal path: pass bias through ProcessInput unchanged.
  Ort::Status ProcessConvBias(QnnModelWrapper& qnn_model_wrapper,
                              const OrtNodeUnit& node_unit,
                              const Ort::Logger& logger,
                              const std::vector<OrtNodeUnitIODef>& inputs,
                              bool is_bq_weight,
                              bool use_lpbq_path,
                              std::vector<std::string>& input_names) const ORT_MUST_USE_RESULT;
};

// How a Conv's bias is built on an NPU backend. See DecideConvBiasPlan.
enum class ConvBiasPlan {
  kQuantized,  // The (re)quantized int32 bias fits: build the Conv quantized as usual.
  kFp16,       // The bias would overflow int32: build Dequantize -> FP16 Conv -> Quantize instead.
  kCpu,        // The bias would overflow int32 and the FP16 Conv cannot be built: leave the node on CPU.
};

struct ConvBiasDecision {
  ConvBiasPlan plan = ConvBiasPlan::kQuantized;
  std::string cpu_reason;  // Set for kCpu.
};

// Defined below. Called from IsOpSupported (so a kCpu Conv is rejected before layout transform) and from
// ProcessConv2D3DInputs.
static Ort::Status DecideConvBiasPlan(QnnModelWrapper& qnn_model_wrapper,
                                      const OrtNodeUnit& node_unit,
                                      Qnn_DataType_t declared_output_dtype,
                                      ConvBiasDecision& decision);

// Conv/ConvTranspose ops are sensitive with data layout, no special validation so far
// The nodes from 1st call of GetCapability do not get layout transformer applied, it's still NCHW
// The nodes from 2nd call of GetCapability get layout transformer applied, it's NHWC
// Need to do op validation in 1st call of GetCapability
Ort::Status ConvOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger) const {
  if (node_unit.Domain() == kMSInternalNHWCDomain) {  // Use QNN validation API if layout is NHWC.
    return AddToModelBuilder(qnn_model_wrapper, node_unit, logger, true);
  }

  const auto& inputs = node_unit.Inputs();
  RETURN_IF(inputs.size() < 2, "QNN Conv must have at least 2 inputs.");

  const auto& input_0 = inputs[0];
  std::vector<uint32_t> input_shape;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(input_0.shape, input_shape), "Cannot get shape");
  if (input_shape.size() != 5 && input_shape.size() != 4 && input_shape.size() != 3) {
    return MAKE_EP_FAIL("QNN Conv only supports 3D(rank 5), 2D (rank 4) or 1D (rank 3) inputs.");
  }

  ONNXTensorElementDataType input_data_type = input_0.type;
  std::string error_msg = "QNN EP: Data type " + std::to_string(static_cast<int>(input_data_type)) +
                          " is not supported for Conv operator in CPU backend.";
  RETURN_IF_ERROR(DataTypeCheckForCpuBackend(qnn_model_wrapper, input_data_type, error_msg));

  OrtNodeAttrHelper node_helper(node_unit);
  auto auto_pad = node_helper.Get("auto_pad", std::string("NOTSET"));
  RETURN_IF(auto_pad != "NOTSET" && auto_pad != "SAME_LOWER" && auto_pad != "SAME_UPPER" && auto_pad != "VALID",
            ("QNN Conv operators do not support 'auto_pad' value: " + auto_pad).c_str());

  OnnxConvType conv_type = {};
  RETURN_IF_ERROR(GetOnnxConvType(node_unit.OpType(), conv_type));

  if (conv_type == OnnxConvType::kConvTranspose) {
    // QNN's TransposeConv2d only supports default dilation values of 1.
    constexpr int32_t default_dilation = 1;
    auto dilations = node_helper.Get("dilations", std::vector<int32_t>{default_dilation, default_dilation});

    for (auto dilation : dilations) {
      RETURN_IF(dilation != default_dilation,
                "QNN EP: QNN's TransposeConv2d operator only supports default dilation values of 1.");
    }
  }

  // Validate quantization axis for per-channel quantized weights.
  bool is_npu_backend = IsNpuBackend(qnn_model_wrapper.GetQnnBackendType());
  if (is_npu_backend) {
    // Detect block-quantized weight. Per ONNX opset 21, the scale rank equals the weight
    // rank: for a Conv2D weight [OC, IC, H, W] blocked on axis=1 the scale is
    // [OC, IC/block_size, H, W], so scale_shape[1] == num_blocks_per_oc < weight_shape[1].
    if (inputs[1].quant_param.has_value() && inputs[1].quant_param->scale != nullptr) {
      const auto weight_scale_shape = utils::GetInitializerShape(inputs[1].quant_param->scale,
                                                                 qnn_model_wrapper.GetOrtApi());
      std::vector<uint32_t> weight_shape;
      if (!qnn_model_wrapper.GetOnnxShape(inputs[1].shape, weight_shape) ||
          weight_shape.size() != 4) {
        // BQ only supported for Conv2D (rank-4 weight); skip for Conv1D (rank-3) and Conv3D (rank-5).
      } else {
        const bool is_block_quant = (weight_scale_shape.size() == weight_shape.size() &&
                                     weight_scale_shape.size() > 1 &&
                                     weight_scale_shape[1] < weight_shape[1]);
        if (is_block_quant) {
          const int64_t num_blocks_per_oc = weight_scale_shape[1];
          const int64_t ic = static_cast<int64_t>(weight_shape[1]);

          // Validate bitwidth (from weight element type) and block_size against HTP constraints.
          const uint32_t bitwidth = bq::GetBQBitwidth(inputs[1].type);
          int64_t block_size = 0;
          RETURN_IF_ERROR(bq::ResolveBlockSize(inputs[1], ic, num_blocks_per_oc, "Conv", block_size));
          RETURN_IF_ERROR(bq::ValidateBQBitwidthAndBlockSize(bitwidth, block_size, "Conv"));

          // Return success; full QNN validation is done in the NHWC IsOpSupported path.
          return Ort::Status();
        }  // end is_block_quant
      }  // end else (weight shape obtainable)
    }  // end quant_param check

    // HTP requires activation bitwidth >= weight bitwidth (a16w16, a16w8, a16w4, a8w8, a8w4). Checked
    // here, not in ProcessInputs, so an unsatisfiable combo is rejected before layout transform runs.
    // Conv's actual compute bitwidth is always the wider of the activation's and the output's: when
    // the activation is wider, it's Converted down only after Conv (AddOpWithQuantizedOutput);
    // otherwise the activation is Converted up to the output's precision before Conv runs.
    // See utils::ConvertInputToPrecision.
    Qnn_DataType_t declared_output_dtype = QNN_DATATYPE_FLOAT_32;
    RETURN_IF_ERROR(utils::GetQnnDataType(node_unit.Outputs()[0].quant_param.has_value(),
                                          node_unit.Outputs()[0].type, declared_output_dtype));
    Qnn_DataType_t act_dtype_check = QNN_DATATYPE_FLOAT_32;
    RETURN_IF_ERROR(utils::GetQnnDataType(input_0.quant_param.has_value(), input_0.type, act_dtype_check));
    Qnn_DataType_t weight_dtype = QNN_DATATYPE_FLOAT_32;
    RETURN_IF_ERROR(utils::GetQnnDataType(inputs[1].quant_param.has_value(), inputs[1].type, weight_dtype));
    const int weight_bitwidth = utils::FixedPointBitWidth(weight_dtype);
    const int compute_bitwidth = std::max(utils::FixedPointBitWidth(act_dtype_check),
                                          utils::FixedPointBitWidth(declared_output_dtype));
    // compute_bitwidth == 0 means both activation and output are float, so there's
    // no fixed-point constraint to enforce.
    RETURN_IF_NOT(compute_bitwidth == 0 || weight_bitwidth <= compute_bitwidth,
                  ("Conv's weight bitwidth (" + std::to_string(weight_bitwidth) +
                   ") exceeds its compute bitwidth (" + std::to_string(compute_bitwidth) + ")")
                      .c_str());

    // V68 HTP only supports a16w8 among the 16-bit-activation combos, not a16w16 (unlike later
    // HTP archs). Reject here so EP doesn't commit to this op in GetCapability and only discover
    // the failure during QNN's own graph validation. An unset arch (NONE, e.g. AI Hub conversion)
    // is not V68, so it's left to backend validation.
    const int act_bitwidth = utils::FixedPointBitWidth(act_dtype_check);
    RETURN_IF_NOT(qnn_model_wrapper.GetHtpArch() != QNN_HTP_DEVICE_ARCH_V68 ||
                      act_bitwidth != 16 || weight_bitwidth != 16,
                  "QNN EP: Conv a16w16 is not supported on V68 HTP (only a16w8).");

    // Reject a Conv whose int32 bias would overflow once its activation is widened and that cannot run in FP16
    // instead. Checked here, in the first (NCHW) pass, because rejecting it after layout transform fails the session.
    ConvBiasDecision bias_decision;
    RETURN_IF_ERROR(DecideConvBiasPlan(qnn_model_wrapper, node_unit, declared_output_dtype, bias_decision));
    RETURN_IF(bias_decision.plan == ConvBiasPlan::kCpu, bias_decision.cpu_reason.c_str());

    // checking for per-channel quantization
    const auto& input_1 = inputs[1];  // weight
    bool is_per_axis_quant = false;
    int64_t quant_axis = 0;
    RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(input_1, is_per_axis_quant, quant_axis));

    if (is_per_axis_quant) {
      if (conv_type == OnnxConvType::kConvTranspose) {
        RETURN_IF_NOT(quant_axis == 1,
                      "ConvTranspose's input[1] must be use axis == 1 for per-channel quantization");
      } else {
        RETURN_IF_NOT(quant_axis == 0, "Conv's input[1] must be use axis == 0 for per-channel quantization");
      }
    }
  }

  return Ort::Status();
}

Ort::Status ConvOpBuilder::GetInputChannelNumber(QnnModelWrapper& qnn_model_wrapper,
                                                 const OrtNodeUnit& node_unit,
                                                 uint32_t& input_channel_number) const {
  const auto& input_0 = node_unit.Inputs()[0];
  input_channel_number = 0;
  std::vector<uint32_t> input_shape;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(input_0.shape, input_shape), "Cannot get shape");
  // Conv input 0 is NHWC layout now, get the channel data from the last dim.
  input_channel_number = input_shape.back();

  return Ort::Status();
}

// Dequantizes an INT32 bias to FP16 for an FP16 Conv: the non-native BQ (BW_FLOAT_BLOCK) Conv and the
// overflowing-bias FP16 fallback (see ProcessFp16FallbackBias).
static Ort::Status ProcessBqFp16Bias(QnnModelWrapper& qnn_model_wrapper,
                                     const OrtNodeUnit& node_unit,
                                     const OrtNodeUnitIODef& bias_def,
                                     std::vector<std::string>& input_names) {
  TensorInfo bias_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(bias_def, bias_info));
  RETURN_IF_NOT(bias_info.is_initializer, "QNN EP: FP16 Conv bias must be a constant initializer");

  std::vector<uint8_t> raw_bias_bytes;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(bias_info.initializer_tensor, raw_bias_bytes));

  std::vector<float> bias_scale_vals;
  if (bias_def.quant_param.has_value() && bias_def.quant_param->scale != nullptr) {
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackScales(bias_def.quant_param->scale, bias_scale_vals));
  }

  const size_t num_elems = bias_info.shape[0];
  RETURN_IF_NOT(raw_bias_bytes.size() == num_elems * sizeof(int32_t), "QNN EP: FP16 Conv bias size mismatch");
  RETURN_IF_NOT(bias_scale_vals.size() <= 1 || bias_scale_vals.size() == num_elems,
                "QNN EP: FP16 Conv bias scale count must be 1 (per-tensor) or OC (per-channel)");

  std::vector<uint8_t> fp16_bias_bytes;
  RETURN_IF_ERROR(utils::DequantizeInt32BiasToFp16(raw_bias_bytes, bias_scale_vals, fp16_bias_bytes));

  const std::string fp16_bias_name = utils::NodeUnitBaseName(node_unit) + "_bias_fp16";
  return qnn_model_wrapper.AddStaticBiasTensor(fp16_bias_name, bias_info.shape, QNN_DATATYPE_FLOAT_16,
                                               QnnQuantParamsWrapper(), std::move(fp16_bias_bytes), input_names);
}

Ort::Status ConvOpBuilder::ProcessConvBias(QnnModelWrapper& qnn_model_wrapper,
                                           const OrtNodeUnit& node_unit,
                                           const Ort::Logger& logger,
                                           const std::vector<OrtNodeUnitIODef>& inputs,
                                           bool is_bq_weight,
                                           bool use_lpbq_path,
                                           std::vector<std::string>& input_names) const {
  // BQ FP16 path.
  if (is_bq_weight && !use_lpbq_path) {
    return ProcessBqFp16Bias(qnn_model_wrapper, node_unit, inputs[2], input_names);
  }

  // Read the activation's quant params from the tensor actually bound to input_names[0], not
  // inputs[0]: a mixed-precision Conv rebinds input_names[0] to a Converted activation with a
  // rescaled quant encoding (see ProcessConv2D3DInputs), and the bias scale must match that.
  const auto& activation_wrapper = qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]);
  const QnnQuantParamsWrapper& input0_quant_param = activation_wrapper.GetQnnQuantParams();
  TensorInfo input1_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], input1_info));

  // LPBQ and per-tensor/per-channel path: use shared quantized op bias processing.
  // This handles: INT32 quantized (check/requantize if mismatch), float (quantize).
  // non-initializer or unquantized (pass through normally).
  bool was_handled = false;
  RETURN_IF_ERROR(utils::ProcessBiasForQuantizedOp(qnn_model_wrapper, logger, node_unit, inputs[2],
                                                   input0_quant_param, input1_info.quant_param,
                                                   input_names, was_handled));
  if (was_handled) {
    return Ort::Status();
  }

  // Process bias normally: non-initializer, or activation/weight not quantized.
  return ProcessInput(qnn_model_wrapper, inputs[2], logger, input_names);
}

// In a mixed precision model, a Conv whose activation is widened to its output's precision (e.g. uint8 -> uint16)
// gets a finer activation scale, so its bias (quantized at activation_scale * weight_scale) needs proportionally
// larger int32 values and can overflow int32. Such a bias must never be silently clamped. When it would overflow,
// the Conv runs in FP16 instead (HTP has an all-FP16 configuration for Conv2d, DepthWiseConv2d, Conv3d,
// TransposeConv2d and TransposeConv3d), and only stays on CPU when FP16 cannot represent it:
//  - the weight is not a constant, so it cannot be dequantized when the graph is built, or
//  - a weight or bias value is outside the finite FP16 range.
//
// kQuantized also covers every Conv with no widened, requantized bias at all: no bias input, not an NPU backend,
// float or matching-precision activation/output, or a block-quantized weight (its bias takes a separate path).
//
// The decision reads only the node unit's own definitions, so it is the same in the first (NCHW) GetCapability
// pass, where no QNN tensor exists yet, in the second (NHWC) pass and in ProcessInputs.
static Ort::Status DecideConvBiasPlan(QnnModelWrapper& qnn_model_wrapper,
                                      const OrtNodeUnit& node_unit,
                                      Qnn_DataType_t declared_output_dtype,
                                      ConvBiasDecision& decision) {
  decision = ConvBiasDecision{};
  const auto& inputs = node_unit.Inputs();
  // No bias: nothing to overflow. Not an NPU backend: the activation is never widened.
  if (inputs.size() != 3 || !IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())) {
    return Ort::Status();
  }

  // Read from the node unit's own definitions, not from QNN tensors, so the answer is the same in the first
  // (NCHW) GetCapability pass, where no tensor exists yet, and in ProcessInputs.
  TensorInfo act_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], act_info));
  if (utils::FixedPointBitWidth(act_info.qnn_data_type) == 0 ||
      utils::FixedPointBitWidth(declared_output_dtype) == 0 || !act_info.quant_param.IsPerTensor()) {
    return Ort::Status();
  }

  if (utils::FixedPointBitWidth(act_info.qnn_data_type) == utils::FixedPointBitWidth(declared_output_dtype)) {
    return Ort::Status();
  }

  TensorInfo weight_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], weight_info));
  // Only per-tensor and per-channel weights reach the bias quantization checked here. Block-quantized weights
  // (BLOCK, BW_FLOAT_BLOCK, LPBQ) keep their bias on a separate path.
  if (!weight_info.quant_param.IsPerTensor(/*include_bw*/ true) && !weight_info.quant_param.IsPerChannel()) {
    return Ort::Status();
  }

  float post_convert_scale = 0.0f;
  RETURN_IF_ERROR(utils::GetPostConvertActivationScale(act_info.qnn_data_type, act_info.quant_param,
                                                       declared_output_dtype, post_convert_scale));
  bool saturates = false;
  RETURN_IF_ERROR(utils::BiasRequantizationSaturates(qnn_model_wrapper, inputs[2], weight_info.quant_param,
                                                     post_convert_scale, saturates));
  if (!saturates) {
    return Ort::Status();
  }

  // From here the bias overflows: build the Conv in FP16 unless FP16 cannot represent it.
  const auto stay_on_cpu = [&node_unit, &decision](const std::string& reason) {
    decision.plan = ConvBiasPlan::kCpu;
    decision.cpu_reason = "QNN EP: " + node_unit.OpType() + " " + node_unit.Name() +
                          " has a bias that would overflow int32 after the activation is widened, and " + reason +
                          ", so the node stays on CPU.";
    return Ort::Status();
  };

  // The FP16 Conv dequantizes the weight when the graph is built, so the weight must be a constant.
  if (!weight_info.is_initializer) {
    return stay_on_cpu("the weight is not a constant, so it cannot be converted to FP16");
  }

  // The weight and bias become FP16 constants, so every value must be finite in FP16.
  static const float kFp16MaxFinite = Ort::Float16_t::FromBits(Ort::Float16_t::kMaxValueBits).ToFloat();
  for (const auto* def : {&inputs[1], &inputs[2]}) {
    float max_abs = 0.0f;
    bool is_supported = false;
    RETURN_IF_ERROR(utils::GetConstantMaxAbs(qnn_model_wrapper, *def, max_abs, is_supported));
    if (!is_supported) {
      return stay_on_cpu(def->name + " cannot be read as a constant");
    }
    if (!(max_abs <= kFp16MaxFinite)) {
      return stay_on_cpu(def->name + " has a value outside the FP16 range (|x| = " + std::to_string(max_abs) + ")");
    }
  }

  decision.plan = ConvBiasPlan::kFp16;
  return Ort::Status();
}

// Adds the FP16 bias of the FP16 Conv fallback: an int32 bias is dequantized with its own scales, a float32 bias
// is converted directly.
static Ort::Status ProcessFp16FallbackBias(QnnModelWrapper& qnn_model_wrapper,
                                           const OrtNodeUnit& node_unit,
                                           const OrtNodeUnitIODef& bias_def,
                                           std::vector<std::string>& input_names) {
  TensorInfo bias_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(bias_def, bias_info));
  if (bias_info.qnn_data_type != QNN_DATATYPE_FLOAT_32) {
    return ProcessBqFp16Bias(qnn_model_wrapper, node_unit, bias_def, input_names);
  }

  RETURN_IF_NOT(bias_info.is_initializer, "QNN EP: FP16 Conv fallback bias must be a constant initializer");
  std::vector<uint8_t> raw_bias_bytes;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(bias_info.initializer_tensor, raw_bias_bytes));
  const size_t num_elems = bias_info.shape[0];
  RETURN_IF_NOT(raw_bias_bytes.size() == num_elems * sizeof(float), "FP16 Conv fallback bias size mismatch");

  std::vector<uint8_t> fp16_bias_bytes(num_elems * sizeof(uint16_t));
  const auto* f32_ptr = reinterpret_cast<const float*>(raw_bias_bytes.data());
  auto* u16_ptr = reinterpret_cast<uint16_t*>(fp16_bias_bytes.data());
  for (size_t i = 0; i < num_elems; ++i) {
    const Ort::Float16_t fp16_val(f32_ptr[i]);
    std::memcpy(&u16_ptr[i], &fp16_val.val, sizeof(uint16_t));
  }

  const std::string fp16_bias_name = utils::NodeUnitBaseName(node_unit) + "_bias_fp16";
  return qnn_model_wrapper.AddStaticBiasTensor(fp16_bias_name, bias_info.shape, QNN_DATATYPE_FLOAT_16,
                                               QnnQuantParamsWrapper(), std::move(fp16_bias_bytes), input_names);
}

Ort::Status ConvOpBuilder::ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger,
                                         std::vector<std::string>& input_names,
                                         bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() >= 2, "Expecting at least two inputs.");

  std::vector<uint32_t> input0_shape;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(inputs[0].shape, input0_shape),
                "QNN EP: Cannot get shape for first input");

  if (input0_shape.size() == 3) {
    return ProcessConv1DInputs(qnn_model_wrapper, node_unit, logger, input_names, do_op_validation);
  } else if (input0_shape.size() == 4 || input0_shape.size() == 5) {
    return ProcessConv2D3DInputs(qnn_model_wrapper, node_unit, logger, input_names, do_op_validation);
  }

  return MAKE_EP_FAIL("QNN Conv only supports 3D(rank 5), 2D (rank 4) or 1D (rank 3) inputs.");
}

Ort::Status ConvOpBuilder::ProcessConv2D3DInputs(QnnModelWrapper& qnn_model_wrapper,
                                                 const OrtNodeUnit& node_unit,
                                                 const Ort::Logger& logger,
                                                 std::vector<std::string>& input_names,
                                                 bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();
  const size_t num_inputs = inputs.size();
  OnnxConvType conv_type = {};
  RETURN_IF_ERROR(GetOnnxConvType(node_unit.OpType(), conv_type));

  RETURN_IF_NOT(num_inputs >= 2, "Expecting at least two inputs.");  // Checked by IsOpSupported.

  //
  // Input 0
  //
  RETURN_IF_ERROR(ProcessInput(qnn_model_wrapper, inputs[0], logger, input_names));
  const std::string act_name = input_names[0];  // activation (input 0)
  const auto& act_wrapper = qnn_model_wrapper.GetQnnTensorWrapper(act_name);
  Qnn_DataType_t act_dtype = act_wrapper.GetTensorDataType();

  // Convert a mixed-precision activation/output pair before Conv runs.
  bool use_fp16_fallback = false;
  if (IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())) {
    // 1. Read the Conv's own declared (Q-node) output precision.
    const auto& conv_output = node_unit.Outputs()[0];
    Qnn_DataType_t declared_output_dtype = QNN_DATATYPE_FLOAT_32;
    RETURN_IF_ERROR(utils::GetQnnDataType(conv_output.quant_param.has_value(), conv_output.type,
                                          declared_output_dtype));
    ConvBiasDecision bias_decision;
    RETURN_IF_ERROR(DecideConvBiasPlan(qnn_model_wrapper, node_unit, declared_output_dtype, bias_decision));
    // IsOpSupported already rejected a kCpu Conv before layout transform, so this only guards against misuse.
    RETURN_IF(bias_decision.plan == ConvBiasPlan::kCpu, bias_decision.cpu_reason.c_str());
    use_fp16_fallback = bias_decision.plan == ConvBiasPlan::kFp16;
    if (use_fp16_fallback) {
      if (!do_op_validation) {
        ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_WARNING,
                    (node_unit.OpType() + " " + node_unit.Name() +
                     ": bias would overflow int32 at the widened activation scale, running it in FP16.")
                        .c_str());
      }
      // FP16 Conv: the weight and bias are emitted as FP16 below, and the output is quantized back.
      const std::string fp16_act_name = utils::UniqueNameGenerator().New(act_name, "_fp16");
      RETURN_IF_ERROR(qnn_model_wrapper.AddDequantizeNode(act_name, fp16_act_name, QNN_DATATYPE_FLOAT_16,
                                                          std::vector<uint32_t>(act_wrapper.GetTensorDims()),
                                                          do_op_validation));
      input_names[0] = fp16_act_name;
    } else {
      // 2. Convert the activation to the output's precision before Conv consumes it, so Conv computes and emits
      // natively at declared_output_dtype. A 16-bit activation feeding an 8-bit output is left to
      // AddOpWithQuantizedOutput, which computes Conv at 16-bit and narrows only the output.
      RETURN_IF_ERROR(utils::ConvertInputToPrecision(qnn_model_wrapper, node_unit, input_names[0],
                                                     declared_output_dtype, do_op_validation));
    }
    act_dtype = qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetTensorDataType();
  }

  // Detect block-quantized weight. Per ONNX opset 21, the scale rank equals the weight rank
  // with scale_shape[1] < weight_shape[1] (the blocked IC axis). Weight is always NCHW
  // [OC,IC,H,W] in both NCHW and NHWC domains; IC at index 1, so scale_shape[1] == num_blocks_per_oc.
  bool is_bq_weight = false;
  std::vector<int64_t> bq_scale_shape;
  if (IsNpuBackend(qnn_model_wrapper.GetQnnBackendType()) &&
      inputs[1].quant_param.has_value() && inputs[1].quant_param->scale != nullptr) {
    bq_scale_shape = utils::GetInitializerShape(inputs[1].quant_param->scale,
                                                qnn_model_wrapper.GetOrtApi());
    std::vector<uint32_t> bq_weight_shape;
    if (qnn_model_wrapper.GetOnnxShape(inputs[1].shape, bq_weight_shape) &&
        bq_scale_shape.size() > 1 &&
        bq_weight_shape.size() == 4) {  // BQ only for Conv2D (rank-4 weight); not Conv3D (rank-5)
      // Weight is NCHW [OC,IC,H,W]: IC is always at index 1.
      is_bq_weight = (bq_scale_shape.size() == bq_weight_shape.size() &&
                      bq_scale_shape[1] < static_cast<int64_t>(bq_weight_shape[1]));
    }
  }

  const std::string& input1_name = inputs[1].name;
  TensorInfo input_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], input_info));

  // use_lpbq_path: take the BLOCKWISE_EXPANSION (LPBQ) kernel path instead of BW_FLOAT_BLOCK.
  // All four conditions must hold:
  //   1. NPU backend - LPBQ is an HTP-only encoding.
  //   2. 16-bit quantized activation (uint16/int16) - LPBQ requires INT16 activation input.
  //   3. Weight is a constant initializer - dynamic weights cannot be LPBQ-encoded at graph-prepare time.
  //   4. Weight quant params are LPBQ - enable_block_quant_weight_optimization=1 and INT4 weight with symmetric ZPs.
  const bool use_lpbq_path = IsNpuBackend(qnn_model_wrapper.GetQnnBackendType()) &&
                             utils::IsQuant16bit(act_dtype) &&
                             input_info.is_initializer &&
                             input_info.quant_param.IsLPBQ();

  // For logging and debugging purposes.
  if (is_bq_weight) {
    if (use_lpbq_path) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                  ("Conv weight encoding: LPBQ (BLOCKWISE_EXPANSION) for " + input1_name).c_str());
    } else {
      const char* reason = !IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())
                               ? "non-NPU backend"
                           : !utils::IsQuant16bit(act_dtype)
                               ? "activation not 16-bit quantized"
                           : !input_info.is_initializer
                               ? "weight is not a constant initializer"
                           : !input_info.quant_param.IsLPBQ()
                               ? "weight quant params not LPBQ (enable_block_quant_weight_optimization=0, non-INT4, or asymmetric ZP)"
                               : "unknown";
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                  ("Conv weight encoding: non-LPBQ block-quant path for " + input1_name +
                   " [LPBQ skipped: " + reason + "] — native BQ (BLOCK) vs BW_FLOAT_BLOCK is decided below")
                      .c_str());
    }
  }

  if (is_bq_weight && !use_lpbq_path) {
    RETURN_IF_NOT(input_info.is_initializer, "QNN EP: BQ Conv weight must be a constant initializer");

    // Activation handling: the non-native BQ kernel (BW_FLOAT_BLOCK) requires FP16, so INT16 → FP16 via
    // Dequantize. The native BQ kernel (ENCODING_BLOCK) consumes INT16 directly and needs no Dequantize.
    // The insertion is deferred until the offsets are known, since offset symmetry is one of the
    // native-BQ preconditions checked by bq::IsHTPSupportedNativeBQ below.

    // Common: transpose weight data from OIHW→HWIO (or IOHW→HWIO for ConvTranspose).
    // TransposeFromNchwToHwcn unpacks INT4 to INT8 internally (1 byte per element).
    const bool is_3d = (input_info.shape.size() == 5);
    std::vector<uint8_t> unpacked_tensor;
    if (conv_type == OnnxConvType::kConv) {
      RETURN_IF_ERROR(utils::TransposeFromNchwToHwcn(qnn_model_wrapper,
                                                     input_info.initializer_tensor,
                                                     unpacked_tensor, is_3d));
    } else {
      RETURN_IF_ERROR(utils::TransposeFromCnhwToHwcn(qnn_model_wrapper,
                                                     input_info.initializer_tensor,
                                                     unpacked_tensor, is_3d));
    }
    std::vector<uint32_t> hwcn_shape(input_info.shape.size());
    if (conv_type == OnnxConvType::kConv) {
      RETURN_IF_ERROR(utils::NchwShapeToHwcn<uint32_t>(input_info.shape, hwcn_shape));
    } else {
      RETURN_IF_ERROR(utils::CnhwShapeToHwcn<uint32_t>(input_info.shape, hwcn_shape));
    }
    Qnn_TensorType_t tensor_type = qnn_model_wrapper.GetTensorType(input1_name);

    // BQ path: manually build QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK quant params.
    const int64_t OC = static_cast<int64_t>(input_info.shape[0]);
    const int64_t IC = static_cast<int64_t>(input_info.shape[1]);
    const int64_t nb = bq_scale_shape[1];  // num_blocks_per_oc
    int64_t block_size = 0;
    RETURN_IF_ERROR(bq::ResolveBlockSize(inputs[1], IC, nb, "Conv", block_size));
    const uint32_t bitwidth = bq::GetBQBitwidth(inputs[1].type);

    // For unsigned types (UINT2/UINT4/UINT8), shift weight data to the signed domain.
    const bool is_unsigned_weight = bq::IsUnsignedBQType(inputs[1].type);
    if (is_unsigned_weight) {
      RETURN_IF_ERROR(utils::TransformUnsignedToSignedFixedPoint(unpacked_tensor,
                                                                 static_cast<int64_t>(bitwidth)));
    }

    // QNN BW_FLOAT_BLOCK blockSize for HWCN weight: {1, 1, block_size, 1}.
    // Each block spans block_size consecutive IC elements; H and W dimensions are not blocked.
    const std::vector<uint32_t> block_size_arr = {1u, 1u, static_cast<uint32_t>(block_size), 1u};

    // Read ONNX per-block float scales: flat [OC * nb] in OC-major order.
    // QNN BW_FLOAT_BLOCK expects scales in [OC, nb] order — same as ONNX, no reordering needed.
    std::vector<float> scales_qnn;
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackScales(inputs[1].quant_param->scale, scales_qnn));
    RETURN_IF_NOT(static_cast<int64_t>(scales_qnn.size()) == OC * nb,
                  "QNN EP: BQ Conv scale size mismatch");

    // Float offsets in [OC, nb] order.
    std::vector<float> offsets_qnn;
    RETURN_IF_ERROR(bq::ComputeBQOffsets(qnn_model_wrapper, inputs[1].quant_param->zero_point,
                                         is_unsigned_weight, bitwidth, OC * nb, offsets_qnn));

    // Prefer the HTP native BQ kernel (QNN_QUANTIZATION_ENCODING_BLOCK) when the BQ parameters satisfy its
    // constraints: it consumes the INT16 activation and produces an INT16 output directly, avoiding the
    // INT16→FP16 activation Dequantize and FP16→INT16 output Quantize that BW_FLOAT_BLOCK requires.
    // Restricted to the bias-less case (num_inputs < 3): with a bias present the BW_FLOAT_BLOCK path also
    // dequantizes the INT32 bias to FP16 (see ProcessConv2D3DBias), which the native kernel does not expect.
    const bool is_supported_native_bq = num_inputs < 3 &&
                                        bq::IsHTPSupportedNativeBQ(qnn_model_wrapper.GetHtpArch(),
                                                                   act_dtype,
                                                                   bitwidth,
                                                                   static_cast<uint32_t>(block_size),
                                                                   static_cast<uint32_t>(OC),
                                                                   gsl::span<const float>(offsets_qnn));

    QnnQuantParamsWrapper bq_quant_params;
    if (is_supported_native_bq) {
      // Native BQ requires symmetric quantization; IsHTPSupportedNativeBQ has verified all offsets are zero.
      const std::vector<int32_t> offsets_sym(offsets_qnn.size(), 0);
      bq_quant_params = QnnQuantParamsWrapper::Block(gsl::span<const float>(scales_qnn),
                                                     gsl::span<const int32_t>(offsets_sym),
                                                     gsl::span<const uint32_t>(block_size_arr));
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  ("Conv weight encoding: native BQ (BLOCK) for " + input1_name).c_str());
    } else {
      bq_quant_params = QnnQuantParamsWrapper::BwFloatBlock(gsl::span<const float>(scales_qnn),
                                                            gsl::span<const float>(offsets_qnn),
                                                            bitwidth,
                                                            gsl::span<const uint32_t>(block_size_arr));
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  ("Conv weight encoding: BW_FLOAT_BLOCK for " + input1_name).c_str());

      // Non-native BQ kernel computes in FP16, so dequantize the INT16 activation first.
      if (utils::IsQuant16bit(act_dtype)) {
        // Reuse the original DequantizeLinear output name for the FP16 tensor so the QNN graph
        // stays aligned with the ONNX graph naming.
        const std::string fp16_act_name = Ort::ConstNode(&node_unit.GetNode()).GetInputs()[0].GetName();
        RETURN_IF_ERROR(bq::AddInt16ToFp16DequantForActivation(qnn_model_wrapper,
                                                               act_name,
                                                               fp16_act_name,
                                                               do_op_validation,
                                                               "Conv"));
        input_names[0] = fp16_act_name;
      }
    }

    // Always use SFIXED_POINT_8: unsigned types are pre-converted by TransformUnsignedToSignedFixedPoint.
    QnnTensorWrapper bq_weight_wrapper(input1_name, tensor_type,
                                       QNN_DATATYPE_SFIXED_POINT_8,
                                       std::move(bq_quant_params),
                                       std::move(hwcn_shape),
                                       std::move(unpacked_tensor));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(bq_weight_wrapper)),
                  "Failed to add BQ Conv weight tensor.");
    input_names.push_back(input1_name);
  } else {
    //
    // Input 1: weight. This input must be transposed manually by QNN EP.
    //
    std::string actual_name = input_info.is_initializer ? input1_name : utils::UniqueNameGenerator().New(input1_name, "_transpose");
    if (use_fp16_fallback) {
      // The FP16 weight must not share a tensor name with another Conv that reads the same initializer quantized.
      actual_name = utils::UniqueNameGenerator().New(node_unit, "_weight_fp16");
    }
    input_names.push_back(actual_name);

    std::vector<uint32_t> actual_shape;
    actual_shape.resize(input_info.shape.size());

    // Change shape to HWCN, it could be initializer or normal input
    if (conv_type == OnnxConvType::kConv) {
      RETURN_IF_ERROR(utils::NchwShapeToHwcn<uint32_t>(input_info.shape, actual_shape));
    } else if (conv_type == OnnxConvType::kConvTranspose) {
      RETURN_IF_ERROR(utils::CnhwShapeToHwcn<uint32_t>(input_info.shape, actual_shape));
    } else {
      return MAKE_EP_FAIL(("QNN EP: Unexpected convolution op type: " + node_unit.OpType()).c_str());
    }

    bool is_3d = (input_info.shape.size() == 5);
    RETURN_IF(is_3d && use_lpbq_path, "LPBQ is only supported for Conv2d (rank-4 weights)");

    std::vector<uint8_t> unpacked_tensor;
    if (input_info.is_initializer) {
      // Get transposed initializer bytes.
      if (conv_type == OnnxConvType::kConv) {
        RETURN_IF_ERROR(utils::TransposeFromNchwToHwcn(qnn_model_wrapper, input_info.initializer_tensor, unpacked_tensor, is_3d));
      } else if (conv_type == OnnxConvType::kConvTranspose) {
        RETURN_IF_ERROR(utils::TransposeFromCnhwToHwcn(qnn_model_wrapper, input_info.initializer_tensor, unpacked_tensor, is_3d));
      } else {
        return MAKE_EP_FAIL(("QNN EP: Unexpected convolution op type: " + node_unit.OpType()).c_str());
      }

      // Transpose quantization parameter's axis if this is using per-channel or LPBQ quantization.
      if (input_info.quant_param.IsPerChannel() || use_lpbq_path) {
        std::vector<size_t> perm;
        if (is_3d) {
          perm = conv_type == OnnxConvType::kConv ? nchw2hwcn_perm_3d : cnhw2hwcn_perm_3d;
        } else {
          perm = conv_type == OnnxConvType::kConv ? nchw2hwcn_perm : cnhw2hwcn_perm;
        }
        std::vector<size_t> perm_inv(perm.size());
        RETURN_IF_ERROR(utils::InvertPerm<size_t>(perm, perm_inv));
        RETURN_IF_ERROR(input_info.quant_param.HandleTranspose<size_t>(perm_inv));
      }
    } else {
      // Add transpose node above weight input.
      RETURN_IF(input_info.quant_param.IsPerChannel() || use_lpbq_path,
                "Non-constant Conv inputs only support per-tensor quantization");
      bool is_graph_input = qnn_model_wrapper.IsGraphInput(input1_name);
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Add HWCN Transpose node after input: " + input1_name).c_str());

      if (!qnn_model_wrapper.IsQnnTensorWrapperExist(input1_name)) {
        QnnTensorWrapper weight_tensor_wrapper;
        RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(inputs[1], weight_tensor_wrapper));
        RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(weight_tensor_wrapper)), "Failed to add weight tensor.");
      }

      if (conv_type == OnnxConvType::kConv) {
        RETURN_IF_ERROR(qnn_model_wrapper.AddNchwToHwcnTranspose(node_unit.Index(),
                                                                 input1_name,
                                                                 actual_name,
                                                                 input_info.shape,
                                                                 actual_shape,
                                                                 input_info.qnn_data_type,
                                                                 input_info.quant_param,
                                                                 do_op_validation,
                                                                 is_graph_input,
                                                                 false,
                                                                 is_3d));
      } else if (conv_type == OnnxConvType::kConvTranspose) {
        RETURN_IF_ERROR(qnn_model_wrapper.AddCnhwToHwcnTranspose(node_unit.Index(),
                                                                 input1_name,
                                                                 actual_name,
                                                                 input_info.shape,
                                                                 actual_shape,
                                                                 input_info.qnn_data_type,
                                                                 input_info.quant_param,
                                                                 do_op_validation,
                                                                 is_graph_input,
                                                                 false,
                                                                 is_3d));
      } else {
        return MAKE_EP_FAIL(("QNN EP: Unexpected convolution op type: " + node_unit.OpType()).c_str());
      }
    }

    if (use_fp16_fallback) {
      std::vector<uint8_t> fp16_weight;
      RETURN_IF_ERROR(utils::DequantizeToFp16(unpacked_tensor, actual_shape, input_info.quant_param,
                                              input_info.qnn_data_type, fp16_weight));
      QnnTensorWrapper fp16_tensorwrapper(actual_name, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_16,
                                          QnnQuantParamsWrapper(), std::move(actual_shape), std::move(fp16_weight));
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fp16_tensorwrapper)), "Failed to add tensor.");
    } else {
      Qnn_TensorType_t tensor_type = qnn_model_wrapper.GetTensorType(actual_name);
      QnnTensorWrapper input_tensorwrapper(actual_name, tensor_type, input_info.qnn_data_type,
                                           std::move(input_info.quant_param),
                                           std::move(actual_shape), std::move(unpacked_tensor));
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(input_tensorwrapper)), "Failed to add tensor.");
    }

    // Workaround that inserts a QNN Convert op before input[1] (converts from quantized uint16 to signed symmetric int16)
    // to avoid a QNN validation failure.
    //
    // QNN graph WITHOUT workaround (fails validation):
    //     input_0_uint16 ---> Conv ---> output_uint16
    //                         ^
    //                         |
    //     input_1_uint16 -----+
    //
    // QNN graph WITH workaround (passes validation):
    //     input_0_uint16 ----------------------> Conv ---> output_uint16
    //                                            ^
    //                                            |
    //     input_1_uint16 --> Convert(to int16) --+

    std::string weight_input_name = input_names.back();
    const auto& weight_tensor_wrapper = qnn_model_wrapper.GetQnnTensorWrapper(weight_input_name);

    if (weight_tensor_wrapper.GetTensorDataType() == QNN_DATATYPE_UFIXED_POINT_16) {
      const auto& quant_param_wrapper = weight_tensor_wrapper.GetQnnQuantParams();
      const Qnn_QuantizeParams_t& quant_param = quant_param_wrapper.Get();
      const auto& transformed_input1_shape = weight_tensor_wrapper.GetTensorDims();

      RETURN_IF_NOT(quant_param_wrapper.IsPerTensor(),
                    "Conv's INT16 weight inputs only support INT16 per-tensor quantization");

      // Insert Convert op after Weight, replacing the weight name (last element) in place.
      std::string convert_output_name = utils::UniqueNameGenerator().New(weight_input_name, "_convert");

      RETURN_IF_ERROR(utils::InsertConvertOp(qnn_model_wrapper,
                                             weight_input_name,
                                             convert_output_name,
                                             QNN_DATATYPE_UFIXED_POINT_16,
                                             QNN_DATATYPE_SFIXED_POINT_16,
                                             quant_param.scaleOffsetEncoding.offset,
                                             quant_param.scaleOffsetEncoding.scale,
                                             transformed_input1_shape,
                                             true,  // Symmetric
                                             do_op_validation));
      input_names.back() = convert_output_name;
    }
  }  // end else (non-BQ weight path)

  //
  // Input 2: bias
  //
  const bool has_bias_input = num_inputs == 3;
  if (has_bias_input) {
    if (use_fp16_fallback) {
      RETURN_IF_ERROR(ProcessFp16FallbackBias(qnn_model_wrapper, node_unit, inputs[2], input_names));
    } else {
      RETURN_IF_ERROR(ProcessConvBias(qnn_model_wrapper, node_unit, logger,
                                      inputs, is_bq_weight, use_lpbq_path, input_names));
    }
  }

#if QNN_API_VERSION_MAJOR == 2 && (QNN_API_VERSION_MINOR >= 16 && QNN_API_VERSION_MINOR <= 18)
  if (!has_bias_input && IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())) {
    // Bias is implicit. QNN SDK 2.23/2.24/2.25 (QNN API version 2.16/2.17/2.18) has a validation bug for
    // implicit bias inputs, so provide an explicit bias of all 0 (quantized int32).
    // Read the activation's quant params from the tensor actually bound to input_names[0] (see the
    // matching comment in ProcessConvBias); the bias value is 0 either way, but keep the source consistent.
    const QnnQuantParamsWrapper& input0_quant_param =
        qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetQnnQuantParams();

    TensorInfo input1_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], input1_info));

    if (input0_quant_param.IsPerTensor(/*include_bw*/ true) && input1_info.quant_param.IsQuantized()) {
      const std::string bias_name = qnn::utils::UniqueNameGenerator().New(node_unit, "_implicit_bias");
      std::vector<uint32_t> bias_shape = {input1_info.shape[0]};
      RETURN_IF_ERROR(AddZeroBiasInput(qnn_model_wrapper, input0_quant_param, input1_info.quant_param,
                                       std::move(bias_shape), bias_name, logger, input_names));
    }
  }
#endif

  return Ort::Status();
}

Ort::Status ConvOpBuilder::ProcessConv1DInputs(QnnModelWrapper& qnn_model_wrapper,
                                               const OrtNodeUnit& node_unit,
                                               const Ort::Logger& logger,
                                               std::vector<std::string>& input_names,
                                               bool do_op_validation) const {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();
  const auto& inputs = node_unit.Inputs();
  const size_t num_inputs = inputs.size();
  OnnxConvType conv_type = {};
  RETURN_IF_ERROR(GetOnnxConvType(node_unit.OpType(), conv_type));

  RETURN_IF_NOT(num_inputs >= 2, "Expecting at least two inputs.");  // Checked by IsOpSupported.

  //
  // Input 0
  //

  {
    const std::string& input0_name = inputs[0].name;
    TensorInfo input0_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input0_info));

    const std::string conv_input0_name = input0_info.is_initializer ? input0_name
                                                                    : utils::UniqueNameGenerator().New(input0_name, "_reshape");
    input_names.push_back(conv_input0_name);

    if (!qnn_model_wrapper.IsQnnTensorWrapperExist(conv_input0_name)) {
      std::vector<uint8_t> unpacked_tensor;
      if (input0_info.is_initializer) {
        RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(input0_info.initializer_tensor, unpacked_tensor));
      }

      std::vector<uint32_t> shape = {
          input0_info.shape[0],  // N
          1,                     // Height == 1
          input0_info.shape[1],  // Width
          input0_info.shape[2]   // Channels
      };

      if (!input0_info.is_initializer) {
        RETURN_IF(input0_info.quant_param.IsPerChannel(),
                  "Non-constant Conv inputs only support per-tensor quantization");

        // Add Reshape node to transform 1D input to 2D (i.e., set height to 1).
        // We don't need to do this for initializers, because the number of elements does not change. We can just
        // modify the shape dimensions.
        bool is_graph_input = qnn_model_wrapper.IsGraphInput(input0_name);
        RETURN_IF_ERROR(qnn_model_wrapper.AddReshapeNode(input0_name,
                                                         conv_input0_name,
                                                         input0_info.shape,
                                                         shape,
                                                         input0_info.qnn_data_type,
                                                         input0_info.quant_param,
                                                         do_op_validation,
                                                         is_graph_input));
      } else if (input0_info.quant_param.IsPerChannel()) {
        // The reshape (unsqueeze) may require us to shift the quant parameter's axis.
        RETURN_IF_ERROR(input0_info.quant_param.HandleUnsqueeze<uint32_t>(input0_info.shape, shape));
      }

      Qnn_TensorType_t tensor_type = qnn_model_wrapper.GetTensorType(conv_input0_name);
      QnnTensorWrapper input_tensorwrapper(conv_input0_name, tensor_type, input0_info.qnn_data_type,
                                           std::move(input0_info.quant_param), std::move(shape),
                                           std::move(unpacked_tensor));
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(input_tensorwrapper)), "Failed to add tensor.");
    } else {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Tensor already added, skip it: " + input0_name).c_str());
    }
  }

  //
  // Input 1: weight
  // We need to first reshape the weight in order to handle 1D convolutions with the Conv2d operator.
  // Next, we have to transpose the weight because ORT layout transformations do not change the weight layout.
  //
  {
    const std::string& input1_name = inputs[1].name;
    TensorInfo input_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], input_info));

    std::string conv_weight_input_name = input_info.is_initializer ? input1_name : utils::UniqueNameGenerator().New(input1_name, "_transpose");
    input_names.push_back(conv_weight_input_name);

    // Create the shape after reshaping.
    // Set height to 1 to be able to use 2D convolution.
    // Note: Conv shape is [N,C,1,W]. ConvTranspose shape is [C,N,1,W]
    std::vector<uint32_t> shape_2d = {
        input_info.shape[0],  // N
        input_info.shape[1],  // Channels
        1,                    // Height == 1
        input_info.shape[2],  // Width
    };

    std::vector<uint32_t> final_shape;
    final_shape.resize(4);

    // Create the final shape after the weights are transposed to HWCN.
    if (conv_type == OnnxConvType::kConv) {
      RETURN_IF_ERROR(utils::NchwShapeToHwcn<uint32_t>(shape_2d, final_shape));
    } else if (conv_type == OnnxConvType::kConvTranspose) {
      RETURN_IF_ERROR(utils::CnhwShapeToHwcn<uint32_t>(shape_2d, final_shape));
    } else {
      return MAKE_EP_FAIL(("QNN EP: Unexpected convolution op type: " + node_unit.OpType()).c_str());
    }

    const std::string reshape_output = utils::UniqueNameGenerator().New(input1_name, "_reshape");
    std::vector<uint8_t> unpacked_tensor;
    if (input_info.is_initializer) {
      //
      // Create a reshaped "view" of the initializer tensor with [N, C, 1, W] dims for Conv
      // ([C, N, 1, W] for ConvTranspose).
      //
      std::vector<int64_t> shape_2d_int64;
      shape_2d_int64.resize(4);

      std::transform(shape_2d.begin(), shape_2d.end(), shape_2d_int64.begin(), [](uint32_t dim) -> int64_t {
        return static_cast<int64_t>(dim);
      });

      // The reshape (unsqueeze) may require us to shift the quant parameter's axis.
      if (input_info.quant_param.IsPerChannel()) {
        RETURN_IF_ERROR(input_info.quant_param.HandleUnsqueeze<uint32_t>(input_info.shape, shape_2d));
      }

      //
      // Get transposed initializer bytes.
      //
      std::vector<uint8_t> original_tensor_bytes;
      RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(input_info.initializer_tensor,
                                                              original_tensor_bytes));
      unpacked_tensor.resize(original_tensor_bytes.size());

      const OrtTypeInfo* type_info = nullptr;
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetValueInfoTypeInfo(
          static_cast<const OrtValueInfo*>(input_info.initializer_tensor), &type_info));

      const OrtTensorTypeAndShapeInfo* type_shape = nullptr;
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.CastTypeInfoToTensorInfo(type_info, &type_shape));
      ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      ORT_CXX_RETURN_ON_API_FAIL(ort_api.GetTensorElementType(type_shape, &elem_type));
      const size_t elem_byte_size = qnn::utils::GetElementSizeByType(elem_type);
      RETURN_IF(elem_byte_size == 0,
                ("Can't get element byte size from given ONNX type for initializer " + input1_name).c_str());

      if (conv_type == OnnxConvType::kConv) {
        RETURN_IF_ERROR(utils::TransposeFromNchwToHwcn(std::move(shape_2d_int64), elem_byte_size, original_tensor_bytes,
                                                       unpacked_tensor, /*is_3d*/ false));
      } else if (conv_type == OnnxConvType::kConvTranspose) {
        RETURN_IF_ERROR(utils::TransposeFromCnhwToHwcn(std::move(shape_2d_int64), elem_byte_size, original_tensor_bytes,
                                                       unpacked_tensor, /*is_3d*/ false));
      } else {
        return MAKE_EP_FAIL(("QNN EP: Unexpected convolution op type: " + node_unit.OpType()).c_str());
      }

      // Transpose quantization parameter's axis if this is using per-channel quantization.
      if (input_info.quant_param.IsPerChannel()) {
        const std::vector<size_t>& perm = conv_type == OnnxConvType::kConv ? nchw2hwcn_perm : cnhw2hwcn_perm;
        std::vector<size_t> perm_inv(perm.size());
        RETURN_IF_ERROR(utils::InvertPerm<size_t>(perm, perm_inv));
        RETURN_IF_ERROR(input_info.quant_param.HandleTranspose<size_t>(perm_inv));
      }
    } else {
      // Dynamic weight: Add nodes to reshape to 2D, and then transpose.
      RETURN_IF(input_info.quant_param.IsPerChannel(),
                "Non-constant Conv inputs only support per-tensor quantization");

      if (!qnn_model_wrapper.IsQnnTensorWrapperExist(input1_name)) {
        QnnTensorWrapper weight_tensor_wrapper;
        RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(inputs[1], weight_tensor_wrapper));
        RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(weight_tensor_wrapper)), "Failed to add weight tensor.");
      }

      bool is_graph_input = qnn_model_wrapper.IsGraphInput(input1_name);
      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  ("Adding Reshape (to 2D) and HWCN Transpose node after input: " + input1_name).c_str());
      RETURN_IF_ERROR(qnn_model_wrapper.AddReshapeNode(input1_name,
                                                       reshape_output,
                                                       input_info.shape,
                                                       shape_2d,
                                                       input_info.qnn_data_type,
                                                       input_info.quant_param,
                                                       do_op_validation,
                                                       is_graph_input));
      if (conv_type == OnnxConvType::kConv) {
        RETURN_IF_ERROR(qnn_model_wrapper.AddNchwToHwcnTranspose(node_unit.Index(),
                                                                 reshape_output,
                                                                 conv_weight_input_name,
                                                                 shape_2d,
                                                                 final_shape,
                                                                 input_info.qnn_data_type,
                                                                 input_info.quant_param,
                                                                 do_op_validation,
                                                                 false));
      } else if (conv_type == OnnxConvType::kConvTranspose) {
        RETURN_IF_ERROR(qnn_model_wrapper.AddCnhwToHwcnTranspose(node_unit.Index(),
                                                                 reshape_output,
                                                                 conv_weight_input_name,
                                                                 shape_2d,
                                                                 final_shape,
                                                                 input_info.qnn_data_type,
                                                                 input_info.quant_param,
                                                                 do_op_validation,
                                                                 false));
      } else {
        return MAKE_EP_FAIL(("QNN EP: Unexpected convolution op type: " + node_unit.OpType()).c_str());
      }
    }

    Qnn_TensorType_t tensor_type = qnn_model_wrapper.GetTensorType(conv_weight_input_name);
    QnnTensorWrapper input_tensorwrapper(conv_weight_input_name, tensor_type, input_info.qnn_data_type,
                                         std::move(input_info.quant_param), std::move(final_shape),
                                         std::move(unpacked_tensor));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(input_tensorwrapper)), "Failed to add tensor.");
  }

  //
  // Input 2: bias
  //
  if (num_inputs == 3) {
    RETURN_IF_ERROR(ProcessInput(qnn_model_wrapper, inputs[2], logger, input_names));
  }

  return Ort::Status();
}

Ort::Status ConvOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                       const OrtNodeUnit& node_unit,
                                                       std::vector<std::string>&& input_names,
                                                       const Ort::Logger& logger,
                                                       bool do_op_validation) const {
  const auto& outputs = node_unit.Outputs();

  std::vector<uint32_t> output_shape;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(outputs[0].shape, output_shape), "Cannot get shape");
  const bool is_1d_conv = output_shape.size() == 3;
  const bool is_3d_conv = output_shape.size() == 5;

  OnnxConvType conv_type = {};
  RETURN_IF_ERROR(GetOnnxConvType(node_unit.OpType(), conv_type));

  OrtNodeAttrHelper node_helper(node_unit);
  std::vector<std::string> param_tensor_names;

  const auto& input_0 = node_unit.Inputs()[0];
  const auto& input_1 = node_unit.Inputs()[1];
  std::vector<uint32_t> input_0_shape;  // NHW[D]C
  std::vector<uint32_t> input_1_shape;  // NCHW[D]
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(input_0.shape, input_0_shape), "Cannot get shape");
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(input_1.shape, input_1_shape), "Cannot get shape");

  // Kernel shape
  std::vector<uint32_t> kernel_shape;
  kernel_shape = node_helper.Get("kernel_shape", kernel_shape);
  if (kernel_shape.empty()) {  // infer from weight shape
    kernel_shape.assign(input_1_shape.begin() + 2, input_1_shape.end());
  }
  if (is_1d_conv) {
    // insert Hight = 1 for 1D
    kernel_shape.insert(kernel_shape.begin(), 1);
  }

  // Dilations parameter
  std::vector<uint32_t> dilations;
  dilations.assign(kernel_shape.size(), 1);

  if (conv_type == OnnxConvType::kConv) {
    dilations = node_helper.Get("dilations", dilations);

    // Handle 1D conv by setting height dilation to 1.
    if (dilations.size() == 1) {
      const uint32_t width_dilation = dilations[0];
      dilations.resize(2);
      dilations[0] = 1;  // Height == 1
      dilations[1] = width_dilation;
    }

    QnnParamWrapper dilation_paramwrapper(node_unit.Index(), node_unit.Name(), QNN_OP_CONV_2D_PARAM_DILATION,
                                          {SafeInt<uint32_t>(dilations.size())}, std::vector<uint32_t>(dilations));
    param_tensor_names.push_back(dilation_paramwrapper.GetParamTensorName());
    qnn_model_wrapper.AddParamWrapper(std::move(dilation_paramwrapper));
  }

  // Strides parameter.
  std::vector<uint32_t> strides;
  strides.assign(kernel_shape.size(), 1);
  strides = node_helper.Get("strides", strides);
  {
    // Handle 1D conv by setting the height stride to 1.
    if (strides.size() == 1) {
      const uint32_t width_stride = strides[0];
      strides.resize(2);
      strides[0] = 1;  // Height
      strides[1] = width_stride;
    }

    QnnParamWrapper stride_amount_paramwrapper(node_unit.Index(), node_unit.Name(), QNN_OP_CONV_2D_PARAM_STRIDE,
                                               {SafeInt<uint32_t>(strides.size())}, std::vector<uint32_t>(strides));
    param_tensor_names.push_back(stride_amount_paramwrapper.GetParamTensorName());
    qnn_model_wrapper.AddParamWrapper(std::move(stride_amount_paramwrapper));
  }

  // Output padding parameter. (Only for ConvTranspose)
  std::vector<uint32_t> output_padding;
  output_padding.assign(kernel_shape.size(), 0);
  if (conv_type == OnnxConvType::kConvTranspose) {
    output_padding = node_helper.Get("output_padding", output_padding);

    // Handle 1D conv.
    if (output_padding.size() == 1) {
      const uint32_t width_out_pad = output_padding[0];
      output_padding.resize(2);
      output_padding[0] = 0;  // Height: default output padding of 0
      output_padding[1] = width_out_pad;
    }

    QnnParamWrapper output_padding_paramwrapper(node_unit.Index(), node_unit.Name(), QNN_OP_TRANSPOSE_CONV_2D_PARAM_OUTPUT_PADDING,
                                                {static_cast<uint32_t>(output_padding.size())}, std::vector<uint32_t>(output_padding));
    param_tensor_names.push_back(output_padding_paramwrapper.GetParamTensorName());
    qnn_model_wrapper.AddParamWrapper(std::move(output_padding_paramwrapper));
  }

  // Pads attribute
  {
    std::vector<uint32_t> pads;
    pads.assign(kernel_shape.size() * 2, 0);
    pads = node_helper.Get("pads", pads);
    auto auto_pad = node_helper.Get("auto_pad", std::string("NOTSET"));
    RETURN_IF(auto_pad != "NOTSET" && auto_pad != "SAME_LOWER" && auto_pad != "SAME_UPPER" && auto_pad != "VALID",
              ("QNN Conv operators do not support 'auto_pad' value: " + auto_pad).c_str());

    std::vector<int64_t> output_shape_attribute_value = node_helper.Get("output_shape", std::vector<int64_t>());
    bool has_output_shape_attr = !output_shape_attribute_value.empty();

    if (conv_type == OnnxConvType::kConvTranspose && has_output_shape_attr) {
      // Pads are auto generated using the formula:
      // total_padding[i] = stride[i] * (input_size[i] - 1) + output_padding[i] + ((kernel_shape[i] - 1) * dilations[i] + 1) - output_shape[i]
      // Then distributed using auto_pad rules.

      ORT_CXX_LOG(logger,
                  ORT_LOGGING_LEVEL_VERBOSE,
                  "ConvTranspose with 'output_shape' attribute. Calculating pads since output_shape is specified, pad values are ignored");

      // input_dims for calculation are (H, W, D...) excluding N, C
      std::vector<uint32_t> input_dims(input_0_shape.begin() + 1, input_0_shape.end() - 1);

      if (is_1d_conv) {  // Adjust input_dims and output_shape_attribute_value for 1D conv logic
        input_dims.insert(input_dims.begin(), 1);
        output_shape_attribute_value.insert(output_shape_attribute_value.begin(), 1);
      }

      pads.assign(kernel_shape.size() * 2, 0);  // Reset pads before filling
      size_t rank = input_dims.size();

      RETURN_IF_NOT(rank == output_shape_attribute_value.size(),
                    "QNN EP: ConvTranspose 'output_shape' attribute rank mismatch "
                    "with input dims for padding calculation.");

      for (size_t dim = 0; dim < rank; ++dim) {
        int64_t pad_head = 0;
        int64_t pad_tail = 0;
        AutoPadType pad_type = StringToAutoPadType(auto_pad);  // Use current auto_pad for distribution

        auto total_pad = ComputeTotalPad(input_dims[dim], strides[dim], output_padding[dim],
                                         kernel_shape[dim], dilations[dim], output_shape_attribute_value[dim]);
        DistributePadding(pad_type, total_pad, pad_head, pad_tail);

        pads[dim] = gsl::narrow<uint32_t>(pad_head);
        pads[rank + dim] = gsl::narrow<uint32_t>(pad_tail);
      }

    } else if (auto_pad != "NOTSET") {  // Case: auto_pad is SAME_UPPER/LOWER/VALID, no output_shape attribute
      auto pad_type = qnn::StringToAutoPadType(auto_pad);
      // skip N, C, input0 shape NHWC
      std::vector<uint32_t> input_dims(input_0_shape.begin() + 1, input_0_shape.end() - 1);
      std::vector<uint32_t> output_dims(output_shape.begin() + 1, output_shape.end() - 1);
      if (is_1d_conv) {
        // insert Height = 1 for 1D
        input_dims.insert(input_dims.begin(), 1);
        output_dims.insert(output_dims.begin(), 1);
      }
      size_t rank = input_dims.size();
      for (size_t dim = 0; dim < rank; ++dim) {
        int64_t pad_head = pads[dim];
        int64_t pad_tail = pads[rank + dim];
        if (conv_type == OnnxConvType::kConv) {
          RETURN_IF_ERROR(qnn::ComputePad(input_dims[dim],
                                          strides[dim],
                                          kernel_shape[dim],
                                          dilations[dim],
                                          pad_type,
                                          pad_head,
                                          pad_tail));
        } else if (conv_type == OnnxConvType::kConvTranspose) {
          auto total_pad = qnn::ComputeTotalPad(input_dims[dim], strides[dim], output_padding[dim],
                                                kernel_shape[dim], dilations[dim], output_dims[dim]);
          qnn::DistributePadding(pad_type, total_pad, pad_head, pad_tail);
        }
        pads[dim] = gsl::narrow<uint32_t>(pad_head);
        pads[rank + dim] = gsl::narrow<uint32_t>(pad_tail);
      }
    } else {
      // Handle 1D conv by setting padding for height to 0.
      if (pads.size() == 2) {
        const uint32_t width_pad_begin = pads[0];
        const uint32_t width_pad_end = pads[1];
        pads.resize(4);
        pads[0] = 0;  // Height pad begin: 0
        pads[1] = width_pad_begin;
        pads[2] = 0;  // Height pad end: 0
        pads[3] = width_pad_end;
      }
    }

    ReArrangePads(pads);
    uint32_t pad_size = gsl::narrow<uint32_t>(pads.size() / 2);
    QnnParamWrapper pad_amount_paramwrapper(node_unit.Index(), node_unit.Name(), QNN_OP_CONV_2D_PARAM_PAD_AMOUNT,
                                            {pad_size, 2}, std::move(pads));
    param_tensor_names.push_back(pad_amount_paramwrapper.GetParamTensorName());
    qnn_model_wrapper.AddParamWrapper(std::move(pad_amount_paramwrapper));
  }

  const uint32_t group = node_helper.Get("group", static_cast<uint32_t>(1));
  const uint32_t num_output_channels = output_shape.back();
  uint32_t num_input_channels = 0;
  RETURN_IF_ERROR(GetInputChannelNumber(qnn_model_wrapper, node_unit, num_input_channels));

  // There's DepthWiseConv2d, but no DepthWiseConv3d
  const bool is_depthwise_conv2d = (!is_3d_conv) && (conv_type == OnnxConvType::kConv) &&
                                   (num_input_channels == num_output_channels) &&
                                   (group == num_output_channels);

  if (!is_depthwise_conv2d) {  // DepthWiseConv2d does not need a group parameter.
    RETURN_IF_ERROR(AddQnnScalar<uint32_t>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(), group,
                                           QNN_OP_CONV_2D_PARAM_GROUP, param_tensor_names));
  } else {
    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Using DepthWiseConv2d instead of Conv2d for node " + node_unit.Name()).c_str());
  }

  // reuse_sparse_indices parameter: only for Conv2d and Conv3d (not DepthWiseConv2d, not ConvTranspose).
  // Defaults to false. Set to true when the same sparse weight indices are reused across inference calls.
  if (conv_type == OnnxConvType::kConv && !is_depthwise_conv2d) {
    Qnn_Scalar_t reuse_sparse_scalar = QNN_SCALAR_INIT;
    reuse_sparse_scalar.dataType = QNN_DATATYPE_BOOL_8;
    reuse_sparse_scalar.bool8Value = 0;
    const char* param_name = is_3d_conv ? QNN_OP_CONV_3D_PARAM_REUSE_SPARSE_INDICIES
                                        : QNN_OP_CONV_2D_PARAM_REUSE_SPARSE_INDICES;
    QnnParamWrapper reuse_sparse_paramwrapper(node_unit.Index(), node_unit.Name(),
                                              param_name, reuse_sparse_scalar);
    param_tensor_names.push_back(reuse_sparse_paramwrapper.GetParamTensorName());
    qnn_model_wrapper.AddParamWrapper(std::move(reuse_sparse_paramwrapper));
  }

  std::string output_node_type;
  if (is_3d_conv) {
    if (conv_type == OnnxConvType::kConv) {
      output_node_type = QNN_OP_CONV_3D;
    } else {
      output_node_type = QNN_OP_TRANSPOSE_CONV_3D;
    }
  } else {
    output_node_type = is_depthwise_conv2d ? QNN_OP_DEPTH_WISE_CONV_2D : GetQnnOpType(node_unit.OpType());
  }

  QnnQuantParamsWrapper output_quantize_param;
  RETURN_IF_ERROR(output_quantize_param.Init(qnn_model_wrapper, outputs[0]));
  bool is_quantized_tensor = outputs[0].quant_param.has_value();

  ONNXTensorElementDataType output_type = outputs[0].type;
  Qnn_DataType_t qnn_data_type = QNN_DATATYPE_FLOAT_32;
  RETURN_IF_ERROR(utils::GetQnnDataType(is_quantized_tensor, output_type, qnn_data_type));

  const Qnn_DataType_t activation_qnn_data_type =
      qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetTensorDataType();

  // Detect the non-native BQ Conv from the weight tensor's quant encoding.
  // native BQ (BLOCK)             : Conv outputs INT16 → standard quantized output path.
  // non-native BQ (BW_FLOAT_BLOCK): Conv outputs FP16 → need FP16 intermediate + Quantize(FP16→INT16).
  // LPBQ (BLOCKWISE_EXPANSION)    : Conv outputs INT16 → standard quantized output path.
  // NOTE: IsBlockQuantized() is true for both BLOCK and BW_FLOAT_BLOCK, so match the encoding directly.
  // input_names[1] is the weight — IsOpSupported guarantees Conv has >= 2 inputs.
  bool is_bw_float_block = false;
  if (qnn_model_wrapper.IsQnnTensorWrapperExist(input_names[1])) {
    const auto& quant_params = qnn_model_wrapper.GetQnnTensorWrapper(input_names[1]).GetQnnQuantParams().Get();
    is_bw_float_block = quant_params.encodingDefinition == QNN_DEFINITION_DEFINED &&
                        quant_params.quantizationEncoding == QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK;
  }

  const auto& output_name = outputs[0].name;
  if (is_1d_conv) {
    const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(output_name);
    std::vector<uint32_t> output_shape_2d = {
        output_shape[0],  // N
        1,                // H == 1
        output_shape[1],  // W
        output_shape[2],  // C
    };
    const std::string conv_output_name = utils::UniqueNameGenerator().New(output_name, "_conv");
    RETURN_IF_ERROR(utils::AddOpWithQuantizedOutput(qnn_model_wrapper, utils::UniqueNameGenerator().New(node_unit),
                                                    output_node_type, std::move(input_names),
                                                    std::move(param_tensor_names), conv_output_name,
                                                    QNN_TENSOR_TYPE_NATIVE, qnn_data_type,
                                                    output_quantize_param.Copy(),
                                                    std::vector<uint32_t>(output_shape_2d),
                                                    activation_qnn_data_type, do_op_validation));

    // Add Reshape to convert QNN Conv2d/TransposeConv2d/DepthWiseConv2d output back to 1D.
    RETURN_IF_ERROR(qnn_model_wrapper.AddReshapeNode(conv_output_name,
                                                     output_name,
                                                     output_shape_2d,
                                                     output_shape,
                                                     qnn_data_type,
                                                     output_quantize_param,
                                                     do_op_validation,
                                                     false,
                                                     is_graph_output));
  } else {
    const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(output_name);
    Qnn_TensorType_t tensor_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;

    // FP16 Conv: the non-native BQ kernel, or the FP16 fallback for an overflowing bias. The fallback is the only
    // path that emits an FP16 weight under a quantized output, so the weight dtype identifies it.
    const bool is_fp16_weight_conv =
        qnn_model_wrapper.IsQnnTensorWrapperExist(input_names[1]) &&
        qnn_model_wrapper.GetQnnTensorWrapper(input_names[1]).GetTensorDataType() == QNN_DATATYPE_FLOAT_16;
    if ((is_bw_float_block || is_fp16_weight_conv) && is_quantized_tensor) {
      // Both FP16 Convs (non-native BQ and the overflowing-bias fallback) output FP16, while downstream QDQ
      // expects the declared quantized type.
      // Emit: Conv (FP16 output) → Quantize (FP16 → declared quantized output).
      // Reuse the original QuantizeLinear input name for the FP16 tensor so the QNN graph
      // stays aligned with the ONNX graph naming.
      const std::string conv_fp16_out = Ort::ConstNode(&node_unit.GetNode()).GetOutputs()[0].GetName();
      QnnTensorWrapper fp16_out_wrapper(conv_fp16_out, QNN_TENSOR_TYPE_NATIVE,
                                        QNN_DATATYPE_FLOAT_16, QnnQuantParamsWrapper(),
                                        std::vector<uint32_t>(output_shape));
      RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fp16_out_wrapper)),
                    "Failed to add FP16 Conv output tensor.");
      RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit),
                                                    QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                    output_node_type,
                                                    std::move(input_names),
                                                    {conv_fp16_out},
                                                    std::move(param_tensor_names),
                                                    do_op_validation),
                    "Failed to add FP16 Conv node.");
      RETURN_IF_ERROR(bq::AddFp16ToInt16QuantizeOutput(qnn_model_wrapper,
                                                       conv_fp16_out, output_name,
                                                       tensor_type, qnn_data_type,
                                                       std::move(output_quantize_param),
                                                       std::move(output_shape), do_op_validation));
    } else {
      RETURN_IF_ERROR(utils::AddOpWithQuantizedOutput(qnn_model_wrapper, utils::UniqueNameGenerator().New(node_unit),
                                                      output_node_type, std::move(input_names),
                                                      std::move(param_tensor_names), output_name, tensor_type,
                                                      qnn_data_type, std::move(output_quantize_param),
                                                      std::move(output_shape), activation_qnn_data_type,
                                                      do_op_validation));
    }
  }

  return Ort::Status();
}

void CreateConvOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<ConvOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
