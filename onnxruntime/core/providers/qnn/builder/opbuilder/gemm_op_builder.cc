// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include <gsl/gsl>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/opbuilder/mixed_precision_convert_utils.h"
#include "core/providers/qnn/builder/qnn_bq_utils.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

namespace {

// Detects a block-quantized Gemm weight B, accounting for transB.
// For transB=0: B is [K, N], scale is [K/block_size, N], blocked on axis 0.
// For transB=1: B is [N, K], scale is [N, K/block_size], blocked on axis 1.
// Both cases: K is the contraction axis (blocked axis). Returns true if blocked weight detected.
bool IsBQGemmWeight(const QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnitIODef& weight,
                    int64_t trans_b) {
  if (!IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())) {
    return false;
  }
  if (!weight.quant_param.has_value() || weight.quant_param->scale == nullptr) {
    return false;
  }
  const auto scale_shape = utils::GetInitializerShape(weight.quant_param->scale, qnn_model_wrapper.GetOrtApi());
  std::vector<uint32_t> weight_shape;
  if (!QnnModelWrapper::GetOnnxShape(weight.shape, weight_shape) || weight_shape.size() != 2) {
    return false;  // BQ only for rank-2 Gemm weight.
  }
  if (scale_shape.size() != 2) {
    return false;
  }
  // For transB=0: B=[K,N], blocked on axis 0 → scale=[num_blocks, N], scale_shape[0] < weight_shape[0].
  // For transB=1: B=[N,K], blocked on axis 1 → scale=[N, num_blocks], scale_shape[1] < weight_shape[1].
  const size_t block_axis = (trans_b == 0) ? 0 : 1;
  return bq::IsBQScale(scale_shape, weight_shape, block_axis);
}

bool IsLPBQGemmWeight(const QnnModelWrapper& qnn_model_wrapper, const OrtNodeUnit& node_unit,
                      const char*& failure_reason) {
  failure_reason = nullptr;
  const auto& inputs = node_unit.Inputs();
  if (inputs.size() < 2 || node_unit.Outputs().empty()) {
    return false;
  }

  TensorInfo weight_info = {};
  const bool has_wt_info = qnn_model_wrapper.GetTensorInfo(inputs[1], weight_info).IsOK();
  if (!has_wt_info || !weight_info.quant_param.IsLPBQ() || !weight_info.is_initializer ||
      weight_info.shape.size() != 2) {
    failure_reason = "weight is not LPBQ";
    return false;
  }

  TensorInfo act_info = {};
  const bool has_act_info = qnn_model_wrapper.GetTensorInfo(inputs[0], act_info).IsOK();
  const bool is_act_int16 = has_act_info && act_info.shape.size() == 2 &&
                            act_info.quant_param.IsQuantized() && utils::IsQuant16bit(act_info.qnn_data_type);
  if (!is_act_int16) {
    failure_reason = "activation must be rank-2 and 16-bit quantized";
    return false;
  }

  TensorInfo output_info = {};
  const bool has_output_info = qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info).IsOK();
  const bool is_output_int16 = has_output_info && output_info.shape.size() == 2 &&
                               output_info.quant_param.IsQuantized() && utils::IsQuant16bit(output_info.qnn_data_type);
  if (!is_output_int16) {
    failure_reason = "output must be rank-2 and 16-bit quantized";
    return false;
  }

  return true;
}

// QNN FullyConnected accepts a vector bias, or a scalar bias for one output channel. Other valid
// ONNX Gemm C broadcasts require a separate ElementWiseAdd.
bool RequiresFcAddDecomposition(const OrtNodeUnit& node_unit, bool is_native_bias) {
  OrtNodeAttrHelper node_helper(node_unit);
  const float beta = node_helper.Get("beta", 1.0f);
  if (node_unit.Inputs().size() != 3 || beta == 0.0f) {
    return false;
  }
  if (is_native_bias) {
    return true;
  }

  std::vector<uint32_t> weight_shape;
  std::vector<uint32_t> bias_shape;
  if (!QnnModelWrapper::GetOnnxShape(node_unit.Inputs()[1].shape, weight_shape) ||
      !QnnModelWrapper::GetOnnxShape(node_unit.Inputs()[2].shape, bias_shape) ||
      weight_shape.size() != 2) {
    return false;
  }

  const int64_t trans_b = node_helper.Get("transB", static_cast<int64_t>(0));
  const uint32_t output_channels = trans_b == 0 ? weight_shape[1] : weight_shape[0];
  return !utils::IsCompatibleFcBiasShape(bias_shape, output_channels);
}

}  // namespace

class GemmOpBuilder : public BaseOpBuilder {
 public:
  GemmOpBuilder() : BaseOpBuilder("GemmOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(GemmOpBuilder);

 protected:
  Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger) const override final ORT_MUST_USE_RESULT;

  Ort::Status ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger,
                            std::vector<std::string>& input_names,
                            bool do_op_validation) const override ORT_MUST_USE_RESULT;

  Ort::Status ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          std::vector<std::string>&& input_names,
                                          const Ort::Logger& logger,
                                          bool do_op_validation) const override ORT_MUST_USE_RESULT;

 private:
  enum class Lowering { kSingle,
                        kLPBQ,
                        kBlockQuantized,
                        kReshaped,
                        kDecomposed };
  struct LoweringPlan {
    Lowering lowering = Lowering::kSingle;
    bool use_matmul = false;
    const char* lpbq_skip_reason = nullptr;
  };

  LoweringPlan GetLoweringPlan(const QnnModelWrapper& qnn_model_wrapper,
                               const OrtNodeUnit& node_unit) const;
  Ort::Status ExplictOpCheck(const OrtNodeUnit& node_unit, const LoweringPlan& plan) const;
  Ort::Status RegisterGemmInput(QnnModelWrapper& qnn_model_wrapper,
                                const OrtNodeUnit& node_unit,
                                size_t input_index,
                                gsl::span<const int64_t> input_trans_flags,
                                const Ort::Logger& logger,
                                std::vector<std::string>& input_names,
                                bool do_op_validation) const ORT_MUST_USE_RESULT;
  // Block-quantized (BW_FLOAT_BLOCK) weight path for Gemm→QNN FullyConnected.
  Ort::Status ProcessInputsForBQGemm(QnnModelWrapper& qnn_model_wrapper,
                                     const OrtNodeUnit& node_unit,
                                     int64_t trans_b,
                                     float beta,
                                     const Ort::Logger& logger,
                                     std::vector<std::string>& input_names,
                                     bool do_op_validation) const ORT_MUST_USE_RESULT;
  // LPBQ (BLOCKWISE_EXPANSION) weight path for Gemm→QNN Conv2D with 1×1 filters.
  Ort::Status ProcessInputsForLPBQGemm(QnnModelWrapper& qnn_model_wrapper,
                                       const OrtNodeUnit& node_unit,
                                       int64_t trans_a,
                                       int64_t trans_b,
                                       float beta,
                                       const Ort::Logger& logger,
                                       std::vector<std::string>& input_names,
                                       bool do_op_validation) const ORT_MUST_USE_RESULT;
};

GemmOpBuilder::LoweringPlan GemmOpBuilder::GetLoweringPlan(const QnnModelWrapper& qnn_model_wrapper,
                                                           const OrtNodeUnit& node_unit) const {
  OrtNodeAttrHelper node_helper(node_unit);
  const auto& inputs = node_unit.Inputs();
  const int64_t trans_b = node_helper.Get("transB", static_cast<int64_t>(0));
  const bool has_bias = inputs.size() == 3 && node_helper.Get("beta", 1.0f) != 0.0f;
  const bool is_native_bias = has_bias &&
                              qnn_model_wrapper.GetTensorType(inputs[2].name) == QNN_TENSOR_TYPE_NATIVE;

  LoweringPlan plan;
  plan.use_matmul = qnn_model_wrapper.GetModelSettings().use_native_matmul;
  if (inputs.size() < 2) {
    return plan;
  }

  if (IsBQGemmWeight(qnn_model_wrapper, inputs[1], trans_b)) {
    if (IsLPBQGemmWeight(qnn_model_wrapper, node_unit, plan.lpbq_skip_reason)) {
      plan.lowering = Lowering::kLPBQ;
    } else {
      plan.lowering = Lowering::kBlockQuantized;
    }
  } else if (node_unit.GetOutputReshapeNode() != nullptr) {
    plan.lowering = Lowering::kReshaped;
  } else if (RequiresFcAddDecomposition(node_unit, is_native_bias) || (plan.use_matmul && has_bias)) {
    // QNN MatMul requires a separate Add for bias.
    plan.lowering = Lowering::kDecomposed;
  }
  return plan;
}

Ort::Status GemmOpBuilder::ExplictOpCheck(const OrtNodeUnit& node_unit, const LoweringPlan& plan) const {
  OrtNodeAttrHelper node_helper(node_unit);
  auto alpha = node_helper.Get("alpha", (float)1.0);
  RETURN_IF(alpha != 1.0, "QNN FullyConnected Op only support alpha=1.0.");
  auto beta = node_helper.Get("beta", (float)1.0);
  RETURN_IF(beta != 1.0 && beta != 0.0, "QNN FullyConnected Op only support beta=1.0 or beta=0.0.");

  // Split non-FC-compatible C broadcasts into FullyConnected + ElementWiseAdd. BQ Gemm only
  // supports FullyConnected, so it still requires a compatible bias shape.
  if (node_unit.Inputs().size() == 3 && beta != 0.0f && plan.lowering != Lowering::kDecomposed) {
    auto& inputB = node_unit.Inputs()[1];
    std::vector<uint32_t> inputB_shape;
    RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputB.shape, inputB_shape) && inputB_shape.size() == 2,
                  "QNN FullyConnected Op requires a rank-2 B input.");

    auto& inputC = node_unit.Inputs()[2];
    std::vector<uint32_t> inputC_shape;
    RETURN_IF_NOT(QnnModelWrapper::GetOnnxShape(inputC.shape, inputC_shape), "Cannot get C shape.");

    auto transB = node_helper.Get("transB", static_cast<int64_t>(0));
    auto output_channels = (transB == 0) ? inputB_shape.at(1) : inputB_shape.at(0);
    RETURN_IF(!utils::IsCompatibleFcBiasShape(inputC_shape, output_channels),
              "QNN FullyConnected Op requires scalar C for N=1, or C with shape [N] or [1, N].");
  }

  return Ort::Status();
}

Ort::Status GemmOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger) const {
  // Other lowerings construct their own outputs and cannot use the precision bridge.
  if (IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())) {
    const auto& inputs = node_unit.Inputs();
    const auto& outputs = node_unit.Outputs();
    Qnn_DataType_t act_qnn_data_type = QNN_DATATYPE_FLOAT_32;
    Qnn_DataType_t output_qnn_data_type = QNN_DATATYPE_FLOAT_32;
    RETURN_IF_ERROR(utils::GetQnnDataType(inputs[0].quant_param.has_value(), inputs[0].type,
                                          act_qnn_data_type));
    RETURN_IF_ERROR(utils::GetQnnDataType(outputs[0].quant_param.has_value(), outputs[0].type,
                                          output_qnn_data_type));
    if (utils::NeedsPrecisionConvert(act_qnn_data_type, output_qnn_data_type)) {
      const LoweringPlan plan = GetLoweringPlan(qnn_model_wrapper, node_unit);
      RETURN_IF(plan.lowering == Lowering::kLPBQ,
                "QNN EP: mixed activation/output precision is not supported for LPBQ Gemm.");
      RETURN_IF(plan.lowering == Lowering::kBlockQuantized,
                "QNN EP: mixed activation/output precision is not supported for a block-quantized weight.");
      RETURN_IF(plan.lowering == Lowering::kReshaped,
                "QNN EP: mixed activation/output precision is not supported for a Gemm with an "
                "absorbed Reshape.");
      RETURN_IF(plan.lowering == Lowering::kDecomposed,
                "QNN EP: mixed activation/output precision is not supported for a Gemm that needs "
                "the FullyConnected + Add decomposition.");
    }
  }

  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

Ort::Status GemmOpBuilder::RegisterGemmInput(QnnModelWrapper& qnn_model_wrapper,
                                             const OrtNodeUnit& node_unit,
                                             size_t input_index,
                                             gsl::span<const int64_t> input_trans_flags,
                                             const Ort::Logger& logger,
                                             std::vector<std::string>& input_names,
                                             bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();
  const auto& input = inputs[input_index];
  const auto& input_name = input.name;

  QnnQuantParamsWrapper quantize_param;
  RETURN_IF_ERROR(quantize_param.Init(qnn_model_wrapper, input));

  if (qnn_model_wrapper.IsQnnTensorWrapperExist(input_name) && input_trans_flags[input_index] == 0) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, ("Tensor already added, skip it: " + input_name).c_str());
    input_names.push_back(input_name);
    return Ort::Status();
  }

  Qnn_DataType_t qnn_data_type = QNN_DATATYPE_FLOAT_32;
  RETURN_IF_ERROR(utils::GetQnnDataType(input.quant_param.has_value(), input.type, qnn_data_type));

  std::vector<uint32_t> input_shape;
  RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(input.shape, input_shape), "Cannot get shape");

  std::vector<uint8_t> unpacked_tensor;
  bool is_constant_input = qnn_model_wrapper.IsConstantInput(input_name);
  if (is_constant_input) {
    const auto* input_tensor = qnn_model_wrapper.GetConstantTensor(input_name);
    if (1 == input_trans_flags[input_index]) {
      RETURN_IF_ERROR(quantize_param.HandleTranspose<size_t>(std::vector<size_t>({1, 0})));
      RETURN_IF_ERROR(
          utils::TwoDimensionTranspose(qnn_model_wrapper, input_shape, input_tensor, unpacked_tensor, logger));
    } else {
      RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(input_tensor, unpacked_tensor));
    }
  }

  std::string input_tensor_name = input_name;
  if (1 == input_trans_flags[input_index] && !is_constant_input) {
    RETURN_IF(quantize_param.IsPerChannel(), "Non-constant Gemm inputs only support per-tensor quantization");

    std::vector<uint32_t> old_input_shape(input_shape);
    input_shape[0] = old_input_shape[1];
    input_shape[1] = old_input_shape[0];
    const std::string& node_input_name(input_name);
    input_tensor_name = input_tensor_name + "_transpose";
    std::vector<uint32_t> perm{1, 0};
    RETURN_IF_ERROR(qnn_model_wrapper.AddTransposeNode(node_unit.Index(), node_input_name, input_tensor_name,
                                                       old_input_shape, perm, input_shape,
                                                       qnn_data_type, quantize_param, do_op_validation,
                                                       qnn_model_wrapper.IsGraphInput(node_input_name)));
  }

  if (input_index == 2 && 2 == input_shape.size() && input_shape[0] == 1) {
    input_shape[0] = input_shape[1];
    input_shape.resize(1);
  }

  input_names.push_back(input_tensor_name);
  Qnn_TensorType_t tensor_type = qnn_model_wrapper.GetTensorType(input_tensor_name);
  QnnTensorWrapper input_tensorwrapper(input_tensor_name, tensor_type, qnn_data_type, std::move(quantize_param),
                                       std::move(input_shape), std::move(unpacked_tensor));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(input_tensorwrapper)), "Failed to add tensor.");
  return Ort::Status();
}

Ort::Status GemmOpBuilder::ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                                         const OrtNodeUnit& node_unit,
                                         const Ort::Logger& logger,
                                         std::vector<std::string>& input_names,
                                         bool do_op_validation) const {
  OrtNodeAttrHelper node_helper(node_unit);
  const int64_t trans_a = node_helper.Get("transA", static_cast<int64_t>(0));
  const int64_t trans_b = node_helper.Get("transB", static_cast<int64_t>(0));
  const float beta = node_helper.Get("beta", 1.0f);
  const auto& inputs = node_unit.Inputs();
  const LoweringPlan plan = GetLoweringPlan(qnn_model_wrapper, node_unit);

  if (do_op_validation) {
    RETURN_IF_ERROR(ExplictOpCheck(node_unit, plan));
  }

  if (plan.lpbq_skip_reason != nullptr) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                ("Gemm LPBQ path skipped: " + std::string(plan.lpbq_skip_reason) +
                 "; using BQ FullyConnected")
                    .c_str());
  }

  // LPBQ Gemm→Conv2D: activation is 4-D, weight is [1,1,K,N] with BLOCKWISE_EXPANSION.
  // Conv2D outputs INT16 directly.
  if (plan.lowering == Lowering::kLPBQ) {
    return ProcessInputsForLPBQGemm(qnn_model_wrapper, node_unit, trans_a, trans_b, beta, logger,
                                    input_names, do_op_validation);
  }

  // Block-quantized weight: translate to QNN FullyConnected with BW_FLOAT_BLOCK weight.
  if (plan.lowering == Lowering::kBlockQuantized) {
    return ProcessInputsForBQGemm(qnn_model_wrapper, node_unit, trans_b, beta, logger, input_names,
                                  do_op_validation);
  }

  // for Input A, B, C: 1 -- need transpose, 0 -- not needed
  std::vector<int64_t> input_trans_flag(3, 0);
  const bool use_matmul_path = plan.use_matmul;
  const int64_t transA = node_helper.Get("transA", (int64_t)0);
  auto transB = node_helper.Get("transB", (int64_t)0);
  // FC path needs weight in [N,K]; MatMul path keeps weight in [K,N] and expresses the
  // transpose via QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1 instead of a host-side data transpose.
  // Similarly, transA is handled by QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0 on the MatMul path;
  // suppress host-side data transposition for input A when use_native_matmul is set.
  input_trans_flag.at(0) = (!use_matmul_path && transA != 0) ? 1 : 0;
  input_trans_flag.at(1) = (!use_matmul_path && transB == 0) ? 1 : 0;

  // Convert activation before encoding bias, which must use the activation's scale.
  RETURN_IF_ERROR(RegisterGemmInput(qnn_model_wrapper, node_unit, 0, input_trans_flag, logger, input_names,
                                    do_op_validation));

  bool activation_widened = false;
  if (IsNpuBackend(qnn_model_wrapper.GetQnnBackendType())) {
    const Qnn_DataType_t act_qnn_data_type =
        qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetTensorDataType();
    Qnn_DataType_t output_qnn_data_type = QNN_DATATYPE_FLOAT_32;
    RETURN_IF_ERROR(utils::GetQnnDataType(node_unit.Outputs()[0].quant_param.has_value(),
                                          node_unit.Outputs()[0].type, output_qnn_data_type));
    activation_widened = utils::NeedsPrecisionConvert(act_qnn_data_type, output_qnn_data_type) &&
                         !utils::IsNarrowingQuantOutput(act_qnn_data_type, output_qnn_data_type);
    if (activation_widened) {
      RETURN_IF_ERROR(utils::ConvertInputToPrecision(qnn_model_wrapper, node_unit, input_names[0],
                                                     output_qnn_data_type, do_op_validation));
    }
  }

  for (size_t input_i = 1; input_i < inputs.size(); ++input_i) {
    if (input_i == 2) {
      if (beta == 0.0f) {
        continue;
      }

      // Only extend ordinary FC handling to the per-axis bias mismatch in #1223.
      // Other encodings must keep the generic path, including per-channel activations.
      const bool quantized_fc_bias = IsNpuBackend(qnn_model_wrapper.GetQnnBackendType()) &&
                                     !use_matmul_path && plan.lowering != Lowering::kDecomposed &&
                                     inputs[2].quant_param.has_value();
      if (activation_widened || quantized_fc_bias) {
        const auto& act_quant_param =
            qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetQnnQuantParams();
        const auto& weight_quant_param =
            qnn_model_wrapper.GetQnnTensorWrapper(input_names[1]).GetQnnQuantParams();
        bool per_axis_bias = false;
        if (!activation_widened && inputs[2].quant_param->block_size.value_or(0) == 0 &&
            act_quant_param.IsPerTensor(/*include_bw*/ true) &&
            weight_quant_param.IsPerTensor(/*include_bw*/ true)) {
          int64_t axis = 0;
          RETURN_IF_ERROR(qnn_model_wrapper.IsPerChannelQuantized(inputs[2], per_axis_bias, axis));
        }
        if (activation_widened || per_axis_bias) {
          bool was_handled = false;
          RETURN_IF_ERROR(utils::ProcessBiasForQuantizedOp(qnn_model_wrapper, logger, node_unit, inputs[2],
                                                           act_quant_param, weight_quant_param,
                                                           input_names, was_handled));
          if (was_handled) {
            continue;
          }
        }
      }
    }

    RETURN_IF_ERROR(RegisterGemmInput(qnn_model_wrapper, node_unit, input_i, input_trans_flag, logger,
                                      input_names, do_op_validation));
  }

  return Ort::Status();
}

Ort::Status GemmOpBuilder::ProcessInputsForLPBQGemm(QnnModelWrapper& qnn_model_wrapper,
                                                    const OrtNodeUnit& node_unit,
                                                    int64_t trans_a,
                                                    int64_t trans_b,
                                                    float beta,
                                                    const Ort::Logger& logger,
                                                    std::vector<std::string>& input_names,
                                                    bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();

  //
  // Input A (activation): INT16, shape [M, K] (or [K, M] if transA=1).
  // Reshape to 4D [1, 1, M, K] (NHWC) for Conv2D.
  //
  TensorInfo act_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], act_info));

  // Add activation to QNN graph.
  if (!qnn_model_wrapper.IsQnnTensorWrapperExist(inputs[0].name)) {
    QnnTensorWrapper act_wrapper;
    RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(act_info, inputs[0].name, act_wrapper));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(act_wrapper)), "Failed to add act tensor.");
  }
  input_names.push_back(inputs[0].name);

  std::string act_name = input_names[0];
  std::vector<uint32_t> act_shape_mk = act_info.shape;

  // transA=1: activation is [K, M]; transpose to [M, K].
  if (trans_a != 0) {
    const std::vector<uint32_t> transposed_shape = {act_info.shape[1], act_info.shape[0]};
    const std::string transposed_name = act_name + "_transpose";
    RETURN_IF_ERROR(qnn_model_wrapper.AddTransposeNode(node_unit.Index(), act_name, transposed_name,
                                                       act_info.shape, {1u, 0u},
                                                       transposed_shape, act_info.qnn_data_type,
                                                       act_info.quant_param.Copy(), do_op_validation,
                                                       /*is_for_input=*/false, /*is_for_output=*/false));
    act_name = transposed_name;
    act_shape_mk = transposed_shape;
    input_names[0] = act_name;
  }

  // Reshape [M, K] → [1, 1, M, K] (NHWC for Conv2D).
  const std::vector<uint32_t> act_shape_4d = {1u, 1u, act_shape_mk[0], act_shape_mk[1]};
  const std::string act_4d_name = act_name + "_reshape_4d";
  {
    QnnQuantParamsWrapper act_quant_4d = act_info.quant_param.Copy();
    RETURN_IF_ERROR(act_quant_4d.HandleUnsqueeze<uint32_t>(act_shape_mk, act_shape_4d));
    QnnTensorWrapper act_4d_wrapper(act_4d_name, QNN_TENSOR_TYPE_NATIVE, act_info.qnn_data_type,
                                    std::move(act_quant_4d), std::vector<uint32_t>(act_shape_4d));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(act_4d_wrapper)),
                  "Failed to add 4D activation tensor for LPBQ Gemm.");
  }
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, "_reshape_4d"),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_RESHAPE,
                                                {act_name}, {act_4d_name}, {}, do_op_validation),
                "Failed to add activation reshape node for LPBQ Gemm.");
  input_names[0] = act_4d_name;

  //
  // Input B (weight): LPBQ, shape [K, N] (transB=0) or [N, K] (transB=1).
  // RegisterLPBQWeightAsConv1x1Filter expects [K, N].
  //
  TensorInfo weight_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], weight_info));

  std::vector<uint8_t> unpacked_weight;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(weight_info.initializer_tensor, unpacked_weight));

  // For transB=1: weight is [N, K]; transpose data and quant params to [K, N].
  TensorInfo weight_info_kn = weight_info;
  if (trans_b != 0) {
    std::vector<uint32_t> nk_shape = weight_info.shape;  // [N, K]
    std::vector<uint8_t> transposed;
    RETURN_IF_ERROR(utils::TwoDimensionTranspose<uint8_t>(unpacked_weight, nk_shape, transposed,
                                                          logger, do_op_validation));
    unpacked_weight = std::move(transposed);
    weight_info_kn.shape = {nk_shape[1], nk_shape[0]};  // [K, N]
    RETURN_IF_ERROR(weight_info_kn.quant_param.HandleTranspose<uint32_t>(std::vector<uint32_t>({1u, 0u})));
  }

  // Register as [1, 1, K, N] (HWCN 1×1 filter).
  RETURN_IF_ERROR(bq::RegisterLPBQWeightAsConv1x1Filter(qnn_model_wrapper, inputs[1].name, weight_info_kn,
                                                        std::move(unpacked_weight), input_names));

  //
  // Input C (bias, optional): use ProcessBiasForQuantizedOp.
  // The registered weight tensor (after unsqueeze to [1,1,K,N]) carries the LPBQ quant params.
  //
  if (inputs.size() == 3 && beta != 0.0f) {
    const std::string& weight_4d_name = input_names.back();
    const auto& weight_4d_quant = qnn_model_wrapper.GetQnnTensorWrapper(weight_4d_name).GetQnnQuantParams();
    bool was_handled = false;
    RETURN_IF_ERROR(utils::ProcessBiasForQuantizedOp(qnn_model_wrapper, logger, node_unit, inputs[2],
                                                     act_info.quant_param, weight_4d_quant,
                                                     input_names, was_handled));
    RETURN_IF_NOT(was_handled, "Failed to add bias tensor for LPBQ Gemm");
  }

  return Ort::Status();
}

Ort::Status GemmOpBuilder::ProcessInputsForBQGemm(QnnModelWrapper& qnn_model_wrapper,
                                                  const OrtNodeUnit& node_unit,
                                                  int64_t trans_b,
                                                  float beta,
                                                  const Ort::Logger& logger,
                                                  std::vector<std::string>& input_names,
                                                  bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();

  // transA=1 means the ONNX activation is [K, M]; QNN FullyConnected needs [M, K], so we insert a
  // Transpose after the FP16 dequantize.
  OrtNodeAttrHelper node_helper(node_unit);
  const int64_t trans_a = node_helper.Get("transA", static_cast<int64_t>(0));

  // Determine weight shape and K, N dimensions.
  // transB=0: B=[K,N], blocked on axis 0; transB=1: B=[N,K], blocked on axis 1.
  TensorInfo weight_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[1], weight_info));
  RETURN_IF_NOT(weight_info.is_initializer, "QNN EP: BQ Gemm weight must be a constant initializer");
  RETURN_IF_NOT(weight_info.shape.size() == 2, "QNN EP: BQ Gemm weight must be rank-2");

  // QNN FC weight is [N, K]. From ONNX:
  //   transB=0: B=[K,N] → must transpose to [N,K]; K is the blocked axis.
  //   transB=1: B=[N,K] → already [N,K], no transpose needed.
  const int64_t N = (trans_b == 0) ? static_cast<int64_t>(weight_info.shape[1])
                                   : static_cast<int64_t>(weight_info.shape[0]);
  const int64_t K = (trans_b == 0) ? static_cast<int64_t>(weight_info.shape[0])
                                   : static_cast<int64_t>(weight_info.shape[1]);

  //
  // Input A (activation): dequantize INT16→FP16 if needed, then transpose to [M, K] if transA=1.
  // QNN HTP BQ FullyConnected accepts a 2-D [M, K] activation with a 2-D BW_FLOAT_BLOCK weight.
  //
  TensorInfo act_info = {};
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], act_info));
  RETURN_IF_NOT(act_info.shape.size() == 2,
                "QNN EP: BQ Gemm activation must be rank-2 ([M, K], or [K, M] when transA=1)");

  // Add activation to QNN graph (handles graph-input / already-added cases).
  if (!qnn_model_wrapper.IsQnnTensorWrapperExist(inputs[0].name)) {
    QnnTensorWrapper act_wrapper;
    RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(act_info, inputs[0].name, act_wrapper));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(act_wrapper)), "Failed to add act tensor.");
  }
  input_names.push_back(inputs[0].name);

  {
    const std::string act_name = input_names[0];
    const auto& act_wrapper = qnn_model_wrapper.GetQnnTensorWrapper(act_name);
    const std::vector<uint32_t> act_shape_2d = act_wrapper.GetTensorDims();

    // BW_FLOAT_BLOCK FC requires FP16 activation; dequantize the INT16 activation to FP16.
    // Reuse the original DequantizeLinear output name for the FP16 tensor so the QNN graph
    // stays aligned with the ONNX graph naming.
    const std::string fp16_name = Ort::ConstNode(&node_unit.GetNode()).GetInputs()[0].GetName();
    RETURN_IF_ERROR(bq::AddInt16ToFp16DequantForActivation(qnn_model_wrapper, act_name,
                                                           fp16_name, do_op_validation, "Gemm"));
    input_names[0] = fp16_name;

    // transA=1: the FP16 activation is [K, M]; transpose to [M, K] for QNN FullyConnected.
    if (trans_a != 0) {
      RETURN_IF_NOT(act_shape_2d.size() == 2, "QNN EP: BQ Gemm transA=1 requires a rank-2 activation");
      const std::vector<uint32_t> transposed_shape = {act_shape_2d[1], act_shape_2d[0]};
      const std::string transposed_name = fp16_name + "_transpose";
      RETURN_IF_ERROR(qnn_model_wrapper.AddTransposeNode(node_unit.Index(), fp16_name, transposed_name,
                                                         act_shape_2d, /*transpose_perm=*/{1u, 0u},
                                                         transposed_shape, QNN_DATATYPE_FLOAT_16,
                                                         QnnQuantParamsWrapper(), do_op_validation,
                                                         /*is_for_input=*/false, /*is_for_output=*/false));
      input_names[0] = transposed_name;
    }
  }

  //
  // Weight B: orient to [N, K] (QNN FC weight layout), build 2-D BW_FLOAT_BLOCK quant params.
  // QNN HTP BQ FullyConnected accepts a 2-D weight [N, K] with block_sizes={1, block_size}:
  // K is the contraction axis (axis 1), blocked into num_blocks chunks.
  //
  const std::string& weight_name = inputs[1].name;
  const auto scale_shape = utils::GetInitializerShape(inputs[1].quant_param->scale, qnn_model_wrapper.GetOrtApi());
  RETURN_IF_NOT(scale_shape.size() == 2, "QNN EP: BQ Gemm scale must be rank-2");

  // num_blocks is the number of blocks along K.
  const int64_t num_blocks = (trans_b == 0) ? scale_shape[0] : scale_shape[1];
  int64_t block_size = 0;
  RETURN_IF_ERROR(bq::ResolveBlockSize(inputs[1], K, num_blocks, "Gemm", block_size));
  const uint32_t bitwidth = bq::GetBQBitwidth(inputs[1].type);
  RETURN_IF_ERROR(bq::ValidateBQBitwidthAndBlockSize(bitwidth, block_size, "Gemm"));

  // Unpack weight to one byte per element (sub-byte INT2/INT4 expanded to INT8).
  std::vector<uint8_t> unpacked_weight;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(weight_info.initializer_tensor, unpacked_weight));

  // For unsigned types, shift to signed domain.
  const bool is_unsigned = bq::IsUnsignedBQType(inputs[1].type);
  if (is_unsigned) {
    RETURN_IF_ERROR(utils::TransformUnsignedToSignedFixedPoint(unpacked_weight,
                                                               static_cast<int64_t>(bitwidth)));
  }

  // Transpose B to [N, K] if transB=0 (ONNX B is [K, N]).
  if (trans_b == 0) {
    std::vector<uint32_t> kn_shape = {static_cast<uint32_t>(K), static_cast<uint32_t>(N)};
    std::vector<uint8_t> transposed;
    RETURN_IF_ERROR(utils::TwoDimensionTranspose<uint8_t>(unpacked_weight, kn_shape, transposed,
                                                          logger, do_op_validation));
    unpacked_weight = std::move(transposed);
  }
  // transB=1: B=[N,K] already in the right layout.

  // block_sizes for 2-D weight [N, K]: K is axis 1, so block_sizes = {1, block_size}.
  const std::vector<uint32_t> block_size_arr = {1u, static_cast<uint32_t>(block_size)};

  // Scales/offsets must be in [N, num_blocks] order (N-major = row-major for [N,K] weight):
  //   transB=0: ONNX scale=[num_blocks, N] → transpose to [N, num_blocks].
  //   transB=1: ONNX scale=[N, num_blocks] → already correct.
  std::vector<float> onnx_scales;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackScales(inputs[1].quant_param->scale, onnx_scales));
  RETURN_IF_NOT(static_cast<int64_t>(onnx_scales.size()) == N * num_blocks,
                "QNN EP: BQ Gemm scale size mismatch");

  // Float offsets: unsigned_bias - onnx_zp (matching Conv BQ convention).
  std::vector<float> onnx_offsets;
  RETURN_IF_ERROR(bq::ComputeBQOffsets(qnn_model_wrapper, inputs[1].quant_param->zero_point,
                                       is_unsigned, bitwidth, N * num_blocks, onnx_offsets));

  std::vector<float> scales_qnn, offsets_qnn;
  if (trans_b == 0) {
    // Transpose from [num_blocks, N] to [N, num_blocks].
    const std::vector<uint32_t> transpose_shape = {static_cast<uint32_t>(num_blocks), static_cast<uint32_t>(N)};
    RETURN_IF_ERROR(utils::TwoDimensionTranspose<float>(onnx_scales, transpose_shape, scales_qnn, logger));
    RETURN_IF_ERROR(utils::TwoDimensionTranspose<float>(onnx_offsets, transpose_shape, offsets_qnn, logger));
  } else {
    scales_qnn = std::move(onnx_scales);
    offsets_qnn = std::move(onnx_offsets);
  }

  QnnQuantParamsWrapper bq_quant_params = QnnQuantParamsWrapper::BwFloatBlock(gsl::span<const float>(scales_qnn),
                                                                              gsl::span<const float>(offsets_qnn),
                                                                              bitwidth,
                                                                              gsl::span<const uint32_t>(block_size_arr));

  // 2-D weight [N, K] with BW_FLOAT_BLOCK encoding.
  std::vector<uint32_t> weight_shape_2d = {static_cast<uint32_t>(N), static_cast<uint32_t>(K)};
  Qnn_TensorType_t tensor_type = qnn_model_wrapper.GetTensorType(weight_name);
  QnnTensorWrapper bq_weight_wrapper(weight_name, tensor_type,
                                     QNN_DATATYPE_SFIXED_POINT_8,
                                     std::move(bq_quant_params),
                                     std::move(weight_shape_2d),
                                     std::move(unpacked_weight));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(bq_weight_wrapper)),
                "Failed to add BQ Gemm weight tensor.");
  input_names.push_back(weight_name);

  //
  // Input C (bias): must be an INT32-quantized initializer; dequantize to FP16 for the BQ kernel.
  // If beta=0.0, skip bias (existing convention). Float bias is not yet supported.
  //
  if (inputs.size() == 3 && beta != 0.0f) {
    TensorInfo bias_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[2], bias_info));
    RETURN_IF(!bias_info.is_initializer, "QNN EP: BQ Gemm bias must be a constant initializer");

    std::vector<uint32_t> bias_shape = bias_info.shape;
    // Collapse [1, N]→[N] (the existing Gemm convention for bias).
    if (bias_shape.size() == 2 && bias_shape[0] == 1) {
      bias_shape = {bias_shape[1]};
    }

    const std::string fp16_bias_name = inputs[2].name + "_fp16";
    std::vector<uint8_t> fp16_bias_bytes(static_cast<size_t>(N) * sizeof(uint16_t));

    RETURN_IF_NOT(bias_info.qnn_data_type == QNN_DATATYPE_SFIXED_POINT_32,
                  "QNN EP: BQ Gemm bias must be INT32-quantized; float bias is not yet supported");
    // Dequantize INT32 bias to FP16 using per-tensor or per-channel scale.
    std::vector<uint8_t> raw_bias_bytes;
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(bias_info.initializer_tensor, raw_bias_bytes));
    std::vector<float> bias_scales;
    if (inputs[2].quant_param.has_value() && inputs[2].quant_param->scale != nullptr) {
      RETURN_IF_ERROR(qnn_model_wrapper.UnpackScales(inputs[2].quant_param->scale, bias_scales));
    }
    // The dequantization below assumes a symmetric (zero-point == 0) bias, which is the convention
    // for INT32 QDQ bias (bias_scale = input_scale * weight_scale, zp = 0). A non-zero zero-point
    // would require subtracting it before scaling; reject it rather than silently mis-dequantizing.
    if (inputs[2].quant_param.has_value() && inputs[2].quant_param->zero_point != nullptr) {
      std::vector<int32_t> bias_zps;
      ONNXTensorElementDataType bias_zp_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
      RETURN_IF_ERROR(qnn_model_wrapper.UnpackZeroPoints(inputs[2].quant_param->zero_point, bias_zps, bias_zp_type));
      for (const int32_t zp : bias_zps) {
        RETURN_IF(zp != 0, "QNN EP: BQ Gemm bias must use zero-point 0 (symmetric); non-zero is not supported");
      }
    }
    RETURN_IF_NOT(raw_bias_bytes.size() == static_cast<size_t>(N) * sizeof(int32_t),
                  "QNN EP: BQ Gemm INT32 bias size mismatch");
    const bool is_per_channel_bias = bias_scales.size() == static_cast<size_t>(N);
    const auto* i32_ptr = reinterpret_cast<const int32_t*>(raw_bias_bytes.data());
    auto* u16_ptr = reinterpret_cast<uint16_t*>(fp16_bias_bytes.data());
    for (size_t i = 0; i < static_cast<size_t>(N); ++i) {
      const float scale = bias_scales.empty() ? 1.0f : (is_per_channel_bias ? bias_scales[i] : bias_scales[0]);
      const Ort::Float16_t fp16(static_cast<float>(i32_ptr[i]) * scale);
      memcpy(&u16_ptr[i], &fp16.val, sizeof(uint16_t));
    }

    QnnTensorWrapper fp16_bias_wrapper(fp16_bias_name, QNN_TENSOR_TYPE_STATIC,
                                       QNN_DATATYPE_FLOAT_16, QnnQuantParamsWrapper(),
                                       std::move(bias_shape),
                                       std::move(fp16_bias_bytes));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fp16_bias_wrapper)),
                  "Failed to add FP16 bias tensor for BQ Gemm.");
    input_names.push_back(fp16_bias_name);
  }

  return Ort::Status();
}

Ort::Status GemmOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                       const OrtNodeUnit& node_unit,
                                                       std::vector<std::string>&& input_names,
                                                       const Ort::Logger& logger,
                                                       bool do_op_validation) const {
  OrtNodeAttrHelper node_helper(node_unit);
  const int64_t trans_b_out = node_helper.Get("transB", static_cast<int64_t>(0));
  const LoweringPlan plan = GetLoweringPlan(qnn_model_wrapper, node_unit);

  // LPBQ Gemm->Conv2D with 1x1 filters
  if (plan.lowering == Lowering::kLPBQ) {
    const std::string& org_output_name = node_unit.Outputs()[0].name;
    TensorInfo output_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));

    const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(org_output_name);

    // Conv2D output shape: [1, 1, M, N] (4D NHWC).
    const std::vector<uint32_t> conv2d_output_shape = {1u, 1u, output_info.shape[0], output_info.shape[1]};
    QnnQuantParamsWrapper conv2d_out_quant = output_info.quant_param.Copy();
    RETURN_IF_ERROR(conv2d_out_quant.HandleUnsqueeze<uint32_t>(output_info.shape, conv2d_output_shape));

    const std::string conv2d_out_name = org_output_name + "_conv2d";
    RETURN_IF_ERROR(bq::AddConv2DNodeforBQLowering(qnn_model_wrapper, node_unit,
                                                   std::move(input_names),
                                                   conv2d_out_name,
                                                   conv2d_output_shape,
                                                   output_info.qnn_data_type,
                                                   conv2d_out_quant,
                                                   /*is_graph_output=*/false,
                                                   do_op_validation));

    // Reshape [1, 1, M, N] → [M, N].
    RETURN_IF_ERROR(qnn_model_wrapper.AddReshapeNode(conv2d_out_name, org_output_name,
                                                     conv2d_output_shape, output_info.shape,
                                                     output_info.qnn_data_type,
                                                     conv2d_out_quant, output_info.quant_param,
                                                     do_op_validation,
                                                     /*is_for_input=*/false,
                                                     /*is_for_output=*/is_graph_output));
    return Ort::Status();
  }

  // BQ Gemm→FC: activation stays 2-D, weight is 2-D [N,K] with BW_FLOAT_BLOCK.
  // FC outputs FP16 → re-quantize to INT16.
  if (plan.lowering == Lowering::kBlockQuantized) {
    const std::string& org_output_name = node_unit.Outputs()[0].name;
    TensorInfo output_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));
    const std::vector<uint32_t>& output_shape = output_info.shape;  // [M, N]
    RETURN_IF_NOT(output_shape.size() == 2, "QNN EP: BQ Gemm output must be rank-2 [M, N]");
    RETURN_IF_NOT(output_info.quant_param.IsQuantized(),
                  "QNN EP: BQ Gemm output must be INT16-quantized; float output is not yet supported");

    const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(org_output_name);
    const Qnn_TensorType_t out_tensor_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;

    // FullyConnected → 2-D FP16 intermediate tensor, then Quantize to INT16.
    // Reuse the original QuantizeLinear input name for the FP16 tensor so the QNN graph
    // stays aligned with the ONNX graph naming.
    const std::string fc_fp16_out = Ort::ConstNode(&node_unit.GetNode()).GetOutputs()[0].GetName();
    QnnTensorWrapper fp16_wrapper(fc_fp16_out, QNN_TENSOR_TYPE_NATIVE,
                                  QNN_DATATYPE_FLOAT_16, QnnQuantParamsWrapper(),
                                  std::vector<uint32_t>(output_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fp16_wrapper)),
                  "Failed to add FP16 BQ Gemm FC output tensor.");
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_FULLY_CONNECTED,
                                                  std::move(input_names), {fc_fp16_out},
                                                  {}, do_op_validation),
                  "Failed to add BQ FullyConnected node.");
    RETURN_IF_ERROR(bq::AddFp16ToInt16QuantizeOutput(qnn_model_wrapper,
                                                     fc_fp16_out, org_output_name,
                                                     out_tensor_type, output_info.qnn_data_type,
                                                     output_info.quant_param.Copy(),
                                                     output_shape, do_op_validation));
    return Ort::Status();
  }

  // MatMulAddFusion post-Gemm Reshape absorbed by the QDQ selector: FC (rank-2, encoded) followed
  // by a QNN Reshape (rank-N, same encoding). node_unit.Outputs()[0] already reflects the Reshape's
  // rank-N shape and the terminal Q's encoding.
  if (plan.lowering == Lowering::kReshaped) {
    const std::string& final_output_name = node_unit.Outputs()[0].name;
    TensorInfo final_output_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], final_output_info));

    // Derive FC's rank-2 output shape [M, N] from the rank-2 activation input [M, K] and the
    // weight [K, N] (transB=0 asserted for MatMulAddFusion pattern).
    TensorInfo act_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], act_info));
    TensorInfo weight_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[1], weight_info));
    RETURN_IF_NOT(act_info.shape.size() == 2, "QNN EP: absorbed-Reshape Gemm activation must be rank-2 [M, K].");
    RETURN_IF_NOT(weight_info.shape.size() == 2, "QNN EP: absorbed-Reshape Gemm weight must be rank-2 [K, N].");
    const int64_t trans_b = node_helper.Get("transB", static_cast<int64_t>(0));
    RETURN_IF_NOT(trans_b == 0, "QNN EP: absorbed-Reshape Gemm only supports transB=0.");
    const int64_t trans_a = node_helper.Get("transA", static_cast<int64_t>(0));
    RETURN_IF_NOT(trans_a == 0, "QNN EP: absorbed-Reshape Gemm only supports transA=0.");
    // fc_output_shape = [M, N]: with transA=0 the activation is [M, K] so act_info.shape[0] == M.
    std::vector<uint32_t> fc_output_shape{act_info.shape[0], weight_info.shape[1]};

    const bool final_is_graph_output = qnn_model_wrapper.IsGraphOutput(final_output_name);

    // FC intermediate tensor: rank-2 shape, same encoding as the final output.
    const std::string fc_output_name = final_output_name + "_fc";
    QnnTensorWrapper fc_out_wrapper(fc_output_name, QNN_TENSOR_TYPE_NATIVE, final_output_info.qnn_data_type,
                                    final_output_info.quant_param.Copy(), std::vector<uint32_t>(fc_output_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fc_out_wrapper)),
                  "Failed to add FC output tensor for absorbed-Reshape Gemm.");

    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, QNN_OP_FULLY_CONNECTED),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                  QNN_OP_FULLY_CONNECTED,
                                                  std::move(input_names),
                                                  {fc_output_name},
                                                  {},
                                                  do_op_validation),
                  "Failed to add FullyConnected node (absorbed-Reshape path).");

    // Final Reshape tensor: rank-N shape, same encoding.
    Qnn_TensorType_t final_tensor_type = final_is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
    QnnTensorWrapper final_wrapper(final_output_name, final_tensor_type, final_output_info.qnn_data_type,
                                   final_output_info.quant_param.Copy(),
                                   std::vector<uint32_t>(final_output_info.shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(final_wrapper)),
                  "Failed to add final Reshape output tensor for absorbed-Reshape Gemm.");
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, QNN_OP_RESHAPE),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                  QNN_OP_RESHAPE,
                                                  {fc_output_name},
                                                  {final_output_name},
                                                  {},
                                                  do_op_validation),
                  "Failed to add Reshape node (absorbed-Reshape path).");
    return Ort::Status();
  }

  const bool use_matmul = plan.use_matmul;
  const int64_t trans_a_out = node_helper.Get("transA", static_cast<int64_t>(0));

  if (plan.lowering == Lowering::kDecomposed) {
    // Gemm input and output must be at least rank 2 for the FC + Add decomposition.
    const std::string& org_output_name = node_unit.Outputs()[0].name;
    TensorInfo input_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Inputs()[0], input_info));
    TensorInfo output_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));
    std::vector<uint32_t> output_shape = output_info.shape;
    QnnQuantParamsWrapper op_output_quant_param = output_info.quant_param.Copy();

    const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(org_output_name);

    // Create MatMul or FullyConnected node (inputs [0] and [1] only; bias handled by Add below).
    std::vector<std::string> gemm_input_0_1;
    gemm_input_0_1.push_back(input_names[0]);
    gemm_input_0_1.push_back(input_names[1]);
    const std::string fc_output_name = org_output_name + "_fc";
    QnnTensorWrapper fully_connected_output(fc_output_name, QNN_TENSOR_TYPE_NATIVE, input_info.qnn_data_type,
                                            QnnQuantParamsWrapper(), std::vector<uint32_t>(output_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(fully_connected_output)),
                  "Failed to add FullyConnected output tensor.");

    if (use_matmul) {
      std::vector<std::string> matmul_param_tensor_names;
      RETURN_IF_ERROR(AddQnnScalar<bool>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(),
                                         trans_a_out != 0,
                                         QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0, matmul_param_tensor_names));
      RETURN_IF_ERROR(AddQnnScalar<bool>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(),
                                         trans_b_out != 0,
                                         QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1, matmul_param_tensor_names));
      RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, QNN_OP_MAT_MUL),
                                                    QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                    QNN_OP_MAT_MUL,
                                                    std::move(gemm_input_0_1),
                                                    {fc_output_name},
                                                    std::move(matmul_param_tensor_names),
                                                    do_op_validation),
                    "Failed to add MatMul node (FC+Add decomposition path).");
    } else {
      RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, QNN_OP_FULLY_CONNECTED),
                                                    QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                    QNN_OP_FULLY_CONNECTED,
                                                    std::move(gemm_input_0_1),
                                                    {fc_output_name},
                                                    {},
                                                    do_op_validation),
                    "Failed to add FullyConnected node.");
    }

    // Create Add Node
    Qnn_TensorType_t op_output_tensor_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
    QnnTensorWrapper op_output_tensor_wrapper(org_output_name, op_output_tensor_type, output_info.qnn_data_type,
                                              op_output_quant_param.Copy(), std::vector<uint32_t>(output_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(op_output_tensor_wrapper)),
                  "Failed to add ElementWiseAdd output tensor.");
    std::string bias_name = input_names[2];

    std::string add_node_name = utils::UniqueNameGenerator().New(node_unit, QNN_OP_ELEMENT_WISE_ADD);
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(add_node_name,
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                  QNN_OP_ELEMENT_WISE_ADD,
                                                  {fc_output_name, bias_name},
                                                  {org_output_name},
                                                  {},
                                                  do_op_validation),
                  "Failed to add ElementWiseAdd node.");
  } else if (use_matmul) {
    std::vector<std::string> param_tensor_names;
    RETURN_IF_ERROR(AddQnnScalar<bool>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(),
                                       trans_a_out != 0,
                                       QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0, param_tensor_names));
    RETURN_IF_ERROR(AddQnnScalar<bool>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(),
                                       trans_b_out != 0,
                                       QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1, param_tensor_names));
    const Qnn_DataType_t activation_qnn_data_type =
        qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetTensorDataType();
    RETURN_IF_ERROR(ProcessOutputsAcrossPrecision(qnn_model_wrapper, node_unit,
                                                  std::move(input_names),
                                                  std::move(param_tensor_names),
                                                  logger, do_op_validation, QNN_OP_MAT_MUL,
                                                  activation_qnn_data_type));
  } else {
    const Qnn_DataType_t activation_qnn_data_type =
        qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]).GetTensorDataType();
    // Weight-only Gemm (float activation, quantized static weight). HTP has no float32 kernel with a quantized
    // weight, so AddOpWithQuantizedOutput runs FullyConnected in float16 between Casts.
    const bool is_weight_only = IsNpuBackend(qnn_model_wrapper.GetQnnBackendType()) &&
                                activation_qnn_data_type == QNN_DATATYPE_FLOAT_32 &&
                                qnn_model_wrapper.GetQnnTensorWrapper(input_names[1]).GetQnnQuantParams().IsQuantized();
    if (is_weight_only) {
      const auto& output = node_unit.Outputs()[0];
      TensorInfo output_info = {};
      RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(output, output_info));
      const Qnn_TensorType_t output_tensor_type =
          qnn_model_wrapper.IsGraphOutput(output.name) ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
      return utils::AddOpWithQuantizedOutput(qnn_model_wrapper, utils::UniqueNameGenerator().New(node_unit),
                                             QNN_OP_FULLY_CONNECTED, std::move(input_names), {}, output.name,
                                             output_tensor_type, output_info.qnn_data_type,
                                             output_info.quant_param.Copy(), std::vector<uint32_t>(output_info.shape),
                                             activation_qnn_data_type, do_op_validation);
    }
    RETURN_IF_ERROR(ProcessOutputsAcrossPrecision(qnn_model_wrapper, node_unit,
                                                  std::move(input_names), {},
                                                  logger, do_op_validation,
                                                  GetQnnOpType(node_unit.OpType()),
                                                  activation_qnn_data_type));
  }
  return Ort::Status();
}

void CreateGemmOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<GemmOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
