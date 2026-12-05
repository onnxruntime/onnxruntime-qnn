// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

class ConcatOpBuilder : public BaseOpBuilder {
 public:
  ConcatOpBuilder() : BaseOpBuilder("ConcatOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ConcatOpBuilder);

 protected:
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
};

// If `input_name`'s quantization encoding (scale/offset) differs from `output_quant_param`
// (both per-tensor, same dtype), inserts a QNN Convert node that re-encodes `input_name` to
// exactly match the Concat's output encoding, and returns the Convert's output name. Otherwise
// returns `input_name` unchanged.
//
// This lets Concat fuse (via the relaxed check in OrtVariadicNodeGroupSelector::Check) even when
// an input's QDQ encoding doesn't match the output's: instead of silently feeding QNN's fused
// Concat a raw code under the wrong encoding (the original bug) or rejecting the fusion outright
// (PR1106's fix), each mismatched input is bridged to the output's encoding with a single native
// HTP Convert op -- the same pattern softmax_op_builder.cc uses to bridge Softmax's natural
// encoding to a consumer-expected encoding.
//
// Restricted to NPU (HTP/DSP) backends, mirroring softmax_op_builder.cc's NeedsBoundedOutputSplit
// gate: on the CPU/GPU backends, Convert does not reliably perform the quantization-aware
// requantization this bridge depends on (observed empirically -- CI model tests on the QNN CPU
// backend showed large output deviations when a Convert-bridged Concat ran there, consistent with
// Convert being treated more like a reinterpret/Cast on that backend). On those backends, a
// genuine mismatch is instead reported as an error so capability validation rejects the node and
// QNN EP falls back to another provider for it, matching pre-PR1106-relaxation behavior there.
static Ort::Status MaybeInsertConcatInputConvert(QnnModelWrapper& qnn_model_wrapper,
                                                 const OrtNodeUnit& node_unit,
                                                 const std::string& input_name,
                                                 Qnn_DataType_t output_qnn_data_type,
                                                 const QnnQuantParamsWrapper& output_quant_param,
                                                 bool do_op_validation,
                                                 /*out*/ std::string& converted_name) {
  converted_name = input_name;

  const QnnTensorWrapper& input_tensor = qnn_model_wrapper.GetQnnTensorWrapper(input_name);
  const QnnQuantParamsWrapper& input_quant_param = input_tensor.GetQnnQuantParams();

  // Only bridge a same-dtype, per-tensor-quantized mismatch. Per-channel inputs, unquantized
  // (float) inputs, or a dtype mismatch are left untouched -- the selector's existing
  // IsQDQPairSupported check (still enforced for those cases) governs whether such a group fuses.
  if (input_tensor.GetTensorDataType() != output_qnn_data_type ||
      !input_quant_param.IsPerTensor() || !output_quant_param.IsPerTensor()) {
    return Ort::Status();
  }

  float input_scale = 0.0f;
  int32_t input_offset = 0;
  float output_scale = 0.0f;
  int32_t output_offset = 0;
  RETURN_IF_ERROR(input_quant_param.GetPerTensorScaleOffset(input_scale, input_offset));
  RETURN_IF_ERROR(output_quant_param.GetPerTensorScaleOffset(output_scale, output_offset));

  if (input_scale == output_scale && input_offset == output_offset) {
    return Ort::Status();
  }

  RETURN_IF_NOT(IsNpuBackend(qnn_model_wrapper.GetQnnBackendType()),
                "Concat input encoding mismatch: the Convert bridge is only supported on NPU "
                "(HTP/DSP) backends; rejecting this node on the current backend so it falls "
                "back to another execution provider.");

  const std::string convert_output_name = utils::UniqueNameGenerator().New(input_name, "_convert_to_concat_out");
  QnnTensorWrapper convert_output_tensorwrapper(convert_output_name,
                                                QNN_TENSOR_TYPE_NATIVE,
                                                output_qnn_data_type,
                                                output_quant_param.Copy(),
                                                std::vector<uint32_t>(input_tensor.GetTensorDims()));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(convert_output_tensorwrapper)),
                "Failed to add Concat input Convert output tensor.");
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit, QNN_OP_CONVERT),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                QNN_OP_CONVERT,
                                                {input_name},
                                                {convert_output_name},
                                                {},
                                                do_op_validation),
                "Failed to add Concat input Convert node.");

  converted_name = convert_output_name;
  return Ort::Status();
}

Ort::Status ConcatOpBuilder::ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                                           const OrtNodeUnit& node_unit,
                                           const Ort::Logger& logger,
                                           std::vector<std::string>& input_names,
                                           bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();

  // The output's encoding is the target every mismatched input gets bridged to below.
  TensorInfo output_info = {};
  const bool have_output_info =
      qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info).IsOK();

  for (const auto& input : inputs) {
    const auto& input_name = input.name;
    bool has_zero_dim = false;

    // Check if the tensor has a 0 dimension
    if (qnn_model_wrapper.IsConstantInput(input_name)) {
      // Process constant inputs (initializers)
      const OrtValueInfo* input_tensor = qnn_model_wrapper.GetConstantTensor(input_name);
      if (input_tensor != nullptr) {
        const auto& shape = Ort::ConstValueInfo(input_tensor).TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
        if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
          // Found a 0 dimension, skip this input
          ORT_CXX_LOG(logger,
                      ORT_LOGGING_LEVEL_VERBOSE,
                      ("Constant input tensor " + input_name + " has a 0 dimension, excluding from Concat").c_str());
          has_zero_dim = true;
        }
      }
    } else {
      // Process non-constant inputs
      std::vector<uint32_t> shape;
      RETURN_IF_NOT(qnn_model_wrapper.GetOnnxShape(input.shape, shape), "Cannot get shape");

      if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        // Found a 0 dimension, skip this input
        ORT_CXX_LOG(logger,
                    ORT_LOGGING_LEVEL_VERBOSE,
                    ("Constant input tensor " + input_name + " has a 0 dimension, excluding from Concat").c_str());
        has_zero_dim = true;
      }
    }

    // Process the input if it doesn't have a 0 dimension
    if (!has_zero_dim) {
      RETURN_IF_ERROR(ProcessInput(qnn_model_wrapper, input, logger, input_names));

      if (have_output_info) {
        std::string& registered_name = input_names.back();
        std::string converted_name;
        RETURN_IF_ERROR(MaybeInsertConcatInputConvert(qnn_model_wrapper, node_unit, registered_name,
                                                      output_info.qnn_data_type, output_info.quant_param,
                                                      do_op_validation, converted_name));
        registered_name = converted_name;
      }
    }
  }

  // If all inputs have 0 dimensions, return an error as Concat requires at least one non-zero dimension input
  RETURN_IF(input_names.empty(), "Concat operation requires at least one input without a 0 dimension");

  return Ort::Status();
}

Ort::Status ConcatOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                         const OrtNodeUnit& node_unit,
                                                         std::vector<std::string>&& input_names,
                                                         const Ort::Logger& logger,
                                                         bool do_op_validation) const {
  if (input_names.size() < 1) {
    return Ort::Status();
  }

  std::vector<std::string> param_tensor_names;

  // Process axis attribute
  int32_t axis = 0;
  RETURN_IF_ERROR(GetCanonicalizedAxisAttribute(qnn_model_wrapper, node_unit, "axis", 0, axis));
  RETURN_IF_ERROR(AddQnnScalar<uint32_t>(qnn_model_wrapper, node_unit.Index(), node_unit.Name(),
                                         static_cast<uint32_t>(axis), QNN_OP_CONCAT_PARAM_AXIS, param_tensor_names));

  // Process outputs
  return ProcessOutputs(qnn_model_wrapper, node_unit,
                        std::move(input_names),
                        std::move(param_tensor_names),
                        logger, do_op_validation, GetQnnOpType(node_unit.OpType()));
}

void CreateConcatOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<ConcatOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
