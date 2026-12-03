// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

class ConstantOfShapeOpBuilder : public BaseOpBuilder {
 public:
  ConstantOfShapeOpBuilder() : BaseOpBuilder("ConstantOfShapeOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(ConstantOfShapeOpBuilder);

  Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger) const override ORT_MUST_USE_RESULT;

 protected:
  // The shape input is a constant consumed at build time, so it is not added as a QNN tensor.
  Ort::Status ProcessInputs(QnnModelWrapper& /*qnn_model_wrapper*/,
                            const OrtNodeUnit& /*node_unit*/,
                            const Ort::Logger& /*logger*/,
                            std::vector<std::string>& /*input_names*/,
                            bool /*do_op_validation*/) const override {
    return Ort::Status();
  }

  Ort::Status ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          std::vector<std::string>&& input_names,
                                          const Ort::Logger& logger,
                                          bool do_op_validation) const override ORT_MUST_USE_RESULT;
};

namespace {

// Largest constant we will materialize on the host and embed in the QNN graph.
// Bigger ones fall back to CPU. Chosen to fit e.g. a 4096x4096 float32 mask.
constexpr size_t kMaxConstantBytes = size_t{64} << 20;  // 64 MiB

struct ConstantOfShapeInfo {
  Qnn_DataType_t output_dtype = QNN_DATATYPE_UNDEFINED;  // QNN type of the node's output tensor.
  Qnn_DataType_t buffer_dtype = QNN_DATATYPE_UNDEFINED;  // QNN type of the static host buffer (int64 is stored as int32).
  std::vector<uint8_t> value_bytes;                      // Raw bytes of one fill value, sized to buffer_dtype.

  std::vector<uint32_t> out_shape;  // Output dimensions, from the constant shape input.
  size_t count = 1;                 // Total number of output elements (product of out_shape).
};

// Returns a buffer of `count` copies of the fill value.
// Writes the value once, then repeatedly copies the already-filled prefix after itself (doubling each step).
std::vector<uint8_t> FillOutput(const ConstantOfShapeInfo& constant_of_shape_info) {
  const size_t element_size = constant_of_shape_info.value_bytes.size();
  const size_t total_bytes = constant_of_shape_info.count * element_size;
  std::vector<uint8_t> out_bytes(total_bytes);
  if (total_bytes == 0) {
    return out_bytes;
  }

  std::memcpy(out_bytes.data(), constant_of_shape_info.value_bytes.data(), element_size);
  for (size_t filled = element_size; filled < total_bytes; filled *= 2) {
    const size_t bytes_to_copy = std::min(filled, total_bytes - filled);
    std::memcpy(out_bytes.data() + filled, out_bytes.data(), bytes_to_copy);
  }
  return out_bytes;
}

// Stores `v` as the fill value and records the output and buffer dtypes together.
template <typename T>
void SetValue(ConstantOfShapeInfo& constant_of_shape_info, T v,
              Qnn_DataType_t output_dtype, Qnn_DataType_t buffer_dtype) {
  static_assert(std::is_trivially_copyable_v<T>, "SetValue requires a trivially copyable type");
  constant_of_shape_info.value_bytes.resize(sizeof(T));
  std::memcpy(constant_of_shape_info.value_bytes.data(), &v, sizeof(T));
  constant_of_shape_info.output_dtype = output_dtype;
  constant_of_shape_info.buffer_dtype = buffer_dtype;
}

Ort::Status ParseValueAttribute(const OrtNodeUnit& node_unit,
                                ConstantOfShapeInfo& constant_of_shape_info) {
  Ort::ConstOpAttr attr;
  const Ort::Status attr_status = Ort::ConstNode(&node_unit.GetNode()).GetAttributeByName("value", attr);

  // ONNX default when "value" is absent: a one-element float32 tensor containing 0.
  // A failed lookup is treated as absent, matching OrtNodeAttrHelper::Get.
  if (!attr_status.IsOK() || nullptr == attr) {
    SetValue(constant_of_shape_info, 0.0f, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_32);
    return Ort::Status();
  }

  Ort::Value v{nullptr};
  RETURN_IF_ERROR(attr.GetTensorAttributeAsOrtValue(v));

  const auto info = v.GetTensorTypeAndShapeInfo();
  const ONNXTensorElementDataType element_type = info.GetElementType();
  RETURN_IF_NOT(info.GetElementCount() == 1, "ConstantOfShape: value must be a one-element tensor");

  switch (element_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      SetValue(constant_of_shape_info, *v.GetTensorData<float>(), QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_FLOAT_32);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      SetValue(constant_of_shape_info, *v.GetTensorData<int32_t>(), QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_32);
      break;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
      // QNN stores the constant as int32 and casts to int64, so the value must fit in int32.
      const int64_t constant_value = *v.GetTensorData<int64_t>();
      constexpr int64_t kI32Min = std::numeric_limits<int32_t>::min();
      constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
      RETURN_IF_NOT(constant_value >= kI32Min && constant_value <= kI32Max,
                    "ConstantOfShape: int64 value exceeds int32 range; not supported by QNN EP.");
      SetValue(constant_of_shape_info, static_cast<int32_t>(constant_value),
               QNN_DATATYPE_INT_64, QNN_DATATYPE_INT_32);
      break;
    }
    default:
      return MAKE_EP_FAIL(("ConstantOfShape: unsupported value type " + std::to_string(element_type) +
                           "; QNN EP supports only float32, int32, and int64.")
                              .c_str());
  }
  return Ort::Status();
}

Ort::Status ValidateAndGetShape(QnnModelWrapper& qnn_model_wrapper,
                                const OrtNodeUnit& node_unit,
                                ConstantOfShapeInfo& constant_of_shape_info) {
  const auto& inputs = node_unit.Inputs();
  RETURN_IF_NOT(inputs.size() == 1, "ConstantOfShape: requires input size == 1");
  RETURN_IF_NOT(qnn_model_wrapper.IsConstantInput(inputs[0].name),
                "ConstantOfShape: input must be constant initializer "
                "Dynamic inputs are not supported by QNN EP");

  TensorInfo input_info;
  RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(inputs[0], input_info));
  RETURN_IF_NOT(input_info.shape.size() == 1, "ConstantOfShape: input must be 1-D");
  RETURN_IF_NOT(input_info.qnn_data_type == QNN_DATATYPE_INT_64,
                "ConstantOfShape: requires dimensions of output tensor to be int64");
  RETURN_IF(input_info.shape[0] == 0, "ConstantOfShape: an empty shape input (scalar output) is not supported");

  std::vector<uint8_t> shape_bytes;
  RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(
      input_info.initializer_tensor, shape_bytes, true, input_info.shape[0] * sizeof(int64_t)));
  std::vector<int64_t> dimensions(shape_bytes.size() / sizeof(int64_t), 0);
  std::memcpy(dimensions.data(), shape_bytes.data(), shape_bytes.size());

  const size_t element_size = constant_of_shape_info.value_bytes.size();
  RETURN_IF_NOT(element_size > 0, "ConstantOfShape: fill value must be parsed before the shape is validated");

  for (const int64_t current_dim : dimensions) {
    RETURN_IF_NOT(current_dim > 0, "ConstantOfShape: requires every dimension to be positive");

    // Check the byte cap before multiplying so the product cannot overflow. The cap also bounds every
    // dimension and the element count far below UINT32_MAX, so the uint32_t cast below is lossless.
    const size_t dim = static_cast<size_t>(current_dim);
    RETURN_IF_NOT(constant_of_shape_info.count <= kMaxConstantBytes / element_size / dim,
                  "ConstantOfShape: output larger than the 64 MiB limit is not supported");

    constant_of_shape_info.out_shape.push_back(static_cast<uint32_t>(dim));
    constant_of_shape_info.count *= dim;
  }
  return Ort::Status();
}

Ort::Status BuildInfo(QnnModelWrapper& qnn_model_wrapper,
                      const OrtNodeUnit& node_unit,
                      ConstantOfShapeInfo& constant_of_shape_info) {
  RETURN_IF_ERROR(ParseValueAttribute(node_unit, constant_of_shape_info));
  return ValidateAndGetShape(qnn_model_wrapper, node_unit, constant_of_shape_info);
}
}  // namespace

Ort::Status ConstantOfShapeOpBuilder::IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                                                    const OrtNodeUnit& node_unit,
                                                    const Ort::Logger& logger) const {
  ConstantOfShapeInfo constant_of_shape_info;
  // Fail fast on cheap ONNX-level checks before the QNN validation pass. BuildInfo runs again in
  // ProcessAttributesAndOutputs; that is cheap because no buffer is filled here.
  RETURN_IF_ERROR(BuildInfo(qnn_model_wrapper, node_unit, constant_of_shape_info));
  return BaseOpBuilder::IsOpSupported(qnn_model_wrapper, node_unit, logger);
}

Ort::Status ConstantOfShapeOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                                  const OrtNodeUnit& node_unit,
                                                                  std::vector<std::string>&& /*input_names*/,
                                                                  const Ort::Logger& /*logger*/,
                                                                  bool do_op_validation) const {
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(outputs.size() == 1, "ConstantOfShape: can have only one output");
  const auto& output_name = outputs[0].name;

  ConstantOfShapeInfo constant_of_shape_info;
  RETURN_IF_ERROR(BuildInfo(qnn_model_wrapper, node_unit, constant_of_shape_info));
  std::vector<uint8_t> out_bytes = FillOutput(constant_of_shape_info);

  // A static tensor cannot be a graph output, so the filled constant feeds a node that produces the output.
  const std::string static_name = utils::UniqueNameGenerator().New(node_unit, "_constant_of_shape");
  QnnTensorWrapper static_tensor(static_name,
                                 QNN_TENSOR_TYPE_STATIC,
                                 constant_of_shape_info.buffer_dtype,
                                 QnnQuantParamsWrapper(),
                                 std::vector<uint32_t>(constant_of_shape_info.out_shape),
                                 std::move(out_bytes));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(static_tensor)),
                "ConstantOfShape: failed to add static-values tensor");

  const bool is_graph_output = qnn_model_wrapper.IsGraphOutput(output_name);
  const Qnn_TensorType_t out_type = is_graph_output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
  QnnTensorWrapper out_tensor(output_name, out_type, constant_of_shape_info.output_dtype,
                              QnnQuantParamsWrapper(),
                              std::vector<uint32_t>(constant_of_shape_info.out_shape));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(out_tensor)),
                "ConstantOfShape: failed to add output tensor");

  // Bridge node from the static buffer to the output:
  //  - int64 output: Cast(INT_32 -> INT_64).
  //  - Otherwise: Reshape, used as an identity because the output shape equals the input shape. Reshape needs
  //    no parameters, unlike an identity Transpose, which would need a permutation param. (Range uses an
  //    identity Transpose; both work. Reshape is used here because it is simpler.)
  const bool needs_cast = constant_of_shape_info.buffer_dtype != constant_of_shape_info.output_dtype;
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit),
                                                QNN_OP_PACKAGE_NAME_QTI_AISW,
                                                needs_cast ? QNN_OP_CAST : QNN_OP_RESHAPE,
                                                {static_name},
                                                {output_name},
                                                {},
                                                do_op_validation),
                needs_cast ? "ConstantOfShape: failed to add Cast node"
                           : "ConstantOfShape: failed to add Reshape node");

  return Ort::Status();
}

void CreateConstantOfShapeOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<ConstantOfShapeOpBuilder>());
}
}  // namespace qnn
}  // namespace onnxruntime
