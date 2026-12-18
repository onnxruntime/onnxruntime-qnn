// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/qnn_utils.h"

namespace onnxruntime {
namespace qnn {

namespace {

std::string NewTriluTensorName(QnnModelWrapper& qnn_model_wrapper,
                               const OrtNodeUnit& node_unit,
                               const std::string& suffix) {
  const auto is_used = [&](const std::string& name) {
    if (qnn_model_wrapper.IsTensorNameInUse(name)) {
      return true;
    }
    for (const auto& input : node_unit.Inputs()) {
      if (input.name == name) return true;
    }
    for (const auto& output : node_unit.Outputs()) {
      if (output.name == name) return true;
    }
    return false;
  };
  // The shared generator tracks generated names only. Also reserve ONNX values
  // so AddTensorWrapper cannot silently reuse a model tensor for an intermediate.
  std::string name;
  do {
    name = utils::UniqueNameGenerator().New(node_unit, suffix);
  } while (is_used(name));
  return name;
}

}  // namespace

class TriluOpBuilder : public BaseOpBuilder {
 public:
  TriluOpBuilder() : BaseOpBuilder("TriluOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(TriluOpBuilder);

  Ort::Status IsOpSupported(QnnModelWrapper& qnn_model_wrapper,
                            const OrtNodeUnit& node_unit,
                            const Ort::Logger& logger) const override ORT_MUST_USE_RESULT {
    // k is a host-only INT64 parameter, so validate the emitted Select instead of
    // applying the generic input datatype checks to it.
    return AddToModelBuilder(qnn_model_wrapper, node_unit, logger, true);
  }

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

Ort::Status TriluOpBuilder::ProcessInputs(QnnModelWrapper& qnn_model_wrapper,
                                          const OrtNodeUnit& node_unit,
                                          const Ort::Logger& logger,
                                          std::vector<std::string>& input_names,
                                          bool do_op_validation) const {
  const auto& inputs = node_unit.Inputs();
  const auto& outputs = node_unit.Outputs();
  RETURN_IF_NOT(inputs.size() >= 1 && inputs.size() <= 2 && inputs[0].Exists(),
                "QNN Trilu requires x and an optional scalar k input.");
  RETURN_IF_NOT(outputs.size() == 1 && outputs[0].Exists(), "QNN Trilu requires exactly one output.");
  RETURN_IF(node_unit.UnitType() != OrtNodeUnit::Type::SingleNode ||
                inputs[0].quant_param.has_value() || outputs[0].quant_param.has_value(),
            "QNN Trilu does not support QDQ or quantized tensors.");
  RETURN_IF_NOT(inputs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                    inputs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16,
                "QNN Trilu supports only float32 and float16 tensors.");
  RETURN_IF_NOT(outputs[0].type == inputs[0].type,
                "QNN Trilu requires matching input and output data types.");
  RETURN_IF_NOT(inputs[0].shape.has_value() && inputs[0].shape->size() >= 2 && inputs[0].shape->size() <= 5,
                "QNN Trilu requires a static input shape of rank 2 through 5.");
  RETURN_IF_NOT(outputs[0].shape == inputs[0].shape,
                "QNN Trilu requires identical static input and output shapes.");

  const bool is_float32 = inputs[0].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  const Qnn_DataType_t data_type = is_float32 ? QNN_DATATYPE_FLOAT_32 : QNN_DATATYPE_FLOAT_16;
  const size_t element_size = is_float32 ? sizeof(float) : sizeof(uint16_t);
  constexpr uint64_t max_tensor_bytes = std::numeric_limits<uint32_t>::max();
  const uint64_t max_tensor_elements = max_tensor_bytes / element_size;
  uint64_t element_count = 1;
  std::vector<uint32_t> shape;
  shape.reserve(inputs[0].shape->size());
  for (int64_t dim : *inputs[0].shape) {
    RETURN_IF_NOT(dim > 0 && static_cast<uint64_t>(dim) <= std::numeric_limits<uint32_t>::max(),
                  "QNN Trilu requires positive static dimensions representable as uint32.");
    RETURN_IF_NOT(static_cast<uint64_t>(dim) <= max_tensor_elements / element_count,
                  "QNN Trilu input exceeds the QNN uint32 tensor byte-size limit.");
    element_count *= static_cast<uint64_t>(dim);
    shape.push_back(static_cast<uint32_t>(dim));
  }

  const int64_t upper = OrtNodeAttrHelper(node_unit).Get("upper", static_cast<int64_t>(1));
  RETURN_IF_NOT(upper == 0 || upper == 1, "QNN Trilu upper must be 0 or 1.");
  int64_t k = 0;
  if (inputs.size() == 2 && inputs[1].Exists()) {
    RETURN_IF_NOT(inputs[1].type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 &&
                      !inputs[1].quant_param.has_value() && inputs[1].shape.has_value() && inputs[1].shape->empty(),
                  "QNN Trilu k must be an INT64 scalar.");
    RETURN_IF_NOT(qnn_model_wrapper.IsConstantInput(inputs[1].name),
                  "QNN Trilu requires constant k; dynamic k is not supported.");
    const OrtValueInfo* k_tensor = qnn_model_wrapper.GetConstantTensor(inputs[1].name);
    RETURN_IF(k_tensor == nullptr, "QNN Trilu could not read the constant k initializer.");
    std::vector<uint8_t> k_bytes;
    RETURN_IF_ERROR(qnn_model_wrapper.UnpackInitializerData(k_tensor, k_bytes, true, sizeof(k)));
    std::memcpy(&k, k_bytes.data(), sizeof(k));
  }

  const uint32_t rows = shape[shape.size() - 2];
  const uint32_t columns = shape.back();
  const uint64_t mask_size = static_cast<uint64_t>(rows) * columns;
  std::vector<uint8_t> mask_bytes;
  RETURN_IF_NOT(mask_size <= max_tensor_bytes && mask_size <= mask_bytes.max_size(),
                "QNN Trilu mask exceeds the supported static tensor size.");
  try {
    mask_bytes.resize(static_cast<size_t>(mask_size));
  } catch (const std::bad_alloc&) {
    return MAKE_EP_FAIL("QNN Trilu could not allocate the static triangular mask.");
  }
  for (uint32_t row = 0; row < rows; ++row) {
    for (uint32_t column = 0; column < columns; ++column) {
      // Both indices fit uint32. Subtract in INT64 and compare k directly so
      // even INT64_MIN/MAX k cannot overflow or be narrowed.
      const int64_t diagonal = static_cast<int64_t>(column) - static_cast<int64_t>(row);
      mask_bytes[static_cast<size_t>(row) * columns + column] =
          static_cast<uint8_t>(upper == 1 ? diagonal >= k : diagonal <= k);
    }
  }

  // Only x is registered as an ONNX input. k never reaches ProcessInt64Tensors.
  RETURN_IF_ERROR(ProcessInput(qnn_model_wrapper, inputs[0], logger, input_names));
  std::vector<uint32_t> select_shape = shape;
  if (shape.size() == 5) {
    // HTP Select does not reliably broadcast a rank-5 mask. Collapse only the
    // leading batch axes, keeping the final matrix axes intact.
    const uint32_t batch = static_cast<uint32_t>(element_count / mask_size);
    select_shape = {batch, rows, columns};
    const std::string reshaped_input_name = NewTriluTensorName(qnn_model_wrapper, node_unit, "_trilu_reshape_input");
    RETURN_IF_ERROR(qnn_model_wrapper.AddReshapeNode(input_names[0], reshaped_input_name, shape, select_shape,
                                                     data_type, QnnQuantParamsWrapper(), do_op_validation,
                                                     qnn_model_wrapper.IsGraphInput(input_names[0]), false));
    input_names[0] = reshaped_input_name;
  }
  std::vector<uint32_t> mask_shape(select_shape.size(), 1);
  mask_shape[mask_shape.size() - 2] = rows;
  mask_shape.back() = columns;
  const std::string mask_name = NewTriluTensorName(qnn_model_wrapper, node_unit, "_trilu_mask");
  QnnTensorWrapper mask_tensor(mask_name, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_BOOL_8,
                               QnnQuantParamsWrapper(), std::move(mask_shape), std::move(mask_bytes));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(mask_tensor)),
                "QNN Trilu failed to add the static triangular mask tensor.");
  input_names.push_back(mask_name);

  // All-zero bytes encode positive zero in both IEEE float16 and float32.
  const std::string zero_name = NewTriluTensorName(qnn_model_wrapper, node_unit, "_trilu_zero");
  QnnTensorWrapper zero_tensor(zero_name, QNN_TENSOR_TYPE_STATIC, data_type,
                               QnnQuantParamsWrapper(), std::vector<uint32_t>{1},
                               std::vector<uint8_t>(element_size, 0));
  RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(zero_tensor)),
                "QNN Trilu failed to add the positive-zero tensor.");
  input_names.push_back(zero_name);
  return Ort::Status();
}

Ort::Status TriluOpBuilder::ProcessAttributesAndOutputs(QnnModelWrapper& qnn_model_wrapper,
                                                        const OrtNodeUnit& node_unit,
                                                        std::vector<std::string>&& input_names,
                                                        const Ort::Logger& logger,
                                                        bool do_op_validation) const {
  // Select chooses positive zero for discarded values without arithmetic on x.
  if (node_unit.Inputs()[0].shape->size() == 5) {
    const QnnTensorWrapper& input_tensor = qnn_model_wrapper.GetQnnTensorWrapper(input_names[0]);
    const std::vector<uint32_t> select_shape = input_tensor.GetTensorDims();
    const Qnn_DataType_t data_type = input_tensor.GetTensorDataType();
    const std::string selected_name = NewTriluTensorName(qnn_model_wrapper, node_unit, "_trilu_select_output");
    QnnTensorWrapper selected_tensor(selected_name, QNN_TENSOR_TYPE_NATIVE, data_type,
                                     QnnQuantParamsWrapper(), std::vector<uint32_t>(select_shape));
    RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(selected_tensor)),
                  "QNN Trilu failed to add the rank-3 Select output tensor.");
    std::swap(input_names[0], input_names[1]);
    RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(utils::UniqueNameGenerator().New(node_unit),
                                                  QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OP_ELEMENT_WISE_SELECT,
                                                  std::move(input_names), {selected_name}, {}, do_op_validation),
                  "QNN Trilu rank-3 ElementWiseSelect validation or creation failed.");
    TensorInfo output_info = {};
    RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(node_unit.Outputs()[0], output_info));
    return qnn_model_wrapper.AddReshapeNode(selected_name, node_unit.Outputs()[0].name,
                                            select_shape, output_info.shape, data_type,
                                            QnnQuantParamsWrapper(), do_op_validation, false,
                                            qnn_model_wrapper.IsGraphOutput(node_unit.Outputs()[0].name));
  }
  std::swap(input_names[0], input_names[1]);
  auto status = ProcessOutputs(qnn_model_wrapper, node_unit, std::move(input_names), {},
                               logger, do_op_validation, QNN_OP_ELEMENT_WISE_SELECT);
  RETURN_IF_NOT(status.IsOK(),
                ("QNN Trilu ElementWiseSelect validation or creation failed: " + status.GetErrorMessage()).c_str());
  return Ort::Status();
}

void CreateTriluOpBuilder(const std::string& op_type, OpBuilderRegistrations& op_registrations) {
  op_registrations.AddOpBuilder(op_type, std::make_unique<TriluOpBuilder>());
}

}  // namespace qnn
}  // namespace onnxruntime
