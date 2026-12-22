// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "core/providers/qnn/builder/qnn_op_types.h"
#include "core/providers/qnn/builder/qnn_node_group/udo_fusion.h"

#include <algorithm>
#include <gsl/gsl>
#include <map>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <QnnOpDef.h>

#include "core/providers/qnn/builder/qnn_model_wrapper.h"
#include "core/providers/qnn/builder/qnn_utils.h"
#include "core/providers/qnn/ort_api.h"

namespace onnxruntime {
namespace qnn {

namespace {

Ort::Status GetIoSlots(const QnnModelWrapper& wrapper, const OrtNodeUnit& target,
                       const std::map<size_t, const OrtNodeUnit*>& input_dqs,
                       const std::map<size_t, const OrtNodeUnit*>& output_qs,
                       std::vector<UDOQDQFusion::IoSlot>& input_slots,
                       std::vector<UDOQDQFusion::IoSlot>& output_slots) {
  const OrtApi& api = wrapper.GetOrtApi();
  std::unordered_set<std::string> reserved;
  auto get_values = [&](const auto* owner, auto count_fn, auto values_fn,
                        std::vector<const OrtValueInfo*>& values) -> Ort::Status {
    size_t count = 0;
    ORT_CXX_RETURN_ON_API_FAIL(count_fn(owner, &count));
    values.resize(count);
    ORT_CXX_RETURN_ON_API_FAIL(values_fn(owner, values.data(), count));
    for (const auto* value : values) {
      if (value != nullptr) {
        const char* name = nullptr;
        ORT_CXX_RETURN_ON_API_FAIL(api.GetValueInfoName(value, &name));
        if (name != nullptr) reserved.emplace(name);
      }
    }
    return Ort::Status();
  };
  std::vector<const OrtValueInfo*> inputs, outputs;
  RETURN_IF_ERROR(get_values(&target.GetNode(), api.Node_GetNumInputs, api.Node_GetInputs, inputs));
  RETURN_IF_ERROR(get_values(&target.GetNode(), api.Node_GetNumOutputs, api.Node_GetOutputs, outputs));
  const bool has_holes = std::find(inputs.begin(), inputs.end(), nullptr) != inputs.end() ||
                         std::find(outputs.begin(), outputs.end(), nullptr) != outputs.end();
  if (has_holes) {
    // Reserve all graph names, including unused inputs, before binding optional slots.
    const OrtGraph* graph = &wrapper.GetOrtGraph();
    std::vector<const OrtValueInfo*> values;
    RETURN_IF_ERROR(get_values(graph, api.Graph_GetNumInputs, api.Graph_GetInputs, values));
    RETURN_IF_ERROR(get_values(graph, api.Graph_GetNumOutputs, api.Graph_GetOutputs, values));
    RETURN_IF_ERROR(get_values(graph, api.Graph_GetNumInitializers, api.Graph_GetInitializers, values));
    size_t count = 0;
    ORT_CXX_RETURN_ON_API_FAIL(api.Graph_GetNumNodes(graph, &count));
    std::vector<const OrtNode*> nodes(count);
    ORT_CXX_RETURN_ON_API_FAIL(api.Graph_GetNodes(graph, nodes.data(), count));
    for (const auto* node : nodes) {
      RETURN_IF_ERROR(get_values(node, api.Node_GetNumInputs, api.Node_GetInputs, values));
      RETURN_IF_ERROR(get_values(node, api.Node_GetNumOutputs, api.Node_GetOutputs, values));
    }
    for (const auto& entry : wrapper.GetModelTensorsMap()) reserved.emplace(entry.first);
  }
  auto bind = [&](const auto& values, const auto& definitions, const auto& edges,
                  bool is_input, auto& slots) -> Ort::Status {
    RETURN_IF(values.size() != definitions.size(), "Custom op I/O metadata does not match the original slots.");
    for (size_t i = 0; i < values.size(); ++i) {
      if (values[i] == nullptr) {
        RETURN_IF(definitions[i].Exists(), "Absent custom op slot has tensor metadata.");
        const std::string base = utils::NodeUnitBaseName(target) +
                                 (is_input ? "_null_input_" : "_null_output_") + std::to_string(i);
        std::string name = base;
        for (size_t suffix = 1; !reserved.emplace(name).second; ++suffix) name = base + "_" + std::to_string(suffix);
        slots.push_back({nullptr, std::move(name)});
      } else {
        RETURN_IF_NOT(definitions[i].Exists(), "Present custom op slot has unrepresentable tensor metadata.");
        const auto edge = edges.find(i);
        const auto* definition = edge == edges.end() ? &definitions[i]
                                 : is_input          ? &edge->second->Inputs()[0]
                                                     : &edge->second->Outputs()[0];
        RETURN_IF_NOT(definition->Exists() && definition->type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED,
                      "Custom op boundary has unrepresentable tensor metadata.");
        if (target.UnitType() == OrtNodeUnit::Type::QDQGroup) {
          // A failed Q/DQ parse must not silently replace the grouped boundary with float I/O.
          for (const auto* node : is_input ? target.GetDQNodes() : target.GetQNodes()) {
            std::vector<const OrtValueInfo*> connected, boundary;
            RETURN_IF_ERROR(get_values(node, is_input ? api.Node_GetNumOutputs : api.Node_GetNumInputs,
                                       is_input ? api.Node_GetOutputs : api.Node_GetInputs, connected));
            if (connected.empty() || connected[0] != values[i]) continue;
            RETURN_IF_ERROR(get_values(node, is_input ? api.Node_GetNumInputs : api.Node_GetNumOutputs,
                                       is_input ? api.Node_GetInputs : api.Node_GetOutputs, boundary));
            RETURN_IF(boundary.empty() || boundary[0] == nullptr || !definition->quant_param.has_value(),
                      "Custom op grouped boundary has unrepresentable quantization metadata.");
            const char* name = nullptr;
            ORT_CXX_RETURN_ON_API_FAIL(api.GetValueInfoName(boundary[0], &name));
            RETURN_IF(name == nullptr || definition->name != name,
                      "Custom op grouped boundary does not match its Q/DQ edge.");
          }
        }
        slots.push_back({definition, definition->name});
      }
    }
    return Ort::Status();
  };
  RETURN_IF_ERROR(bind(inputs, target.Inputs(), input_dqs, true, input_slots));
  return bind(outputs, target.Outputs(), output_qs, false, output_slots);
}

bool SameQuantization(const QnnQuantParamsWrapper& lhs, const QnnQuantParamsWrapper& rhs) {
  const auto& a = lhs.Get();
  const auto& b = rhs.Get();
  if (a.encodingDefinition != b.encodingDefinition || a.quantizationEncoding != b.quantizationEncoding) return false;
  if (a.encodingDefinition != QNN_DEFINITION_DEFINED) return true;
  auto same_scale_offsets = [](const auto* x, const auto* y, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      if (x[i].scale != y[i].scale || x[i].offset != y[i].offset) return false;
    }
    return true;
  };
  switch (a.quantizationEncoding) {
    case QNN_QUANTIZATION_ENCODING_SCALE_OFFSET:
      return same_scale_offsets(&a.scaleOffsetEncoding, &b.scaleOffsetEncoding, 1);
    case QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
      return a.bwScaleOffsetEncoding.bitwidth == b.bwScaleOffsetEncoding.bitwidth &&
             same_scale_offsets(&a.bwScaleOffsetEncoding, &b.bwScaleOffsetEncoding, 1);
    case QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET:
      return a.axisScaleOffsetEncoding.axis == b.axisScaleOffsetEncoding.axis &&
             a.axisScaleOffsetEncoding.numScaleOffsets == b.axisScaleOffsetEncoding.numScaleOffsets &&
             same_scale_offsets(a.axisScaleOffsetEncoding.scaleOffset, b.axisScaleOffsetEncoding.scaleOffset,
                                a.axisScaleOffsetEncoding.numScaleOffsets);
    case QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: {
      const auto& x = a.bwAxisScaleOffsetEncoding;
      const auto& y = b.bwAxisScaleOffsetEncoding;
      if (x.axis != y.axis || x.bitwidth != y.bitwidth || x.numElements != y.numElements) return false;
      for (size_t i = 0; i < x.numElements; ++i) {
        if (x.scales[i] != y.scales[i] || (x.offsets ? x.offsets[i] : 0) != (y.offsets ? y.offsets[i] : 0)) return false;
      }
      return true;
    }
    case QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION: {
      const auto& x = *a.blockwiseExpansion;
      const auto& y = *b.blockwiseExpansion;
      const size_t channels = lhs.GetPerChannelScalesSize();
      if (channels != rhs.GetPerChannelScalesSize() || x.axis != y.axis ||
          x.numBlocksPerAxis != y.numBlocksPerAxis || x.blockScaleBitwidth != y.blockScaleBitwidth ||
          x.blockScaleStorageType != y.blockScaleStorageType ||
          !same_scale_offsets(x.scaleOffsets, y.scaleOffsets, channels)) return false;
      // Init(OrtNodeUnitIODef) produces 8-bit block scales.
      return x.blockScaleStorageType == QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8 &&
             std::equal(x.blocksScale8, x.blocksScale8 + channels * x.numBlocksPerAxis, y.blocksScale8);
    }
    default:
      return false;
  }
}

Ort::Status CheckExclusiveConsumer(const OrtApi& ort_api, const OrtValueInfo* value_info,
                                   const OrtNode* expected_consumer, bool allow_multiple_uses = false) {
  bool is_graph_output = false;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_IsGraphOutput(value_info, &is_graph_output));
  RETURN_IF(is_graph_output, "Cannot fuse a float value that is a graph output.");

  size_t num_consumers = 0;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_GetValueNumConsumers(value_info, &num_consumers));
  RETURN_IF(num_consumers == 0 || (!allow_multiple_uses && num_consumers != 1),
            "Cannot fuse a float value without an exclusive consumer.");
  std::vector<const OrtNode*> consumers(num_consumers);
  std::vector<int64_t> consumer_indices(num_consumers);
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_GetValueConsumers(value_info, consumers.data(),
                                                                 consumer_indices.data(), num_consumers));
  for (const OrtNode* consumer : consumers) {
    RETURN_IF(consumer != expected_consumer, "Cannot fuse a float value consumed outside the UDO candidate.");
  }
  return Ort::Status();
}

Ort::Status GetInputNodeUnits(const QnnModelWrapper& qnn_model_wrapper,
                              const OrtNodeUnit& node_unit,
                              const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_unit_map,
                              const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& qnn_node_group_map,
                              /*out*/ std::map<size_t, const OrtNodeUnit*>& input_node_units) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();
  const OrtNode& node = node_unit.GetNode();

  // input must be of a valid type.
  // Get node inputs
  size_t num_inputs = 0;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetNumInputs(&node, &num_inputs));
  std::vector<const OrtValueInfo*> inputs(num_inputs);
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetInputs(&node, inputs.data(), inputs.size()));

  for (size_t i = 0; i < num_inputs; ++i) {
    const OrtValueInfo* input_value_info = inputs[i];
    if (input_value_info == nullptr) {
      continue;
    }

    // Get the producer of this input
    const OrtNode* input_node = nullptr;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_GetValueProducer(input_value_info, &input_node, nullptr));
    if (input_node != nullptr) {
      const auto input_node_unit_it = node_unit_map.find(input_node);
      RETURN_IF(input_node_unit_it == node_unit_map.end(), "Input node has no OrtNodeUnit mapping.");
      const OrtNodeUnit* input_node_unit = input_node_unit_it->second;
      if (input_node_unit->OpType() != kOpDequantizeLinear) {
        continue;
      }

      RETURN_IF_ERROR(CheckExclusiveConsumer(ort_api, input_value_info, &node, /*allow_multiple_uses=*/true));

      // Check if input quant node has already been handled. Should not be the case if the calling
      // fusion function has been called in topological order, but check to be safe.
      RETURN_IF(qnn_node_group_map.count(input_node_unit) != 0,
                "Input quant node has been added");

      RETURN_IF(input_node_unit->UnitType() != OrtNodeUnit::Type::SingleNode, "Input node is not in single format.");
      input_node_units[i] = input_node_unit;
    }
  }
  return Ort::Status();
}

Ort::Status GetOutputNodeUnits(const QnnModelWrapper& qnn_model_wrapper,
                               const OrtNodeUnit& node_unit,
                               const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_unit_map,
                               const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& qnn_node_group_map,
                               /*out*/ std::map<size_t, const OrtNodeUnit*>& output_node_units) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();
  const OrtNode& node = node_unit.GetNode();

  // Child must be of a valid type.
  // Get node outputs
  size_t num_outputs = 0;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetNumOutputs(&node, &num_outputs));
  std::vector<const OrtValueInfo*> outputs(num_outputs);
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetOutputs(&node, outputs.data(), outputs.size()));

  for (size_t i = 0; i < num_outputs; ++i) {
    const OrtValueInfo* output_value_info = outputs[i];
    if (output_value_info == nullptr) {
      continue;
    }

    // Get the consumer of this output
    size_t num_consumers = 0;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_GetValueNumConsumers(output_value_info, &num_consumers));
    std::vector<const OrtNode*> output_nodes(num_consumers);
    std::vector<int64_t> output_consumer_indices(num_consumers);
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.ValueInfo_GetValueConsumers(output_value_info,
                                                                   output_nodes.data(),
                                                                   output_consumer_indices.data(),
                                                                   num_consumers));
    for (const OrtNode* output_node : output_nodes) {
      if (output_node == nullptr) {
        continue;
      }
      const auto output_node_unit_it = node_unit_map.find(output_node);
      RETURN_IF(output_node_unit_it == node_unit_map.end(), "Output node has no OrtNodeUnit mapping.");
      const OrtNodeUnit* output_node_unit = output_node_unit_it->second;
      if (output_node_unit->OpType() != kOpQuantizeLinear) {
        continue;
      }

      RETURN_IF_ERROR(CheckExclusiveConsumer(ort_api, output_value_info, output_node));
      RETURN_IF(output_consumer_indices[0] != 0, "UDO output is not the QuantizeLinear data input.");
      RETURN_IF(qnn_node_group_map.count(output_node_unit) != 0, "Output quant node has been added.");
      RETURN_IF(output_node_unit->UnitType() != OrtNodeUnit::Type::SingleNode, "Output node is not in single format.");
      output_node_units[i] = output_node_unit;
    }
  }
  return Ort::Status();
}

static Ort::Status CreateOrValidateOnQnn(
    const std::string& op_type,
    const std::string& op_package,
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& node_unit,
    const std::vector<UDOQDQFusion::IoSlot>& input_slots,
    const std::vector<UDOQDQFusion::IoSlot>& output_slots,
    bool do_op_validation,
    const Ort::Logger& logger) {
  const OrtApi& ort_api = qnn_model_wrapper.GetOrtApi();
  const std::string node_name = utils::UniqueNameGenerator().New(node_unit);

  std::vector<std::string> input_names, output_names;
  auto add_slots = [&](const auto& slots, auto& names) -> Ort::Status {
    for (const auto& slot : slots) {
      if (slot.definition == nullptr) {
        if (qnn_model_wrapper.IsQnnTensorWrapperExist(slot.name)) {
          RETURN_IF(qnn_model_wrapper.GetQnnTensorWrapper(slot.name).GetTensorType() != QNN_TENSOR_TYPE_NULL,
                    "Custom op optional slot collides with a live tensor.");
        } else {
          RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(QnnTensorWrapper::MakeNull(slot.name)),
                        "Failed to add null tensor.");
        }
      } else {
        TensorInfo info;
        RETURN_IF_ERROR(qnn_model_wrapper.GetTensorInfo(*slot.definition, info));
        QnnTensorWrapper tensor;
        RETURN_IF_ERROR(qnn_model_wrapper.MakeTensorWrapper(info, slot.name, tensor));
        if (qnn_model_wrapper.IsQnnTensorWrapperExist(slot.name)) {
          const auto& existing = qnn_model_wrapper.GetQnnTensorWrapper(slot.name);
          RETURN_IF(existing.GetTensorType() == QNN_TENSOR_TYPE_NULL ||
                        existing.GetTensorDataType() != tensor.GetTensorDataType() || existing.GetTensorDims() != tensor.GetTensorDims() ||
                        !SameQuantization(existing.GetQnnQuantParams(), tensor.GetQnnQuantParams()),
                    "Custom op tensor name has conflicting type, shape or quantization encoding.");
        } else {
          RETURN_IF_NOT(qnn_model_wrapper.AddTensorWrapper(std::move(tensor)), "Failed to add custom op tensor.");
        }
      }
      names.push_back(slot.name);
    }
    return Ort::Status();
  };
  RETURN_IF_ERROR(add_slots(input_slots, input_names));
  RETURN_IF_ERROR(add_slots(output_slots, output_names));

  // get qnn params
  size_t num_attributes = 0;
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetNumAttributes(&(node_unit.GetNode()), &num_attributes));
  std::vector<const OrtOpAttr*> attributes(num_attributes);
  ORT_CXX_RETURN_ON_API_FAIL(ort_api.Node_GetAttributes(&(node_unit.GetNode()), attributes.data(), attributes.size()));

  OrtNodeAttrHelper node_helper(node_unit);
  std::vector<std::string> param_names;
  for (const OrtOpAttr* attr : attributes) {
    OrtOpAttrType attr_type = ORT_OP_ATTR_UNDEFINED;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.OpAttr_GetType(attr, &attr_type));
    const char* attribute_name;
    ORT_CXX_RETURN_ON_API_FAIL(ort_api.OpAttr_GetName(attr, &attribute_name));
    std::string attr_name = std::string(attribute_name);

    ORT_CXX_LOG(logger,
                ORT_LOGGING_LEVEL_VERBOSE,
                ("Parse attribute name: " + attr_name + " for op " + node_name).c_str());
    switch (attr_type) {
      case ORT_OP_ATTR_FLOAT: {
        auto optional_float = node_helper.GetFloat(attr_name);
        RETURN_IF_NOT(optional_float.has_value(),
                      ("Failed to get values from attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        RETURN_IF_ERROR(AddQnnScalar<float>(qnn_model_wrapper, node_unit.Index(), node_name, optional_float.value(),
                                            attr_name, param_names));
        break;
      }
      case ORT_OP_ATTR_FLOATS: {
        auto optional_floats = node_helper.GetFloats(attr_name);
        RETURN_IF_NOT(optional_floats.has_value(),
                      ("Failed to get values from attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        std::vector<float> floats_data(optional_floats.value().begin(), optional_floats.value().end());
        auto param_wrapper = createQnnParamWrapper<float>(node_unit.Index(), node_name, attr_name,
                                                          {static_cast<uint32_t>(floats_data.size())}, std::move(floats_data));
        param_names.push_back(param_wrapper.GetParamTensorName());
        RETURN_IF_NOT(qnn_model_wrapper.AddParamWrapper(std::move(param_wrapper)),
                      ("Failed to add tensor attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        break;
      }
      case ORT_OP_ATTR_INT: {
        auto optional_int64 = node_helper.GetInt64(attr_name);
        RETURN_IF_NOT(optional_int64.has_value(),
                      ("Failed to get values from attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        RETURN_IF(optional_int64.value() < std::numeric_limits<int32_t>::min() ||
                      optional_int64.value() > std::numeric_limits<int32_t>::max(),
                  "Custom op INT attribute is outside the INT32 package ABI.");
        RETURN_IF_ERROR(AddQnnScalar<int32_t>(qnn_model_wrapper,
                                              node_unit.Index(),
                                              node_name,
                                              static_cast<int32_t>(optional_int64.value()),
                                              attr_name,
                                              param_names));
        break;
      }
      case ORT_OP_ATTR_INTS: {
        auto optional_int64s = node_helper.GetInt64s(attr_name);
        RETURN_IF_NOT(optional_int64s.has_value(),
                      ("Failed to get values from attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        std::vector<int32_t> int32s_data(optional_int64s.value().size(), 0);
        for (size_t i = 0; i < optional_int64s.value().size(); i++) {
          const int64_t value = optional_int64s.value()[i];
          RETURN_IF(value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max(),
                    "Custom op INTS attribute is outside the INT32 package ABI.");
          int32s_data[i] = static_cast<int32_t>(value);
        }
        auto param_wrapper = createQnnParamWrapper<int32_t>(node_unit.Index(), node_name, attr_name,
                                                            {static_cast<uint32_t>(int32s_data.size())}, std::move(int32s_data));
        param_names.push_back(param_wrapper.GetParamTensorName());
        RETURN_IF_NOT(qnn_model_wrapper.AddParamWrapper(std::move(param_wrapper)),
                      ("Failed to add tensor attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        break;
      }
      case ORT_OP_ATTR_STRING: {
        auto optional_string = node_helper.GetString(attr_name);
        RETURN_IF_NOT(optional_string.has_value(),
                      ("Failed to get values from attr " + attr_name +
                       " in op " + node_name + " to qnn_model_wrapper.")
                          .c_str());
        RETURN_IF_ERROR(AddQnnScalar(qnn_model_wrapper, node_unit.Index(), node_name, optional_string.value(),
                                     attr_name, param_names));
        break;
      }
      default: {
        return MAKE_EP_FAIL(("Failed to add scalar attr " + attr_name + " data_type " + std::to_string(attr_type) +
                             " in op " + node_name + " to qnn_model_wrapper.")
                                .c_str());
      }
    }
  }
  RETURN_IF_NOT(qnn_model_wrapper.CreateQnnNode(node_name,
                                                op_package,
                                                op_type,
                                                std::move(input_names),
                                                std::move(output_names),
                                                std::move(param_names),
                                                do_op_validation),
                "Failed to add node.");

  return Ort::Status();
}

}  // namespace

std::unique_ptr<IQnnNodeGroup> UDOQDQFusion::TryFusion(
    const std::string& op_type,
    const std::string& op_package,
    QnnModelWrapper& qnn_model_wrapper,
    const OrtNodeUnit& udo_node_unit,
    const std::unordered_map<const OrtNode*, const OrtNodeUnit*>& node_to_node_unit,
    const std::unordered_map<const OrtNodeUnit*, const IQnnNodeGroup*>& node_unit_to_qnn_node_group,
    const Ort::Logger& logger,
    Mode mode) {
  const bool fuse_qdq = mode == Mode::Fused;
  const std::string diagnostic = "UDO node '" + udo_node_unit.Name() + "', package '" + op_package +
                                 "', candidate " + (mode == Mode::Grouped ? "grouped" : fuse_qdq ? "fused"
                                                                                                 : "unfused");
  const bool is_qdq_group = udo_node_unit.UnitType() == OrtNodeUnit::Type::QDQGroup;
  if (is_qdq_group && (udo_node_unit.GetRedundantClipNode() || udo_node_unit.GetOutputReshapeNode())) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                (diagnostic + " rejected: existing QDQ groups with extra Clip/Reshape nodes are not supported.").c_str());
    return nullptr;
  }
  // find all input DequantizeLinear nodes
  std::map<size_t, const OrtNodeUnit*> input_node_units;
  // find all output QuantizeLinear nodes
  std::map<size_t, const OrtNodeUnit*> output_node_units;
  if (fuse_qdq) {
    Ort::Status status = GetInputNodeUnits(qnn_model_wrapper, udo_node_unit, node_to_node_unit, node_unit_to_qnn_node_group, input_node_units);
    if (!status.IsOK()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (diagnostic + " rejected: " + status.GetErrorMessage()).c_str());
      return nullptr;
    }
    status = GetOutputNodeUnits(qnn_model_wrapper, udo_node_unit, node_to_node_unit, node_unit_to_qnn_node_group, output_node_units);
    if (!status.IsOK()) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (diagnostic + " rejected: " + status.GetErrorMessage()).c_str());
      return nullptr;
    }
  }

  if (fuse_qdq && input_node_units.empty() && output_node_units.empty()) {
    return nullptr;  // The caller will validate the identical unfused I/O once.
  }

  std::vector<IoSlot> input_slots, output_slots;
  Ort::Status status = GetIoSlots(qnn_model_wrapper, udo_node_unit, input_node_units, output_node_units,
                                  input_slots, output_slots);
  if (status.IsOK()) {
    status = CreateOrValidateOnQnn(op_type, op_package, qnn_model_wrapper, udo_node_unit,
                                   input_slots, output_slots, true, logger);
  }
  if (!status.IsOK()) {
    ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE, (diagnostic + " rejected: " + status.GetErrorMessage()).c_str());
    if (!fuse_qdq || is_qdq_group) {
      ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_VERBOSE,
                  ("No UDO candidate accepted for node '" + udo_node_unit.Name() +
                   "' in package '" + op_package + "'; continuing with remaining candidates or native support checks.")
                      .c_str());
    }
    return nullptr;
  }

  ORT_CXX_LOG(logger, ORT_LOGGING_LEVEL_INFO, (diagnostic + " passed validation.").c_str());
  return std::make_unique<UDOQDQFusion>(op_type, op_package, input_node_units, udo_node_unit, output_node_units,
                                        std::move(input_slots), std::move(output_slots));
}

UDOQDQFusion::UDOQDQFusion(
    const std::string& op_type,
    const std::string& op_package,
    const std::map<size_t, const OrtNodeUnit*>& input_node_units,
    const OrtNodeUnit& node_unit,
    const std::map<size_t, const OrtNodeUnit*>& output_node_units,
    std::vector<IoSlot> input_slots,
    std::vector<IoSlot> output_slots)
    : op_type_(op_type),
      op_package_(op_package),
      node_unit_(&node_unit),
      input_slots_(std::move(input_slots)),
      output_slots_(std::move(output_slots)) {
  // only return input dq nodes / node unit / output q nodes since they are the same group
  for (auto& input_node_unit : input_node_units) {
    if (std::find(all_nodes_.begin(), all_nodes_.end(), input_node_unit.second) == all_nodes_.end()) {
      all_nodes_.push_back(input_node_unit.second);
    }
  }
  all_nodes_.push_back(node_unit_);
  for (auto& output_node_unit : output_node_units) {
    all_nodes_.push_back(output_node_unit.second);
  }
}
Ort::Status UDOQDQFusion::IsSupported(QnnModelWrapper& qmw, const Ort::Logger& logger) const {
  return CreateOrValidateOnQnn(op_type_, op_package_, qmw, *node_unit_, input_slots_, output_slots_, true, logger);
}

Ort::Status UDOQDQFusion::AddToModelBuilder(QnnModelWrapper& qmw, const Ort::Logger& logger) const {
  return CreateOrValidateOnQnn(op_type_, op_package_, qmw, *node_unit_, input_slots_, output_slots_, false, logger);
}

gsl::span<const OrtNodeUnit* const> UDOQDQFusion::GetNodeUnits() const {
  return gsl::make_span<const OrtNodeUnit* const>(all_nodes_.data(), all_nodes_.size());
}

const OrtNodeUnit* UDOQDQFusion::GetTargetNodeUnit() const {
  return node_unit_;
}

}  // namespace qnn
}  // namespace onnxruntime
