// Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: MIT

#include <cmath>
#include <limits>

#include "core/providers/qnn/builder/op_builder_factory.h"
#include "core/providers/qnn/builder/opbuilder/base_op_builder.h"
#include "core/providers/qnn/builder/opbuilder/rnn_op_utils.h"

namespace onnxruntime {
namespace qnn {

#ifdef QNN_HTP_GROUP_QUERY_ATTENTION_AVAILABLE
class MultiHeadLatentAttentionOpBuilder : public BaseOpBuilder {
 public:
  MultiHeadLatentAttentionOpBuilder() : BaseOpBuilder("MultiHeadLatentAttentionOpBuilder") {}
  ORT_DISALLOW_COPY_ASSIGNMENT_AND_MOVE(MultiHeadLatentAttentionOpBuilder);

 protected:
  Ort::Status IsOpSupported(QnnModelWrapper& model, const OrtNodeUnit& node,
                            const Ort::Logger& logger) const override {
    RETURN_IF_NOT(model.GetQnnBackendType() == QnnBackendType::HTP,
                  "MultiHeadLatentAttention is supported only on HTP");
    const auto& inputs = node.Inputs();
    const auto& outputs = node.Outputs();
    RETURN_IF_NOT(inputs.size() == 5 && inputs[0].Exists() && inputs[1].Exists() &&
                      inputs[3].Exists() && inputs[4].Exists(),
                  "MultiHeadLatentAttention requires query, key and sequence lengths");
    RETURN_IF_NOT(!outputs.empty() && outputs.size() <= 2 && outputs[0].Exists(),
                  "MultiHeadLatentAttention requires output and an optional present_kv");
    OrtNodeAttrHelper attrs(node);
    const int64_t heads = attrs.Get("num_heads", int64_t{0});
    const int64_t value_size = attrs.Get("v_head_size", int64_t{0});
    const int64_t offset = attrs.Get("v_offset", int64_t{0});
    RETURN_IF_NOT(heads > 0 && heads <= std::numeric_limits<uint32_t>::max() &&
                      value_size > 0 && offset >= 0 && attrs.HasAttr("scale"),
                  "Invalid or missing MLA attributes");
    const float scale = attrs.Get("scale", 0.0f);
    RETURN_IF_NOT(std::isfinite(scale) && scale > 0.0f, "MLA scale must be finite and positive");
    TensorInfo query{}, key{}, lengths{}, total{}, output{};
    RETURN_IF_ERROR(model.GetTensorInfo(inputs[0], query));
    RETURN_IF_ERROR(model.GetTensorInfo(inputs[1], key));
    RETURN_IF_ERROR(model.GetTensorInfo(inputs[3], lengths));
    RETURN_IF_ERROR(model.GetTensorInfo(inputs[4], total));
    RETURN_IF_ERROR(model.GetTensorInfo(outputs[0], output));
    RETURN_IF_NOT(query.shape.size() == 3 && key.shape.size() == 3 && output.shape.size() == 3,
                  "MLA query, key and output must have rank 3");
    const auto& q = query.shape;
    const auto& k = key.shape;
    RETURN_IF_NOT(q[0] > 0 && q[1] > 0 && k[2] > 0 && q[0] == k[0] && q[1] == k[1] &&
                      static_cast<uint64_t>(q[2]) == static_cast<uint64_t>(heads) * k[2] &&
                      offset < k[2] && value_size <= k[2] - offset &&
                      output.shape[0] == q[0] && output.shape[1] == q[1] &&
                      static_cast<uint64_t>(output.shape[2]) == static_cast<uint64_t>(heads) * value_size,
                  "Invalid MLA shapes or value slice");
    RETURN_IF_NOT((query.qnn_data_type == QNN_DATATYPE_FLOAT_16 || query.qnn_data_type == QNN_DATATYPE_FLOAT_32) &&
                      key.qnn_data_type == query.qnn_data_type && output.qnn_data_type == query.qnn_data_type,
                  "MLA supports matching FP16 or FP32 query, key and output");
    RETURN_IF_NOT(lengths.qnn_data_type == QNN_DATATYPE_INT_32 && lengths.shape == std::vector<uint32_t>{q[0]} &&
                      total.qnn_data_type == QNN_DATATYPE_INT_32 &&
                      (total.shape.empty() || total.shape == std::vector<uint32_t>{1}),
                  "Invalid MLA sequence length tensors");
    for (size_t i = 0; i < 2; ++i) {
      const auto& cache = i == 0 ? inputs[2] : (outputs.size() > 1 ? outputs[1] : inputs[2]);
      if (!cache.Exists()) {
        continue;
      }
      TensorInfo info{};
      RETURN_IF_ERROR(model.GetTensorInfo(cache, info));
      RETURN_IF_NOT(info.shape.size() == 4 && info.shape[0] == q[0] && info.shape[1] == 1 &&
                        info.shape[2] > 0 && info.shape[3] == k[2] && info.qnn_data_type == query.qnn_data_type,
                    "Invalid MLA cache shape or type");
    }
    return AddToModelBuilder(model, node, logger, true);
  }

  Ort::Status ProcessInputs(QnnModelWrapper& model, const OrtNodeUnit& node, const Ort::Logger& logger,
                            std::vector<std::string>& names, bool do_op_validation) const override {
    ORT_UNUSED_PARAMETER(do_op_validation);
    const auto& inputs = node.Inputs();
    for (const size_t index : {0u, 3u, 4u, 1u, 1u, 2u, 2u}) {
      if (!inputs[index].Exists()) {
        const auto name = utils::UniqueNameGenerator().New(node, "_null");
        RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper::MakeNull(name)), "Failed to add null MLA input");
        names.push_back(name);
        continue;
      }
      if (index == 4) {
        // GQA requires a scalar; HTP Reshape cannot produce rank 0.
        const auto& name = inputs[index].name;
        if (!model.IsQnnTensorWrapperExist(name)) {
          TensorInfo info{};
          RETURN_IF_ERROR(model.GetTensorInfo(inputs[index], info));
          info.shape.clear();
          QnnTensorWrapper wrapper;
          RETURN_IF_ERROR(model.MakeTensorWrapper(info, name, wrapper));
          RETURN_IF_NOT(model.AddTensorWrapper(std::move(wrapper)), "Failed to add MLA sequence length scalar");
        } else {
          RETURN_IF_NOT(model.GetQnnTensorWrapper(name).GetTensorDims().empty(),
                        "MLA total sequence length is shared with a non-scalar QNN tensor");
        }
        names.push_back(name);
      } else {
        RETURN_IF_ERROR(ProcessInput(model, inputs[index], logger, names));
      }
    }
    for (size_t i = names.size(); i < 10; ++i) {
      const auto name = utils::UniqueNameGenerator().New(node, "_null");
      RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper::MakeNull(name)), "Failed to add null MLA input");
      names.push_back(name);
    }
    return Ort::Status();
  }

  Ort::Status ProcessAttributesAndOutputs(QnnModelWrapper& model, const OrtNodeUnit& node,
                                          std::vector<std::string>&& inputs, const Ort::Logger& logger,
                                          bool validation) const override {
    ORT_UNUSED_PARAMETER(logger);
    OrtNodeAttrHelper attrs(node);
    const uint32_t heads = SafeInt<uint32_t>(attrs.Get("num_heads", int64_t{0}));
    const uint32_t value_size = SafeInt<uint32_t>(attrs.Get("v_head_size", int64_t{0}));
    const int32_t offset = SafeInt<int32_t>(attrs.Get("v_offset", int64_t{0}));
    TensorInfo query{};
    RETURN_IF_ERROR(model.GetTensorInfo(node.Inputs()[0], query));
    const auto& q = query.shape;
    const uint32_t width = q[2] / heads;
    const auto full_output = utils::UniqueNameGenerator().New(node, "_full_output");
    RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper(full_output, QNN_TENSOR_TYPE_NATIVE,
                                                          query.qnn_data_type, QnnQuantParamsWrapper{},
                                                          std::vector<uint32_t>(q))),
                  "Failed to add MLA attention output");
    TensorInfo cache{};
    const bool has_present = node.Outputs().size() > 1 && node.Outputs()[1].Exists();
    if (has_present) {
      RETURN_IF_ERROR(model.GetTensorInfo(node.Outputs()[1], cache));
    } else if (node.Inputs()[2].Exists()) {
      RETURN_IF_ERROR(model.GetTensorInfo(node.Inputs()[2], cache));
    } else {
      cache.shape = {q[0], 1, q[1], width};
      cache.qnn_data_type = query.qnn_data_type;
    }
    std::vector<std::string> outputs{full_output};
    // shortcut: GQA computes full-width values and an extra cache, replace with native MLA when QNN exposes it.
    for (size_t i = 0; i < 2; ++i) {
      const auto name = i == 0 && has_present ? node.Outputs()[1].name
                                              : utils::UniqueNameGenerator().New(node, "_cache");
      const auto type = model.IsGraphOutput(name) ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE;
      RETURN_IF_NOT(model.AddTensorWrapper(QnnTensorWrapper(name, type, cache.qnn_data_type,
                                                            QnnQuantParamsWrapper{}, std::vector<uint32_t>(cache.shape))),
                    "Failed to add MLA cache output");
      outputs.push_back(name);
    }
    std::vector<std::string> params;
    RETURN_IF_ERROR(AddQnnScalar(model, node.Index(), node.Name(), heads,
                                 QNN_OP_GROUP_QUERY_ATTENTION_PARAM_NUM_HEADS, params));
    RETURN_IF_ERROR(AddQnnScalar(model, node.Index(), node.Name(), uint32_t{1},
                                 QNN_OP_GROUP_QUERY_ATTENTION_PARAM_KV_NUM_HEADS, params));
    RETURN_IF_ERROR(AddQnnScalar(model, node.Index(), node.Name(), uint32_t{0},
                                 QNN_OP_GROUP_QUERY_ATTENTION_PARAM_DO_ROTARY, params));
    RETURN_IF_ERROR(AddQnnScalar(model, node.Index(), node.Name(), attrs.Get("scale", 0.0f),
                                 QNN_OP_GROUP_QUERY_ATTENTION_PARAM_SCALE, params));
    RETURN_IF_NOT(model.CreateQnnNode(utils::UniqueNameGenerator().New(node), QNN_OP_PACKAGE_NAME_QTI_AISW,
                                      QNN_OP_GROUP_QUERY_ATTENTION, std::move(inputs), std::move(outputs),
                                      std::move(params), validation),
                  "Failed to add MLA attention node");
    const auto reshaped = utils::UniqueNameGenerator().New(node, "_heads");
    const auto sliced = utils::UniqueNameGenerator().New(node, "_values");
    const std::vector<uint32_t> full_shape{q[0], q[1], heads, width};
    const std::vector<uint32_t> value_shape{q[0], q[1], heads, value_size};
    RETURN_IF_ERROR(model.AddReshapeNode(full_output, reshaped, q, full_shape, query.qnn_data_type,
                                         QnnQuantParamsWrapper{}, validation, false));
    const std::vector<std::vector<int32_t>> ranges{{0, SafeInt<int32_t>(q[0]), 1},
                                                   {0, SafeInt<int32_t>(q[1]), 1},
                                                   {0, SafeInt<int32_t>(heads), 1},
                                                   {offset, SafeInt<int32_t>(static_cast<uint64_t>(offset) + value_size), 1}};
    RETURN_IF_ERROR(rnn_utils::AddStridedSlice(model, node, reshaped, sliced, full_shape, value_shape, ranges,
                                               0, 0, 0, 0, query.qnn_data_type, QnnQuantParamsWrapper{},
                                               validation, false, false));
    const auto& output_name = node.Outputs()[0].name;
    TensorInfo output{};
    RETURN_IF_ERROR(model.GetTensorInfo(node.Outputs()[0], output));
    return model.AddReshapeNode(sliced, output_name, value_shape, output.shape, query.qnn_data_type,
                                QnnQuantParamsWrapper{}, validation, false, model.IsGraphOutput(output_name));
  }
};

void CreateMultiHeadLatentAttentionOpBuilder(const std::string& op_type, OpBuilderRegistrations& registrations) {
  registrations.AddOpBuilder(op_type, std::make_unique<MultiHeadLatentAttentionOpBuilder>());
}
#else
void CreateMultiHeadLatentAttentionOpBuilder(const std::string& op_type, OpBuilderRegistrations& registrations) {
  ORT_UNUSED_PARAMETER(op_type);
  ORT_UNUSED_PARAMETER(registrations);
}
#endif

}  // namespace qnn
}  // namespace onnxruntime
